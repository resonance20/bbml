import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange

from bbml.foundations.flux.datamodels import FluxConfig


class RotaryPositionEmbedding(nn.Module):
    """3D Rotary Position Embeddings for (time, height, width) dimensions"""

    def __init__(self, dim: int, theta: int = 10000, axes_dim: list[int] = [16, 56, 56]):
        super().__init__()
        self.dim = dim
        self.theta = theta
        self.axes_dim = axes_dim

        # axes_dim splits the dimension across [time_dim, height_dim, width_dim]
        assert sum(axes_dim) == dim, f"Sum of axes_dim {sum(axes_dim)} must equal dim {dim}"

    def forward(self, x: torch.Tensor, positions: tuple[torch.Tensor, torch.Tensor, torch.Tensor]):
        """
        Args:
            x: [B, N, D] tensor
            positions: tuple of (t_pos [B, N], h_pos [B, N], w_pos [B, N])

        Returns:
            x with rotary position embeddings applied [B, N, D]
        """
        t_pos, h_pos, w_pos = positions
        device = x.device
        dtype = x.dtype

        # Split dimensions for each axis
        t_dim, h_dim, w_dim = self.axes_dim
        x_t, x_h, x_w = torch.split(x, [t_dim, h_dim, w_dim], dim=-1)

        # Apply RoPE to each component
        x_t = self._apply_rope_1d(x_t, t_pos, t_dim)
        x_h = self._apply_rope_1d(x_h, h_pos, h_dim)
        x_w = self._apply_rope_1d(x_w, w_pos, w_dim)

        # Concatenate back
        return torch.cat([x_t, x_h, x_w], dim=-1)

    def _apply_rope_1d(self, x: torch.Tensor, pos: torch.Tensor, dim: int):
        """Apply 1D RoPE to a tensor"""
        # Create frequency bands
        freqs = 1.0 / (self.theta ** (torch.arange(0, dim, 2, device=x.device, dtype=x.dtype) / dim))

        # Compute angles: pos [B, N] -> [B, N, dim//2]
        angles = pos.unsqueeze(-1) * freqs.unsqueeze(0).unsqueeze(0)

        # Compute sin and cos
        cos_angles = torch.cos(angles)
        sin_angles = torch.sin(angles)

        # Split x into even and odd indices
        x_even = x[..., 0::2]  # [B, N, dim//2]
        x_odd = x[..., 1::2]  # [B, N, dim//2]

        # Apply rotation
        x_rotated_even = x_even * cos_angles - x_odd * sin_angles
        x_rotated_odd = x_even * sin_angles + x_odd * cos_angles

        # Interleave back
        x_out = torch.stack([x_rotated_even, x_rotated_odd], dim=-1)
        x_out = rearrange(x_out, '... d two -> ... (d two)')

        return x_out


class TimestepEmbedder(nn.Module):
    """Embeds scalar timesteps into vector representations using sinusoidal encoding"""

    def __init__(self, hidden_size: int, frequency_embedding_size: int = 256):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(frequency_embedding_size, hidden_size),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size),
        )
        self.frequency_embedding_size = frequency_embedding_size

    @staticmethod
    def timestep_embedding(t: torch.Tensor, dim: int, max_period: int = 10000):
        """
        Create sinusoidal timestep embeddings.
        Args:
            t: [B] tensor of timesteps
            dim: output dimension
            max_period: controls the minimum frequency of the embeddings
        Returns:
            [B, dim] tensor of positional embeddings
        """
        half = dim // 2
        freqs = torch.exp(
            -math.log(max_period) * torch.arange(start=0, end=half, dtype=torch.float32, device=t.device) / half
        )
        args = t[:, None].float() * freqs[None]
        embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if dim % 2:
            embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
        return embedding

    def forward(self, t: torch.Tensor):
        """
        Args:
            t: [B] timesteps
        Returns:
            [B, hidden_size] embeddings
        """
        t_freq = self.timestep_embedding(t, self.frequency_embedding_size)
        t_emb = self.mlp(t_freq)
        return t_emb


class AdaLayerNormZero(nn.Module):
    """
    Adaptive Layer Normalization with zero initialization for modulation.
    Used for conditioning on timestep and pooled text embeddings.
    """

    def __init__(self, hidden_size: int, conditioning_dim: int):
        super().__init__()
        self.norm = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.linear = nn.Linear(conditioning_dim, 6 * hidden_size)

        # Zero initialization for stable training
        nn.init.zeros_(self.linear.weight)
        nn.init.zeros_(self.linear.bias)

    def forward(self, x: torch.Tensor, conditioning: torch.Tensor):
        """
        Args:
            x: [B, N, D] input tensor
            conditioning: [B, conditioning_dim] conditioning vector (timestep + text pooling)

        Returns:
            modulated tensor, gate parameters
        """
        # Compute modulation parameters
        params = self.linear(conditioning)  # [B, 6*D]
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = params.chunk(6, dim=-1)

        # Normalize
        x_norm = self.norm(x)

        return {
            'x_norm': x_norm,
            'shift_msa': shift_msa.unsqueeze(1),
            'scale_msa': scale_msa.unsqueeze(1),
            'gate_msa': gate_msa.unsqueeze(1),
            'shift_mlp': shift_mlp.unsqueeze(1),
            'scale_mlp': scale_mlp.unsqueeze(1),
            'gate_mlp': gate_mlp.unsqueeze(1),
        }


class MLP(nn.Module):
    """Feed-forward network with GELU activation"""

    def __init__(self, in_features: int, hidden_features: int, dropout: float = 0.0):
        super().__init__()
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = nn.GELU(approximate='tanh')
        self.fc2 = nn.Linear(hidden_features, in_features)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor):
        x = self.fc1(x)
        x = self.act(x)
        x = self.dropout(x)
        x = self.fc2(x)
        x = self.dropout(x)
        return x


class FluxAttention(nn.Module):
    """Multi-head attention with RoPE support"""

    def __init__(self, config: FluxConfig, is_cross_attn: bool = False):
        super().__init__()
        self.num_heads = config.num_heads
        self.head_dim = config.hidden_size // config.num_heads
        self.hidden_size = config.hidden_size
        self.is_cross_attn = is_cross_attn

        self.q_proj = nn.Linear(config.hidden_size, config.hidden_size, bias=True)

        if is_cross_attn:
            # Cross-attention: K, V from context (T5 embeddings)
            self.k_proj = nn.Linear(config.context_in_dim, config.hidden_size, bias=True)
            self.v_proj = nn.Linear(config.context_in_dim, config.hidden_size, bias=True)
        else:
            # Self-attention
            self.k_proj = nn.Linear(config.hidden_size, config.hidden_size, bias=True)
            self.v_proj = nn.Linear(config.hidden_size, config.hidden_size, bias=True)

        self.out_proj = nn.Linear(config.hidden_size, config.hidden_size, bias=True)
        self.dropout = nn.Dropout(config.dropout)

        self.rope = RotaryPositionEmbedding(
            dim=self.head_dim,
            theta=config.theta,
            axes_dim=config.axes_dim
        )

    def forward(
        self,
        x: torch.Tensor,
        context: Optional[torch.Tensor] = None,
        positions: Optional[tuple] = None,
    ):
        """
        Args:
            x: [B, N, D] query tensor
            context: [B, M, D_ctx] context tensor (for cross-attention)
            positions: tuple of position tensors for RoPE

        Returns:
            [B, N, D] attended tensor
        """
        B, N, D = x.shape

        # Compute Q, K, V
        q = self.q_proj(x)  # [B, N, D]

        if self.is_cross_attn and context is not None:
            k = self.k_proj(context)  # [B, M, D]
            v = self.v_proj(context)  # [B, M, D]
            M = context.shape[1]
        else:
            k = self.k_proj(x)  # [B, N, D]
            v = self.v_proj(x)  # [B, N, D]
            M = N

        # Reshape to multi-head
        q = rearrange(q, 'b n (h d) -> b h n d', h=self.num_heads)
        k = rearrange(k, 'b m (h d) -> b h m d', h=self.num_heads)
        v = rearrange(v, 'b m (h d) -> b h m d', h=self.num_heads)

        # Apply RoPE to Q and K if positions provided and not cross-attention
        if positions is not None and not self.is_cross_attn:
            q_flat = rearrange(q, 'b h n d -> b n (h d)')
            k_flat = rearrange(k, 'b h m d -> b m (h d)')
            q_flat = self.rope(q_flat, positions)
            k_flat = self.rope(k_flat, positions)
            q = rearrange(q_flat, 'b n (h d) -> b h n d', h=self.num_heads)
            k = rearrange(k_flat, 'b m (h d) -> b h m d', h=self.num_heads)

        # Scaled dot-product attention
        scale = self.head_dim ** -0.5
        attn = torch.matmul(q, k.transpose(-2, -1)) * scale  # [B, H, N, M]
        attn = F.softmax(attn, dim=-1)
        attn = self.dropout(attn)

        # Apply attention to values
        out = torch.matmul(attn, v)  # [B, H, N, D]
        out = rearrange(out, 'b h n d -> b n (h d)')

        # Output projection
        out = self.out_proj(out)
        return out


class DoubleStreamAttention(nn.Module):
    """
    Dual-stream attention that processes image and text jointly.
    This is a key component unique to Flux architecture.
    """

    def __init__(self, config: FluxConfig):
        super().__init__()
        self.num_heads = config.num_heads
        self.head_dim = config.hidden_size // config.num_heads
        self.hidden_size = config.hidden_size

        # Separate projections for image and text streams
        self.img_q_proj = nn.Linear(config.hidden_size, config.hidden_size)
        self.img_k_proj = nn.Linear(config.hidden_size, config.hidden_size)
        self.img_v_proj = nn.Linear(config.hidden_size, config.hidden_size)

        self.txt_q_proj = nn.Linear(config.hidden_size, config.hidden_size)
        self.txt_k_proj = nn.Linear(config.hidden_size, config.hidden_size)
        self.txt_v_proj = nn.Linear(config.hidden_size, config.hidden_size)

        # Output projections
        self.img_out_proj = nn.Linear(config.hidden_size, config.hidden_size)
        self.txt_out_proj = nn.Linear(config.hidden_size, config.hidden_size)

        self.dropout = nn.Dropout(config.dropout)
        self.rope = RotaryPositionEmbedding(
            dim=self.head_dim,
            theta=config.theta,
            axes_dim=config.axes_dim
        )

    def forward(
        self,
        img: torch.Tensor,
        txt: torch.Tensor,
        img_positions: Optional[tuple] = None,
    ):
        """
        Args:
            img: [B, N_img, D] image tokens
            txt: [B, N_txt, D] text tokens
            img_positions: tuple of position tensors for image RoPE

        Returns:
            img_out [B, N_img, D], txt_out [B, N_txt, D]
        """
        B, N_img, D = img.shape
        N_txt = txt.shape[1]

        # Compute Q, K, V for both streams
        img_q = self.img_q_proj(img)
        img_k = self.img_k_proj(img)
        img_v = self.img_v_proj(img)

        txt_q = self.txt_q_proj(txt)
        txt_k = self.txt_k_proj(txt)
        txt_v = self.txt_v_proj(txt)

        # Concatenate image and text for joint attention
        q = torch.cat([img_q, txt_q], dim=1)  # [B, N_img+N_txt, D]
        k = torch.cat([img_k, txt_k], dim=1)  # [B, N_img+N_txt, D]
        v = torch.cat([img_v, txt_v], dim=1)  # [B, N_img+N_txt, D]

        # Apply RoPE to image positions only
        if img_positions is not None:
            # Apply RoPE to img_q and img_k
            img_q = self.rope(img_q, img_positions)
            img_k = self.rope(img_k, img_positions)

            # Re-concatenate
            q = torch.cat([img_q, txt_q], dim=1)
            k = torch.cat([img_k, txt_k], dim=1)

        # Reshape to multi-head
        q = rearrange(q, 'b n (h d) -> b h n d', h=self.num_heads)
        k = rearrange(k, 'b n (h d) -> b h n d', h=self.num_heads)
        v = rearrange(v, 'b n (h d) -> b h n d', h=self.num_heads)

        # Scaled dot-product attention
        scale = self.head_dim ** -0.5
        attn = torch.matmul(q, k.transpose(-2, -1)) * scale
        attn = F.softmax(attn, dim=-1)
        attn = self.dropout(attn)

        # Apply attention to values
        out = torch.matmul(attn, v)  # [B, H, N_img+N_txt, D]
        out = rearrange(out, 'b h n d -> b n (h d)')

        # Split back into image and text streams
        img_out, txt_out = torch.split(out, [N_img, N_txt], dim=1)

        # Output projections
        img_out = self.img_out_proj(img_out)
        txt_out = self.txt_out_proj(txt_out)

        return img_out, txt_out


class FluxTransformerBlock(nn.Module):
    """Double-stream transformer block that processes image and text together"""

    def __init__(self, config: FluxConfig):
        super().__init__()
        self.hidden_size = config.hidden_size

        # Adaptive layer norms
        conditioning_dim = config.hidden_size  # timestep_emb + pooled_text_emb
        self.norm1 = AdaLayerNormZero(config.hidden_size, conditioning_dim)

        # Double-stream attention
        self.attn = DoubleStreamAttention(config)

        # MLP
        self.norm2 = nn.LayerNorm(config.hidden_size, eps=1e-6)
        self.mlp = MLP(
            config.hidden_size,
            int(config.hidden_size * config.mlp_ratio),
            config.dropout
        )

    def forward(
        self,
        img: torch.Tensor,
        txt: torch.Tensor,
        conditioning: torch.Tensor,
        img_positions: Optional[tuple] = None,
    ):
        """
        Args:
            img: [B, N_img, D] image tokens
            txt: [B, N_txt, D] text tokens
            conditioning: [B, D] conditioning (timestep + pooled text embedding)
            img_positions: tuple of position tensors for RoPE

        Returns:
            img_out, txt_out
        """
        # Adaptive normalization
        img_mod = self.norm1(img, conditioning)
        txt_norm = self.norm2(txt)

        # Apply modulation to image
        img_normed = img_mod['x_norm'] * (1 + img_mod['scale_msa']) + img_mod['shift_msa']

        # Double-stream attention
        img_attn, txt_attn = self.attn(img_normed, txt_norm, img_positions)

        # Apply gate to image attention
        img_attn = img_attn * img_mod['gate_msa']

        # Residual connection
        img = img + img_attn
        txt = txt + txt_attn

        # MLP for image stream with modulation
        img_mod_mlp = img_mod['x_norm'] * (1 + img_mod['scale_mlp']) + img_mod['shift_mlp']
        img_mlp = self.mlp(self.norm2(img_mod_mlp))
        img_mlp = img_mlp * img_mod['gate_mlp']
        img = img + img_mlp

        # MLP for text stream
        txt = txt + self.mlp(self.norm2(txt))

        return img, txt


class FluxSingleStreamBlock(nn.Module):
    """Single-stream transformer block that processes image only"""

    def __init__(self, config: FluxConfig):
        super().__init__()
        self.norm1 = nn.LayerNorm(config.hidden_size, eps=1e-6)
        self.attn = FluxAttention(config, is_cross_attn=False)
        self.norm2 = nn.LayerNorm(config.hidden_size, eps=1e-6)
        self.mlp = MLP(
            config.hidden_size,
            int(config.hidden_size * config.mlp_ratio),
            config.dropout
        )

    def forward(self, x: torch.Tensor, positions: Optional[tuple] = None):
        """
        Args:
            x: [B, N, D] image tokens
            positions: tuple of position tensors for RoPE

        Returns:
            [B, N, D] transformed tokens
        """
        # Self-attention with residual
        x = x + self.attn(self.norm1(x), positions=positions)

        # MLP with residual
        x = x + self.mlp(self.norm2(x))

        return x


class FluxTransformer(nn.Module):
    """Main Flux diffusion transformer"""

    def __init__(self, config: FluxConfig):
        super().__init__()
        self.config = config

        # Input embeddings
        self.x_embedder = nn.Linear(config.in_channels, config.hidden_size)

        # Timestep embedding
        self.time_embedder = TimestepEmbedder(config.hidden_size)

        # Text conditioning projections
        self.context_embedder = nn.Linear(config.context_in_dim, config.hidden_size)  # T5
        self.vector_embedder = nn.Linear(config.vec_in_dim, config.hidden_size)  # CLIP pooled

        # Transformer blocks
        # Double-stream blocks (process image + text together)
        self.blocks = nn.ModuleList([
            FluxTransformerBlock(config) for _ in range(config.depth)
        ])

        # Single-stream blocks (process image only)
        self.single_blocks = nn.ModuleList([
            FluxSingleStreamBlock(config) for _ in range(config.depth_single_blocks)
        ])

        # Output projection
        self.norm_out = nn.LayerNorm(config.hidden_size, eps=1e-6)
        self.proj_out = nn.Linear(config.hidden_size, config.in_channels)

    def forward(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        context: torch.Tensor,
        y: torch.Tensor,
    ):
        """
        Args:
            x: [B, C, H, W] latent image
            t: [B] timesteps in [0, 1]
            context: [B, seq_len, context_dim] T5 embeddings
            y: [B, vec_dim] pooled CLIP embeddings

        Returns:
            [B, C, H, W] predicted velocity
        """
        B, C, H, W = x.shape

        # Flatten spatial dimensions: [B, C, H, W] -> [B, H*W, C]
        x = rearrange(x, 'b c h w -> b (h w) c')

        # Project to hidden size
        x = self.x_embedder(x)  # [B, H*W, D]

        # Embed timestep
        t_emb = self.time_embedder(t)  # [B, D]

        # Embed pooled text (CLIP)
        y_emb = self.vector_embedder(y)  # [B, D]

        # Combine timestep and text pooling for conditioning
        conditioning = t_emb + y_emb  # [B, D]

        # Project context (T5 embeddings)
        txt = self.context_embedder(context)  # [B, seq_len, D]

        # Create position encodings for image tokens
        # For simplicity, use linear positions (can be enhanced)
        N = H * W
        t_pos = t.unsqueeze(1).expand(B, N)  # [B, N] - same timestep for all positions
        h_pos = torch.arange(H, device=x.device).repeat_interleave(W).unsqueeze(0).expand(B, -1).float()
        w_pos = torch.arange(W, device=x.device).repeat(H).unsqueeze(0).expand(B, -1).float()
        positions = (t_pos, h_pos, w_pos)

        # Process through double-stream blocks
        for block in self.blocks:
            x, txt = block(x, txt, conditioning, positions)

        # Process through single-stream blocks (image only)
        for block in self.single_blocks:
            x = block(x, positions)

        # Output projection
        x = self.norm_out(x)
        x = self.proj_out(x)

        # Reshape back to image: [B, H*W, C] -> [B, C, H, W]
        x = rearrange(x, 'b (h w) c -> b c h w', h=H, w=W)

        return x


class AutoencoderKL(nn.Module):
    """Variational Autoencoder for latent space compression (KL-regularized)"""

    def __init__(self, config: FluxConfig):
        super().__init__()
        self.config = config

        # Simple placeholder VAE architecture
        # In practice, this would be a complex encoder-decoder with residual blocks
        # For now, implementing a basic structure that can be replaced with pretrained weights

        latent_channels = config.vae_latent_channels
        hidden_channels = 128

        # Encoder: 1024 -> 512 -> 256 -> 128
        self.encoder = nn.Sequential(
            nn.Conv2d(3, hidden_channels, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(hidden_channels, hidden_channels, 4, stride=2, padding=1),  # 512
            nn.SiLU(),
            nn.Conv2d(hidden_channels, hidden_channels, 4, stride=2, padding=1),  # 256
            nn.SiLU(),
            nn.Conv2d(hidden_channels, hidden_channels, 4, stride=2, padding=1),  # 128
            nn.SiLU(),
            nn.Conv2d(hidden_channels, latent_channels, 3, padding=1),
        )

        # Decoder: 128 -> 256 -> 512 -> 1024
        self.decoder = nn.Sequential(
            nn.Conv2d(latent_channels, hidden_channels, 3, padding=1),
            nn.SiLU(),
            nn.ConvTranspose2d(hidden_channels, hidden_channels, 4, stride=2, padding=1),  # 256
            nn.SiLU(),
            nn.ConvTranspose2d(hidden_channels, hidden_channels, 4, stride=2, padding=1),  # 512
            nn.SiLU(),
            nn.ConvTranspose2d(hidden_channels, hidden_channels, 4, stride=2, padding=1),  # 1024
            nn.SiLU(),
            nn.Conv2d(hidden_channels, 3, 3, padding=1),
        )

        # Scaling factor for latent normalization (from SDXL VAE)
        self.scale_factor = 0.13025

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """
        Encode images to latent space
        Args:
            x: [B, 3, H, W] images in range [-1, 1]
        Returns:
            [B, latent_channels, H/8, W/8] latents
        """
        latents = self.encoder(x)
        latents = latents * self.scale_factor
        return latents

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """
        Decode latents to images
        Args:
            z: [B, latent_channels, H/8, W/8] latents
        Returns:
            [B, 3, H, W] images in range [-1, 1]
        """
        z = z / self.scale_factor
        images = self.decoder(z)
        return images
