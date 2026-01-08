from pathlib import Path
from typing import Any
import warnings

from safetensors.torch import load_file, save_model
import torch
from torch import Tensor, nn
import torch.nn.functional as F
from PIL import Image

from bbml.core.datamodels.configs import FoundationConfig, TrainerConfig
from bbml.core.foundation import Foundation
from bbml.data.transforms import DataTransform, ImageDataTransform
from bbml.foundations.flux.datamodels import FluxConfig, FluxInput, FluxOutput
from bbml.foundations.flux.model import FluxTransformer, AutoencoderKL
from bbml import logger


class FluxTextEncoders(nn.Module):
    """Wrapper for CLIP and T5 text encoders"""

    def __init__(self, config: FluxConfig):
        super().__init__()
        from transformers import CLIPTextModel, CLIPTokenizer
        from transformers import T5EncoderModel, T5Tokenizer

        self.config = config

        # Initialize CLIP
        if config.use_clip:
            self.clip_tokenizer = CLIPTokenizer.from_pretrained(config.clip_model)
            self.clip_model = CLIPTextModel.from_pretrained(config.clip_model)
            self.clip_model.eval()

        # Initialize T5
        if config.use_t5:
            self.t5_tokenizer = T5Tokenizer.from_pretrained(config.t5_model)
            self.t5_model = T5EncoderModel.from_pretrained(config.t5_model)
            self.t5_model.eval()

    @torch.no_grad()
    def encode(self, prompts: str | list[str]) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Encode text prompts using CLIP and T5

        Args:
            prompts: single prompt or list of prompts

        Returns:
            tuple of (pooled_clip_embeds [B, 768], t5_embeds [B, seq_len, 4096])
        """
        if isinstance(prompts, str):
            prompts = [prompts]

        device = next(self.parameters()).device

        # Encode with CLIP
        if self.config.use_clip:
            clip_inputs = self.clip_tokenizer(
                prompts,
                padding="max_length",
                max_length=77,
                truncation=True,
                return_tensors="pt"
            ).to(device)

            clip_outputs = self.clip_model(**clip_inputs)
            pooled_embeds = clip_outputs.pooler_output  # [B, 768]
        else:
            pooled_embeds = torch.zeros(len(prompts), self.config.vec_in_dim, device=device)

        # Encode with T5
        if self.config.use_t5:
            t5_inputs = self.t5_tokenizer(
                prompts,
                padding="max_length",
                max_length=512,
                truncation=True,
                return_tensors="pt"
            ).to(device)

            t5_outputs = self.t5_model(**t5_inputs)
            t5_embeds = t5_outputs.last_hidden_state  # [B, seq_len, 4096]
        else:
            # Dummy T5 embeddings if not using T5
            t5_embeds = torch.zeros(len(prompts), 512, self.config.context_in_dim, device=device)

        return pooled_embeds, t5_embeds


class FluxImageDataTransform(DataTransform):
    """Transform for (image, caption) pairs during training"""

    def __init__(self, resolution: int = 1024):
        self.resolution = resolution
        self.img_transform = ImageDataTransform(size=resolution, crop="center")

    def transform(self, inp: tuple[Image.Image, str]) -> dict:
        """
        Transform a single (image, caption) pair

        Args:
            inp: tuple of (PIL.Image, caption_string)

        Returns:
            dict with keys 'image' and 'caption'
        """
        image, caption = inp
        image_tensor = self.img_transform.transform(image)

        # Normalize to [-1, 1] for VAE
        image_tensor = image_tensor * 2.0 - 1.0

        return {"image": image_tensor, "caption": caption}

    def batch_transform(self, inp: list[dict]) -> dict:
        """
        Batch transform multiple samples

        Args:
            inp: list of dicts with 'image' and 'caption' keys

        Returns:
            dict with batched tensors
        """
        images = torch.stack([x["image"] for x in inp])
        captions = [x["caption"] for x in inp]

        return {
            "image": images,
            "caption": captions
        }


class FluxFoundation(Foundation):
    """Flux.1 [dev] diffusion model foundation"""

    def __init__(self, config: FluxConfig, train_config: TrainerConfig | None):
        super().__init__(config, train_config)
        self.config: FluxConfig  # Type annotation

        # Initialize components
        self.vae = AutoencoderKL(config)
        self.text_encoders = FluxTextEncoders(config)
        self.transformer = FluxTransformer(config)

        # Freeze VAE and text encoders (only train transformer)
        self.vae.requires_grad_(False)
        self.text_encoders.requires_grad_(False)

        # Load pretrained if specified
        if config.from_hf is not None:
            self.from_hf(config.from_hf)

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.dtype = torch.bfloat16

    # ========== Trainable Interface ==========

    def single_step(self, batch: dict[str, Any]) -> Tensor:
        """
        Flow matching training objective

        Flow matching: interpolate between noise and data
        x_t = (1 - t) * x_0 + t * x_1  (linear interpolation)
        where x_0 ~ N(0,I) and x_1 is data

        Model learns velocity field: v_theta(x_t, t) = x_1 - x_0
        Loss: ||v_theta(x_t, t) - (x_1 - x_0)||^2

        Args:
            batch: dict with keys 'image' [B, 3, H, W] and 'caption' [B]

        Returns:
            loss scalar tensor
        """
        images = batch["image"].to(device=self.device, dtype=self.dtype)
        captions = batch["caption"]

        # 1. Encode images to latents via VAE
        with torch.no_grad():
            latents = self.vae.encode(images)  # [B, 16, H/8, W/8]

        # 2. Encode text via CLIP + T5
        with torch.no_grad():
            pooled_embeds, context_embeds = self.text_encoders.encode(captions)
            pooled_embeds = pooled_embeds.to(dtype=self.dtype)
            context_embeds = context_embeds.to(dtype=self.dtype)

        # 3. Sample timesteps uniformly in [0, 1]
        batch_size = latents.shape[0]
        t = torch.rand(batch_size, device=self.device, dtype=self.dtype)

        # Apply timestep shift (Flux paper section 3.3)
        t = self.apply_timestep_shift(t)

        # 4. Sample noise
        noise = torch.randn_like(latents)

        # 5. Flow matching: interpolate between noise and data
        # x_t = (1 - t) * noise + t * latents
        t_expanded = t.view(-1, 1, 1, 1)
        noisy_latents = (1 - t_expanded) * noise + t_expanded * latents

        # 6. Predict velocity using transformer
        pred_velocity = self.transformer(
            x=noisy_latents,
            t=t,
            context=context_embeds,
            y=pooled_embeds
        )

        # 7. Compute loss: target is (latents - noise)
        target_velocity = latents - noise
        loss = F.mse_loss(pred_velocity, target_velocity, reduction="mean")

        logger.log({
            "diffusion_loss": loss.item(),
            "timestep_mean": t.mean().item(),
        })

        return loss

    def apply_timestep_shift(self, t: torch.Tensor) -> torch.Tensor:
        """
        Apply timestep shift from Flux paper for better sampling

        Shift formula: t' = shift / (shift + (1 - t) / t)

        Args:
            t: timesteps in [0, 1]

        Returns:
            shifted timesteps
        """
        shift = self.config.timestep_shift
        # Add small epsilon to avoid division by zero
        eps = 1e-8
        t_shifted = shift / (shift + (1 - t) / (t + eps))
        return t_shifted

    def get_train_parameters(self):
        """Get parameters for optimizer (only transformer is trainable)"""
        param_dict = {pn: p for pn, p in self.transformer.named_parameters()
                      if p.requires_grad}

        # Weight decay on 2D+ params (matrices), not on 1D (biases/layer norms)
        decay_params = [p for n, p in param_dict.items() if p.dim() >= 2]
        nodecay_params = [p for n, p in param_dict.items() if p.dim() < 2]

        optim_groups = [
            {'params': decay_params, 'weight_decay': self.config.weight_decay},
            {'params': nodecay_params, 'weight_decay': 0.0}
        ]

        num_decay_params = sum(p.numel() for p in decay_params)
        num_nodecay_params = sum(p.numel() for p in nodecay_params)
        print(f"num decayed parameter tensors: {len(decay_params)}, with {num_decay_params:,} parameters")
        print(f"num non-decayed parameter tensors: {len(nodecay_params)}, with {num_nodecay_params:,} parameters")

        return optim_groups

    @property
    def data_transforms(self) -> dict[str, DataTransform]:
        """Data transforms for training"""
        return {"data": FluxImageDataTransform(resolution=self.config.img_resolution)}

    # ========== Runnable Interface ==========

    @property
    def input_model(self):
        return FluxInput

    @property
    def output_model(self):
        return FluxOutput

    @torch.no_grad()
    def run(self, input: FluxInput) -> FluxOutput:
        """
        Text-to-image generation using Euler sampling

        Args:
            input: FluxInput with prompt and generation parameters

        Returns:
            FluxOutput with generated images
        """
        self.eval()

        # Handle single or batch prompts
        prompts = [input.prompt] if isinstance(input.prompt, str) else input.prompt
        batch_size = len(prompts) * input.num_images

        # 1. Encode text
        pooled_embeds, context_embeds = self.text_encoders.encode(prompts)
        pooled_embeds = pooled_embeds.to(device=self.device, dtype=self.dtype)
        context_embeds = context_embeds.to(device=self.device, dtype=self.dtype)

        # Repeat for num_images
        if input.num_images > 1:
            pooled_embeds = pooled_embeds.repeat_interleave(input.num_images, dim=0)
            context_embeds = context_embeds.repeat_interleave(input.num_images, dim=0)

        # 2. Initialize latents from noise
        generator = None
        if input.seed is not None:
            generator = torch.Generator(device=self.device).manual_seed(input.seed)

        latent_h = input.height // self.config.vae_scale_factor
        latent_w = input.width // self.config.vae_scale_factor
        latents = torch.randn(
            (batch_size, self.config.vae_latent_channels, latent_h, latent_w),
            device=self.device,
            dtype=self.dtype,
            generator=generator
        )

        # 3. Euler sampling: integrate from t=1 to t=0
        # In flow matching, we start from noise (t=1) and move to data (t=0)
        timesteps = torch.linspace(1.0, 0.0, input.num_inference_steps + 1, device=self.device)

        for i in range(input.num_inference_steps):
            t_curr = timesteps[i]
            t_next = timesteps[i + 1]
            dt = t_next - t_curr

            # Predict velocity at current timestep
            t_batch = torch.full((batch_size,), t_curr, device=self.device, dtype=self.dtype)

            pred_velocity = self.transformer(
                x=latents,
                t=t_batch,
                context=context_embeds,
                y=pooled_embeds
            )

            # Euler step: x_{t+dt} = x_t + dt * v(x_t, t)
            latents = latents + dt * pred_velocity

        # 4. Decode latents to images
        images_tensor = self.vae.decode(latents)  # [B, 3, H, W] in range [-1, 1]

        # 5. Convert to PIL images
        from torchvision.transforms.functional import to_pil_image

        # Normalize from [-1, 1] to [0, 1]
        images_tensor = torch.clamp((images_tensor + 1.0) / 2.0, 0, 1)

        images = [to_pil_image(img.cpu()) for img in images_tensor]

        return FluxOutput(images=images, prompt=input.prompt)

    # ========== Serializable Interface ==========

    def save(self, save_path: str | Path):
        """Save model checkpoint (transformer only, VAE/text encoders are frozen)"""
        if not isinstance(save_path, Path):
            save_path = Path(save_path)
        save_path.mkdir(parents=True, exist_ok=True)

        # Save only transformer weights
        save_model(self.transformer, save_path / "transformer.safetensors")
        print(f"Saved Flux transformer to {save_path}")

    def load(self, load_path: str | Path):
        """Load model checkpoint"""
        if not isinstance(load_path, Path):
            load_path = Path(load_path)

        transformer_path = load_path / "transformer.safetensors"
        if transformer_path.exists():
            state_dict = load_file(str(transformer_path))
            missing, unexpected = self.transformer.load_state_dict(
                state_dict, strict=False, assign=True
            )
            if missing:
                warnings.warn(f"Transformer missing keys: {missing}")
            if unexpected:
                warnings.warn(f"Transformer unexpected keys: {unexpected}")
            print(f"Loaded Flux transformer from {load_path}")
        else:
            raise FileNotFoundError(f"No transformer checkpoint found at {transformer_path}")

    def from_hf(self, model_id: str):
        """
        Load pretrained Flux weights from HuggingFace

        This requires mapping HF diffusers FluxPipeline weights to our custom implementation.
        This is a complex task and is left as a future enhancement.

        Args:
            model_id: HuggingFace model ID (e.g., "black-forest-labs/FLUX.1-dev")
        """
        print(f"Loading Flux weights from {model_id}")
        print("Note: from_hf is not fully implemented yet. Weights must be manually mapped.")
        print("You can train from scratch or implement weight mapping from diffusers.FluxPipeline")

        # TODO: Implement weight mapping from HF diffusers
        # from diffusers import FluxPipeline
        # pipe = FluxPipeline.from_pretrained(model_id, torch_dtype=self.dtype)
        # Map pipe.transformer -> self.transformer
        # Map pipe.vae -> self.vae
        # etc.

        pass
