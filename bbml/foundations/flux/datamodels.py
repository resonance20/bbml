from typing import Literal

from pydantic import BaseModel, Field, ConfigDict
from bbml.core.datamodels.configs import FoundationConfig


class FluxConfig(FoundationConfig):
    """Configuration for Flux.1 diffusion model"""

    # Model variant and loading
    variant: Literal["dev", "schnell"] = "dev"
    from_hf: str | None = None  # e.g., "black-forest-labs/FLUX.1-dev"

    # Architecture dimensions (Flux.1 [dev] defaults)
    img_resolution: int = 1024
    in_channels: int = 64  # VAE latent: 16 channels × 4 for patchifying
    vec_in_dim: int = 768  # CLIP pooled embedding dim
    context_in_dim: int = 4096  # T5-XXL sequence embedding dim
    hidden_size: int = 3072
    mlp_ratio: float = 4.0
    num_heads: int = 24
    depth: int = 19  # Double-stream transformer blocks
    depth_single_blocks: int = 38  # Single-stream blocks
    axes_dim: list[int] = Field(default_factory=lambda: [16, 56, 56])  # RoPE axes
    theta: int = 10_000  # RoPE base

    # VAE configuration
    vae_scale_factor: int = 8  # Spatial downsampling
    vae_latent_channels: int = 16

    # Text encoder configs
    use_clip: bool = True
    use_t5: bool = True
    clip_model: str = "openai/clip-vit-large-patch14"
    t5_model: str = "google/t5-v1_1-xxl"

    # Training
    weight_decay: float = 1e-2
    dropout: float = 0.0
    num_train_timesteps: int = 1000
    timestep_shift: float = 1.0  # Shift for flow matching


class FluxInput(BaseModel):
    """Input schema for Flux inference"""

    prompt: str | list[str]
    negative_prompt: str | None = None  # Unused in dev (guidance-distilled)
    num_inference_steps: int = 50
    guidance_scale: float = 1.0  # Always 1.0 for dev variant
    height: int = 1024
    width: int = 1024
    seed: int | None = None
    num_images: int = 1


class FluxOutput(BaseModel):
    """Output schema for Flux inference"""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    images: list | None = None  # list[PIL.Image.Image]
    latents: object | None = None  # torch.Tensor (optional)
    prompt: str | list[str] | None = None
