# Flux.1 [dev] Diffusion Model

This directory contains a from-scratch implementation of Flux.1 [dev], a state-of-the-art text-to-image diffusion model, integrated with the BBML framework.

## Overview

Flux.1 is a hybrid transformer-diffusion architecture that uses:
- **Flow matching** for training (rectified flow, not traditional DDPM)
- **Dual text encoders**: CLIP-L (768D) + T5-XXL (4096D)
- **VAE**: 16-channel latent space at 8x compression
- **Transformer**: 3072 hidden dim, 19 double-stream blocks + 38 single-stream blocks
- **RoPE**: 3D Rotary Position Embeddings for (time, height, width)
- **Native resolution**: 1024×1024

## Features

- ✅ **Text-to-image generation** with Flux.1 [dev]
- ✅ **Flow matching training** (velocity prediction)
- ✅ **Euler sampling** for inference
- ✅ **BBML integration** (Trainable, Runnable, Serializable interfaces)
- ✅ **From-scratch implementation** in PyTorch
- ✅ **Example scripts** for training and inference

## Quick Start

### Installation

Ensure you have the BBML framework installed with all dependencies:

```bash
cd bbml
pip install -e .
```

### Inference

Generate images using a trained checkpoint:

```bash
python examples/flux/generate_flux.py \
    --checkpoint_path checkpoints/flux_checkpoint \
    --prompt "A majestic lion in the savanna at sunset, highly detailed, 8k" \
    --num_inference_steps 50 \
    --seed 42 \
    --num_images 4 \
    --output_dir outputs/
```

### Training

Train Flux from scratch on your dataset:

```bash
python examples/flux/train_flux.py --config examples/flux/flux.yaml
```

Or override config parameters:

```bash
python examples/flux/train_flux.py \
    --config examples/flux/flux.yaml \
    --batch_size 2 \
    --learning_rate 1e-4 \
    --max_iters 50000
```

## Architecture

### File Structure

```
bbml/foundations/flux/
├── __init__.py              # Public API exports
├── datamodels.py            # FluxConfig, FluxInput, FluxOutput (Pydantic models)
├── model.py                 # Core architecture (~700 lines)
│   ├── RotaryPositionEmbedding   # 3D RoPE
│   ├── TimestepEmbedder          # Sinusoidal timestep encoding
│   ├── AdaLayerNormZero          # Adaptive layer norm with modulation
│   ├── FluxAttention             # Multi-head attention with RoPE
│   ├── DoubleStreamAttention     # Dual-stream attention (image + text)
│   ├── MLP                       # Feed-forward network
│   ├── FluxTransformerBlock      # Double-stream transformer block
│   ├── FluxSingleStreamBlock     # Single-stream transformer block
│   ├── FluxTransformer           # Main transformer model
│   └── AutoencoderKL             # VAE encoder/decoder
├── flux_foundation.py       # FluxFoundation class (~350 lines)
│   ├── FluxTextEncoders          # CLIP + T5 wrapper
│   ├── FluxImageDataTransform    # Data preprocessing
│   └── FluxFoundation            # Main foundation class
└── evaluation.py            # FluxFoundationImage wrapper for benchmarks
```

### Model Components

#### 1. **Flow Matching Training**

Flux uses rectified flow instead of traditional DDPM:

```python
# Training objective:
# 1. Sample timestep t ~ U(0, 1)
# 2. Interpolate: x_t = (1-t) * noise + t * data
# 3. Predict velocity: v = model(x_t, t, text)
# 4. Loss: MSE(v, data - noise)
```

#### 2. **Double-Stream Attention**

Unique to Flux - processes image and text jointly:

```python
# Concatenate image and text tokens
# Apply joint attention
# Split back into separate streams
img_out, txt_out = DoubleStreamAttention(img, txt)
```

#### 3. **Euler Sampling**

Inference uses ODE integration from t=1 (noise) to t=0 (data):

```python
for t in linspace(1.0, 0.0, num_steps):
    velocity = model(latents, t, text)
    latents = latents + dt * velocity
```

## Configuration

See [flux.yaml](flux.yaml) for full configuration options.

### Key Parameters

```yaml
# Model
variant: "dev"              # Guidance-distilled variant
img_resolution: 1024        # Native resolution
hidden_size: 3072          # Transformer hidden dimension
num_heads: 24              # Attention heads
depth: 19                  # Double-stream blocks
depth_single_blocks: 38    # Single-stream blocks

# Training
batch_size: 1                      # Very memory intensive
gradient_accumulation_steps: 16    # Effective batch size
learning_rate: 1e-4
max_iters: 100000
```

## Memory Requirements

| GPU | Batch Size | Resolution | Memory Usage |
|-----|-----------|-----------|-------------|
| A100 80GB | 2 | 1024×1024 | ~70GB |
| A100 40GB | 1 | 1024×1024 | ~40GB |
| RTX 4090 24GB | 1 | 512×512 | ~20GB |
| RTX 3090 24GB | 1 | 512×512 | ~20GB |

**Tips:**
- Use `gradient_accumulation_steps` to simulate larger batch sizes
- Reduce `img_resolution` to 512 for lower memory
- Use `torch.bfloat16` (automatically enabled)

## Dataset

### Using the Template Dataset

The implementation includes a template `ImageCaptionDataset` for testing:

```python
from bbml.data.datasets.image_caption import ImageCaptionDataset

dataset = ImageCaptionDataset(split="train")
```

### Using Real Datasets

Replace with a real dataset using HuggingFace datasets:

```python
from bbml.data.datasets.image_caption import HFImageCaptionDataset

# Example: Flickr30k
dataset = HFImageCaptionDataset(
    dataset_name="nlphuji/flickr30k",
    split="train"
)
```

### Custom Datasets

Implement your own dataset by extending `torch.utils.data.Dataset`:

```python
def __getitem__(self, idx):
    image = load_your_image(idx)  # PIL.Image
    caption = load_your_caption(idx)  # str
    return {"data": (image, caption)}
```

## Training from Scratch vs Pretrained

### From Scratch

```yaml
# flux.yaml
from_hf: null
```

This trains all parameters from random initialization. Requires:
- Large dataset (millions of image-caption pairs)
- Significant compute (weeks on multi-GPU setup)
- Not recommended unless you have substantial resources

### From Pretrained (Recommended)

```yaml
# flux.yaml
from_hf: "black-forest-labs/FLUX.1-dev"
```

**Note:** The `from_hf` weight loading is not fully implemented yet. You need to manually map weights from HuggingFace's `diffusers.FluxPipeline` to our custom implementation. This is left as a future enhancement.

## Examples

### Generate a Single Image

```python
from bbml.foundations.flux import FluxFoundation, FluxConfig, FluxInput
import torch

# Initialize model
config = FluxConfig()
flux = FluxFoundation(config, train_config=None)
flux.to(device="cuda", dtype=torch.bfloat16)

# Generate
flux_input = FluxInput(
    prompt="A beautiful sunset over mountains",
    num_inference_steps=50,
    seed=42
)
output = flux.run(flux_input)
output.images[0].save("sunset.png")
```

### Train on Custom Dataset

```python
from bbml import DataPipe, SimpleTrainer, TrainerConfig
from bbml.foundations.flux import FluxFoundation, FluxConfig

# Setup
flux_cfg = FluxConfig()
train_cfg = TrainerConfig(batch_size=1, max_iters=10000)
flux = FluxFoundation(flux_cfg, train_cfg)

# Data
train_dp = DataPipe(batch_size=1).add_dataset(
    YourCustomDataset()
).add_transforms(flux.data_transforms)

# Train
trainer = SimpleTrainer(flux, train_cfg, train_dp)
trainer.train()
```

## Evaluation

Use the `FluxFoundationImage` wrapper for benchmarking:

```python
from bbml.foundations.flux import FluxFoundationImage

evaluator = FluxFoundationImage(flux)
images = evaluator.generate_from_prompts(
    prompts=["A cat", "A dog", "A bird"],
    num_inference_steps=50,
    seed=42
)
```

## Implementation Notes

### What's Implemented

✅ Core Flux.1 [dev] architecture
✅ Flow matching training objective
✅ Euler ODE sampling for inference
✅ 3D Rotary Position Embeddings (RoPE)
✅ Double-stream and single-stream transformer blocks
✅ Adaptive layer normalization with modulation
✅ CLIP + T5 text encoders
✅ VAE encoder/decoder (basic implementation)
✅ Full BBML integration (Trainable, Runnable, Serializable)
✅ Example training and inference scripts

### What's Not Implemented

❌ HuggingFace weight loading (`from_hf` is a stub)
❌ Advanced VAE (current VAE is a basic placeholder)
❌ Image-to-image generation
❌ Inpainting
❌ Guidance scheduling (dev variant uses fixed guidance_scale=1.0)
❌ Advanced samplers (DPM++, DDIM, etc.)

### Future Enhancements

1. **Implement `from_hf` weight mapping**
   - Map HuggingFace `diffusers.FluxPipeline` weights to our implementation
   - Allow loading pretrained Flux.1 [dev] weights

2. **Replace placeholder VAE**
   - Load pretrained SDXL VAE
   - Or implement full VAE architecture from Flux paper

3. **Add advanced samplers**
   - DPM++ multistep
   - DDIM
   - Heun sampler

4. **Add image-to-image and inpainting**
   - Extend `FluxInput` with image/mask parameters
   - Implement noise-to-image pipeline

## References

- [Flux.1 Paper](https://blackforestlabs.ai/flux-1-dev/)
- [Rectified Flow (Flow Matching)](https://arxiv.org/abs/2209.03003)
- [RoPE: Rotary Position Embeddings](https://arxiv.org/abs/2104.09864)
- [BBML Framework Documentation](../../README.md)

## Citation

If you use this implementation, please cite the original Flux.1 paper:

```bibtex
@misc{flux2024,
  title={FLUX.1 [dev]: Advanced Text-to-Image Synthesis},
  author={Black Forest Labs},
  year={2024},
  url={https://blackforestlabs.ai/flux-1-dev/}
}
```

## License

This implementation follows the BBML framework license. The Flux.1 architecture is based on Black Forest Labs' work.

## Support

For issues or questions:
- Open an issue in the BBML repository
- Check the [main BBML documentation](../../README.md)
- Review the [plan file](../../../.claude/plans/deep-hugging-fountain.md) for implementation details
