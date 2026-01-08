"""
Inference script for Flux.1 [dev] diffusion model

Usage:
    python generate_flux.py --checkpoint_path checkpoints/flux_checkpoint
    python generate_flux.py --checkpoint_path checkpoints/flux_checkpoint --prompt "A cat in a hat"
"""

import argparse
from pathlib import Path

import torch

from bbml.foundations.flux import FluxFoundation, FluxConfig, FluxInput


def main():
    parser = argparse.ArgumentParser(description="Generate images using Flux.1 [dev]")

    # Model arguments
    parser.add_argument(
        "--checkpoint_path",
        type=str,
        default=None,
        help="Path to model checkpoint directory"
    )
    parser.add_argument(
        "--from_hf",
        type=str,
        default=None,
        help="Load pretrained model from HuggingFace (e.g., 'black-forest-labs/FLUX.1-dev')"
    )

    # Generation arguments
    parser.add_argument(
        "--prompt",
        type=str,
        default="A majestic lion in the savanna at sunset, highly detailed, 8k",
        help="Text prompt for image generation"
    )
    parser.add_argument(
        "--negative_prompt",
        type=str,
        default=None,
        help="Negative prompt (unused in Flux.1 [dev])"
    )
    parser.add_argument(
        "--num_inference_steps",
        type=int,
        default=50,
        help="Number of denoising steps"
    )
    parser.add_argument(
        "--guidance_scale",
        type=float,
        default=1.0,
        help="Guidance scale (always 1.0 for Flux.1 [dev])"
    )
    parser.add_argument(
        "--height",
        type=int,
        default=1024,
        help="Image height"
    )
    parser.add_argument(
        "--width",
        type=int,
        default=1024,
        help="Image width"
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility"
    )
    parser.add_argument(
        "--num_images",
        type=int,
        default=1,
        help="Number of images to generate"
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="outputs",
        help="Directory to save generated images"
    )

    args = parser.parse_args()

    print("=" * 80)
    print("Flux.1 [dev] Image Generation")
    print("=" * 80)
    print(f"Prompt: {args.prompt}")
    print(f"Steps: {args.num_inference_steps}")
    print(f"Seed: {args.seed}")
    print(f"Resolution: {args.width}x{args.height}")
    print(f"Number of images: {args.num_images}")
    print("=" * 80)

    # Initialize model
    config = FluxConfig(from_hf=args.from_hf)
    flux = FluxFoundation(config, train_config=None)

    # Load checkpoint if provided
    if args.checkpoint_path:
        print(f"\nLoading checkpoint from {args.checkpoint_path}...")
        flux.load(Path(args.checkpoint_path))

    # Move to GPU if available
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32

    print(f"Using device: {device}, dtype: {dtype}")
    flux.to(device=device, dtype=dtype)

    # Create input
    flux_input = FluxInput(
        prompt=args.prompt,
        negative_prompt=args.negative_prompt,
        num_inference_steps=args.num_inference_steps,
        guidance_scale=args.guidance_scale,
        height=args.height,
        width=args.width,
        seed=args.seed,
        num_images=args.num_images
    )

    # Generate images
    print("\nGenerating images...")
    output = flux.run(flux_input)

    # Save images
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"\nSaving {len(output.images)} images to {output_dir}/")
    for i, img in enumerate(output.images):
        output_path = output_dir / f"flux_output_{i:04d}_seed{args.seed}.png"
        img.save(output_path)
        print(f"  Saved: {output_path}")

    print("\nGeneration complete!")
    print("=" * 80)


if __name__ == "__main__":
    main()
