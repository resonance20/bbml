"""
Training script for Flux.1 [dev] diffusion model

Usage:
    python train_flux.py --config flux.yaml
    python train_flux.py --config flux.yaml --batch_size 2 --learning_rate 1e-4
"""

from bbml import DataPipe, SimpleTrainer, TrainerConfig, run_interface
from bbml.data.datasets.image_caption import ImageCaptionDataset
from bbml.data.transforms import IdentityDataTransform
from bbml.foundations.flux import FluxFoundation, FluxConfig


def train_fn(cfg_dict: dict):
    """
    Training function for Flux model

    Args:
        cfg_dict: configuration dictionary (from YAML or command line)
    """
    # Initialize configs
    train_cfg = TrainerConfig(**cfg_dict)
    flux_cfg = FluxConfig(**cfg_dict)

    print("=" * 80)
    print("Flux.1 [dev] Training")
    print("=" * 80)
    print(f"Variant: {flux_cfg.variant}")
    print(f"Image resolution: {flux_cfg.img_resolution}")
    print(f"Batch size: {train_cfg.batch_size}")
    print(f"Gradient accumulation steps: {train_cfg.gradient_accumulation_steps}")
    print(f"Max iterations: {train_cfg.max_iters}")
    print(f"Learning rate: {train_cfg.learning_rate}")
    print("=" * 80)

    # Initialize foundation
    flux = FluxFoundation(flux_cfg, train_cfg)

    # Move to device
    flux.to(device=flux.device, dtype=flux.dtype)

    print(f"\nModel initialized on device: {flux.device} with dtype: {flux.dtype}")

    # Training data pipeline
    print("\nSetting up training data pipeline...")
    train_dp = DataPipe(
        batch_size=train_cfg.batch_size,
        shuffle=True,
        num_workers=8,
    ).add_dataset(
        ImageCaptionDataset(split="train")
    ).add_transforms(
        flux.data_transforms
    )

    # Validation data pipeline
    print("Setting up validation data pipeline...")
    val_dp = DataPipe(
        batch_size=1,  # Generate one image at a time for validation
        shuffle=False,
        num_workers=2,
    ).add_dataset(
        ImageCaptionDataset(split="validation"),
        index_range=(0, train_cfg.num_validation_samples)
    ).add_transforms(
        flux.data_transforms
    )

    # Test data pipeline (for generating sample images)
    print("Setting up test data pipeline...")
    test_dp = DataPipe(
        batch_size=1,
        shuffle=False,
        num_workers=1,
    ).add_dataset(
        ImageCaptionDataset(split="test"),
        index_range=(0, train_cfg.num_test_samples)
    ).add_transforms(
        {"prompt": IdentityDataTransform()}  # Just pass prompts for generation
    )

    # Initialize trainer
    print("\nInitializing trainer...")
    trainer = SimpleTrainer(
        foundation=flux,
        config=train_cfg,
        train_dp=train_dp,
        val_dp=val_dp,
        test_dp=test_dp,
    )

    # Start training
    print("\nStarting training...")
    print("=" * 80)
    trainer.train()

    print("\nTraining complete!")


if __name__ == "__main__":
    run_interface(train_fn)
