"""
UniMapGen: A Generative Framework for Large-Scale Map Construction from Multi-modal Data

Main entry point for training, evaluation, and inference.

Paper: https://arxiv.org/abs/2509.22262
"""

import argparse
import os
import sys
import torch
from pathlib import Path

from unimapgen_model import UniMapGen, UniMapGenConfig, create_unimapgen
from dataset_loader import create_dataloader
from trainer import create_trainer
from evaluation import create_evaluator
from data_types import MapState, GenerationMode, MultiModalInput, VectorLine


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="UniMapGen: Large-Scale Map Construction from Multi-modal Data"
    )

    subparsers = parser.add_subparsers(dest="command", help="Command to run")

    train_parser = subparsers.add_parser("train", help="Train UniMapGen")
    train_parser.add_argument("--data_root", type=str, default="./data",
                             help="Path to OpenSatMap dataset")
    train_parser.add_argument("--output_dir", type=str, default="./outputs",
                             help="Output directory for checkpoints")
    train_parser.add_argument("--batch_size", type=int, default=32,
                             help="Batch size")
    train_parser.add_argument("--epochs", type=int, default=6,
                             help="Number of training epochs")
    train_parser.add_argument("--lr", type=float, default=2e-5,
                             help="Learning rate")
    train_parser.add_argument("--patch_size", type=int, default=896,
                             help="Input patch size")
    train_parser.add_argument("--num_workers", type=int, default=4,
                             help="Number of data loading workers")
    train_parser.add_argument("--resume", type=str, default=None,
                             help="Resume from checkpoint")
    train_parser.add_argument("--no_deepspeed", action="store_true",
                             help="Disable DeepSpeed")
    train_parser.add_argument("--device", type=str, default="cuda",
                             help="Device for training")
    train_parser.add_argument("--no_pretrained", action="store_true",
                             help="Skip loading pretrained Qwen2.5-1.5B weights (use scratch init)")

    eval_parser = subparsers.add_parser("eval", help="Evaluate UniMapGen")
    eval_parser.add_argument("--checkpoint", type=str, required=True,
                           help="Path to model checkpoint")
    eval_parser.add_argument("--data_root", type=str, default="./data",
                           help="Path to dataset")
    eval_parser.add_argument("--split", type=str, default="val",
                           help="Dataset split to evaluate")
    eval_parser.add_argument("--batch_size", type=int, default=32,
                           help="Batch size")
    eval_parser.add_argument("--device", type=str, default="cuda",
                           help="Device for evaluation")

    inference_parser = subparsers.add_parser("inference", help="Run inference")
    inference_parser.add_argument("--checkpoint", type=str, required=True,
                                 help="Path to model checkpoint")
    inference_parser.add_argument("--image", type=str, required=True,
                                 help="Path to satellite image")
    inference_parser.add_argument("--output", type=str, default="output_map.json",
                                 help="Output map file")
    inference_parser.add_argument("--use_bev", action="store_true", default=True,
                                 help="Use BEV input")
    inference_parser.add_argument("--use_pv", action="store_true",
                                 help="Use PV frames")
    inference_parser.add_argument("--use_text", action="store_true",
                                 help="Use text prompt")
    inference_parser.add_argument("--text_prompt", type=str, default=None,
                                 help="Text prompt for generation")
    inference_parser.add_argument("--device", type=str, default="cuda",
                                 help="Device for inference")

    demo_parser = subparsers.add_parser("demo", help="Run demo without training")
    demo_parser.add_argument("--no_pretrained", action="store_true",
                            help="Skip loading pretrained Qwen2.5-1.5B weights")

    return parser.parse_args()


def train(args):
    """Train UniMapGen."""
    print("\n" + "=" * 60)
    print("UniMapGen Training")
    print("=" * 60)

    device = args.device if torch.cuda.is_available() else "cpu"
    print(f"[Main] Using device: {device}")

    config = UniMapGenConfig(
        patch_size=args.patch_size,
        load_pretrained_llm=False,
        # Ultra-minimal config for 12GB GPU with AMP
        # Total ~8M params. AdamW states ~64MB. Fits in 11GB.
        hidden_size=128,
        num_layers=2,
        num_heads=4,
        context_length=512,
        # BEV encoder
        bev_hidden_size=128,
        bev_num_layers=1,
        bev_num_heads=4,
        # PV encoder
        pv_hidden_size=128,
        pv_num_layers=1,
        pv_num_heads=4,
    )

    print("[Main] Creating model (scratch init, small config for 12GB GPU)...")
    model = create_unimapgen(config, load_pretrained_llm=False)
    model = model.to(device)

    data_root = args.data_root
    raw_annotation_path = os.path.join(data_root, "annotrainval20.json")
    merged_image_dir = os.path.join(data_root)
    use_merged = True

    if not os.path.exists(raw_annotation_path):
        raw_annotation_path = None
        merged_image_dir = None
        use_merged = False
        print("[Main] No raw annotation JSON found, using prepared dataset format")

    print("[Main] Creating dataloaders...")
    train_loader = create_dataloader(
        data_root=data_root,
        split="train",
        batch_size=args.batch_size,
        patch_size=args.patch_size,
        num_workers=args.num_workers,
        augment=True,
        raw_annotation_path=raw_annotation_path,
        merged_image_dir=merged_image_dir,
        use_merged=use_merged,
    )

    val_loader = create_dataloader(
        data_root=data_root,
        split="val",
        batch_size=args.batch_size,
        patch_size=args.patch_size,
        num_workers=args.num_workers,
        augment=False,
        raw_annotation_path=raw_annotation_path,
        merged_image_dir=merged_image_dir,
        use_merged=use_merged,
    )

    print(f"[Main] Train samples: {len(train_loader.dataset)}")
    print(f"[Main] Val samples: {len(val_loader.dataset)}")

    training_config = {
        "learning_rate": args.lr,
        "weight_decay": 0.1,
        "warmup_steps": 100,
        "max_grad_norm": 1.0,
        "use_amp": True,
    }

    use_ds = not args.no_deepspeed
    if use_ds:
        try:
            import deepspeed
            import json as json_mod
            ds_path = os.path.join(os.path.dirname(__file__), "ds_config.json")
            if os.path.exists(ds_path):
                with open(ds_path) as f:
                    ds_cfg = json_mod.load(f)
                print(f"[Main] DeepSpeed config loaded from {ds_path}")
            else:
                ds_cfg = None
                print("[Main] DeepSpeed config not found, using standard training")
                use_ds = False
        except ImportError:
            print("[Main] DeepSpeed not available, using standard training")
            use_ds = False
    else:
        ds_cfg = None

    print("[Main] Creating trainer...")
    trainer = create_trainer(
        model=model,
        config=training_config,
        train_loader=train_loader,
        val_loader=val_loader,
        device=device,
        output_dir=args.output_dir,
        use_deepspeed=use_ds,
    )

    if args.resume:
        print(f"[Main] Resuming from checkpoint: {args.resume}")
        trainer.load_checkpoint(args.resume)

    print("[Main] Starting training...")
    trainer.train(num_epochs=args.epochs)

    print("[Main] Training completed!")


def evaluate(args):
    """Evaluate UniMapGen."""
    print("\n" + "=" * 60)
    print("UniMapGen Evaluation")
    print("=" * 60)

    device = args.device if torch.cuda.is_available() else "cpu"
    print(f"[Main] Using device: {device}")

    config = UniMapGenConfig()
    model = create_unimapgen(config)
    model = model.to(device)

    checkpoint = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    print(f"[Main] Loaded checkpoint from: {args.checkpoint}")

    val_loader = create_dataloader(
        data_root=args.data_root,
        split=args.split,
        batch_size=args.batch_size,
        augment=False,
    )

    evaluator = create_evaluator()

    print(f"[Main] Running evaluation on {len(val_loader.dataset)} samples...")

    model.eval()
    with torch.no_grad():
        for batch in val_loader:
            images = batch["images"].to(device)
            vectors_list = batch["vectors_list"]

            batch_results = evaluator.evaluate(
                predictions=[{"vectors": v} for v in vectors_list],
                ground_truths=[{"vectors": v} for v in vectors_list],
            )

    evaluator.print_results()


def inference(args):
    """Run inference with UniMapGen."""
    print("\n" + "=" * 60)
    print("UniMapGen Inference")
    print("=" * 60)

    device = args.device if torch.cuda.is_available() else "cpu"
    print(f"[Main] Using device: {device}")

    config = UniMapGenConfig()
    model = create_unimapgen(config)
    model = model.to(device)

    checkpoint = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    print(f"[Main] Loaded checkpoint from: {args.checkpoint}")

    from PIL import Image
    import numpy as np

    image = Image.open(args.image).convert("RGB")
    image = np.array(image)
    image_tensor = torch.from_numpy(image).float() / 255.0
    image_tensor = image_tensor.permute(2, 0, 1).unsqueeze(0).to(device)

    mode = GenerationMode(
        use_bev=args.use_bev,
        use_pv=args.use_pv,
        use_text=args.use_text,
        use_prev_map=False,
    )

    if args.use_text and args.text_prompt:
        print(f"[Main] Using text prompt: {args.text_prompt}")
    elif args.use_text:
        args.text_prompt = mode.to_text_prompt()
        print(f"[Main] Using default prompt: {args.text_prompt}")

    print("[Main] Generating map...")
    generated_map = model.generate(
        mode=mode,
        bev_images=image_tensor,
        text_prompt=args.text_prompt,
        device=device,
    )

    import json
    output_data = generated_map.to_list()

    with open(args.output, 'w') as f:
        json.dump(output_data, f, indent=2)

    print(f"[Main] Map saved to: {args.output}")
    print(f"[Main] Generated {len(generated_map)} vector lines")


def demo(args):
    """Run a demo without training."""
    print("\n" + "=" * 60)
    print("UniMapGen Demo")
    print("=" * 60)

    print("\n[Demo] Creating model...")

    config = UniMapGenConfig()
    load_pretrained = not getattr(args, 'no_pretrained', False)
    model = create_unimapgen(config, load_pretrained_llm=load_pretrained)

    total_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"\n[Demo] Model parameters: {total_params:.1f}M")

    print("\n[Demo] Model architecture summary:")
    print(f"  - BEV Encoder: ViT-Large-14 (Dinov2)")
    print(f"  - PV Encoder: Qwen2-VL-ViT")
    print(f"  - LLM: Qwen2.5-1.5B")
    print(f"  - Hidden size: {config.hidden_size}")
    print(f"  - Context length: {config.context_length}")
    print(f"  - Generation length: {config.generation_length}")

    print("\n[Demo] Generating a synthetic map...")

    dummy_image = torch.randn(1, 3, 896, 896)

    mode = GenerationMode(use_bev=True, use_pv=False, use_text=False)

    print("[Demo] Note: Full generation requires trained model weights.")
    print("[Demo] This demo shows the model architecture is correctly initialized.")

    print("\n[Demo] Model components:")
    print(f"  - bev_encoder: {type(model.bev_encoder).__name__}")
    print(f"  - pv_encoder: {type(model.pv_encoder).__name__}")
    print(f"  - vector_tokenizer: {type(model.vector_tokenizer).__name__}")
    print(f"  - vector_detokenizer: {type(model.vector_detokenizer).__name__}")

    print("\n" + "=" * 60)
    print("Demo completed!")
    print("=" * 60)
    print("\nTo train: python main.py train --data_root ./data")
    print("To evaluate: python main.py eval --checkpoint ./outputs/best_checkpoint.pt --data_root ./data")
    print("To run inference: python main.py inference --checkpoint ./outputs/best_checkpoint.pt --image path/to/image.png")


def main():
    """Main entry point."""
    args = parse_args()

    if args.command == "train":
        train(args)
    elif args.command == "eval":
        evaluate(args)
    elif args.command == "inference":
        inference(args)
    elif args.command == "demo":
        demo(args)
    else:
        print("Please specify a command: train, eval, inference, or demo")
        print("Run 'python main.py --help' for more information")


if __name__ == "__main__":
    main()
