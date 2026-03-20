"""
Trainer for UniMapGen.

Handles training loop with DeepSpeed and multi-GPU support.

Paper: UniMapGen - Section 4 Implementation Details
- Batch size: 32
- Optimizer: AdamW with weight decay 0.1
- Learning rate: 2e-5 with cosine decay
- Warmup: 100 steps
- Epochs: 6
- Precision: BF16 with DeepSpeed
"""

import os
import math
from typing import Dict, List, Optional, Any
from pathlib import Path
import warnings

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR

from tqdm import tqdm


class UniMapGenTrainer:
    """Trainer for UniMapGen model."""

    def __init__(
        self,
        model: nn.Module,
        config: Dict[str, Any],
        train_loader: DataLoader,
        val_loader: Optional[DataLoader] = None,
        device: str = "cuda",
        output_dir: str = "./outputs",
        use_deepspeed: bool = True,
    ):
        """
        Args:
            model: UniMapGen model
            config: Training configuration
            train_loader: Training data loader
            val_loader: Validation data loader (optional)
            device: Device for training
            output_dir: Directory to save checkpoints
            use_deepspeed: Whether to use DeepSpeed
        """
        self.model = model
        self.config = config
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.use_deepspeed = use_deepspeed

        self.current_epoch = 0
        self.global_step = 0
        self.best_val_loss = float('inf')

        self._setup_optimizer()
        self._setup_scheduler()
        self._setup_scaler()

    def _setup_optimizer(self):
        """Setup optimizer."""
        lr = self.config.get("learning_rate", 2e-5)
        weight_decay = self.config.get("weight_decay", 0.1)

        self.optimizer = AdamW(
            self.model.parameters(),
            lr=lr,
            weight_decay=weight_decay,
            betas=(0.9, 0.999),
        )

        print(f"[Trainer] Optimizer: AdamW, lr={lr}, weight_decay={weight_decay}")

    def _setup_scheduler(self):
        """Setup learning rate scheduler with warmup and cosine decay."""
        warmup_steps = self.config.get("warmup_steps", 100)
        max_steps = self.config.get("max_steps", 10000)

        warmup_scheduler = LinearLR(
            self.optimizer,
            start_factor=0.1,
            end_factor=1.0,
            total_iters=warmup_steps,
        )

        cosine_scheduler = CosineAnnealingLR(
            self.optimizer,
            T_max=max_steps - warmup_steps,
            eta_min=1e-7,
        )

        self.scheduler = SequentialLR(
            self.optimizer,
            schedulers=[warmup_scheduler, cosine_scheduler],
            milestones=[warmup_steps],
        )

        print(f"[Trainer] Scheduler: warmup={warmup_steps} steps, cosine decay")

    def _setup_scaler(self):
        """Setup gradient scaler for mixed precision training."""
        self.use_amp = self.config.get("use_amp", True)
        self.scaler = torch.cuda.amp.GradScaler(enabled=self.use_amp)
        print(f"[Trainer] Mixed precision: {'BF16' if self.use_amp else 'FP32'}")

    def train(self, num_epochs: int = 6):
        """Main training loop.

        Args:
            num_epochs: Number of training epochs
        """
        print(f"\n[Trainer] Starting training for {num_epochs} epochs")
        print(f"[Trainer] Training samples: {len(self.train_loader.dataset)}")
        if self.val_loader:
            print(f"[Trainer] Validation samples: {len(self.val_loader.dataset)}")

        for epoch in range(num_epochs):
            self.current_epoch = epoch

            train_loss = self.train_epoch()
            print(f"[Epoch {epoch+1}/{num_epochs}] Train Loss: {train_loss:.4f}")

            if self.val_loader:
                val_loss = self.validate()
                print(f"[Epoch {epoch+1}/{num_epochs}] Val Loss: {val_loss:.4f}")

                if val_loss < self.best_val_loss:
                    self.best_val_loss = val_loss
                    self.save_checkpoint("best_checkpoint.pt")

            if (epoch + 1) % 2 == 0:
                self.save_checkpoint(f"checkpoint_epoch_{epoch+1}.pt")

        print("[Trainer] Training completed!")

    def train_epoch(self) -> float:
        """Train for one epoch."""
        self.model.train()
        total_loss = 0.0
        num_batches = 0

        pbar = tqdm(self.train_loader, desc=f"Epoch {self.current_epoch+1}")

        for batch in pbar:
            loss = self.train_step(batch)

            total_loss += loss
            num_batches += 1

            pbar.set_postfix({
                "loss": f"{loss:.4f}",
                "lr": f"{self.optimizer.param_groups[0]['lr']:.2e}",
            })

            self.global_step += 1

        return total_loss / num_batches

    def train_step(self, batch: Dict[str, Any]) -> float:
        """Single training step.

        Args:
            batch: Training batch

        Returns:
            Loss value
        """
        images = batch["images"].to(self.device)
        vectors_list = batch["vectors_list"]

        with torch.cuda.amp.autocast(enabled=self.use_amp, dtype=torch.bfloat16):
            loss = self.compute_loss(images, vectors_list)

        self.scaler.scale(loss).backward()

        if self.config.get("max_grad_norm", None):
            self.scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(
                self.model.parameters(),
                self.config["max_grad_norm"]
            )

        self.scaler.step(self.optimizer)
        self.scaler.update()
        self.optimizer.zero_grad()

        self.scheduler.step()

        return loss.item()

    def compute_loss(
        self,
        images: torch.Tensor,
        vectors_list: List[List[Dict]],
    ) -> torch.Tensor:
        """Compute training loss: multimodal prefix + autoregressive LM loss.

        Strategy: Encode multimodal features (BEV/PV/map) as a prefix, then use
        the LLM to predict the serialized target map sequence (teacher forcing).

        Loss = CE(predict_next_token | multimodal_context + prefix_tokens, target_tokens)

        Args:
            images: Input images [B, 3, H, W]
            vectors_list: List of vector annotations per sample

        Returns:
            Loss tensor
        """
        from map_serialization import MapSerializer, VectorTokenizer as SerialVectorTokenizer

        B = images.shape[0]
        device = images.device

        multimodal_embeds, input_embeds_list, target_ids_list, attention_mask = \
            self._prepare_multimodal_batch(images, vectors_list, device)

        if multimodal_embeds is None:
            return torch.tensor(0.0, device=device, requires_grad=True)

        multimodal_seq_len = multimodal_embeds.shape[1]

        combined_embeds = torch.cat([multimodal_embeds, input_embeds_list], dim=1)

        B_int = combined_embeds.shape[0]
        dummy_input_ids = torch.zeros(
            B_int, combined_embeds.shape[1],
            dtype=torch.long, device=device
        )

        outputs = self.model.llm(
            inputs_embeds=combined_embeds,
            attention_mask=attention_mask,
            output_hidden_states=False,
        )
        logits = outputs.logits

        T_pad, V = logits.shape[1], logits.shape[2]
        total_seq_len = multimodal_seq_len + input_embeds_list.shape[1]

        shift_logits = logits[:, multimodal_seq_len - 1 : total_seq_len - 1, :].contiguous()
        shift_labels = target_ids_list.contiguous()

        flat_logits = shift_logits.view(-1, V)
        flat_labels = shift_labels.view(-1)

        loss_fct = nn.CrossEntropyLoss(ignore_index=-100, reduction='mean')
        loss = loss_fct(flat_logits, flat_labels)

        return loss

    def _prepare_multimodal_batch(
        self,
        images: torch.Tensor,
        vectors_list: List[List[Dict]],
        device: torch.device,
    ):
        """Prepare multimodal embeddings and target sequences for a batch.

        Returns:
            multimodal_embeds: [B, multimod_seq_len, hidden]
            input_embeds: [B, target_seq_len, hidden]
            target_ids: [B, target_seq_len]
            attention_mask: [B, multimod_seq_len + target_seq_len]
        """
        from data_types import VectorLine, MapState
        from map_serialization import MapSerializer, VectorTokenizer

        B = images.shape[0]
        serializer = MapSerializer(sampling_distance=6.0)
        vector_tokenizer = VectorTokenizer()

        bev_features = self.model.encode_bev(images)

        max_target_len = 0
        for vectors in vectors_list:
            vector_lines = [VectorLine.from_dict(v) for v in vectors]
            map_state = MapState(vectors=vector_lines)
            serialized = serializer.serialize_map(map_state)

            if not serialized:
                serialized = "{points:[],category:Lane line,line_type:solid line,start_type:start,end_type:end}"

            token_ids = vector_tokenizer.encode(serialized)
            max_target_len = max(max_target_len, len(token_ids))

        max_target_len = min(max_target_len, 2048)
        max_target_len = max(max_target_len, 2)

        multimodal_seq_len = bev_features.shape[1]
        max_seq_len = multimodal_seq_len + max_target_len

        B_int = bev_features.shape[0]
        attention_mask = torch.ones(B_int, max_seq_len, device=device, dtype=torch.long)

        all_input_embeds = []
        all_target_ids = []

        for vectors in vectors_list:
            vector_lines = [VectorLine.from_dict(v) for v in vectors]
            map_state = MapState(vectors=vector_lines)
            serialized = serializer.serialize_map(map_state)

            if not serialized:
                serialized = "{points:[],category:Lane line,line_type:solid line,start_type:start,end_type:end}"

            token_ids = vector_tokenizer.encode(serialized)
            token_ids = token_ids[:max_target_len]

            if len(token_ids) < max_target_len:
                token_ids = token_ids + [-100] * (max_target_len - len(token_ids))

            token_ids_tensor = torch.tensor(token_ids, dtype=torch.long, device=device)
            all_target_ids.append(token_ids_tensor)

            input_ids = token_ids_tensor.clone()
            input_ids[input_ids == -100] = 0

            input_embeds = self.model.llm.model.embed_tokens(input_ids)
            all_input_embeds.append(input_embeds)

        input_embeds_stacked = torch.stack(all_input_embeds)
        target_ids_stacked = torch.stack(all_target_ids)

        return bev_features, input_embeds_stacked, target_ids_stacked, attention_mask

    @torch.no_grad()
    def validate(self) -> float:
        """Run validation."""
        self.model.eval()
        total_loss = 0.0
        num_batches = 0

        for batch in tqdm(self.val_loader, desc="Validation"):
            images = batch["images"].to(self.device)
            vectors_list = batch["vectors_list"]

            with torch.cuda.amp.autocast(enabled=self.use_amp, dtype=torch.bfloat16):
                loss = self.compute_loss(images, vectors_list)

            total_loss += loss.item()
            num_batches += 1

        return total_loss / num_batches

    def save_checkpoint(self, filename: str):
        """Save model checkpoint.

        Args:
            filename: Checkpoint filename
        """
        checkpoint_path = self.output_dir / filename

        checkpoint = {
            "epoch": self.current_epoch,
            "global_step": self.global_step,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict(),
            "best_val_loss": self.best_val_loss,
            "config": self.config,
        }

        torch.save(checkpoint, checkpoint_path)
        print(f"[Trainer] Saved checkpoint to {checkpoint_path}")

    def load_checkpoint(self, checkpoint_path: str):
        """Load model checkpoint.

        Args:
            checkpoint_path: Path to checkpoint file
        """
        checkpoint = torch.load(checkpoint_path, map_location=self.device)

        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        self.scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        self.current_epoch = checkpoint["epoch"]
        self.global_step = checkpoint["global_step"]
        self.best_val_loss = checkpoint["best_val_loss"]

        print(f"[Trainer] Loaded checkpoint from {checkpoint_path}")
        print(f"[Trainer] Resuming from epoch {self.current_epoch+1}, step {self.global_step}")


class DeepSpeedTrainer(UniMapGenTrainer):
    """Trainer with DeepSpeed acceleration."""

    def __init__(self, *args, deepspeed_config: Optional[Dict] = None, **kwargs):
        """Initialize DeepSpeed trainer.

        Args:
            deepspeed_config: DeepSpeed configuration dictionary
        """
        super().__init__(*args, **kwargs)

        if self.use_deepspeed:
            self._init_deepspeed(deepspeed_config)

    def _init_deepspeed(self, config: Optional[Dict] = None):
        """Initialize DeepSpeed."""
        try:
            import deepspeed

            if config is None:
                config = {
                    "train_batch_size": 32,
                    "train_micro_batch_size_per_gpu": 1,
                    "gradient_accumulation_steps": 32,
                    "optimizer": {
                        "type": "AdamW",
                        "params": {
                            "lr": 2e-5,
                            "weight_decay": 0.1,
                        }
                    },
                    "fp16": {"enabled": False},
                    "bf16": {"enabled": True},
                    "gradient_clipping": 1.0,
                }

            self.ds_engine, _, _, _ = deepspeed.initialize(
                model=self.model,
                optimizer=self.optimizer,
                config=config,
            )

            print("[DeepSpeedTrainer] DeepSpeed initialized successfully")

        except ImportError:
            warnings.warn("DeepSpeed not available, falling back to standard training")
            self.use_deepspeed = False

    def train_step(self, batch: Dict[str, Any]) -> float:
        """Single training step with DeepSpeed."""
        if self.use_deepspeed:
            return self._train_step_deepspeed(batch)
        return super().train_step(batch)

    def _train_step_deepspeed(self, batch: Dict[str, Any]) -> float:
        """DeepSpeed training step."""
        images = batch["images"].to(self.device)
        vectors_list = batch["vectors_list"]

        self.ds_engine.zero_grad()

        loss = self.compute_loss(images, vectors_list)

        self.ds_engine.backward(loss)
        self.ds_engine.step()

        return loss.item()


def create_trainer(
    model: nn.Module,
    config: Dict[str, Any],
    train_loader: DataLoader,
    val_loader: Optional[DataLoader] = None,
    device: str = "cuda",
    output_dir: str = "./outputs",
    use_deepspeed: bool = True,
) -> UniMapGenTrainer:
    """Factory function to create trainer.

    Args:
        model: UniMapGen model
        config: Training configuration
        train_loader: Training data loader
        val_loader: Validation data loader
        device: Device for training
        output_dir: Directory for checkpoints
        use_deepspeed: Whether to use DeepSpeed

    Returns:
        Trainer instance
    """
    if use_deepspeed:
        try:
            import deepspeed
            return DeepSpeedTrainer(
                model=model,
                config=config,
                train_loader=train_loader,
                val_loader=val_loader,
                device=device,
                output_dir=output_dir,
                use_deepspeed=True,
            )
        except ImportError:
            pass

    return UniMapGenTrainer(
        model=model,
        config=config,
        train_loader=train_loader,
        val_loader=val_loader,
        device=device,
        output_dir=output_dir,
        use_deepspeed=False,
    )
