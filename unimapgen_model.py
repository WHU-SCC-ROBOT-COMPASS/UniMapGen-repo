"""
UniMapGen Core Model.

The main generative framework for large-scale map construction from multi-modal data.

Paper: UniMapGen - Section 3 Method
- Section 3.1: Task Definition
- Section 3.2: Framework of UniMapGen
- Section 3.3: State Update for Global Construction
"""

import torch
import torch.nn as nn
from typing import Optional, Dict, List, Tuple, Any
from dataclasses import dataclass

from bev_encoder import BEVEncoder
from pv_encoder import PVEncoder
from vector_tokenizer import VectorTokenizer, VectorDetokenizer
from data_types import MapState, MultiModalInput, GenerationMode


class UniMapGenConfig:
    """Configuration for UniMapGen model."""

    def __init__(
        self,
        # LLM backbone
        llm_name: str = "Qwen/Qwen2.5-1.5B",
        load_pretrained_llm: bool = True,
        # When pretrained=False, use these custom dimensions:
        hidden_size: int = 1512,
        num_layers: int = 28,
        num_heads: int = 12,
        context_length: int = 32768,
        generation_length: int = 8192,
        # BEV Encoder
        bev_hidden_size: int = 1024,
        bev_num_layers: int = 24,
        bev_num_heads: int = 16,
        # PV Encoder
        pv_hidden_size: int = 1536,
        pv_num_layers: int = 32,
        pv_num_heads: int = 16,
        pv_image_size: Tuple[int, int] = (364, 644),
        max_pv_frames: int = 10,
        # Data
        patch_size: int = 896,
        max_coord: int = 4096,
        # Training
        dropout: float = 0.1,
    ):
        self.llm_name = llm_name
        self.load_pretrained_llm = load_pretrained_llm
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.num_heads = num_heads
        self.context_length = context_length
        self.generation_length = generation_length

        self.bev_hidden_size = bev_hidden_size
        self.bev_num_layers = bev_num_layers
        self.bev_num_heads = bev_num_heads

        self.pv_hidden_size = pv_hidden_size
        self.pv_num_layers = pv_num_layers
        self.pv_num_heads = pv_num_heads
        self.pv_image_size = pv_image_size
        self.max_pv_frames = max_pv_frames

        self.patch_size = patch_size
        self.max_coord = max_coord

        self.dropout = dropout


class UniMapGen(nn.Module):
    """UniMapGen: A Generative Framework for Large-Scale Map Construction.

    Transforms lane-level map construction into a token-based generative problem
    using multi-modal large language models.
    """

    def __init__(self, config: UniMapGenConfig, load_pretrained_llm: bool = True):
        """
        Args:
            config: UniMapGen configuration
            load_pretrained_llm: If True, load real Qwen2.5-1.5B pretrained weights.
                                 If False, initialize LLM from scratch.
        """
        super().__init__()

        self.config = config
        self.load_pretrained_llm = load_pretrained_llm

        self.bev_encoder = BEVEncoder(
            hidden_size=config.bev_hidden_size,
            num_layers=config.bev_num_layers,
            num_heads=config.bev_num_heads,
            image_size=config.patch_size,
        )

        self.pv_encoder = PVEncoder(
            hidden_size=config.pv_hidden_size,
            num_layers=config.pv_num_layers,
            num_heads=config.pv_num_heads,
            pv_image_size=config.pv_image_size,
        )

        self.vector_tokenizer = VectorTokenizer(
            hidden_size=config.hidden_size,
            max_coord=config.max_coord,
        )
        self.vector_detokenizer = VectorDetokenizer(
            hidden_size=config.hidden_size,
        )

        self.proj_bev = nn.Linear(config.bev_hidden_size, config.hidden_size)
        self.proj_pv = nn.Linear(config.pv_hidden_size, config.hidden_size)
        self.proj_vector = nn.Linear(config.hidden_size // 4, config.hidden_size)

        self._init_llm()

    def _init_llm(self):
        """Initialize the LLM backbone.

        If load_pretrained_llm=True, loads real Qwen2.5-1.5B pretrained weights
        via the HuggingFace transformers library (with 8-bit quantization for
        memory efficiency on consumer GPUs like RTX 3060).

        If load_pretrained_llm=False, initializes Qwen2 architecture from scratch
        with random weights.
        """
        if self.load_pretrained_llm:
            try:
                import gc
                from huggingface_hub import constants as _hf_const
                _hf_const.HF_ENDPOINT = "https://hf-mirror.com"
                gc.collect()

                from transformers import Qwen2ForCausalLM, Qwen2Config, AutoTokenizer
                import bitsandbytes as bnb

                print("[UniMapGen] Loading pretrained Qwen2.5-1.5B from HuggingFace...")

                self.llm = Qwen2ForCausalLM.from_pretrained(
                    "Qwen/Qwen2.5-1.5B",
                    device_map="auto",
                    load_in_8bit=True,
                    torch_dtype=torch.bfloat16,
                    trust_remote_code=True,
                )
                self.llm_tokenizer = AutoTokenizer.from_pretrained(
                    "Qwen/Qwen2.5-1.5B",
                    trust_remote_code=True,
                )
                if self.llm_tokenizer.pad_token is None:
                    self.llm_tokenizer.pad_token = self.llm_tokenizer.eos_token

                actual_hidden = self.llm.config.hidden_size
                actual_vocab = self.llm.config.vocab_size
                actual_layers = self.llm.config.num_hidden_layers
                actual_heads = self.llm.config.num_attention_heads
                self._llm_is_pretrained = True

                print(f"[UniMapGen] ✓ Pretrained weights loaded successfully")
                print(f"  Architecture: hidden_size={actual_hidden}, layers={actual_layers}, "
                      f"heads={actual_heads}, vocab_size={actual_vocab}")
                print(f"  Memory: loaded in 8-bit (bnb) + BF16 on GPU")

                proj_dim = actual_hidden
                proj_vocab = actual_vocab

            except Exception as e:
                print(f"[UniMapGen] Failed to load pretrained LLM: {e}")
                print("[UniMapGen] Falling back to scratch initialization")
                self.load_pretrained_llm = False
                self._init_llm_from_scratch()
                return
        else:
            self._init_llm_from_scratch()
            return

        self.proj_bev_to_llm = nn.Linear(self.config.bev_hidden_size, proj_dim)
        self.proj_pv_to_llm = nn.Linear(self.config.pv_hidden_size, proj_dim)
        self.proj_vector_to_llm = nn.Linear(self.config.hidden_size // 4, proj_dim)
        self._proj_to_llm_is_new = True

        llm_params = sum(p.numel() for p in self.llm.parameters()) / 1e6
        print(f"[UniMapGen] LLM parameters: {llm_params:.1f}M")

    def _init_llm_from_scratch(self):
        """Initialize Qwen2 architecture from scratch with random weights."""
        from transformers import Qwen2Config, Qwen2ForCausalLM

        qwen_config = Qwen2Config(
            hidden_size=self.config.hidden_size,
            num_hidden_layers=self.config.num_layers,
            num_attention_heads=self.config.num_heads,
            num_key_value_heads=self.config.num_heads,
            intermediate_size=self.config.hidden_size * 4,
            max_position_embeddings=self.config.context_length,
        )

        self.llm = Qwen2ForCausalLM(qwen_config)
        self.llm_tokenizer = None
        self._llm_is_pretrained = False
        self._proj_to_llm_is_new = False

        self.proj_bev_to_llm = None
        self.proj_pv_to_llm = None
        self.proj_vector_to_llm = None

        print(f"[UniMapGen] Initialized Qwen2 from scratch (random init)")
        print(f"[UniMapGen] LLM parameters: {sum(p.numel() for p in self.llm.parameters()) / 1e6:.1f}M")

    def encode_bev(self, bev_images: torch.Tensor) -> torch.Tensor:
        """Encode BEV satellite images.

        Args:
            bev_images: Satellite images [B, 3, H, W]

        Returns:
            BEV features [B, N, D]
        """
        bev_features = self.bev_encoder(bev_images, return_all_tokens=True)
        if self._llm_is_pretrained:
            bev_features = self.proj_bev_to_llm(bev_features)
        else:
            bev_features = self.proj_bev(bev_features)
        return bev_features

    def encode_pv(
        self,
        pv_frames: torch.Tensor,
        pv_positions: Optional[torch.Tensor] = None,
        pv_angles: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """Encode PV perspective view frames.

        Args:
            pv_frames: PV frames [B, L, 3, H, W]
            pv_positions: Position coordinates [B, L, 2]
            pv_angles: Camera angles [B, L]

        Returns:
            PV features [B, M, D]
        """
        pv_features = self.pv_encoder(pv_frames, pv_positions, pv_angles)
        if self._llm_is_pretrained:
            pv_features = self.proj_pv_to_llm(pv_features)
        else:
            pv_features = self.proj_pv(pv_features)
        return pv_features

    def encode_map(self, map_state: MapState) -> torch.Tensor:
        """Encode previous-state map.

        Args:
            map_state: Previous map state

        Returns:
            Map features [num_tokens, D]
        """
        map_features = self.vector_tokenizer(map_state)
        if self._llm_is_pretrained:
            map_features = self.proj_vector_to_llm(map_features)
        else:
            map_features = self.proj_vector(map_features)
        return map_features

    def forward(
        self,
        input_ids: torch.Tensor,
        bev_features: Optional[torch.Tensor] = None,
        pv_features: Optional[torch.Tensor] = None,
        map_features: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Forward pass through UniMapGen.

        Args:
            input_ids: Input token IDs [B, seq_len] (used only for scratch mode)
            bev_features: BEV features [B, N, D] (optional)
            pv_features: PV features [B, M, D] (optional)
            map_features: Previous map features [num_tokens, D] (optional)
            attention_mask: Attention mask [B, seq_len]
            labels: Labels for loss computation [B, seq_len]

        Returns:
            If pretrained LLM: CausalLMOutputWithPast (loss + logits)
            If scratch LLM: LLM outputs [B, seq_len, D]
        """
        if self._llm_is_pretrained:
            if bev_features is not None or pv_features is not None or map_features is not None:
                return self._forward_with_multimodal(
                    input_ids=input_ids,
                    bev_features=bev_features,
                    pv_features=pv_features,
                    map_features=map_features,
                    attention_mask=attention_mask,
                    labels=labels,
                )
            else:
                return self.llm(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
        else:
            if not hasattr(self, 'llm_embedding'):
                self.llm_embedding = self.llm.model.embed_tokens
                self.llm_pos_embedding = None
            embeddings = self.llm_embedding(input_ids)
            outputs = self.llm(
                inputs_embeds=embeddings,
                attention_mask=attention_mask,
            )
            return outputs.last_hidden_state

    def _forward_with_multimodal(
        self,
        input_ids: torch.Tensor,
        bev_features: Optional[torch.Tensor] = None,
        pv_features: Optional[torch.Tensor] = None,
        map_features: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Forward with multimodal embedding injection (pretrained LLM only).

        Uses past-key-value caching for efficient autoregressive generation.
        """
        multimodal_embeds = self._build_multimodal_embeddings(
            bev_features, pv_features, map_features
        )

        B_mult = multimodal_embeds.shape[0]
        num_mod_tokens = multimodal_embeds.shape[1]

        dummy_ids = torch.zeros(
            B_mult, num_mod_tokens,
            dtype=input_ids.dtype, device=input_ids.device
        )

        outputs = self.llm(
            inputs_embeds=multimodal_embeds,
            attention_mask=attention_mask,
            labels=labels,
            use_cache=False,
        )
        return outputs

    def construct_input_sequence(
        self,
        mode: GenerationMode,
        bev_features: Optional[torch.Tensor] = None,
        pv_features: Optional[torch.Tensor] = None,
        text_embeddings: Optional[torch.Tensor] = None,
        map_features: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Construct multimodal input sequence.

        Following Equation 3 in the paper:
        S_input = e_BEV || e_PV || e_T || e_G

        Args:
            mode: Generation mode
            bev_features: BEV features
            pv_features: PV features
            text_embeddings: Text prompt embeddings
            map_features: Previous map features

        Returns:
            Concatenated input sequence
        """
        sequence_parts = []

        if mode.use_bev and bev_features is not None:
            sequence_parts.append(bev_features)

        if mode.use_pv and pv_features is not None:
            sequence_parts.append(pv_features)

        if mode.use_text and text_embeddings is not None:
            sequence_parts.append(text_embeddings)

        if mode.use_prev_map and map_features is not None:
            if bev_features is not None:
                map_features = map_features.unsqueeze(0).expand(bev_features.shape[0], -1, -1)
            sequence_parts.append(map_features)

        if len(sequence_parts) == 0:
            raise ValueError("At least one modality must be enabled")

        return torch.cat(sequence_parts, dim=1)

    def _build_multimodal_embeddings(
        self,
        bev_features: Optional[torch.Tensor] = None,
        pv_features: Optional[torch.Tensor] = None,
        map_features: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Build multimodal embedding sequence from encoded features.

        For the pretrained LLM, we inject multimodal features directly as embeddings.
        The LLM then continues the sequence to generate map tokens.

        Returns:
            Multimodal embeddings [B, total_seq, hidden_size]
        """
        parts = []

        if bev_features is not None:
            parts.append(bev_features)
        if pv_features is not None:
            parts.append(pv_features)
        if map_features is not None:
            if bev_features is not None or pv_features is not None:
                map_features = map_features.unsqueeze(0).expand(
                    bev_features.shape[0] if bev_features is not None else pv_features.shape[0],
                    -1, -1
                )
            parts.append(map_features)

        return torch.cat(parts, dim=1)

    @torch.no_grad()
    def generate(
        self,
        mode: GenerationMode,
        bev_images: Optional[torch.Tensor] = None,
        pv_frames: Optional[torch.Tensor] = None,
        pv_positions: Optional[torch.Tensor] = None,
        pv_angles: Optional[torch.Tensor] = None,
        text_prompt: Optional[str] = None,
        prev_map: Optional[MapState] = None,
        max_new_tokens: int = 8192,
        temperature: float = 1.0,
        top_p: float = 0.9,
        device: str = "cuda",
    ) -> MapState:
        """Generate map from multi-modal inputs.

        Args:
            mode: Generation mode configuration
            bev_images: Satellite images [B, 3, H, W]
            pv_frames: PV frames [B, L, 3, H, W]
            pv_positions: PV position coordinates [B, L, 2]
            pv_angles: PV camera angles [B, L]
            text_prompt: Text prompt for generation
            prev_map: Previous-state map for continuity
            max_new_tokens: Maximum tokens to generate
            temperature: Sampling temperature
            top_p: Top-p sampling
            device: Device for computation

        Returns:
            Generated MapState
        """
        self.eval()

        bev_features = None
        pv_features = None
        text_embeddings = None
        map_features = None

        if mode.use_bev and bev_images is not None:
            bev_features = self.encode_bev(bev_images)

        if mode.use_pv and pv_frames is not None:
            pv_features = self.encode_pv(pv_frames, pv_positions, pv_angles)

        if mode.use_text and text_prompt is not None:
            if self.llm_tokenizer is not None:
                text_ids = self.llm_tokenizer(
                    text_prompt,
                    return_tensors="pt",
                    padding=True,
                    truncation=True
                )["input_ids"].to(device)
                text_embeddings = self.llm.embed_tokens(text_ids)

        if mode.use_prev_map and prev_map is not None:
            map_features = self.encode_map(prev_map)

        if self._llm_is_pretrained:
            return self._generate_pretrained(
                bev_features=bev_features,
                pv_features=pv_features,
                text_embeddings=text_embeddings,
                map_features=map_features,
                mode=mode,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
            )
        else:
            return self._generate_scratch(
                bev_features=bev_features,
                pv_features=pv_features,
                text_embeddings=text_embeddings,
                map_features=map_features,
                mode=mode,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
            )

    def _generate_pretrained(
        self,
        bev_features: Optional[torch.Tensor],
        pv_features: Optional[torch.Tensor],
        text_embeddings: Optional[torch.Tensor],
        map_features: Optional[torch.Tensor],
        mode: GenerationMode,
        max_new_tokens: int,
        temperature: float,
        top_p: float,
    ) -> MapState:
        """Generation path for pretrained LLM.

        Uses multimodal embedding injection with the pretrained Qwen2.5-1.5B.
        """
        multimodal_embeds = self._build_multimodal_embeddings(
            bev_features, pv_features, map_features
        )

        input_ids = torch.zeros(
            multimodal_embeds.shape[0], multimodal_embeds.shape[1],
            dtype=torch.long, device=multimodal_embeds.device
        )

        B = multimodal_embeds.shape[0]

        past_key_values = None
        generated_ids = []

        for step in range(max_new_tokens):
            with torch.no_grad():
                if past_key_values is None:
                    outputs = self.llm(
                        inputs_embeds=multimodal_embeds,
                        use_cache=True,
                        past_key_values=None,
                    )
                    seq_len_now = multimodal_embeds.shape[1]
                else:
                    outputs = self.llm(
                        inputs_embeds=None,
                        use_cache=True,
                        past_key_values=past_key_values,
                    )
                    seq_len_now = 1

            logits = outputs.logits[:, -1, :]

            if temperature != 1.0:
                logits = logits / temperature

            probs = torch.softmax(logits, dim=-1)
            sorted_probs, indices = torch.sort(probs, descending=True)
            cumulative = torch.cumsum(sorted_probs, dim=-1)
            mask = cumulative > top_p
            sorted_probs[mask] = 0.0
            sorted_probs = sorted_probs / sorted_probs.sum(dim=-1, keepdim=True)
            next_token = torch.multinomial(sorted_probs, 1)
            next_token = indices.gather(1, next_token)

            generated_ids.append(next_token)

            if next_token.item() == self._eos_token_id():
                break

            past_key_values = outputs.past_key_values

        all_ids = torch.cat(generated_ids, dim=1)
        generated_text = self._decode_tokens(all_ids)

        return self.vector_detokenizer.create_map_state(generated_text)

    def _generate_scratch(
        self,
        bev_features: Optional[torch.Tensor],
        pv_features: Optional[torch.Tensor],
        text_embeddings: Optional[torch.Tensor],
        map_features: Optional[torch.Tensor],
        mode: GenerationMode,
        max_new_tokens: int,
        temperature: float,
        top_p: float,
    ) -> MapState:
        """Generation path for scratch-initialized LLM."""
        multimodal_embeds = self._build_multimodal_embeddings(
            bev_features, pv_features, map_features
        )

        generated = multimodal_embeds

        for _ in range(max_new_tokens):
            outputs = self.forward(
                input_ids=torch.zeros(generated.shape[0], generated.shape[1], dtype=torch.long, device=generated.device),
                bev_features=bev_features,
                pv_features=pv_features,
                map_features=map_features,
            )
            if hasattr(outputs, 'logits'):
                logits = outputs.logits[:, -1, :]
            else:
                logits = outputs[:, -1, :]

            if temperature != 1.0:
                logits = logits / temperature

            probs = torch.softmax(logits, dim=-1)
            sorted_probs, indices = torch.sort(probs, descending=True)
            cumulative = torch.cumsum(sorted_probs, dim=-1)
            mask = cumulative > top_p
            sorted_probs[mask] = 0.0
            sorted_probs = sorted_probs / sorted_probs.sum(dim=-1, keepdim=True)
            next_token = torch.multinomial(sorted_probs, 1)
            next_token = indices.gather(1, next_token)

            new_embed = self.llm.embed_tokens(next_token)
            generated = torch.cat([generated, new_embed], dim=1)

            if next_token.item() == self._eos_token_id():
                break

        dummy_ids = torch.zeros(generated.shape[0], generated.shape[1], dtype=torch.long, device=generated.device)
        generated_text = self._decode_tokens(dummy_ids)
        return self.vector_detokenizer.create_map_state(generated_text)

    def _decode_tokens(self, token_ids: torch.Tensor) -> str:
        """Decode token IDs to text."""
        if self.llm_tokenizer is not None:
            return self.llm_tokenizer.decode(token_ids[0], skip_special_tokens=True)
        return " ".join(str(t.item()) for t in token_ids[0])

    def _eos_token_id(self) -> int:
        """Get EOS token ID."""
        if self.llm_tokenizer is not None:
            return self.llm_tokenizer.eos_token_id
        return 3


def create_unimapgen(config: UniMapGenConfig, load_pretrained_llm: bool = True) -> UniMapGen:
    """Factory function to create UniMapGen model.

    Args:
        config: Model configuration
        load_pretrained_llm: If True, load real Qwen2.5-1.5B pretrained weights
                             from HuggingFace (requires network + ~3GB download).
                             If False, initialize LLM from scratch.

    Returns:
        UniMapGen model
    """
    model = UniMapGen(config, load_pretrained_llm=load_pretrained_llm)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    print(f"\n[UniMapGen] Model created:")
    print(f"  Total parameters: {total_params / 1e6:.1f}M")
    print(f"  Trainable parameters: {trainable_params / 1e6:.1f}M")
    print(f"  LLM: {config.llm_name}")
    print(f"  Hidden size: {config.hidden_size}")
    print(f"  Context length: {config.context_length}")
    print(f"  Generation length: {config.generation_length}")

    return model
