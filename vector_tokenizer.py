"""
Vector Tokenizer and Detokenizer for UniMapGen.

Converts map vectors to/from special token sequences for LLM processing.

Paper: UniMapGen - Section 3.2 Model Architecture
- Vector Tokenizer: Converts previous-state map G_{n-1} into special tokens
- Vector Detokenizer: Decodes MLLM output tokens back to map vectors
"""

import torch
import torch.nn as nn
from typing import Dict, List, Tuple, Any, Optional
from data_types import VectorLine, MapState, CATEGORY_TO_ID, LINE_TYPE_TO_ID, ID_TO_CATEGORY, ID_TO_LINE_TYPE
from map_serialization import MapSerializer


class VectorTokenizer(nn.Module):
    """Tokenizes vector maps into special token sequences.

    Converts coordinate numbers and words into special tokens as wholes.
    E.g., 257 -> <257>, 'points' -> <points>
    """

    def __init__(self, hidden_size: int = 1512, max_coord: int = 4096):
        """
        Args:
            hidden_size: Embedding dimension
            max_coord: Maximum coordinate value (image size)
        """
        super().__init__()

        self.hidden_size = hidden_size
        self.max_coord = max_coord

        self.coord_embedding = nn.Embedding(max_coord + 1, hidden_size // 4)

        self.category_embedding = nn.Embedding(len(CATEGORY_TO_ID) + 1, hidden_size // 4)
        self.line_type_embedding = nn.Embedding(len(LINE_TYPE_TO_ID) + 1, hidden_size // 4)
        self.point_type_embedding = nn.Embedding(4, hidden_size // 4)

        self.start_type_embedding = nn.Embedding(3, hidden_size // 4)
        self.end_type_embedding = nn.Embedding(3, hidden_size // 4)

        self.separator_embedding = nn.Parameter(torch.randn(1, hidden_size // 4))
        self.vector_separator = nn.Parameter(torch.randn(1, hidden_size // 4))

        self.projection = nn.Linear(hidden_size // 4, hidden_size)

    def tokenize_coordinate(self, coord: float) -> int:
        """Convert coordinate to token ID."""
        coord_int = int(round(coord))
        coord_int = max(0, min(coord_int, self.max_coord))
        return coord_int

    def forward(self, map_state: MapState) -> torch.Tensor:
        """
        Tokenize a map state into embeddings.

        Args:
            map_state: MapState containing vector lines

        Returns:
            Token embeddings [num_tokens, D/4] ready for projection
        """
        tokens = []

        for vec in map_state.vectors:
            for i, (x, y) in enumerate(vec.points):
                x_token = self.tokenize_coordinate(x)
                y_token = self.tokenize_coordinate(y)

                x_emb = self.coord_embedding(torch.tensor([x_token], device=self.coord_embedding.weight.device))
                y_emb = self.coord_embedding(torch.tensor([y_token], device=self.coord_embedding.weight.device))

                point_type = torch.tensor([0], device=self.coord_embedding.weight.device)
                type_emb = self.point_type_embedding(point_type)

                point_emb = torch.cat([x_emb, y_emb, type_emb], dim=-1)
                tokens.append(point_emb)

            cat_id = CATEGORY_TO_ID.get(vec.category, 0)
            cat_emb = self.category_embedding(torch.tensor([cat_id], device=self.coord_embedding.weight.device))

            line_type_id = LINE_TYPE_TO_ID.get(vec.line_type, 0)
            line_type_emb = self.line_type_embedding(torch.tensor([line_type_id], device=self.coord_embedding.weight.device))

            start_id = {'start': 0, 'end': 1, 'cut': 2}.get(vec.start_type, 0)
            start_emb = self.start_type_embedding(torch.tensor([start_id], device=self.coord_embedding.weight.device))

            end_id = {'start': 0, 'end': 1, 'cut': 2}.get(vec.end_type, 0)
            end_emb = self.end_type_embedding(torch.tensor([end_id], device=self.coord_embedding.weight.device))

            attr_emb = torch.cat([cat_emb, line_type_emb, start_emb, end_emb], dim=-1)
            tokens.append(attr_emb)

            if vec != map_state.vectors[-1]:
                tokens.append(self.vector_separator.unsqueeze(0))

        if len(tokens) == 0:
            return torch.zeros(1, self.hidden_size // 4, device=self.coord_embedding.weight.device)

        token_sequence = torch.cat(tokens, dim=0)

        return token_sequence

    def tokenize_as_string(self, map_state: MapState) -> str:
        """Tokenize map state as string (for text-based LLM input).

        Args:
            map_state: MapState containing vector lines

        Returns:
            Token string for LLM input
        """
        serializer = MapSerializer(sampling_distance=6.0)
        return serializer.serialize_map(map_state)


class VectorDetokenizer(nn.Module):
    """Detokenizes LLM output back to vector maps.

    Decodes MLLM-predicted tokens into vectorized maps.
    """

    def __init__(self, hidden_size: int = 1512, num_categories: int = 3, num_line_types: int = 5):
        """
        Args:
            hidden_size: Hidden dimension
            num_categories: Number of line categories
            num_line_types: Number of line types
        """
        super().__init__()

        self.hidden_size = hidden_size
        self.num_categories = num_categories
        self.num_line_types = num_line_types

        self.category_head = nn.Linear(hidden_size, num_categories)
        self.line_type_head = nn.Linear(hidden_size, num_line_types)
        self.start_type_head = nn.Linear(hidden_size, 3)
        self.end_type_head = nn.Linear(hidden_size, 3)

        self.coord_head = nn.Linear(hidden_size, 2)

    def forward(
        self,
        lm_outputs: torch.Tensor,
        predicted_tokens: List[str]
    ) -> List[VectorLine]:
        """
        Detokenize LLM outputs to vector lines.

        Args:
            lm_outputs: LLM hidden outputs [B, seq_len, D]
            predicted_tokens: List of predicted token strings

        Returns:
            List of VectorLine objects
        """
        vectors = []
        current_points = []
        current_category = "Lane line"
        current_line_type = "solid line"
        current_start_type = "start"
        current_end_type = "end"

        for token in predicted_tokens:
            token = token.strip()

            if token.startswith('<') and token.endswith('>'):
                inner = token[1:-1]

                if inner.isdigit():
                    continue

                elif inner in CATEGORY_TO_ID:
                    current_category = inner.replace('_', ' ')

                elif inner in LINE_TYPE_TO_ID:
                    current_line_type = inner.replace('_', ' ')

                elif inner in ['start', 'end', 'cut']:
                    if not current_points:
                        current_start_type = inner
                    else:
                        current_end_type = inner

            elif token == '<sep>':
                if current_points:
                    vec = VectorLine(
                        points=current_points.copy(),
                        category=current_category,
                        line_type=current_line_type,
                        start_type=current_start_type,
                        end_type=current_end_type
                    )
                    vectors.append(vec)
                    current_points = []
                    current_category = "Lane line"
                    current_line_type = "solid line"
                    current_start_type = "start"
                    current_end_type = "end"

        if current_points:
            vec = VectorLine(
                points=current_points,
                category=current_category,
                line_type=current_line_type,
                start_type=current_start_type,
                end_type=current_end_type
            )
            vectors.append(vec)

        return vectors

    def parse_detokenized_output(self, text_output: str) -> List[Dict[str, Any]]:
        """Parse detokenized text output to vector dictionaries.

        Args:
            text_output: Detokenized text string

        Returns:
            List of vector dictionaries
        """
        import re

        vectors = []
        pattern = r'\{([^}]+)\}'
        matches = re.findall(pattern, text_output)

        for match in matches:
            vec_dict = {}
            parts = match.split(',')

            for part in parts:
                if ':' not in part:
                    continue
                key, value = part.split(':', 1)
                key = key.strip().strip('"\'')
                value = value.strip().strip('"\'')

                if key == 'points':
                    point_matches = re.findall(r'\[(-?\d+\.?\d*),(-?\d+\.?\d*)\]', value)
                    vec_dict['points'] = [[float(x), float(y)] for x, y in point_matches]
                elif key in ['category', 'line_type', 'start_type', 'end_type']:
                    vec_dict[key] = value.replace('_', ' ')

            if 'points' in vec_dict:
                vectors.append(vec_dict)

        return vectors

    def create_map_state(self, text_output: str, state_id: int = 0) -> MapState:
        """Create MapState from detokenized output.

        Args:
            text_output: Detokenized text string
            state_id: State ID for the map

        Returns:
            MapState object
        """
        vector_dicts = self.parse_detokenized_output(text_output)

        vectors = []
        for vdict in vector_dicts:
            vec = VectorLine.from_dict(vdict)
            vectors.append(vec)

        return MapState(vectors=vectors, state_id=state_id)


class VectorTokenizerWrapper:
    """Convenience wrapper for vector tokenization/detokenization."""

    def __init__(self, hidden_size: int = 1512):
        self.tokenizer = VectorTokenizer(hidden_size=hidden_size)
        self.detokenizer = VectorDetokenizer(hidden_size=hidden_size)
        self.serializer = MapSerializer(sampling_distance=6.0)

    def encode_map_for_llm(self, map_state: MapState) -> Tuple[str, torch.Tensor]:
        """Encode map state for LLM input.

        Args:
            map_state: MapState to encode

        Returns:
            Tuple of (token_string, token_embeddings)
        """
        token_string = self.tokenizer.tokenize_as_string(map_state)
        token_emb = self.tokenizer(map_state)

        return token_string, token_emb

    def decode_llm_output(self, text_output: str, state_id: int = 0) -> MapState:
        """Decode LLM output to MapState.

        Args:
            text_output: LLM text output
            state_id: State ID

        Returns:
            Decoded MapState
        """
        return self.detokenizer.create_map_state(text_output, state_id)
