"""
Map Serialization Module for UniMapGen.

Implements the map serialization process described in the paper:
1. Equidistant sampling of vector lines
2. Reordering lines by Euclidean distance from origin
3. Converting to token sequences

Paper: UniMapGen - Section 3.2 Map Serialization
"""

import numpy as np
from typing import List, Tuple, Dict, Any
from data_types import VectorLine, MapState, CATEGORY_TO_ID, LINE_TYPE_TO_ID


class MapSerializer:
    """Handles map vector serialization for LLM input.

    Transforms vectorized maps into token sequences that can be processed
    by the generative model.
    """

    def __init__(self, sampling_distance: float = 6.0):
        """
        Args:
            sampling_distance: Distance in meters between sampled points.
                              Paper uses 6 meters.
        """
        self.sampling_distance = sampling_distance

    def equidistant_sample(self, points: List[Tuple[float, float]]) -> List[Tuple[float, float]]:
        """Sample points at equidistant intervals.

        Unlike fixed-point sampling (e.g., MapTR's 20-point sampling),
        this adaptively allocates points based on line length.

        Args:
            points: List of (x, y) coordinates

        Returns:
            Sampled points at equidistant intervals
        """
        if len(points) < 2:
            return points

        points_array = np.array(points, dtype=np.float32)
        total_length = self._compute_polyline_length(points_array)

        if total_length <= 0:
            return [points[0], points[-1]]

        num_samples = max(2, int(np.ceil(total_length / self.sampling_distance)) + 1)

        distances = np.linspace(0, total_length, num_samples)
        sampled_points = []

        cumulative_length = 0.0
        segment_idx = 0

        for d in distances:
            while segment_idx < len(points_array) - 1:
                seg_start = points_array[segment_idx]
                seg_end = points_array[segment_idx + 1]
                seg_length = np.linalg.norm(seg_end - seg_start)

                if cumulative_length + seg_length >= d:
                    ratio = (d - cumulative_length) / (seg_length + 1e-8)
                    interpolated = seg_start + ratio * (seg_end - seg_start)
                    sampled_points.append(tuple(interpolated))
                    break

                cumulative_length += seg_length
                segment_idx += 1

        if len(sampled_points) < 2:
            return [points[0], points[-1]]

        return sampled_points

    def _compute_polyline_length(self, points: np.ndarray) -> float:
        """Compute total length of polyline."""
        if len(points) < 2:
            return 0.0
        diffs = np.diff(points, axis=0)
        return np.sum(np.linalg.norm(diffs, axis=1))

    def reorder_by_distance(self, vectors: List[VectorLine]) -> List[VectorLine]:
        """Reorder vectors by Euclidean distance from origin.

        Ensures consistent ordering for easier LLM learning.

        Args:
            vectors: List of VectorLine objects

        Returns:
            Reordered vectors by distance from origin
        """
        def get_start_distance(v: VectorLine) -> float:
            if len(v.points) == 0:
                return float('inf')
            first_point = v.points[0]
            return np.sqrt(first_point[0] ** 2 + first_point[1] ** 2)

        return sorted(vectors, key=get_start_distance)

    def serialize_map(self, map_state: MapState) -> str:
        """Convert map state to token sequence string.

        Format: {points: [[x,y],...], category: 'X', line_type: 'Y', ...}

        Args:
            map_state: MapState containing vector lines

        Returns:
            Serialized string representation
        """
        reordered = self.reorder_by_distance(map_state.vectors)
        tokens = []

        for vec in reordered:
            if len(vec.points) == 0:
                continue

            points_str = ",".join(
                f"[{x:.1f},{y:.1f}]" for x, y in vec.points
            )
            token_str = (
                f"{{points:[{points_str}],"
                f"category:{vec.category},"
                f"line_type:{vec.line_type},"
                f"start_type:{vec.start_type},"
                f"end_type:{vec.end_type}}}"
            )
            tokens.append(token_str)

        return ",".join(tokens)

    def deserialize_map(self, serialized: str) -> List[Dict[str, Any]]:
        """Parse serialized string back to vector dictionaries.

        Args:
            serialized: Token sequence string

        Returns:
            List of vector dictionaries
        """
        import re

        vectors = []
        pattern = r'\{([^}]+)\}'
        matches = re.findall(pattern, serialized)

        for match in matches:
            vec_dict = {}
            parts = match.split(',')

            for part in parts:
                if ':' not in part:
                    continue
                key, value = part.split(':', 1)
                key = key.strip()
                value = value.strip()

                if key == 'points':
                    point_matches = re.findall(r'\[(-?\d+\.?\d*),(-?\d+\.?\d*)\]', value)
                    vec_dict['points'] = [[float(x), float(y)] for x, y in point_matches]
                elif key in ['category', 'line_type', 'start_type', 'end_type']:
                    vec_dict[key] = value
                else:
                    try:
                        vec_dict[key] = float(value)
                    except ValueError:
                        vec_dict[key] = value

            if 'points' in vec_dict:
                vectors.append(vec_dict)

        return vectors


class VectorTokenizer:
    """Tokenizes and detokenizes vector sequences for LLM processing.

    Converts coordinate numbers and words into special tokens as wholes.
    E.g., 257 -> <257>, 'points' -> <points>
    """

    SPECIAL_TOKENS = {
        'Curb': '<Curb>',
        'Lane_line': '<Lane_line>',
        'Virtual_Line': '<Virtual_Line>',
        'solid_line': '<solid_line>',
        'thick_solid_line': '<thick_solid_line>',
        'dashed_line': '<dashed_line>',
        'short_dashed_line': '<short_dashed_line>',
        'others': '<others>',
        'start': '<start>',
        'end': '<end>',
        'cut': '<cut>',
        'sep': '<sep>',
    }

    def __init__(self):
        self.token_to_id = {}
        self.id_to_token = {}
        self._build_vocabulary()

    def _build_vocabulary(self):
        """Build token vocabulary."""
        self.token_to_id = {'<pad>': 0, '<unk>': 1, '<bos>': 2, '<eos>': 3}
        self.id_to_token = {v: k for k, v in self.token_to_id.items()}

        for token, representation in self.SPECIAL_TOKENS.items():
            idx = len(self.token_to_id)
            self.token_to_id[representation] = idx
            self.id_to_token[idx] = representation

        for digit in range(10):
            idx = len(self.token_to_id)
            self.token_to_id[f'<{digit}>'] = idx
            self.id_to_token[idx] = f'<{digit}>'

    def tokenize_number(self, num: float) -> List[str]:
        """Tokenize a number as a whole unit.

        Args:
            num: Number to tokenize

        Returns:
            List of tokens
        """
        num_str = str(int(num))
        tokens = [self.SPECIAL_TOKENS.get(d, f'<{d}>') for d in num_str]
        return tokens

    def tokenize_vector(self, vector_dict: Dict[str, Any]) -> List[int]:
        """Tokenize a vector dictionary to token IDs.

        Args:
            vector_dict: Vector dictionary with points, category, etc.

        Returns:
            List of token IDs
        """
        token_ids = []

        token_ids.append(self.token_to_id.get('<bos>', 2))

        if 'points' in vector_dict:
            for x, y in vector_dict['points']:
                token_ids.append(self.token_to_id.get('<[>', len(self.token_to_id)))
                for tx in self.tokenize_number(x):
                    token_ids.append(self.token_to_id.get(tx, 1))
                token_ids.append(self.token_to_id.get('<,>', len(self.token_to_id)))
                for ty in self.tokenize_number(y):
                    token_ids.append(self.token_to_id.get(ty, 1))
                token_ids.append(self.token_to_id.get('<]>', len(self.token_to_id)))

        if 'category' in vector_dict:
            cat_token = self.SPECIAL_TOKENS.get(
                vector_dict['category'].replace(' ', '_'),
                '<unk>'
            )
            token_ids.append(self.token_to_id.get(cat_token, 1))

        token_ids.append(self.token_to_id.get('<eos>', 3))

        return token_ids

    def detokenize_numbers(self, token_ids: List[int]) -> str:
        """Convert token IDs back to number strings."""
        result = []
        for tid in token_ids:
            token = self.id_to_token.get(tid, '')
            if token and token.startswith('<') and token.endswith('>'):
                inner = token[1:-1]
                if inner.isdigit():
                    result.append(inner)
        return ''.join(result)

    def encode(self, text: str) -> List[int]:
        """Encode text to token IDs.

        Args:
            text: Text string to encode

        Returns:
            List of token IDs
        """
        import re
        token_ids = [self.token_to_id.get('<bos>', 2)]

        number_pattern = r'-?\d+\.?\d*'
        matches = list(re.finditer(number_pattern, text))
        last_end = 0

        for match in matches:
            if match.start() > last_end:
                segment = text[last_end:match.start()]
                for char in segment:
                    if char.strip():
                        token_ids.append(self.token_to_id.get('<unk>', 1))

            num = float(match.group())
            tokens = self.tokenize_number(num)
            for t in tokens:
                tid = self.token_to_id.get(t, self.token_to_id.get('<unk>', 1))
                token_ids.append(tid)

            last_end = match.end()

        token_ids.append(self.token_to_id.get('<eos>', 3))
        return token_ids

    def decode(self, token_ids: List[int]) -> str:
        """Decode token IDs back to text.

        Args:
            token_ids: List of token IDs

        Returns:
            Decoded text string
        """
        tokens = [self.id_to_token.get(tid, '<unk>') for tid in token_ids]
        return ' '.join(tokens)


def create_serialized_sequence(
    vectors: List[VectorLine],
    sampling_distance: float = 6.0
) -> str:
    """Convenience function to serialize vector lines.

    Args:
        vectors: List of VectorLine objects
        sampling_distance: Meters between sampled points

    Returns:
        Serialized string for LLM input
    """
    serializer = MapSerializer(sampling_distance=sampling_distance)
    sampled_vectors = []

    for vec in vectors:
        sampled_points = serializer.equidistant_sample(vec.points)
        new_vec = VectorLine(
            points=sampled_points,
            category=vec.category,
            line_type=vec.line_type,
            start_type=vec.start_type,
            end_type=vec.end_type,
            occlusion_level=vec.occlusion_level,
            other_attributes=vec.other_attributes
        )
        sampled_vectors.append(new_vec)

    map_state = MapState(vectors=sampled_vectors)
    return serializer.serialize_map(map_state)
