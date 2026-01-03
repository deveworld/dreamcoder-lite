"""DreamCoder Light - Dataset for Neural Synthesizer

PyTorch Dataset for (examples, code) pairs.
"""

from __future__ import annotations
import json
import torch
from torch.utils.data import Dataset

from .vocab import encode, PAD_IDX


class SynthesisDataset(Dataset):
    """Dataset of (input_examples, target_code) pairs."""

    def __init__(self, data_path: str, max_examples: int = 5, max_code_len: int = 64):
        """Load dataset from JSON file.

        Args:
            data_path: Path to JSON file with {"programs": [...]}
            max_examples: Max number of I/O examples per program
            max_code_len: Max length of target code sequence
        """
        with open(data_path) as f:
            data = json.load(f)

        self.programs = data["programs"]
        self.max_examples = max_examples
        self.max_code_len = max_code_len

    def __len__(self) -> int:
        return len(self.programs)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        item = self.programs[idx]

        # Encode examples as flat integer sequence
        # Format: [in1_len, in1..., out1, in2_len, in2..., out2, ...]
        example_seq = []
        for ex in item["examples"][: self.max_examples]:
            inp = ex["input"]
            out = ex["output"]
            # Encode: length, elements, output
            example_seq.extend([len(inp)] + inp + [out])

        # Pad/truncate examples to fixed size
        max_example_len = self.max_examples * 10  # rough estimate
        if len(example_seq) < max_example_len:
            example_seq.extend([0] * (max_example_len - len(example_seq)))
        else:
            example_seq = example_seq[:max_example_len]

        # Encode code
        code_indices = encode(item["code"])
        if len(code_indices) < self.max_code_len:
            code_indices.extend([PAD_IDX] * (self.max_code_len - len(code_indices)))
        else:
            code_indices = code_indices[: self.max_code_len]

        return {
            "examples": torch.tensor(example_seq, dtype=torch.long),
            "code": torch.tensor(code_indices, dtype=torch.long),
        }


def collate_fn(batch: list[dict]) -> dict[str, torch.Tensor]:
    """Collate function for DataLoader."""
    examples = torch.stack([item["examples"] for item in batch])
    code = torch.stack([item["code"] for item in batch])
    return {"examples": examples, "code": code}
