#!/usr/bin/env python3
"""DreamCoder Light - Program Synthesis Script

Use trained model to synthesize programs from examples.
"""

from __future__ import annotations
import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent.parent))

from neural.model import Seq2SeqSynthesizer
from neural.vocab import decode


# Held-out test cases from TODO.md
HELD_OUT_TESTS = [
    {"name": "sum", "input": [1, 2, 3], "expected": 6},
    {"name": "product", "input": [2, 3, 4], "expected": 24},
    {"name": "length", "input": [5, 5, 5], "expected": 3},
    {"name": "max", "input": [3, 1, 4], "expected": 4},
    {"name": "inc_all_sum", "input": [1, 2], "expected": 5},
    {"name": "first", "input": [7, 8, 9], "expected": 7},
    {"name": "second", "input": [7, 8, 9], "expected": 8},
    {"name": "sum_tail", "input": [1, 2, 3], "expected": 5},
    {"name": "double_sum", "input": [1, 2], "expected": 6},
    {"name": "count_pos", "input": [1, -2, 3], "expected": 2},
]


def encode_examples(examples: list[dict]) -> torch.Tensor:
    """Encode I/O examples to tensor format."""
    seq = []
    for ex in examples[:5]:
        inp = ex["input"]
        out = ex["output"]
        seq.extend([len(inp)] + inp + [out])

    # Pad to fixed size
    max_len = 50
    if len(seq) < max_len:
        seq.extend([0] * (max_len - len(seq)))
    else:
        seq = seq[:max_len]

    return torch.tensor([seq], dtype=torch.long)


def try_execute(code_str: str, test_input: list[int]) -> int | None:
    """Try to execute a synthesized program."""
    # Parse and execute (simplified - just check if it works)
    # In a full implementation, we'd parse the S-expression to AST
    # For now, we'll just return None (placeholder)
    return None


def main():
    parser = argparse.ArgumentParser(description="Synthesize programs")
    parser.add_argument(
        "--model", type=str, default="models/synthesizer.pt", help="Model path"
    )
    parser.add_argument(
        "--test-held-out", action="store_true", help="Test on held-out tasks"
    )
    parser.add_argument("--beam-size", type=int, default=10, help="Beam search size")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load model
    print(f"Loading model from {args.model}...")
    model = Seq2SeqSynthesizer(hidden_size=256, num_layers=2)

    if Path(args.model).exists():
        model.load_state_dict(torch.load(args.model, map_location=device))
        print("Model loaded.")
    else:
        print("Warning: Model file not found, using random weights.")

    model.to(device)
    model.eval()

    if args.test_held_out:
        print("\n" + "=" * 50)
        print("HELD-OUT TASK SYNTHESIS")
        print("=" * 50)

        for test in HELD_OUT_TESTS:
            # Create example
            examples = [{"input": test["input"], "output": test["expected"]}]
            example_tensor = encode_examples(examples).to(device)

            # Generate candidates
            candidates = model.generate(
                example_tensor, max_len=64, beam_size=args.beam_size
            )

            print(f"\n{test['name']}: {test['input']} -> {test['expected']}")
            print("Top candidates:")
            for i, seq in enumerate(candidates[:3]):
                code = decode(seq)
                print(f"  {i + 1}. {code}")


if __name__ == "__main__":
    main()
