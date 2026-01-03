#!/usr/bin/env python3
"""DreamCoder Light - Training Data Generator

Generates and filters training data for the neural synthesizer.
"""

from __future__ import annotations
import argparse
import json
import random
from pathlib import Path
from typing import Any
from collections import Counter

import sys

sys.path.insert(0, str(Path(__file__).parent.parent))

from dsl import evaluate, EvalError, Literal, Var, App, Primitive
from dsl.generator import generate_program, MAX_DEPTH
from dsl.sexpr import to_sexpr
from dsl.types import LIST_INT, INT


# Test inputs for execution
TEST_INPUTS = [
    [1, 2, 3],
    [4, 5],
    [1],
    [],
    [1, 2, 3, 4, 5],
    [10, 20, 30],
    [-1, 0, 1],
    [7],
    [2, 2, 2],
    [1, -2, 3, -4],
]


def execute_program(expr, inputs: list[list[int]]) -> list[dict] | None:
    """Execute a program on multiple inputs.

    Returns list of {input, output} dicts, or None if any execution fails.
    """
    examples = []
    for inp in inputs:
        try:
            result = evaluate(expr, {"x": inp})
            if not isinstance(result, int):
                return None  # We only want Int outputs
            examples.append({"input": inp, "output": result})
        except EvalError:
            return None
        except Exception:
            return None
    return examples


def is_identity(examples: list[dict]) -> bool:
    """Check if program is identity-like (returns first element or similar)."""
    # Check if output == len(input) for all (would be length, not identity)
    # Check if output == input[0] for all non-empty
    first_element_match = all(
        ex["output"] == ex["input"][0] for ex in examples if len(ex["input"]) > 0
    )
    return first_element_match and any(len(ex["input"]) > 0 for ex in examples)


def is_constant(examples: list[dict]) -> bool:
    """Check if program always returns the same value regardless of input."""
    outputs = [ex["output"] for ex in examples]
    return len(set(outputs)) == 1


def contains_fold(sexpr: str) -> bool:
    """Check if S-expression contains fold."""
    return "fold" in sexpr


def generate_dataset(
    count: int, seed: int | None = None, verbose: bool = False
) -> list[dict]:
    """Generate filtered training dataset.

    Args:
        count: Target number of valid programs
        seed: Random seed
        verbose: Print progress

    Returns:
        List of {code, examples} dicts
    """
    rng = random.Random(seed)
    dataset = []
    stats = Counter()
    attempts = 0
    max_attempts = count * 20  # Give up after too many attempts

    while len(dataset) < count and attempts < max_attempts:
        attempts += 1

        # Generate program
        expr = generate_program(seed=rng.randint(0, 10**9))
        if expr is None:
            stats["gen_failed"] += 1
            continue

        # Convert to S-expression
        try:
            sexpr = to_sexpr(expr)
        except Exception:
            stats["sexpr_failed"] += 1
            continue

        # Execute on test inputs
        examples = execute_program(expr, TEST_INPUTS)
        if examples is None:
            stats["exec_failed"] += 1
            continue

        # Filter identity
        if is_identity(examples):
            stats["identity"] += 1
            continue

        # Filter constant (but allow 0 as it can be empty list sum)
        if is_constant(examples) and examples[0]["output"] != 0:
            stats["constant"] += 1
            continue

        # Success!
        dataset.append(
            {
                "code": sexpr,
                "examples": examples[:5],  # Keep first 5 examples
            }
        )
        stats["valid"] += 1

        if verbose and len(dataset) % 100 == 0:
            print(f"Generated {len(dataset)}/{count} programs...")

    if verbose:
        print(f"\nStats after {attempts} attempts:")
        for key, val in sorted(stats.items()):
            print(f"  {key}: {val}")

        # Check fold distribution
        fold_count = sum(1 for d in dataset if contains_fold(d["code"]))
        fold_pct = fold_count / len(dataset) * 100 if dataset else 0
        print(f"\nFold distribution: {fold_count}/{len(dataset)} ({fold_pct:.1f}%)")

    return dataset


def main():
    parser = argparse.ArgumentParser(description="Generate training data")
    parser.add_argument("--count", type=int, default=1000, help="Number of programs")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument(
        "--output", type=str, default="data/train.json", help="Output file"
    )
    parser.add_argument("--verbose", "-v", action="store_true", help="Verbose output")
    args = parser.parse_args()

    print(f"Generating {args.count} programs...")
    dataset = generate_dataset(args.count, args.seed, args.verbose)

    # Ensure output directory exists
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Save dataset
    with open(output_path, "w") as f:
        json.dump({"programs": dataset}, f, indent=2)

    print(f"\nSaved {len(dataset)} programs to {output_path}")

    # Quick stats
    fold_count = sum(1 for d in dataset if contains_fold(d["code"]))
    print(f"Fold programs: {fold_count} ({fold_count / len(dataset) * 100:.1f}%)")


if __name__ == "__main__":
    main()
