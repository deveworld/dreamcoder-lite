#!/usr/bin/env python3
"""Run Stitch compression on generated data to find abstractions."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import stitch_core as stitch


def main():
    # Load programs
    with open("data/stitch_programs.json") as f:
        programs = json.load(f)

    print(f"Running Stitch on {len(programs)} programs...")
    print()

    # Run stitch compression
    result = stitch.compress(
        programs,
        iterations=5,  # Find up to 5 abstractions
        max_arity=3,  # Max 3 arguments per abstraction
        threads=4,  # Use 4 threads
    )

    print("=" * 50)
    print("COMPRESSION RESULTS")
    print("=" * 50)
    print()

    print(f"Found {len(result.abstractions)} abstractions")
    print()

    print("Abstractions found:")
    for i, abstraction in enumerate(result.abstractions):
        print(f"\n  fn_{i} ({abstraction.name}):")
        print(f"    body: {abstraction.body}")
        print(f"    arity: {abstraction.arity}")

    # Check for important patterns
    print("\n" + "=" * 50)
    print("PATTERN CHECK (from TODO.md)")
    print("=" * 50)

    expected_patterns = [
        ("(fold + 0", "Sum pattern: (fold + 0 ...)"),
        ("(fold * 1", "Product pattern: (fold * 1 ...)"),
        ("(fold $", "General fold with lambda"),
        ("(lambda (lambda", "Nested lambda (fold function)"),
    ]

    all_bodies = [a.body for a in result.abstractions]

    for pattern, description in expected_patterns:
        found = any(pattern in body for body in all_bodies)
        status = "✅ FOUND" if found else "❌ NOT FOUND"
        print(f"  {status}: {description}")

    # Save results
    output = {
        "abstractions": [
            {
                "name": abstraction.name,
                "body": abstraction.body,
                "arity": abstraction.arity,
            }
            for abstraction in result.abstractions
        ],
        "rewritten_sample": result.rewritten[:5] if result.rewritten else [],
    }

    with open("data/stitch_output.json", "w") as f:
        json.dump(output, f, indent=2)

    print("\nResults saved to data/stitch_output.json")


if __name__ == "__main__":
    main()
