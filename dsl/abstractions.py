"""DreamCoder Light - Learned Abstractions

Register abstractions discovered by Stitch as new primitives.
"""

from __future__ import annotations
from typing import Callable, Any

from .types import Type, INT, LIST_INT, arrow, ArrowType
from .primitives import PrimitiveFunc, PRIMITIVES
from .ast import Expr, App, Primitive, Lambda, Var, Literal


# Abstractions discovered by Stitch (Phase 3)
# fn_0: (fold #1 #0 x) - General fold pattern
# fn_4: (fn_0 #0 +) = (fold + #0 x) - Sum with variable init


def sum_list(xs: list[int]) -> int:
    """Sum of list elements."""
    return sum(xs)


def product_list(xs: list[int]) -> int:
    """Product of list elements."""
    result = 1
    for x in xs:
        result *= x
    return result


def length_list(xs: list[int]) -> int:
    """Length of list."""
    return len(xs)


# Registered learned abstractions
LEARNED_ABSTRACTIONS: dict[str, PrimitiveFunc] = {}


def register_abstraction(name: str, type_sig: Type, impl: Callable) -> None:
    """Register a new learned abstraction as a primitive."""
    prim = PrimitiveFunc(name, type_sig, impl)
    LEARNED_ABSTRACTIONS[name] = prim
    PRIMITIVES[name] = prim
    print(f"Registered abstraction: {name} : {type_sig}")


def register_stitch_abstractions() -> None:
    """Register abstractions discovered by Stitch."""

    # sum: List[Int] -> Int
    register_abstraction("sum", arrow(LIST_INT, INT), sum_list)

    # product: List[Int] -> Int
    register_abstraction("product", arrow(LIST_INT, INT), product_list)

    # length: List[Int] -> Int
    register_abstraction("length", arrow(LIST_INT, INT), length_list)


def clear_learned_abstractions() -> None:
    """Remove all learned abstractions."""
    for name in list(LEARNED_ABSTRACTIONS.keys()):
        del PRIMITIVES[name]
    LEARNED_ABSTRACTIONS.clear()
