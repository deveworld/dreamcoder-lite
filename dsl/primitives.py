"""DreamCoder Light - Primitive Functions

Built-in primitives with their implementations and type signatures.
"""

from __future__ import annotations
from typing import Callable
from .types import Type, INT, BOOL, LIST_INT, arrow


class PrimitiveFunc:
    """A primitive function with implementation and type."""

    def __init__(self, name: str, type_sig: Type, impl: Callable):
        self.name = name
        self.type_sig = type_sig
        self.impl = impl

    def __repr__(self) -> str:
        return f"{self.name} : {self.type_sig}"


# Arithmetic primitives
ADD = PrimitiveFunc("+", arrow(INT, INT, INT), lambda x: lambda y: x + y)

SUB = PrimitiveFunc("-", arrow(INT, INT, INT), lambda x: lambda y: x - y)

MUL = PrimitiveFunc("*", arrow(INT, INT, INT), lambda x: lambda y: x * y)

# Logic primitives
GT = PrimitiveFunc("gt", arrow(INT, INT, BOOL), lambda x: lambda y: x > y)

# List primitives
CONS = PrimitiveFunc(
    "cons", arrow(INT, LIST_INT, LIST_INT), lambda x: lambda xs: [x] + xs
)

CAR = PrimitiveFunc(
    "car",
    arrow(LIST_INT, INT),
    lambda xs: xs[0],  # Raises IndexError on empty list
)

CDR = PrimitiveFunc(
    "cdr",
    arrow(LIST_INT, LIST_INT),
    lambda xs: xs[1:],  # Returns [] for single-element list
)

IS_EMPTY = PrimitiveFunc("is_empty", arrow(LIST_INT, BOOL), lambda xs: len(xs) == 0)

# Control flow primitives
IF_INT = PrimitiveFunc(
    "if_int",
    arrow(BOOL, INT, INT, INT),
    lambda cond: lambda then_val: lambda else_val: then_val if cond else else_val,
)

IF_LIST = PrimitiveFunc(
    "if_list",
    arrow(BOOL, LIST_INT, LIST_INT, LIST_INT),
    lambda cond: lambda then_val: lambda else_val: then_val if cond else else_val,
)


# Higher-order function: fold (left fold)
# fold : (Int -> Int -> Int) -> Int -> List[Int] -> Int
def _fold_impl(f):
    def with_init(init):
        def with_list(xs):
            acc = init
            for x in xs:
                acc = f(acc)(x)
            return acc

        return with_list

    return with_init


FOLD = PrimitiveFunc(
    "fold", arrow(arrow(INT, INT, INT), INT, LIST_INT, INT), _fold_impl
)

# Registry of all primitives
PRIMITIVES: dict[str, PrimitiveFunc] = {
    "+": ADD,
    "-": SUB,
    "*": MUL,
    "gt": GT,
    "cons": CONS,
    "car": CAR,
    "cdr": CDR,
    "is_empty": IS_EMPTY,
    "if_int": IF_INT,
    "if_list": IF_LIST,
    "fold": FOLD,
}


def get_primitive(name: str) -> PrimitiveFunc:
    """Get a primitive by name."""
    if name not in PRIMITIVES:
        raise ValueError(f"Unknown primitive: {name}")
    return PRIMITIVES[name]
