"""DreamCoder Light - Type System

Monomorphic type system with Int, Bool, List[Int], and Arrow types.
"""

from __future__ import annotations
from dataclasses import dataclass


class Type:
    """Base class for all types."""

    pass


@dataclass(frozen=True)
class IntType(Type):
    """Integer type."""

    def __repr__(self) -> str:
        return "Int"


@dataclass(frozen=True)
class BoolType(Type):
    """Boolean type."""

    def __repr__(self) -> str:
        return "Bool"


@dataclass(frozen=True)
class ListIntType(Type):
    """List of integers type."""

    def __repr__(self) -> str:
        return "List[Int]"


@dataclass(frozen=True)
class ArrowType(Type):
    """Function type: arg_type -> ret_type."""

    arg_type: Type
    ret_type: Type

    def __repr__(self) -> str:
        if isinstance(self.arg_type, ArrowType):
            return f"({self.arg_type}) -> {self.ret_type}"
        return f"{self.arg_type} -> {self.ret_type}"


# Singleton instances for atomic types
INT = IntType()
BOOL = BoolType()
LIST_INT = ListIntType()


def arrow(*types: Type) -> Type:
    """Helper to construct curried function types.

    arrow(A, B, C) = A -> (B -> C)
    """
    if len(types) < 2:
        raise ValueError("Arrow type needs at least 2 types")

    result = types[-1]
    for t in reversed(types[:-1]):
        result = ArrowType(t, result)
    return result
