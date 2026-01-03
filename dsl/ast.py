"""DreamCoder Light - AST Nodes

Abstract Syntax Tree representation for the DSL.
"""

from __future__ import annotations
from dataclasses import dataclass


class Expr:
    """Base class for all expressions."""

    pass


@dataclass
class Literal(Expr):
    """Literal value: 0, 1, or nil (empty list)."""

    value: int | list

    def __repr__(self) -> str:
        if self.value == []:
            return "nil"
        return str(self.value)


@dataclass
class Var(Expr):
    """Variable reference by name or De Bruijn index."""

    name: str | int  # str for named, int for De Bruijn index

    def __repr__(self) -> str:
        if isinstance(self.name, int):
            return f"#{self.name}"
        return self.name


@dataclass
class Lambda(Expr):
    """Lambda abstraction: (lambda (param) body)."""

    param: str | None  # None for De Bruijn notation
    body: Expr

    def __repr__(self) -> str:
        if self.param is None:
            return f"(λ {self.body})"
        return f"(lambda ({self.param}) {self.body})"


@dataclass
class App(Expr):
    """Function application: (func arg)."""

    func: Expr
    arg: Expr

    def __repr__(self) -> str:
        return f"({self.func} {self.arg})"


@dataclass
class Primitive(Expr):
    """Built-in primitive function reference."""

    name: str

    def __repr__(self) -> str:
        return self.name
