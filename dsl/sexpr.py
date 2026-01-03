"""DreamCoder Light - S-Expression Serializer

Converts AST to S-expression strings for Stitch compatibility.
"""

from __future__ import annotations
from .ast import Expr, Literal, Var, Lambda, App, Primitive
from .debruijn import to_debruijn


def to_sexpr(expr: Expr, use_debruijn: bool = True) -> str:
    """Convert an expression to S-expression string.

    Args:
        expr: The expression to convert
        use_debruijn: If True, convert to De Bruijn indices first

    Returns:
        S-expression string compatible with Stitch
    """
    if use_debruijn:
        expr = to_debruijn(expr)

    return _to_sexpr_impl(expr)


def _to_sexpr_impl(expr: Expr) -> str:
    """Internal S-expression conversion."""
    if isinstance(expr, Literal):
        if expr.value == []:
            return "nil"
        elif isinstance(expr.value, list):
            # Convert list to (cons ...) form
            result = "nil"
            for item in reversed(expr.value):
                result = f"(cons {item} {result})"
            return result
        else:
            return str(expr.value)

    elif isinstance(expr, Var):
        if isinstance(expr.name, int):
            return f"#{expr.name}"
        return expr.name

    elif isinstance(expr, Primitive):
        return expr.name

    elif isinstance(expr, Lambda):
        body = _to_sexpr_impl(expr.body)
        if expr.param is None:
            return f"(lambda {body})"
        return f"(lambda ({expr.param}) {body})"

    elif isinstance(expr, App):
        # Collect all applications into a flat list
        apps = []
        current = expr
        while isinstance(current, App):
            apps.append(current.arg)
            current = current.func
        apps.append(current)
        apps.reverse()

        parts = [_to_sexpr_impl(e) for e in apps]
        return f"({' '.join(parts)})"

    else:
        raise ValueError(f"Unknown expression type: {type(expr)}")


def from_sexpr(s: str) -> Expr:
    """Parse S-expression string to AST. (Basic implementation)"""
    # TODO: Full parser for Phase 3
    raise NotImplementedError("S-expression parsing not yet implemented")
