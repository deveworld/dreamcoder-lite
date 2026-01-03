"""DreamCoder Light - Type Checker

Type inference for AST expressions.
"""

from __future__ import annotations

from .ast import Expr, Literal, Var, Lambda, App, Primitive
from .types import Type, INT, LIST_INT, ArrowType
from .primitives import get_primitive


class TypeError(Exception):
    """Type checking error."""

    pass


def infer_type(expr: Expr, env: dict[str, Type] | None = None) -> Type:
    """Infer the type of an expression.

    Args:
        expr: The expression to type-check
        env: Type environment mapping variable names to types

    Returns:
        The inferred type

    Raises:
        TypeError: If the expression is not well-typed
    """
    if env is None:
        env = {}

    if isinstance(expr, Literal):
        if expr.value == []:
            return LIST_INT
        elif isinstance(expr.value, int):
            return INT
        elif isinstance(expr.value, list):
            return LIST_INT
        else:
            raise TypeError(f"Unknown literal type: {expr.value}")

    elif isinstance(expr, Var):
        if isinstance(expr.name, int):
            raise TypeError("De Bruijn indices not supported in type checker")
        if expr.name not in env:
            raise TypeError(f"Unbound variable: {expr.name}")
        return env[expr.name]

    elif isinstance(expr, Primitive):
        prim = get_primitive(expr.name)
        return prim.type_sig

    elif isinstance(expr, Lambda):
        # For lambdas, we need type annotations or inference context
        # Since we're monomorphic, we'll require annotation via env
        raise TypeError("Lambda type inference requires annotation")

    elif isinstance(expr, App):
        func_type = infer_type(expr.func, env)
        arg_type = infer_type(expr.arg, env)

        if not isinstance(func_type, ArrowType):
            raise TypeError(f"Cannot apply non-function type: {func_type}")

        if func_type.arg_type != arg_type:
            raise TypeError(
                f"Type mismatch: expected {func_type.arg_type}, got {arg_type}"
            )

        return func_type.ret_type

    else:
        raise TypeError(f"Unknown expression type: {type(expr)}")


def check_type(expr: Expr, expected: Type, env: dict[str, Type] | None = None) -> bool:
    """Check if an expression has the expected type.

    Returns True if types match, raises TypeError otherwise.
    """
    actual = infer_type(expr, env)
    if actual != expected:
        raise TypeError(f"Expected {expected}, got {actual}")
    return True
