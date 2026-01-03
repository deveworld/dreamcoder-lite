"""DreamCoder Light - De Bruijn Index Converter

Converts between named variables and De Bruijn indices.
"""

from __future__ import annotations
from .ast import Expr, Literal, Var, Lambda, App, Primitive


def to_debruijn(expr: Expr, env: list[str] | None = None) -> Expr:
    """Convert named variables to De Bruijn indices.

    Args:
        expr: Expression with named variables
        env: Stack of bound variable names (innermost first)

    Returns:
        Expression with De Bruijn indices
    """
    if env is None:
        env = []

    if isinstance(expr, Literal):
        return Literal(expr.value)

    elif isinstance(expr, Var):
        if isinstance(expr.name, int):
            # Already De Bruijn
            return Var(expr.name)
        try:
            # Find the variable in the environment
            index = env.index(expr.name)
            return Var(index)
        except ValueError:
            # Free variable - keep as named
            return Var(expr.name)

    elif isinstance(expr, Primitive):
        return Primitive(expr.name)

    elif isinstance(expr, Lambda):
        # Add parameter to environment (innermost = index 0)
        new_env = [expr.param] + env if expr.param else env
        return Lambda(None, to_debruijn(expr.body, new_env))

    elif isinstance(expr, App):
        return App(to_debruijn(expr.func, env), to_debruijn(expr.arg, env))

    else:
        raise ValueError(f"Unknown expression type: {type(expr)}")


def from_debruijn(
    expr: Expr, names: list[str] | None = None, counter: list[int] | None = None
) -> Expr:
    """Convert De Bruijn indices back to named variables.

    Args:
        expr: Expression with De Bruijn indices
        names: Stack of generated variable names
        counter: Mutable counter for generating fresh names

    Returns:
        Expression with named variables
    """
    if names is None:
        names = []
    if counter is None:
        counter = [0]

    if isinstance(expr, Literal):
        return Literal(expr.value)

    elif isinstance(expr, Var):
        if isinstance(expr.name, str):
            # Already named
            return Var(expr.name)
        # De Bruijn index
        if expr.name < len(names):
            return Var(names[expr.name])
        else:
            # Free variable (shouldn't happen in closed terms)
            return Var(f"free_{expr.name}")

    elif isinstance(expr, Primitive):
        return Primitive(expr.name)

    elif isinstance(expr, Lambda):
        # Generate fresh name
        fresh = f"v{counter[0]}"
        counter[0] += 1
        new_names = [fresh] + names
        return Lambda(fresh, from_debruijn(expr.body, new_names, counter))

    elif isinstance(expr, App):
        return App(
            from_debruijn(expr.func, names, counter),
            from_debruijn(expr.arg, names, counter),
        )

    else:
        raise ValueError(f"Unknown expression type: {type(expr)}")
