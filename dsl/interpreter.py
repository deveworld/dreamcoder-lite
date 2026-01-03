"""DreamCoder Light - Interpreter

AST evaluation with safety constraints.
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Any

from .ast import Expr, Literal, Var, Lambda, App, Primitive
from .primitives import get_primitive

# Safety constraints
MAX_STEPS = 1000
MAX_LIST_SIZE = 100
MAX_INT = 10**9


class EvalError(Exception):
    """Evaluation error (e.g., car on empty list, gas exhausted)."""

    pass


@dataclass
class Closure:
    """A closure capturing a lambda and its environment."""

    param: str | None
    body: Expr
    env: dict[str, Any]


class Interpreter:
    """DSL interpreter with gas limit."""

    def __init__(self):
        self.steps = 0

    def evaluate(self, expr: Expr, env: dict[str, Any] | None = None) -> Any:
        """Evaluate an expression in the given environment."""
        if env is None:
            env = {}

        self.steps += 1
        if self.steps > MAX_STEPS:
            raise EvalError(f"Gas exhausted: exceeded {MAX_STEPS} steps")

        if isinstance(expr, Literal):
            return self._check_value(expr.value)

        elif isinstance(expr, Var):
            if isinstance(expr.name, int):
                # De Bruijn index - lookup by index
                raise EvalError("De Bruijn indices require specialized evaluation")
            if expr.name not in env:
                raise EvalError(f"Unbound variable: {expr.name}")
            return env[expr.name]

        elif isinstance(expr, Primitive):
            prim = get_primitive(expr.name)
            # Return a special wrapper for fold that uses interpreter
            if expr.name == "fold":
                return ("__fold__",)  # Marker tuple
            return prim.impl

        elif isinstance(expr, Lambda):
            return Closure(expr.param, expr.body, env.copy())

        elif isinstance(expr, App):
            func_val = self.evaluate(expr.func, env)
            arg_val = self.evaluate(expr.arg, env)
            return self._apply(func_val, arg_val, env)

        else:
            raise EvalError(f"Unknown expression type: {type(expr)}")

    def _apply(self, func_val: Any, arg_val: Any, env: dict[str, Any]) -> Any:
        """Apply a function value to an argument."""
        if isinstance(func_val, Closure):
            new_env = func_val.env.copy()
            if func_val.param is not None:
                new_env[func_val.param] = arg_val
            return self.evaluate(func_val.body, new_env)

        # Handle fold stages: ("__fold__",) -> ("__fold__", f) -> ("__fold__", f, init) -> result
        elif (
            isinstance(func_val, tuple)
            and len(func_val) > 0
            and func_val[0] == "__fold__"
        ):
            if len(func_val) == 1:
                # Stage 1: received function f
                return ("__fold__", arg_val)
            elif len(func_val) == 2:
                # Stage 2: received init value
                return ("__fold__", func_val[1], arg_val)
            elif len(func_val) == 3:
                # Stage 3: received list, execute fold
                f = func_val[1]
                init = func_val[2]
                xs = arg_val
                acc = init
                for x in xs:
                    # Apply f to acc, then to x
                    partial = self._apply(f, acc, env)
                    acc = self._apply(partial, x, env)
                return self._check_value(acc)

        elif callable(func_val):
            # Built-in function (from primitives)
            try:
                result = func_val(arg_val)
                return self._check_value(result)
            except IndexError:
                raise EvalError("car/cdr on empty list")
            except Exception as e:
                raise EvalError(f"Primitive error: {e}")

        else:
            raise EvalError(f"Cannot apply non-function: {func_val}")

    def _check_value(self, value: Any) -> Any:
        """Check safety constraints on a value."""
        if isinstance(value, int):
            if abs(value) > MAX_INT:
                raise EvalError(f"Integer overflow: {value}")
        elif isinstance(value, list):
            if len(value) > MAX_LIST_SIZE:
                raise EvalError(f"List too large: {len(value)} > {MAX_LIST_SIZE}")
        return value


def evaluate(expr: Expr, env: dict[str, Any] | None = None) -> Any:
    """Convenience function to evaluate an expression."""
    interp = Interpreter()
    return interp.evaluate(expr, env)
