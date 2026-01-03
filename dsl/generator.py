"""DreamCoder Light - Type-Directed PCFG Generator

Generates random well-typed expressions for training data.
"""

from __future__ import annotations
import random

from .ast import Expr, Literal, Var, Lambda, App, Primitive
from .types import Type, INT, BOOL, LIST_INT, ArrowType
from .primitives import PRIMITIVES


# Weights for primitives (higher = more likely)
WEIGHTS = {
    "fold": 3.0,  # High weight to encourage fold usage
    "if_int": 1.5,
    "if_list": 1.5,
    "+": 1.5,
    "-": 1.0,
    "*": 1.5,
    "car": 1.5,
    "cdr": 1.2,
    "cons": 1.0,
    "gt": 1.5,
    "is_empty": 1.5,
}

DEFAULT_WEIGHT = 1.0
MAX_DEPTH = 5
MAX_INT_LITERAL = 3  # Small integers for simpler programs


def get_weight(name: str) -> float:
    """Get the weight for a primitive."""
    return WEIGHTS.get(name, DEFAULT_WEIGHT)


def gen_expr(
    target_type: Type,
    env: dict[str, Type],
    depth: int,
    rng: random.Random | None = None,
) -> Expr | None:
    """Generate a random expression of the target type.

    Args:
        target_type: The type the expression should have
        env: Type environment (variable names -> types)
        depth: Current depth (decreases towards 0)
        rng: Random number generator

    Returns:
        A random expression, or None if generation failed
    """
    if rng is None:
        rng = random.Random()

    if depth <= 0:
        # Base case: only terminals
        return gen_terminal(target_type, env, rng)

    # Collect all possible productions
    candidates: list[tuple[float, callable]] = []

    # Option 1: Terminal (lower weight at high depth to encourage recursion)
    terminal_weight = 0.3 if depth > 2 else 1.0
    terminal = gen_terminal(target_type, env, rng)
    if terminal is not None:
        candidates.append((terminal_weight, lambda t=terminal: t))

    # Option 2: Variable from environment (moderate weight)
    for var_name, var_type in env.items():
        if var_type == target_type:
            var_weight = 1.0 if depth > 2 else 2.0
            candidates.append((var_weight, lambda n=var_name: Var(n)))

    # Option 3: Primitive that returns target type
    for prim_name, prim in PRIMITIVES.items():
        result_type = get_result_type(prim.type_sig)
        if result_type == target_type:
            weight = get_weight(prim_name)
            candidates.append(
                (
                    weight,
                    lambda p=prim_name, t=prim.type_sig: gen_application(
                        p, t, env, depth - 1, rng
                    ),
                )
            )

    # Option 4: Lambda (if target is arrow type)
    if isinstance(target_type, ArrowType):
        candidates.append((2.0, lambda: gen_lambda(target_type, env, depth - 1, rng)))

    if not candidates:
        return None

    # Weighted random selection with retry on None
    for _ in range(3):  # Try up to 3 times
        total_weight = sum(w for w, _ in candidates)
        if total_weight == 0:
            return None

        r = rng.random() * total_weight
        cumulative = 0.0

        for weight, generator in candidates:
            cumulative += weight
            if r <= cumulative:
                result = generator()
                if result is not None:
                    return result
                break

    # Last resort: try all candidates
    rng.shuffle(candidates)
    for _, generator in candidates:
        result = generator()
        if result is not None:
            return result

    return None


def gen_terminal(
    target_type: Type, env: dict[str, Type], rng: random.Random
) -> Expr | None:
    """Generate a terminal expression (literal, variable, or primitive)."""
    options: list[Expr] = []

    # Literals
    if target_type == INT:
        options.append(Literal(rng.randint(0, MAX_INT_LITERAL)))
    elif target_type == LIST_INT:
        options.append(Literal([]))  # nil
    elif target_type == BOOL:
        # Bool cannot be a literal - must come from gt or is_empty
        pass

    # Primitives that match the target type exactly (for Arrow types like Int -> Int -> Int)
    # This enables (fold + 0 x) instead of only (fold (lambda ...) 0 x)
    for prim_name, prim in PRIMITIVES.items():
        if prim.type_sig == target_type:
            options.append(Primitive(prim_name))

    # Variables
    for var_name, var_type in env.items():
        if var_type == target_type:
            options.append(Var(var_name))

    if not options:
        return None

    return rng.choice(options)


def get_result_type(t: Type) -> Type:
    """Get the final result type of a (possibly curried) function type."""
    while isinstance(t, ArrowType):
        t = t.ret_type
    return t


def get_arg_types(t: Type) -> list[Type]:
    """Get the argument types of a curried function type."""
    args = []
    while isinstance(t, ArrowType):
        args.append(t.arg_type)
        t = t.ret_type
    return args


def gen_application(
    prim_name: str,
    prim_type: Type,
    env: dict[str, Type],
    depth: int,
    rng: random.Random,
) -> Expr | None:
    """Generate a full application of a primitive."""
    arg_types = get_arg_types(prim_type)

    # Start with the primitive
    expr: Expr = Primitive(prim_name)

    # Apply arguments one by one
    for arg_type in arg_types:
        arg = gen_expr(arg_type, env, depth, rng)
        if arg is None:
            return None
        expr = App(expr, arg)

    return expr


def gen_lambda(
    target_type: ArrowType, env: dict[str, Type], depth: int, rng: random.Random
) -> Expr | None:
    """Generate a lambda expression."""
    # Create fresh parameter name
    param_name = f"v{len(env)}"

    # Extend environment with parameter
    new_env = env.copy()
    new_env[param_name] = target_type.arg_type

    # Generate body
    body = gen_expr(target_type.ret_type, new_env, depth, rng)
    if body is None:
        return None

    return Lambda(param_name, body)


def generate_program(
    input_type: Type = LIST_INT, output_type: Type = INT, seed: int | None = None
) -> Expr | None:
    """Generate a random program: List[Int] -> Int.

    Returns an expression that takes 'x' as input.
    """
    rng = random.Random(seed)
    env = {"x": input_type}
    return gen_expr(output_type, env, MAX_DEPTH, rng)
