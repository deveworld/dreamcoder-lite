"""DreamCoder Light - DSL Package

A minimal functional DSL with fold as the only higher-order primitive.
"""

from .types import (
    Type,
    IntType,
    BoolType,
    ListIntType,
    ArrowType,
    INT,
    BOOL,
    LIST_INT,
    arrow,
)
from .ast import Expr, Literal, Var, Lambda, App, Primitive
from .primitives import PRIMITIVES, get_primitive, PrimitiveFunc
from .interpreter import evaluate, Interpreter, EvalError, Closure
from .type_checker import infer_type, check_type, TypeError
from .debruijn import to_debruijn, from_debruijn
from .generator import generate_program, gen_expr
from .sexpr import to_sexpr

__all__ = [
    # Types
    "Type",
    "IntType",
    "BoolType",
    "ListIntType",
    "ArrowType",
    "INT",
    "BOOL",
    "LIST_INT",
    "arrow",
    # AST
    "Expr",
    "Literal",
    "Var",
    "Lambda",
    "App",
    "Primitive",
    # Primitives
    "PRIMITIVES",
    "get_primitive",
    "PrimitiveFunc",
    # Interpreter
    "evaluate",
    "Interpreter",
    "EvalError",
    "Closure",
    # Type Checker
    "infer_type",
    "check_type",
    "TypeError",
    # De Bruijn
    "to_debruijn",
    "from_debruijn",
    # Generator
    "generate_program",
    "gen_expr",
    # S-Expression
    "to_sexpr",
]
