"""Tests for the type checker."""

import pytest
from dsl import (
    infer_type,
    check_type,
    TypeError,
    Literal,
    Var,
    App,
    Primitive,
    INT,
    BOOL,
    LIST_INT,
    arrow,
)


class TestLiteralTypes:
    def test_int_literal(self):
        assert infer_type(Literal(0)) == INT
        assert infer_type(Literal(42)) == INT

    def test_nil_literal(self):
        assert infer_type(Literal([])) == LIST_INT

    def test_list_literal(self):
        assert infer_type(Literal([1, 2, 3])) == LIST_INT


class TestPrimitiveTypes:
    def test_arithmetic(self):
        assert infer_type(Primitive("+")) == arrow(INT, INT, INT)
        assert infer_type(Primitive("-")) == arrow(INT, INT, INT)
        assert infer_type(Primitive("*")) == arrow(INT, INT, INT)

    def test_logic(self):
        assert infer_type(Primitive("gt")) == arrow(INT, INT, BOOL)

    def test_list_ops(self):
        assert infer_type(Primitive("cons")) == arrow(INT, LIST_INT, LIST_INT)
        assert infer_type(Primitive("car")) == arrow(LIST_INT, INT)
        assert infer_type(Primitive("cdr")) == arrow(LIST_INT, LIST_INT)
        assert infer_type(Primitive("is_empty")) == arrow(LIST_INT, BOOL)

    def test_control(self):
        assert infer_type(Primitive("if_int")) == arrow(BOOL, INT, INT, INT)
        assert infer_type(Primitive("if_list")) == arrow(
            BOOL, LIST_INT, LIST_INT, LIST_INT
        )

    def test_fold(self):
        expected = arrow(arrow(INT, INT, INT), INT, LIST_INT, INT)
        assert infer_type(Primitive("fold")) == expected


class TestApplicationTypes:
    def test_partial_application(self):
        # (+ 1) : Int -> Int
        expr = App(Primitive("+"), Literal(1))
        result = infer_type(expr)
        assert result == arrow(INT, INT)

    def test_full_application(self):
        # (+ 1 2) : Int
        expr = App(App(Primitive("+"), Literal(1)), Literal(2))
        assert infer_type(expr) == INT

    def test_nested_application(self):
        # (car [1, 2, 3]) : Int
        expr = App(Primitive("car"), Literal([1, 2, 3]))
        assert infer_type(expr) == INT


class TestTypeErrors:
    def test_type_mismatch(self):
        # (+ [1, 2] 3) - can't add list and int
        expr = App(App(Primitive("+"), Literal([1, 2])), Literal(3))
        with pytest.raises(TypeError, match="Type mismatch"):
            infer_type(expr)

    def test_apply_non_function(self):
        # (1 2) - can't apply int
        expr = App(Literal(1), Literal(2))
        with pytest.raises(TypeError, match="non-function"):
            infer_type(expr)

    def test_unbound_variable(self):
        with pytest.raises(TypeError, match="Unbound variable"):
            infer_type(Var("x"))


class TestCheckType:
    def test_correct_type(self):
        assert check_type(Literal(42), INT) is True

    def test_incorrect_type(self):
        with pytest.raises(TypeError, match="Expected"):
            check_type(Literal(42), BOOL)
