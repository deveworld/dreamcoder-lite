"""Tests for the interpreter and primitives."""

import pytest
from dsl import (
    evaluate,
    EvalError,
    Literal,
    Var,
    Lambda,
    App,
    Primitive,
)


class TestLiterals:
    def test_int_literal(self):
        assert evaluate(Literal(0)) == 0
        assert evaluate(Literal(1)) == 1
        assert evaluate(Literal(42)) == 42

    def test_nil_literal(self):
        assert evaluate(Literal([])) == []


class TestArithmetic:
    def test_add(self):
        # (+ 1 2) = 3
        expr = App(App(Primitive("+"), Literal(1)), Literal(2))
        assert evaluate(expr) == 3

    def test_sub(self):
        # (- 5 3) = 2
        expr = App(App(Primitive("-"), Literal(5)), Literal(3))
        assert evaluate(expr) == 2

    def test_mul(self):
        # (* 4 5) = 20
        expr = App(App(Primitive("*"), Literal(4)), Literal(5))
        assert evaluate(expr) == 20


class TestLogic:
    def test_gt_true(self):
        # (gt 5 3) = True
        expr = App(App(Primitive("gt"), Literal(5)), Literal(3))
        assert evaluate(expr) is True

    def test_gt_false(self):
        # (gt 2 5) = False
        expr = App(App(Primitive("gt"), Literal(2)), Literal(5))
        assert evaluate(expr) is False


class TestList:
    def test_cons(self):
        # (cons 1 nil) = [1]
        expr = App(App(Primitive("cons"), Literal(1)), Literal([]))
        assert evaluate(expr) == [1]

    def test_cons_multiple(self):
        # (cons 1 (cons 2 nil)) = [1, 2]
        expr = App(
            App(Primitive("cons"), Literal(1)),
            App(App(Primitive("cons"), Literal(2)), Literal([])),
        )
        assert evaluate(expr) == [1, 2]

    def test_car(self):
        # (car [1, 2, 3]) = 1
        expr = App(Primitive("car"), Literal([1, 2, 3]))
        assert evaluate(expr) == 1

    def test_cdr(self):
        # (cdr [1, 2, 3]) = [2, 3]
        expr = App(Primitive("cdr"), Literal([1, 2, 3]))
        assert evaluate(expr) == [2, 3]

    def test_car_empty_error(self):
        # (car nil) -> Error
        expr = App(Primitive("car"), Literal([]))
        with pytest.raises(EvalError, match="car/cdr on empty list"):
            evaluate(expr)

    def test_is_empty_true(self):
        # (is_empty nil) = True
        expr = App(Primitive("is_empty"), Literal([]))
        assert evaluate(expr) is True

    def test_is_empty_false(self):
        # (is_empty [1]) = False
        expr = App(Primitive("is_empty"), Literal([1]))
        assert evaluate(expr) is False


class TestControl:
    def test_if_int_true(self):
        # (if_int True 1 2) = 1
        expr = App(App(App(Primitive("if_int"), Literal(True)), Literal(1)), Literal(2))
        # Wait, Literal(True) is not valid - we need to use gt or is_empty
        # Let's use: (if_int (gt 5 3) 1 2) = 1
        cond = App(App(Primitive("gt"), Literal(5)), Literal(3))
        expr = App(App(App(Primitive("if_int"), cond), Literal(1)), Literal(2))
        assert evaluate(expr) == 1

    def test_if_int_false(self):
        # (if_int (gt 2 5) 1 2) = 2
        cond = App(App(Primitive("gt"), Literal(2)), Literal(5))
        expr = App(App(App(Primitive("if_int"), cond), Literal(1)), Literal(2))
        assert evaluate(expr) == 2


class TestLambda:
    def test_identity(self):
        # ((lambda (x) x) 42) = 42
        expr = App(Lambda("x", Var("x")), Literal(42))
        assert evaluate(expr) == 42

    def test_constant(self):
        # ((lambda (x) 1) 42) = 1
        expr = App(Lambda("x", Literal(1)), Literal(42))
        assert evaluate(expr) == 1

    def test_add_one(self):
        # ((lambda (x) (+ x 1)) 5) = 6
        body = App(App(Primitive("+"), Var("x")), Literal(1))
        expr = App(Lambda("x", body), Literal(5))
        assert evaluate(expr) == 6

    def test_nested_lambda(self):
        # ((lambda (x) ((lambda (y) (+ x y)) 2)) 3) = 5
        inner = Lambda("y", App(App(Primitive("+"), Var("x")), Var("y")))
        outer = Lambda("x", App(inner, Literal(2)))
        expr = App(outer, Literal(3))
        assert evaluate(expr) == 5


class TestFold:
    def test_sum(self):
        # (fold + 0 [1, 2, 3]) = 6
        expr = App(
            App(App(Primitive("fold"), Primitive("+")), Literal(0)), Literal([1, 2, 3])
        )
        assert evaluate(expr) == 6

    def test_product(self):
        # (fold * 1 [2, 3, 4]) = 24
        expr = App(
            App(App(Primitive("fold"), Primitive("*")), Literal(1)), Literal([2, 3, 4])
        )
        assert evaluate(expr) == 24

    def test_fold_empty(self):
        # (fold + 0 []) = 0
        expr = App(App(App(Primitive("fold"), Primitive("+")), Literal(0)), Literal([]))
        assert evaluate(expr) == 0


class TestSafetyConstraints:
    def test_integer_overflow(self):
        # 10^9 * 10^9 should overflow
        big = 10**9
        expr = App(App(Primitive("*"), Literal(big)), Literal(big))
        with pytest.raises(EvalError, match="Integer overflow"):
            evaluate(expr)

    def test_unbound_variable(self):
        expr = Var("undefined")
        with pytest.raises(EvalError, match="Unbound variable"):
            evaluate(expr)
