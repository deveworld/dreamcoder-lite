"""Tests for the 10 held-out tasks from TODO.md."""

from dsl import evaluate, Literal, Var, Lambda, App, Primitive


class TestHeldOutTasks:
    """
    These 10 tasks are the success criteria for the project.
    The model must learn to solve these without seeing them in training data.
    """

    def test_1_sum(self):
        """sum: [1,2,3] -> 6
        Solution: (fold + 0 x)
        """
        x = [1, 2, 3]
        # (fold + 0 [1,2,3])
        expr = App(App(App(Primitive("fold"), Primitive("+")), Literal(0)), Literal(x))
        assert evaluate(expr) == 6

    def test_2_product(self):
        """product: [2,3,4] -> 24
        Solution: (fold * 1 x)
        """
        x = [2, 3, 4]
        expr = App(App(App(Primitive("fold"), Primitive("*")), Literal(1)), Literal(x))
        assert evaluate(expr) == 24

    def test_3_length(self):
        """length: [5,5,5] -> 3
        Solution: (fold (lambda (a e) (+ a 1)) 0 x)
        """
        x = [5, 5, 5]
        # (lambda (a) (lambda (e) (+ a 1)))
        inc_fn = Lambda(
            "a", Lambda("e", App(App(Primitive("+"), Var("a")), Literal(1)))
        )
        expr = App(App(App(Primitive("fold"), inc_fn), Literal(0)), Literal(x))
        assert evaluate(expr) == 3

    def test_4_max(self):
        """max: [3,1,4] -> 4
        Solution: (fold (lambda (a e) (if_int (gt e a) e a)) (car x) (cdr x))
        """
        x = [3, 1, 4]
        # max_fn = (lambda (a) (lambda (e) (if_int (gt e a) e a)))
        max_fn = Lambda(
            "a",
            Lambda(
                "e",
                App(
                    App(
                        App(
                            Primitive("if_int"),
                            App(App(Primitive("gt"), Var("e")), Var("a")),
                        ),
                        Var("e"),
                    ),
                    Var("a"),
                ),
            ),
        )
        # (fold max_fn (car x) (cdr x))
        expr = App(
            App(App(Primitive("fold"), max_fn), App(Primitive("car"), Literal(x))),
            App(Primitive("cdr"), Literal(x)),
        )
        assert evaluate(expr) == 4

    def test_5_inc_all_sum(self):
        """inc_all_sum: [1,2] -> 5
        Solution: (fold (lambda (a e) (+ a (+ e 1))) 0 x)
        Sum of (each element + 1): (1+1) + (2+1) = 5
        """
        x = [1, 2]
        # (lambda (a) (lambda (e) (+ a (+ e 1))))
        inc_sum_fn = Lambda(
            "a",
            Lambda(
                "e",
                App(
                    App(Primitive("+"), Var("a")),
                    App(App(Primitive("+"), Var("e")), Literal(1)),
                ),
            ),
        )
        expr = App(App(App(Primitive("fold"), inc_sum_fn), Literal(0)), Literal(x))
        assert evaluate(expr) == 5

    def test_6_first(self):
        """first: [7,8,9] -> 7
        Solution: (car x)
        """
        x = [7, 8, 9]
        expr = App(Primitive("car"), Literal(x))
        assert evaluate(expr) == 7

    def test_7_second(self):
        """second: [7,8,9] -> 8
        Solution: (car (cdr x))
        """
        x = [7, 8, 9]
        expr = App(Primitive("car"), App(Primitive("cdr"), Literal(x)))
        assert evaluate(expr) == 8

    def test_8_sum_tail(self):
        """sum_tail: [1,2,3] -> 5
        Solution: (fold + 0 (cdr x))
        Sum of all except first: 2 + 3 = 5
        """
        x = [1, 2, 3]
        expr = App(
            App(App(Primitive("fold"), Primitive("+")), Literal(0)),
            App(Primitive("cdr"), Literal(x)),
        )
        assert evaluate(expr) == 5

    def test_9_double_sum(self):
        """double_sum: [1,2] -> 6
        Solution: (* 2 (fold + 0 x))
        2 * (1 + 2) = 6
        """
        x = [1, 2]
        sum_expr = App(
            App(App(Primitive("fold"), Primitive("+")), Literal(0)), Literal(x)
        )
        expr = App(App(Primitive("*"), Literal(2)), sum_expr)
        assert evaluate(expr) == 6

    def test_10_count_pos(self):
        """count_pos: [1,-2,3] -> 2
        Solution: (fold (lambda (a e) (if_int (gt e 0) (+ a 1) a)) 0 x)
        Count positive numbers: 1 and 3 are positive = 2
        """
        x = [1, -2, 3]
        # (lambda (a) (lambda (e) (if_int (gt e 0) (+ a 1) a)))
        count_fn = Lambda(
            "a",
            Lambda(
                "e",
                App(
                    App(
                        App(
                            Primitive("if_int"),
                            App(App(Primitive("gt"), Var("e")), Literal(0)),
                        ),
                        App(App(Primitive("+"), Var("a")), Literal(1)),
                    ),
                    Var("a"),
                ),
            ),
        )
        expr = App(App(App(Primitive("fold"), count_fn), Literal(0)), Literal(x))
        assert evaluate(expr) == 2
