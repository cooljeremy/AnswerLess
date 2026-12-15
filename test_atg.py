from itertools import product
from unittest import TestCase

from allocation import ReadingModel
from generation.atg import generate
from evaluation.niau import evaluate
from intent import revealed, retrieve, sampled


class AllocationTests(TestCase):
    def test_optimality(self):
        model = ReadingModel(capacity=3)
        orders = [x for n in range(7) for x in product(range(2), repeat=n)]
        for pi in ((.5, .5), (.85, .15), (1., 0.)):
            for mode in ("focus", "prose", "structured"):
                best = max(model.utility(pi, mode, x) for x in orders)
                self.assertAlmostEqual(best, model.allocate(pi, mode).utility)
            plan = model.best(pi)
            self.assertAlmostEqual(evaluate(pi, plan.mode, plan.segments, model=model), 1)

    def test_values(self):
        model = ReadingModel()
        self.assertEqual(model.allocate((.7, .2, .1), "focus").segments, (0, 0, 1))
        self.assertAlmostEqual(model.utility((.7,.3), "structured", [0]), .07+.9*(.7*.85-.3*.04))
        self.assertEqual(model.best((.1,)*10).mode, "clarify")
        self.assertAlmostEqual(evaluate((.5,.5), "focus", ["background", 0, "noop"], 0),
                               (.85+.9*.3-.81*.15)/(.85+.9*.3+.81*.0525))

    def test_estimates(self):
        self.assertEqual(revealed(2, [[0,0,1], [1], [], [0]], exclude=1), (2/3,1/3))
        self.assertEqual(sampled(2, [1,1,1,0]), (.25,.75))
        row = dict(question="old", community="c", readings=["b","a"], answers=[[1]])
        self.assertEqual(retrieve("new", ["a","b"], "c", [row]), (.75,.25))

    def test_generation(self):
        replies = iter(['["a","b"]', '[1,0]', 'answer'])
        prompts = []
        def complete(prompt):
            prompts.append(prompt)
            return next(replies)
        result = generate("question", complete)
        self.assertIn("[[0, 3]]", prompts[-1])
        self.assertEqual(result[-1], "answer")
