import sys, os, unittest
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ctxm


class T(unittest.TestCase):
    def test_questions_differ(self):
        self.assertEqual(len({ctxm.question(i) for i in range(4)}), 4)

    def test_al(self):
        self.assertEqual(ctxm.accept_length(100.0, 200.0), 3.0)  # 1 + accepted / drafts
        self.assertIsNone(ctxm.accept_length(0.0, 0.0))

    def test_summary_median_and_mean_al(self):
        rows = [{"tok_s": 100.0, "steps_s": 40.0, "AL": 2.0}, {"tok_s": 120.0, "steps_s": 41.0, "AL": 3.0},
                {"tok_s": 110.0, "steps_s": 42.0, "AL": 4.0}]
        s = ctxm.summarize(rows)
        self.assertEqual((s["tok_s"], s["steps_s"], s["AL"]), (110.0, 41.0, 3.0))


if __name__ == "__main__":
    unittest.main()
