"""Smallest checks for conc2.py: distinct prompts per stream, median logic."""
import sys, os, unittest
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import conc2


class T(unittest.TestCase):
    def test_prompts_distinct_per_stream_and_rep(self):
        seen = {conc2.prompt(rep, i) for rep in range(3) for i in range(8)}
        self.assertEqual(len(seen), 24)

    def test_body_forces_length(self):
        b = conc2.body("m", "hi", 400)
        self.assertEqual((b["max_tokens"], b["min_tokens"], b["ignore_eos"]), (400, 400, True))

    def test_median_agg_and_stream(self):
        reps = [
            {"agg_tok_s": 100.0, "stream_tok_s": [50.0, 50.0]},
            {"agg_tok_s": 300.0, "stream_tok_s": [150.0, 150.0]},
            {"agg_tok_s": 120.0, "stream_tok_s": [60.0, 60.0]},
        ]
        s = conc2.summarize(reps)
        self.assertEqual(s["agg_tok_s"], 120.0)
        self.assertEqual(s["median_stream_tok_s"], 60.0)

    def test_agg_is_total_tokens_over_wall(self):
        r = conc2.rep_stats([{"completion_tokens": 400, "decode_tps": 100.0}] * 4, wall=8.0)
        self.assertEqual(r["agg_tok_s"], 200.0)


    def test_warm_rep_is_not_counted(self):
        # rep -1 is the uncounted warm-up: its prompt differs from every counted rep
        counted = {conc2.prompt(rep, i) for rep in range(3) for i in range(8)}
        self.assertNotIn(conc2.prompt(-1, 0), counted)

    def test_paired_rep_stats(self):
        a = [{"agg_tok_s": 100.0}, {"agg_tok_s": 200.0}]
        b = [{"agg_tok_s": 110.0}, {"agg_tok_s": 180.0}]
        self.assertEqual(conc2.pair_ratio(a, b), [1.1, 0.9])


if __name__ == "__main__":
    unittest.main()
