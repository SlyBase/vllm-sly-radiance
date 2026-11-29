"""Smallest checks for pfx.py: nonce uniqueness, deterministic body, TTFT chunk rule, median logic."""
import sys, os, unittest
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pfx


class T(unittest.TestCase):
    def test_nonce_unique(self):
        n = {pfx.nonce() for _ in range(2000)}
        self.assertEqual(len(n), 2000)

    def test_nonce_has_32_words(self):
        self.assertEqual(len(pfx.nonce().split()), 32)

    def test_prompt_never_shares_prefix(self):
        body = "x" * 1000
        a, b = pfx.make_prompt(body), pfx.make_prompt(body)
        self.assertNotEqual(a[:100], b[:100])  # nonce first -> first KV block differs

    def test_body_deterministic(self):
        self.assertEqual(pfx.slice_text("abcdefgh" * 100, 7, 50), pfx.slice_text("abcdefgh" * 100, 7, 50))

    def test_depth_slices_do_not_nest(self):
        src = "".join(chr(97 + i % 26) * (1 + i % 7) for i in range(5000))
        a = pfx.slice_text(src, 0, 400)
        b = pfx.slice_text(src, 1, 800)
        self.assertFalse(b.startswith(a))

    def test_ttft_chunk_rule(self):
        self.assertFalse(pfx.is_first_token({"choices": [{"delta": {"role": "assistant"}, "finish_reason": None}]}))
        self.assertTrue(pfx.is_first_token({"choices": [{"delta": {"content": "a"}, "finish_reason": None}]}))
        self.assertTrue(pfx.is_first_token({"choices": [{"delta": {}, "finish_reason": "length"}]}))
        self.assertFalse(pfx.is_first_token({"choices": [], "usage": {"prompt_tokens": 3}}))

    def test_summary_median(self):
        rows = [{"ttft_s": 10.0, "prompt_tokens": 1000}, {"ttft_s": 20.0, "prompt_tokens": 1000}]
        s = pfx.summarize(rows)
        self.assertEqual(s["ttft_s"], 15.0)
        self.assertAlmostEqual(s["pp_tps"], 1000 / 15.0, places=1)


if __name__ == "__main__":
    unittest.main()
