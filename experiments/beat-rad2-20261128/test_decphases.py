import sys, os, unittest
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import decphases as D


class T(unittest.TestCase):
    def test_bursts_split_on_gap(self):
        ks = [(0, 10, "a"), (5, 20, "b"), (3_000_000_000, 3_000_000_010, "c")]
        self.assertEqual([len(b) for b in D.bursts(ks)], [2, 1])

    def test_busy_counts_overlap_once(self):
        busy, span, top = D.stats([(0, 10_000_000, "a"), (5_000_000, 20_000_000, "b")])
        self.assertEqual((busy, span), (20.0, 20.0))  # 20 ms union, not 25


if __name__ == "__main__":
    unittest.main()
