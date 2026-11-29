# H5 (PR #273: breakable graphs + MoE tile 64) on the 1.15.3 candidate

Window: owner daidalos-h5, 210 W, production arguments, warm compile cache per image. Scripts: w5.sh (K H5 K2 H5b, then T K3 T2 via ARMS), w6.sh (quality QT/QK), rule.py (pre-set adoption rule), gg.py (greedy gate).
Result: tile 64 alone adopted (T = overlay image 1.15.3-h5 with VLLM_USE_BREAKABLE_CUDAGRAPH=0), graphs rejected (c1 -5.9 %). Numbers: CHANGELOG 1.15.3 and PR #280.
Note: out/*/gsm8 and gsm1 sample files are not copied (size); item-level comparison QT vs QK: 660/660 equal.
