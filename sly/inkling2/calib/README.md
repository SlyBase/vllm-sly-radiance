# Offline tools for the Inkling-2-Mini 4-bit paths (not part of the image)

| File | What |
|---|---|
| `gptq_mx4.py` | GPTQ on the MXFP4 grid the dense path reads (E2M1 + E8M0 per 32); `quantize_model()` GPTQs a loaded model from collected Hessians |
| `calibrate.py` | in-process calibration run (vLLM image, one GPU): Hessians from a code / agent prompt mix, then `gptq_mx4` |
| `gptq_bcq.py` | GPTQ on the BCQ grid (256 e4m3 tables per 32-block, OCP rows 0..15 pinned) + the `bcq4` artifact writer |
| `build_bcq.py` | CPU driver: checkpoint + Hessians -> `bcq4` artifact + relH report (`python build_bcq.py --model --hessians --out`) |
| `experts4.py` | layer 20-23 experts MXFP8 -> NVFP4 layout (CPU) |
| `kld_decode.py` | decode-path KLD on a held-out prompt set, per category, paired bootstrap |
| `run/` | host-side window scripts (`gw run`), `report.py` summary; scripts only, data and checkpoints never go into git |

Runtime counterparts (these ship): `../radiance_inkling2_mxfp4dense.py` (`_DENSE_CODES`, `HESSIAN`),
`../radiance_inkling2_experts4.py`, `../../patch_inkling2_experts4.py`. Tests: `../tests/test_gptq_mx4.py`,
`test_gptq_bcq.py`, `test_build_bcq.py`, `test_mxfp4dense_bcq.py`, `test_experts4*.py`, `test_mxfp4dense_gptq.py`, `test_calibrate.py`, `test_kld_decode.py`, `test_ink_report.py`.
