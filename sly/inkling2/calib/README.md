# Offline tools for the Inkling-2-Mini 4-bit paths (not part of the image)

| File | What |
|---|---|
| `gptq_mx4.py` | GPTQ on the MXFP4 grid the dense path reads (E2M1 + E8M0 per 32); `quantize_model()` GPTQs a loaded model from collected Hessians and writes `dense.safetensors` (`<name>.packed` `[N, K/2]`, `<name>.scale` `[K/32, N]`) |
| `calibrate.py` | in-process calibration run (vLLM image, one GPU, `RADIANCE_INKLING2_HESSIAN=1`): Hessians from a code / agent prompt mix, then `gptq_mx4` |
| `experts4.py` | layer 20-23 experts MXFP8 -> NVFP4 layout (CPU), checkpoint tensor names |
| `kld_decode.py` | decode-path KLD on a held-out prompt set, per category, paired bootstrap |

The pre-quantized checkpoint stores `<module>.weight_packed` (= `packed`) and `<module>.weight_scale` (= `scale.T`,
`[N, K/32]`); see `docs/INKLING2-MINI.md#pre-quantized-checkpoint`. Runtime counterpart that ships:
`../radiance_inkling2_mxfp4dense.py` (`HESSIAN`, `prequant_*`). Tests: `../tests/test_gptq_mx4.py`, `test_experts4.py`,
`test_calibrate.py`, `test_kld_decode.py`, `test_mxfp4dense_hessian.py`.
