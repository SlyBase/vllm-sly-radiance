tokens 64112, 2 warm windows, median wall 22403 ms (2862 tok/s)

| category | ms | % of wall |
|---|---|---|
| MoE GEMM | 8370 | 37.4 |
| expert glue (route/scatter/quant/combine/swiglu) | 1060 | 4.7 |
| attention | 8432 | 37.6 |
| dense GEMM | 1840 | 8.2 |
| sconv | 194 | 0.9 |
| norm/residual | 1107 | 4.9 |
| sampling/draft | 0 | 0.0 |
| other | 524 | 2.3 |
| gap (wall - kernel busy) | 877 | 3.9 |

MoE GEMM achieved (analytic FLOPs / MoE GEMM kernel time): 46.9 TF/s = 46.4 % of 101 TF/s bf16 peak

| top kernels (first window) | calls | ms |
|---|---|---|
| `_expert_gemm_v2` | 2976 | 7892 |
| `_rel_attention_kernel` | 1536 | 7847 |
| `Cijk_Alik_Bljk_BBS_BH_Bias_HA_S_SAB_SCD_SAV_UserArgs_MT96x128x64_MI16x16x1_SN_LDSB0_AFC1_A` | 3038 | 1256 |
| `_situ_quantize_kernel` | 1536 | 712 |
| `_blend_rms_norm_kernel` | 1536 | 442 |
| `void moe_gemv<true>(unsigned char const*, unsigned char const*, float const*, unsigned cha` | 96 | 433 |
| `_attn_res_kernel` | 3872 | 380 |
| `_dequant_act` | 2976 | 377 |
| `_qr_rel_kernel` | 1488 | 323 |
| `_pair_rms_norm_kernel` | 1536 | 281 |
| `_combine_kernel` | 1536 | 203 |
| `_sconv_kernel` | 3072 | 193 |
