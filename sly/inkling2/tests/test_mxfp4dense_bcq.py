"""CPU tests: the bcq4 artifact (calib/gptq_bcq.py) in the dense loader (RADIANCE_INKLING2_MXFP4_DENSE_CODES).

BCQ = 4-bit code x one of 256 e4m3 magnitude tables per 32-block x 2^(row_exp - 127). The W4A8 kernel reads it only
through its PSW readers: fragment-order + PSW-packed nibbles, scale byte = table id, wref = row_exp, tables uploaded
once with set_mag_table. The kernel itself is GPU-only: `ReaderExt` below is an independent model of what the PSW
readers do with the operands (written from the layout docs of radiance_mxfp4.py, NOT from the loader), so a passing
test proves the byte contract, including that every OCP weight of the process (the drafter) still reads rows 0..15.
"""
import ctypes
import sys
from pathlib import Path

import pytest
import torch

import test_mxfp4dense as base
from test_mxfp4dense import K, QROWS, QSIDE, FakeTarget

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "calib"))
import gptq_bcq  # noqa: E402

ENV = dict(RADIANCE_MXFP4_WPERM="1")


@pytest.fixture(autouse=True)
def _restore_env(monkeypatch):  # serving() writes os.environ; monkeypatch puts the originals back
    monkeypatch.setenv("RADIANCE_MXFP4_WPERM", "1")


def make_artifact(tmp_path, shapes, seed=0):
    """Artifact over {name: (n, k)} from RTN-BCQ of random weights -> (tables, {name: (w, packed, tid, rexp)})."""
    g = torch.Generator().manual_seed(seed)
    tables = gptq_bcq.make_tables(torch.sort(torch.rand(240, 8, generator=g) * 6, dim=1).values)
    out = {}
    for name, (n, k) in shapes.items():
        w = torch.randn(n, k, generator=g) * 0.05
        out[name] = (w, *gptq_bcq.rtn_bcq(w, tables))
    gptq_bcq.save_bcq(tmp_path, {n: v[1:] for n, v in out.items()}, tables)
    return tables, out


def undo_psw(b):  # [N, K/2] PSW bytes -> checkpoint-order [N, K/2]; from the docs of psw_pack_w / permute_w
    w = b.reshape(-1, 4).to(torch.int32)
    lo = (w & 7) | ((w >> 7) << 3)
    hi = ((w >> 4) & 7) | ((((w >> 3) & 1).roll(-1, 1)) << 3)
    e = torch.cat([lo, hi], 1)                                    # [lanes, 8] elements e0..e7
    frag = (e[:, 0::2] | (e[:, 1::2] << 4)).to(torch.uint8).reshape(b.shape)
    n, kh = b.shape
    nt, ks = n // 16, kh * 2 // 16
    return (frag.view(nt, ks, 2, 16, 4).permute(0, 3, 1, 2, 4).contiguous().view(n, kh))


class ReaderExt:
    """Stands in for radiance_mxfp4_fp8: records set_mag_table / set_at_psw, serves the PSW reader's matmul."""

    def __init__(self):
        self.table = None
        self.psw = None
        self.uploads = 0

    def set_mag_table(self, ptr):
        self.uploads += 1
        self.table = torch.frombuffer(bytearray(ctypes.string_at(ptr, 2048)), dtype=torch.uint8) \
            .view(torch.float8_e4m3fn).float().view(256, 8)

    def set_at_psw(self, mode):
        self.psw = mode

    def op(self, x2, packed, ws, wref):
        assert self.table is not None and self.psw == 2, "PSW readers need the table upload and set_at_psw(2) first"
        assert packed.is_contiguous() and ws.is_contiguous() and wref.is_contiguous()
        assert packed.shape[0] % 16 == 0 and tuple(ws.shape) == (packed.shape[1] * 2 // 32, packed.shape[0])
        assert wref.shape == (packed.shape[0],)
        raw = undo_psw(packed)
        c = torch.stack([raw & 15, raw >> 4], -1).reshape(packed.shape[0], -1).long()
        mag = self.table[ws.T.long().repeat_interleave(32, 1), c & 7]
        w = torch.where(c >= 8, -mag, mag) * torch.exp2(wref.float() - 127.0)[:, None]
        return (x2.float() @ w.to(torch.bfloat16).float().T).to(torch.bfloat16)


def serving(tmp_path, mode="w4a8", env=None):
    m = base.serving(RADIANCE_INKLING2_MXFP4_DENSE_MODE=mode, RADIANCE_INKLING2_MXFP4_DENSE_CODES=str(tmp_path),
                     **{**ENV, **(env or {})})
    m._ext = ReaderExt()
    m._linear_op = m._ext.op
    return m


def bcq_ref(w_parts, tables):
    p, t, r = w_parts
    return gptq_bcq.dequant_bcq(p, t, r, tables).float()


# ---- fail at load -----------------------------------------------------------------------------------------

def test_gemv_mode_fails_at_load_with_a_clear_message(tmp_path):
    make_artifact(tmp_path, {"layers.0.qkvr.weight": (216, K)})
    m = serving(tmp_path, mode="gemv")
    with pytest.raises(ValueError, match="bcq4.*gemv"):
        m._ready(FakeTarget())


def test_missing_tables_file_fails_at_load(tmp_path):
    make_artifact(tmp_path, {"layers.0.qkvr.weight": (216, K)})
    (tmp_path / "bcq_tables.pt").unlink()
    with pytest.raises(FileNotFoundError, match="bcq_tables.pt"):
        serving(tmp_path)._ready(FakeTarget())


@pytest.mark.parametrize("bad", ["shape", "ocp_row", "not_e4m3"])
def test_bad_tables_fail_at_load(tmp_path, bad):
    tables, _ = make_artifact(tmp_path, {"layers.0.qkvr.weight": (216, K)})
    t = tables.clone()
    if bad == "shape":
        t = t[:255]
    elif bad == "ocp_row":
        t[3, 5] = t[3, 6]            # rows 0..15 must stay the kernel's OCP rows: the drafter reads them
    else:
        t[40, 2] = 1.0 + 2.0 ** -6   # not an e4m3 value
    torch.save(t, tmp_path / "bcq_tables.pt")
    with pytest.raises(ValueError, match="bcq_tables"):
        serving(tmp_path)._ready(FakeTarget())


def test_w4a8_without_the_psw_layout_env_fails_at_load(tmp_path):
    make_artifact(tmp_path, {"layers.0.qkvr.weight": (216, K)})
    m = serving(tmp_path, env=dict(RADIANCE_MXFP4_WPERM="0"))
    with pytest.raises(RuntimeError, match="RADIANCE_MXFP4_WPERM"):
        m._ready(FakeTarget())


def test_shape_mismatch_fails_at_load(tmp_path):
    make_artifact(tmp_path, {"layers.0.qkvr.weight": (200, K)})   # the weight has 216 rows
    m = serving(tmp_path)
    with pytest.raises(ValueError, match="layers.0.qkvr.weight"):
        m.process_target(FakeTarget())


# ---- w4a16: weight-only quality isolation ---------------------------------------------------------------------

def test_w4a16_dequantizes_through_the_tables_and_leaves_other_weights_ocp(tmp_path):
    tables, art = make_artifact(tmp_path, {"layers.0.qkvr.weight": (216, K)})
    m = serving(tmp_path, mode="w4a16")
    model = FakeTarget()
    orig = {n: q.data.clone() for n, q in model.named_parameters()}
    m.process_target(model)
    x = torch.randn(3, K, dtype=torch.bfloat16)
    w0, w1 = model.layers[0].qkvr.weight, model.layers[1].qkvr.weight
    want = (x.float() @ bcq_ref(art["layers.0.qkvr.weight"][1:], tables).to(torch.bfloat16).float().T).to(torch.bfloat16)
    assert torch.equal(m.mxfp4_dense_linear(x, w0), want)
    assert torch.equal(m.mxfp4_dense_linear(x, w1), base.expected(m, x, orig["layers.1.qkvr.weight"]))  # RTN OCP


# ---- w4a8: the PSW byte contract -------------------------------------------------------------------------------

def test_w4a8_uploads_the_tables_once_and_switches_the_kernel_to_psw(tmp_path):
    tables, _ = make_artifact(tmp_path, {"layers.0.qkvr.weight": (216, K)})
    m = serving(tmp_path)
    assert m._ready(FakeTarget()) and m._ready(FakeTarget())      # target and drafter both call it
    assert m._ext.uploads == 1 and m._ext.psw == 2
    assert torch.equal(m._ext.table, tables)


def test_w4a8_bcq_weight_whole_and_row_slices_match_the_kernel_formula(tmp_path):
    """N = 216 is not a multiple of 16 (the PSW readers need it): the entry is padded and the output sliced back.
    The qkvr row slices of a loop pass (152 rows, then 149:181 and 181:213 -- not tile aligned) read the same rows."""
    tables, art = make_artifact(tmp_path, {"layers.0.qkvr.weight": (216, K)})
    m = serving(tmp_path)
    model = FakeTarget()
    m.process_target(model)
    w = model.layers[0].qkvr.weight
    x = torch.randn(3, K, dtype=torch.bfloat16)
    ref = bcq_ref(art["layers.0.qkvr.weight"][1:], tables).to(torch.bfloat16).float()
    full = (x.float() @ ref.T).to(torch.bfloat16)
    assert torch.equal(m.mxfp4_dense_linear(x, w), full)
    for r0, n in ((0, QROWS), (QSIDE, 32), (QSIDE + 32, 32)):
        assert torch.equal(m.mxfp4_dense_linear(x, w[r0:r0 + n]), full[:, r0:r0 + n])


def test_w4a8_tile_aligned_slice_is_a_view_of_the_whole_entry(tmp_path):
    make_artifact(tmp_path, {"layers.0.qkvr.weight": (216, K)})
    m = serving(tmp_path)
    m._ready(FakeTarget())
    p = torch.nn.Parameter(torch.randn(216, K, dtype=torch.bfloat16), requires_grad=False)
    ent, sub = m._entries(p.data, [(16, 32)], "layers.0.qkvr.weight")
    assert sub[0]["packed"].data_ptr() == ent["packed"].data_ptr() + 16 * (K // 2)


def test_ocp_weights_of_the_process_still_read_the_ocp_rows_through_the_bcq_table(tmp_path):
    """The drafter's RTN weights share the process-global kMag: folded scale byte = clamp(wref - e8m0, 0, 15) must hit
    rows 0..15 and reproduce the plain MXFP4 value, whatever the learned rows 16..255 hold."""
    tables, _ = make_artifact(tmp_path, {"layers.0.qkvr.weight": (216, K)})
    m = serving(tmp_path)
    m._ready(FakeTarget())
    torch.manual_seed(11)
    w = torch.randn(256, K, dtype=torch.bfloat16) * 0.05
    p = torch.nn.Parameter(w.clone(), requires_grad=False)
    m.register(p, name="draft.qkv_proj.weight")                    # not in the artifact: RTN
    x = torch.randn(4, K, dtype=torch.bfloat16)
    packed, scale, wref = m.quantize_mxfp4(w)
    ocp_row_values = base.ref_dequant(packed, scale)
    # the fold may clip blocks > 15 binades below the row max (same as prod); this weight has none
    assert int((wref[None, :].int() - scale.int()).max()) <= 15
    want = (x.float() @ ocp_row_values.to(torch.bfloat16).float().T).to(torch.bfloat16)
    assert torch.equal(m.mxfp4_dense_linear(x, p), want)


def test_psw_layout_matches_the_kernel_loaders_own_packers(tmp_path):
    """The loader's copies of permute_w / psw_pack_w are byte-identical to radiance_mxfp4's (skipped without it)."""
    R = pytest.importorskip("radiance_mxfp4")
    make_artifact(tmp_path, {"layers.0.qkvr.weight": (256, K)})
    m = serving(tmp_path)
    packed = torch.randint(0, 256, (256, K // 2), dtype=torch.uint8)
    assert torch.equal(m.psw_layout(packed), R.psw_pack_w(R.permute_w(packed, 256, K), 2))
