"""hq4 on pre-reduced node rows with a MATRIX-DOMAIN error-feedback residual.

History (2026-08-23): the first design carried EF in FACTOR coordinates. Both
a Review review and an independent simulation showed that is WRONG for this
algebra -- the owner applies the node row as the bilinear product b @ a, each
window's factors are a fresh SVD basis, and a carried factor residual lands
in an unrelated basis and becomes noise (worse than no EF, 20/20 seeds).

The corrected design (jury-agreed, Review spec, verified by simulation):
    G      = b a + B_e A_e           (this window's mean + carried residual)
    ship   = Quant(SVD_r(G))
    E_next = G - b_q a_q             (stored factored at rank k=2r: exact
                                      for the quantiser; rank(BA-BqAq)<=2r)
Measured on ReLoRA-shaped deltas at production dims: bf16 0.2675,
hq4 no-EF 0.2773, hq4 + this 0.2693 relative matrix error.
"""

import torch

from mesh.model.federated_relora_controller import NodePrereduceEFStore

r, d_in, inter = 16, 384, 2304


def _pairs(scale=1.0, k=2 * r):
    g = torch.Generator().manual_seed(0)
    return [
        (torch.randn(inter, k, generator=g) * scale, torch.randn(k, d_in, generator=g) * scale),
        (torch.randn(d_in, k, generator=g) * scale, torch.randn(k, inter, generator=g) * scale),
    ]


def _l2(pairs):
    return sum(float((b.float() @ a.float()).norm()) ** 2 for b, a in pairs) ** 0.5


# ----------------------------------------------------------------- store ----

def test_residual_for_is_none_until_a_cycle_closes():
    """FAIL-SAFE: hq4 engages only after ship -> consume -> carry-forward.
    A miswired hook degrades to all-bf16, never to uncompensated hq4."""
    st = NodePrereduceEFStore()
    assert st.residual_for("k", 0) is None
    st.stage("k", 0, "a", _pairs()); st.commit("k", 0, "a", next_base_version=1)
    assert st.residual_for("k", 0) is None, "old base not re-read"
    assert st.residual_for("k", 1) is not None, "carried to the NEW base"


def test_commit_only_on_consume_not_on_stage():
    st = NodePrereduceEFStore()
    st.stage("k", 0, "idem-1", _pairs())
    assert st.residual_for("k", 0) is None, "stage must not promote"
    assert st.commit("k", 0, "idem-1")
    assert abs(_l2(st.residual_for("k", 0)) - _l2(_pairs())) < 1e-3


def test_delivery_failure_keeps_active_discards_candidate():
    st = NodePrereduceEFStore()
    st.stage("k", 0, "a", _pairs(1.0)); st.commit("k", 0, "a")
    st.stage("k", 0, "b", _pairs(5.0))
    st.discard_pending("k", 0)                      # WAN failed
    assert abs(_l2(st.residual_for("k", 0)) - _l2(_pairs(1.0))) < 1e-3, "old active survives"
    assert not st.commit("k", 0, "b")


def test_commit_for_a_different_identity_does_not_promote():
    st = NodePrereduceEFStore()
    st.stage("k", 0, "x", _pairs())
    assert not st.commit("k", 0, "y")
    assert st.residual_for("k", 0) is None


def test_residual_is_keyed_by_base_version():
    st = NodePrereduceEFStore()
    st.stage("k", 3, "a", _pairs()); st.commit("k", 3, "a")
    assert st.residual_for("k", 4) is None
    assert st.residual_for("k", 3) is not None


def test_state_dict_round_trip_persists_active_only_schema2():
    st = NodePrereduceEFStore()
    st.stage("k", 0, "a", _pairs()); st.commit("k", 0, "a")
    st.stage("k", 0, "b", _pairs())                # pending, must NOT persist
    sd = st.state_dict(); assert sd["schema"] == 2
    st2 = NodePrereduceEFStore(); st2.load_state_dict(sd)
    assert abs(_l2(st2.residual_for("k", 0)) - _l2(_pairs())) < 1e-3
    assert not st2.commit("k", 0, "b")


def test_schema1_factor_space_residuals_are_discarded_on_load():
    """A checkpoint from the WRONG (factor-space) design must not be applied."""
    st = NodePrereduceEFStore()
    st.load_state_dict({"active": {"k@0": torch.ones(10)}})  # schema 1 shape
    assert st.residual_for("k", 0) is None


def test_gc_bounds_memory_but_keeps_in_lag_versions():
    st = NodePrereduceEFStore()
    for v in range(10):
        st.stage("k", v, f"i{v}", _pairs()); st.commit("k", v, f"i{v}")
    assert st.gc({"k": 9}, keep_lag=4) == 5
    assert st.residual_for("k", 5) is not None
    assert st.residual_for("k", 4) is None


def test_node_ef_defaults_on_matrix_domain():
    from pathlib import Path
    src = Path("mesh/model/federated_relora_controller.py").read_text()
    assert 'os.environ.get("MESH_FEDERATED_RELORA_PREREDUCE_EF", "1") == "1"' in src
    psrc = Path("mesh/runtime/federated_relora_prereduce.py").read_text()
    assert "error_feedback=None,  # factor-space EF is WRONG here" in psrc
    assert "residual_rank=" in src and "2 * int(runtime.rank)" in src


# ----------------------------------------------------------------- math -----

def _q(x, bits=4):
    s = x.abs().max().clamp_min(1e-8) / (2 ** (bits - 1) - 1)
    return (x / s).round().clamp(-(2 ** (bits - 1)), 2 ** (bits - 1) - 1) * s


def _factor(M, rr):
    U, S, Vh = torch.linalg.svd(M, full_matrices=False)
    s = S[:rr].sqrt()
    return U[:, :rr] * s, s[:, None] * Vh[:rr]


def test_quantiser_error_of_rank_r_product_has_rank_at_most_2r():
    """The algebraic fact that makes k=2r EXACT for the quantiser."""
    b, a = _factor(torch.randn(inter, r) @ torch.randn(r, d_in), r)
    S = torch.linalg.svdvals(b @ a - _q(b) @ _q(a))
    assert float(S[: 2 * r].pow(2).sum() / S.pow(2).sum()) > 1 - 1e-6
    assert float(S[2 * r] / S[0]) < 1e-4


def test_matrix_domain_ef_beats_factor_ef_and_no_ef_on_relora_deltas():
    """THE GATE (Review spec): err_I1 <= err_bf16 + 0.02, err_I1 < err_factorEF,
    on the owner-applied b@a product with ReLoRA-shaped correlated deltas."""
    def run(kind, seeds=6, T=8, lr=0.02):
        errs = []
        for seed in range(seeds):
            g = torch.Generator().manual_seed(seed)
            B = torch.randn(inter, r, generator=g) * 0.1; A = torch.randn(r, d_in, generator=g) * 0.1
            gB = torch.randn(inter, r, generator=g); gA = torch.randn(r, d_in, generator=g)
            true = torch.zeros(inter, d_in); acc = torch.zeros(inter, d_in)
            Eb = torch.zeros(inter, 0); Ea = torch.zeros(0, d_in)
            efb = torch.zeros(inter, r); efa = torch.zeros(r, d_in)
            for _ in range(T):
                gB = 0.9 * gB + 0.1 * torch.randn(inter, r, generator=g)
                gA = 0.9 * gA + 0.1 * torch.randn(r, d_in, generator=g)
                Bn, An = B - lr * gB, A - lr * gA
                dM = Bn @ An - B @ A; B, A = Bn, An; true += dM
                b, a = _factor(dM, r)
                if kind == "bf16":
                    acc += b @ a
                elif kind == "hq4_noEF":
                    acc += _q(b) @ _q(a)
                elif kind == "factorEF":
                    cb, ca = _q(b + efb), _q(a + efa); efb = (b + efb) - cb; efa = (a + efa) - ca
                    acc += cb @ ca
                elif kind == "I1":
                    Gb = torch.cat([b, Eb], 1); Ga = torch.cat([a, Ea], 0)
                    bs, as_ = _factor(Gb @ Ga, r); sh = _q(bs) @ _q(as_)
                    Eb, Ea = _factor(Gb @ Ga - sh, 2 * r); acc += sh
            errs.append(((true - acc).norm() / true.norm()).item())
        return sum(errs) / len(errs)
    e_bf16, e_no, e_f, e_i1 = run("bf16"), run("hq4_noEF"), run("factorEF"), run("I1")
    assert e_i1 <= e_bf16 + 0.02, f"I1 {e_i1:.4f} vs bf16 {e_bf16:.4f}"
    assert e_i1 < e_no, f"I1 {e_i1:.4f} must beat uncompensated {e_no:.4f}"
    assert e_i1 < e_f, f"I1 {e_i1:.4f} must beat factor-EF {e_f:.4f}"


def test_hq4_row_is_roughly_4x_smaller_than_bf16_at_production_width():
    from mesh.runtime.federated_relora_evidence import (
        ExpertStateKey, encode_federated_head_evidence,
    )
    Wp = 2 * r * (d_in + inter)
    row = torch.randn(Wp, generator=torch.Generator().manual_seed(1))
    kw = dict(run_id="r", membership_epoch=0, key=ExpertStateKey(0, 0), composer_id=0,
              base_version=0, snapshot_sequence=1, source_step=1, assignment_count=1,
              total_assignment_count=1, rotation_seed=7, semantics="delta_prereduced",
              participants=(0, 1), participant_sequences=(1, 1), participant_counts=(1, 1),
              participant_anchor_sequences=(0, 0))
    hq4 = encode_federated_head_evidence(row, codec="hq4", block_size=256, error_feedback=None, **kw).artifact.wire_bytes
    bf16 = encode_federated_head_evidence(row, codec="bf16", block_size=1, error_feedback=None, **kw).artifact.wire_bytes
    assert bf16 / hq4 > 3.5, f"bf16 {bf16} / hq4 {hq4}"


# ------------------------------------------------- identity (P0 #2) ------


def test_commit_requires_the_shipped_participant_signature():
    """Review review 2, P0 #2: a fold whose contribution_sequences do NOT
    carry this row's exact participant->sequence pairs must not promote it.
    The owner's own flat row satisfies 'any local seq >= 0' -- identity
    matching is what prevents promoting a row the owner never applied."""
    st = NodePrereduceEFStore()
    st.stage("k", 5, "row-A", _pairs(), signature={1: 100, 2: 101, 3: 102})
    # fold consumed only the owner's flat row (composer 0): no signature match
    assert not st.commit("k", 5, consumed={0: 999})
    assert st.residual_for("k", 5) is None, "must NOT promote on a non-match"
    # fold consumed this node row's exact participants at the shipped seqs
    assert st.commit("k", 5, consumed={1: 100, 2: 101, 3: 102}, next_base_version=6)
    assert st.residual_for("k", 6) is not None


def test_commit_rejects_a_partial_participant_match():
    """A DIFFERENT node row at the same base (some participants overlap, seqs
    differ) must not promote this candidate."""
    st = NodePrereduceEFStore()
    st.stage("k", 5, "row-A", _pairs(), signature={1: 100, 2: 101})
    assert not st.commit("k", 5, consumed={1: 100, 2: 999})   # seq mismatch on 2
    assert not st.commit("k", 5, consumed={1: 100})           # missing 2
    assert st.residual_for("k", 5) is None


def test_matrix_ef_still_helps_under_fold_varying_owner_weights():
    """Review review 2, P1 #7: the owner weights the node row by
    participant_count/total, which varies on straggler folds. EF is carried
    unweighted so it does not EXACTLY telescope, but it must still beat
    no-EF and stay within the gate (bf16 + 0.02). If a future change makes
    EF worse than no-EF under varying weights, default it OFF."""
    r, d_in, inter = 16, 384, 2304

    def _q(x, bits=4):
        s = x.abs().max().clamp_min(1e-8) / (2 ** (bits - 1) - 1)
        return (x / s).round().clamp(-(2 ** (bits - 1)), 2 ** (bits - 1) - 1) * s

    def _factor(M, rr):
        U, S, Vh = torch.linalg.svd(M, full_matrices=False)
        s = S[:rr].sqrt()
        return U[:, :rr] * s, s[:, None] * Vh[:rr]

    def run(kind, seeds=6, T=10, lr=0.02):
        errs = []
        for seed in range(seeds):
            g = torch.Generator().manual_seed(seed)
            B = torch.randn(inter, r, generator=g) * 0.1; A = torch.randn(r, d_in, generator=g) * 0.1
            gB = torch.randn(inter, r, generator=g); gA = torch.randn(r, d_in, generator=g)
            true = torch.zeros(inter, d_in); acc = torch.zeros(inter, d_in)
            Eb = torch.zeros(inter, 0); Ea = torch.zeros(0, d_in)
            for t in range(T):
                w = 8.0 / (8 * [4, 3, 2][t % 3])
                gB = 0.9 * gB + 0.1 * torch.randn(inter, r, generator=g)
                gA = 0.9 * gA + 0.1 * torch.randn(r, d_in, generator=g)
                Bn, An = B - lr * gB, A - lr * gA; dM = Bn @ An - B @ A; B, A = Bn, An
                true += w * dM
                b, a = _factor(dM, r)
                if kind == "bf16":
                    acc += w * (b @ a)
                elif kind == "noEF":
                    acc += w * (_q(b) @ _q(a))
                elif kind == "I1":
                    Gb = torch.cat([b, Eb], 1); Ga = torch.cat([a, Ea], 0)
                    bs, as_ = _factor(Gb @ Ga, r); sh = _q(bs) @ _q(as_)
                    Eb, Ea = _factor(Gb @ Ga - sh, 2 * r); acc += w * sh
            errs.append(((true - acc).norm() / true.norm()).item())
        return sum(errs) / len(errs)

    e_bf, e_no, e_i1 = run("bf16"), run("noEF"), run("I1")
    assert e_i1 < e_no, f"I1 {e_i1:.4f} must beat no-EF {e_no:.4f} even under varying weights"
    assert e_i1 <= e_bf + 0.02, f"I1 {e_i1:.4f} outside gate vs bf16 {e_bf:.4f}"
