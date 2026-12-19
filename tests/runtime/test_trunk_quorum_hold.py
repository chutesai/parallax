"""The trunk home's owner quorum at 1,024 learners, and the sealed ``quorum_hold_s`` (unpublished engineering notes 1).

Measured (an unpublished measurement, six runs of 1,024 learners): every fragment round that got no update
was a NOOP with reason ``quorum``: about 1,025 learner offers were admitted, the round reached its hard
close without an owner offer, and the home discarded every one of them. The owners' offers for those
rounds arrived after the close. The rounds without an owner offer were always those of the LOWEST
fragment ids, because the step-clocked sweep sends fragment ``idx`` on step ``H - idx``: fragment 0 is the
last of a sweep, 240 s of nominal step time into a round of 312 to 330 s, and every second a sweep step
takes beyond its nominal 10 s moves it later.

  1. The sweep and the real round clock, as a model of 24 fragments, 2 owners and 1,024 learners: with
     owner steps of 10.5 s every fragment round has its owner offer; with 13.5 s the first round of the
     lowest fragments closes without one.
  2. The real home, 1,024 learners and one owner on one fragment: the owner's offer 20 s after the hard
     close. Key absent: a quorum NOOP, 1,023 admitted offers discarded, and again in the next round (the
     home's ``noop_streak`` alarm). Key sealed: the round is held, closes as an UPDATE with every offer
     when the owner's arrives, and the next round is anchored there.
  3. Sealed, no owner at all: the hold runs out and the round closes as the same quorum NOOP; there is
     never an update without an owner offer.
  4. Sealed, cohort not met: nothing is held.
  5. Sealed, owner in time: the records are the records of a home without the key, digest for digest.
  6. Key absent: no new config key, no new environment variable, no new profile pin.
"""
from __future__ import annotations

from dataclasses import replace as dc_replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from mesh.control import scale_profile as SP, trunk_authority as TA
from mesh.participant.backends.synthetic.layout import load_layouts_from_genesis, write_synthetic_genesis
from mesh.participant.backends.synthetic.learner import sweep_due_fragments
from mesh.participant.backends.synthetic.payloads import build_trunk_offer
from mesh.runtime.canonical_root import Bounds, Member
from mesh.runtime.trunk_syncer import successor
from mesh.runtime.trunk_syncer.admission import RoundClock, ThroughputClass
from mesh.runtime.trunk_syncer.merge import SyncerConfig
from mesh.runtime.trunk_syncer.syncer import (
    ACCEPTED,
    FragmentSyncState,
    KIND_NOOP,
    KIND_UPDATE,
    REASON_QUORUM,
    SyncerLoopConfig,
    TrunkSyncer,
)
from mesh.runtime.trunk_syncer.wire import cid_of
from ops.a1 import genesis_manifest as gm

HOLD_ENV = "MESH_TRUNK_QUORUM_HOLD_S"
OWNER = 1
STEP_S = 10.0


# ---------------------------------------------------------------------------------------------------
# 1. model: the step-clocked sweep against the real round clock
# ---------------------------------------------------------------------------------------------------

def _sweep_model(owner_step_wall_s: float, *, hold_s: float = 0.0, duration_s: float = 660.0,
                 owner_start_after_home_s: float = 40.0, learners: int = 1024):
    """24 fragments, one round clock each with the sealed home profile's values. Owners and learners run
    the simulator's sweep (``sweep_due_fragments``): one fragment per step. A learner's step takes its
    nominal 10 s; an owner's takes ``owner_step_wall_s`` (its blocking calls to a loaded relay are inside
    its step) while it REPORTS the nominal 10 s, as the simulator's owner does. The deadline roster is the
    owners (two-tier mode). A round that closes without an owner offer is a quorum NOOP. Returns
    ``{fragment: [kind of each closed round]}`` and the offers discarded by NOOPs."""
    pins = successor.pins("home", profile="eight-bee-successor-v4")
    H = int(pins["MESH_TRUNK_H"])
    margin = float(str(pins["MESH_TRUNK_CLOSE_BUDGET"]).split("+")[1])
    frag_ids = list(range(24))
    now = [0.0]
    clocks = {p: RoundClock(H=H, tau=float(pins["MESH_TRUNK_TAU"]), quorum_owners=1, min_cohort=3,
                            grace_gamma=float(pins["MESH_TRUNK_GRACE_GAMMA"]), close_budget="period",
                            close_margin_s=margin, anchored_due=True,
                            step_s_init=float(pins["MESH_TRUNK_STEP_S_INIT"]), clock=lambda: now[0])
              for p in frag_ids}
    version = {p: 0 for p in frag_ids}
    for p in frag_ids:
        clocks[p].open(0, 0.0)
    # events: (time, node, is_owner, step) for every step of every node inside the run
    events = []
    for o in (1, 2):
        k = 1
        while owner_start_after_home_s + k * owner_step_wall_s < duration_s:
            events.append((owner_start_after_home_s + k * owner_step_wall_s, o, True, k))
            k += 1
    for i in range(learners):
        start = 5.0 + 55.0 * i / learners          # the join ramp of a rung
        k = 1
        while start + k * STEP_S < duration_s:
            events.append((start + k * STEP_S, 1000 + i, False, k))
            k += 1
    events.sort()
    sent: dict[tuple[int, int], int] = {}          # (node, fragment) -> version last offered to
    kinds: dict[int, list[str]] = {p: [] for p in frag_ids}
    discarded = 0
    held_since: dict[int, float] = {}
    ei = 0
    t = 0.0
    while t < duration_s:
        t += 1.0
        now[0] = t
        while ei < len(events) and events[ei][0] <= t:
            _when, node, is_owner, step = events[ei]
            ei += 1
            for p in sweep_due_fragments(step, frag_ids, H):
                if sent.get((node, p)) == version[p]:
                    continue
                sent[(node, p)] = version[p]
                clocks[p].note_report(node, STEP_S, t)
                clocks[p].note_sent(node, t)
                clocks[p].note_admitted(owner=is_owner, in_cohort=True, now=t)
        for p in frag_ids:
            c = clocks[p]
            decision = c.poll(t, live={1: STEP_S, 2: STEP_S})
            if decision is None:
                continue
            if c.owners < 1 and c.cohort >= 3 and hold_s > 0.0 and decision.reason != "early":
                held_since.setdefault(p, t)
                if t - held_since[p] < hold_s:
                    continue
            held_since.pop(p, None)
            if c.owners >= 1:
                kinds[p].append(KIND_UPDATE)
            else:
                kinds[p].append(KIND_NOOP)
                discarded += c.cohort
            c.close(decision, t, sync_s=3.0)
            version[p] += 1
            c.open(version[p], t)
    return kinds, discarded


def test_model_owner_steps_near_nominal_serve_every_fragment_round():
    kinds, discarded = _sweep_model(10.5)
    assert all(KIND_NOOP not in ks and ks for ks in kinds.values()), kinds
    assert discarded == 0


def test_model_slow_owner_steps_lose_the_first_round_of_the_lowest_fragments():
    """13.5 s per owner step: the offers of the lowest fragment ids, the last of the sweep, miss the close
    of their round; every learner offer admitted to those rounds is discarded."""
    kinds, discarded = _sweep_model(13.5)
    lost = sorted(p for p, ks in kinds.items() if ks and ks[0] == KIND_NOOP)
    assert lost, kinds
    assert lost == list(range(len(lost))), lost                     # a prefix: fragments 0, 1, 2, ...
    assert all(KIND_NOOP not in kinds[p] for p in range(12, 24)), kinds
    assert discarded >= 1000 * len(lost)


def test_model_hold_turns_every_late_owner_round_into_an_update():
    kinds, discarded = _sweep_model(13.5, hold_s=120.0)
    assert all(ks and set(ks) == {KIND_UPDATE} for ks in kinds.values()), kinds
    assert discarded == 0


# ---------------------------------------------------------------------------------------------------
# 2..5. the real home
# ---------------------------------------------------------------------------------------------------

class _Transport:
    def __init__(self, records):
        self.blobs: dict[str, bytes] = {}
        self._records = records

    def lease(self, fragment_ids, *, genesis=None, token=None):
        return 1

    def pull_envelopes(self, fragment_ids, since_seq, *, max_envelopes=0, max_bytes=0):
        return []

    def fetch_blob(self, cid: str) -> bytes:
        return self.blobs[cid]

    def publish(self, rec, blob):
        self._records.append(rec)

    def put_checkpoint(self, ckpt, payloads):
        pass

    def retain_until(self, fragment_id, version):
        pass


def _loop_cfg(env_extra: dict[str, str]) -> SyncerLoopConfig:
    """The sealed home profile's loop configuration plus the scale switches of the 1,024 rungs, read
    from the environment the way a home reads it. ``env_extra`` carries the key under test: a home
    that does not know the variable ignores it, so the same test runs on the code before the change."""
    env = {str(k): str(v) for k, v in successor.pins("home", profile="eight-bee-successor-v4").items()}
    env.update(TA.sealed_scale_env({"legacy_trunk_home": dict(SP.TRUNK_SCALE_FLAGS_SCALE_1K_V1)}))
    env.update(env_extra)
    cfg = SyncerLoopConfig.from_env(env)
    # two-tier mode (learners never extend a deadline), no small fleet cohort, a fragment alone on its home
    return dc_replace(cfg, learners_non_quorum=True, small_fleet_cohort=False, live_seed_roster=False,
                      close_gap_factor=0.0, absolute_every=16)


def _home(tmp_path: Path, *, n: int, env_extra: dict[str, str] | None = None):
    gen_dir = tmp_path / "gen"
    write_synthetic_genesis(gen_dir, shape_id="fine3_p2_e8_k2_d128_cpu", run_id="a" * 32, run_epoch=0,
                            n_fragments=24, H=24, router_family=True, seed=777)
    layouts, _digs, _man = load_layouts_from_genesis(gen_dir)
    fid = next(f for f, lay in sorted(layouts.items()) if "rda" in lay.classes and "avg" in lay.classes)
    manifest = gm.load_manifest(gen_dir)
    views = gm.class_views_of(manifest, fid, block_size=4096, value_bits=4)
    st0 = FragmentSyncState.genesis(fid, gm.load_pub(manifest, fid, verify=True), classes=sorted(views),
                                    digest=gm.manifest_digests(manifest)[fid], views=views)
    roster = {nid: Member(incarnation=1, weight=1.0, owner=(nid == OWNER)) for nid in range(1, n + 1)}
    tp = {nid: ThroughputClass(max_tokens_per_step=16384, nominal_tokens_per_step=8192) for nid in range(1, n + 1)}
    pins = dict(successor.pins("home", profile="eight-bee-successor-v4"))
    records: list = []
    tr = _Transport(records)
    now_ref = [1000.0]
    alarms: list[str] = []
    syncer = TrunkSyncer(transport=tr, states={fid: st0}, roster=roster, throughput=tp,
                         bounds=Bounds("quorum-hold-test", min_quorum_owners=1), run_epoch=0,
                         loop_cfg=_loop_cfg(env_extra or {}), cfg=SyncerConfig.from_env(pins), views={fid: views},
                         clock=lambda: now_ref[0])
    syncer._alarm = lambda text, _orig=syncer._alarm: (alarms.append(str(text)), _orig(text))[1]
    syncer.start(now=now_ref[0])
    for nid in range(1, n + 1):
        syncer._live[nid] = (STEP_S, now_ref[0])
    return SimpleNamespace(syncer=syncer, tr=tr, records=records, now=now_ref, fid=fid, lay=layouts[fid],
                           alarms=alarms, n=n)


def _offer(h, nid: int, step: int, base: tuple[int, str] | None = None) -> str:
    """One offer built on ``base`` (version, digest); default: the fragment's current version."""
    syncer = h.syncer
    st = syncer.state(h.fid)
    version, digest = base if base is not None else (int(st.version), str(st.digest))
    built = build_trunk_offer(seed=777, participant_id=f"{nid:064x}", node_id=nid, incarnation=1, step=step,
                              layout=h.lay, run_epoch=0, term=syncer.term, version=version,
                              base_digest=digest, steps_in_window=24, tokens_in_window=24 * 8192,
                              density=0.125, debt_density_ratio=0.25, step_s=STEP_S, is_owner=(nid == OWNER))
    for (_c, _k), raw in built.packets.items():
        if raw:
            h.tr.blobs[cid_of(raw)] = raw
    return syncer.intake(built.envelope, built.packets, now=h.now[0])


def _tick_until(h, t_end: float, step_s: float = 5.0) -> list:
    out = []
    while h.now[0] < t_end:
        h.now[0] = min(t_end, h.now[0] + step_s)
        out.extend(h.syncer.tick(now=h.now[0]))
    return out


def _round_with_late_owner(h, round_index: int, owner_late_by_s: float | None):
    """One round of the fragment: every learner offers 60 s after the round opened; the clock runs to
    the hard close; the owner offers ``owner_late_by_s`` after it (None: never). Returns the records
    committed up to the hard close, the hard close time, and the records committed from then until
    150 s after it."""
    syncer, fid = h.syncer, h.fid
    opened = float(syncer._clocks[fid].opened_at)
    base = (int(syncer.state(fid).version), str(syncer.state(fid).digest))   # what the owner trained on
    h.now[0] = opened + 60.0
    for nid in range(2, h.n + 1):
        assert _offer(h, nid, 24 * (round_index + 1)) == "admitted"
    hard = opened + float(syncer._clocks[fid].hard_close_s(syncer._deadline_roster(fid, h.now[0])))
    before = _tick_until(h, hard - 1.0)
    at_close = _tick_until(h, hard + 1.0, step_s=1.0)
    after = []
    if owner_late_by_s is not None:
        after.extend(_tick_until(h, hard + owner_late_by_s, step_s=1.0))
        disp = _offer(h, OWNER, 24 * (round_index + 1), base=base)
        after.extend(_tick_until(h, hard + owner_late_by_s + 2.0, step_s=1.0))
    else:
        disp = None
    after.extend(_tick_until(h, hard + 150.0))
    return SimpleNamespace(before=before, at_close=at_close, after=after, hard=hard, owner_disposition=disp)


def _accepted(rec) -> set[int]:
    return {int(c.node_id) for c in rec.contributors if c.disposition == ACCEPTED}


def test_1024_learners_owner_20s_late_key_absent_two_quorum_noops_and_the_alarm(tmp_path: Path):
    """What the 1,024 rungs measured, on the real home: this is the behaviour of the base commit and it
    is unchanged with the key absent."""
    h = _home(tmp_path, n=1024)
    for r in range(2):
        out = _round_with_late_owner(h, r, 20.0)
        assert out.before == []
        assert len(out.at_close) == 1, "the round closes at its hard close"
        rec = out.at_close[0]
        assert (rec.kind, rec.reason) == (KIND_NOOP, REASON_QUORUM)
        assert _accepted(rec) == set()
        refused = [c for c in rec.contributors if c.disposition != ACCEPTED]
        assert len(refused) == 1023, len(refused)                  # every learner's offer, discarded
        assert out.owner_disposition == "stale_version"            # the owner's work on that base is lost too
        assert out.after == []
    assert h.syncer.state(h.fid).version == 2
    assert any(a.startswith(f"noop_streak:f{h.fid}@v2:quorum") for a in h.alarms), h.alarms


def test_1024_learners_owner_20s_late_key_sealed_every_round_is_an_update(tmp_path: Path):
    """FAILS on the code before the change (the variable is ignored there: both rounds are quorum NOOPs)."""
    h = _home(tmp_path, n=1024, env_extra={HOLD_ENV: "120.0"})
    for r in range(2):
        out = _round_with_late_owner(h, r, 20.0)
        assert out.before == []
        assert out.at_close == [], [(x.kind, x.reason) for x in out.at_close]   # held, not closed as a NOOP
        assert out.owner_disposition == "admitted"
        assert len(out.after) == 1
        rec = out.after[0]
        assert rec.kind == KIND_UPDATE, (rec.kind, rec.reason)
        assert _accepted(rec) == set(range(1, 1025))                 # the owner and every learner
        # the round closed within two ticks of the owner's offer, not at the end of the hold
        assert int(rec.version) == r + 1
    assert h.syncer.state(h.fid).version == 2
    assert not [a for a in h.alarms if a.startswith("noop_streak")], h.alarms


def test_sealed_hold_runs_out_without_an_owner_and_no_update_is_ever_made_without_one(tmp_path: Path):
    h = _home(tmp_path, n=64, env_extra={HOLD_ENV: "120.0"})
    syncer, fid = h.syncer, h.fid
    opened = float(syncer._clocks[fid].opened_at)
    h.now[0] = opened + 60.0
    for nid in range(2, h.n + 1):
        assert _offer(h, nid, 24) == "admitted"
    hard = opened + float(syncer._clocks[fid].hard_close_s(syncer._deadline_roster(fid, h.now[0])))
    assert _tick_until(h, hard + 118.0, step_s=1.0) == []           # held for the whole sealed time
    recs = _tick_until(h, hard + 125.0, step_s=1.0)
    assert len(recs) == 1
    assert (recs[0].kind, recs[0].reason) == (KIND_NOOP, REASON_QUORUM)
    assert _accepted(recs[0]) == set()
    assert syncer.state(fid).version == 1


def test_sealed_hold_does_not_hold_a_round_whose_cohort_is_not_met(tmp_path: Path):
    h = _home(tmp_path, n=64, env_extra={HOLD_ENV: "120.0"})
    syncer, fid = h.syncer, h.fid
    opened = float(syncer._clocks[fid].opened_at)
    h.now[0] = opened + 60.0
    assert _offer(h, 2, 24) == "admitted"                           # one learner: below min_cohort 3
    hard = opened + float(syncer._clocks[fid].hard_close_s(syncer._deadline_roster(fid, h.now[0])))
    assert _tick_until(h, hard - 1.0) == []
    recs = _tick_until(h, hard + 2.0, step_s=1.0)
    assert len(recs) == 1 and recs[0].kind == KIND_NOOP


def test_owner_in_time_sealed_and_absent_commit_the_same_records(tmp_path: Path):
    digests = {}
    for label, extra in (("absent", {}), ("sealed", {HOLD_ENV: "120.0"})):
        h = _home(tmp_path / label, n=48, env_extra=extra)
        syncer, fid = h.syncer, h.fid
        rows = []
        for r in range(3):
            opened = float(syncer._clocks[fid].opened_at)
            h.now[0] = opened + 60.0
            for nid in range(1, h.n + 1):
                assert _offer(h, nid, 24 * (r + 1)) == "admitted"
            recs = []
            while not recs and h.now[0] < opened + 400.0:
                recs = _tick_until(h, h.now[0] + 5.0)
            assert len(recs) == 1 and recs[0].kind == KIND_UPDATE
            rows.append((int(recs[0].version), str(recs[0].digest), str(recs[0].blob_cid),
                         round(h.now[0] - opened, 3)))
        digests[label] = rows
    assert digests["absent"] == digests["sealed"]


# ---------------------------------------------------------------------------------------------------
# 6. the key: absent means absent
# ---------------------------------------------------------------------------------------------------

def test_key_absent_changes_no_config_no_environment_and_no_profile_pin():
    pins = successor.pins("home", profile="eight-bee-successor-v4")
    assert HOLD_ENV not in pins
    cfg = SyncerLoopConfig.from_env({str(k): str(v) for k, v in pins.items()})
    assert float(getattr(cfg, "quorum_hold_s")) == 0.0
    assert "quorum_hold_s" not in cfg.to_dict()
    for name in ("scale_1k_v1", "scale_1k_v2", "scale_1k_v2_w2", "scale_1k_v2_w2_hs"):
        lth = SP.selected_blocks(SP.derive(name, 1024))["legacy_trunk_home"]
        assert "quorum_hold_s" not in lth
        assert HOLD_ENV not in TA.sealed_scale_env({"legacy_trunk_home": lth})


def test_sealed_key_reaches_the_home_and_a_wrong_environment_is_refused():
    for base in ("scale_1k_v2", "scale_1k_v2_w2", "scale_1k_v2_w2_hs"):
        want = SP.selected_blocks(SP.derive(base, 1024))
        got = SP.selected_blocks(SP.derive(base + "_qh", 1024))
        assert got["legacy_trunk_home"].pop("quorum_hold_s") == "120.0"
        assert got == want                                           # every other value is the base profile's
        b, q = SP.derive(base, 1024), SP.derive(base + "_qh", 1024)
        assert {k: v for k, v in q.items() if k != "name"} == {k: v for k, v in b.items() if k != "name"}
    lth = SP.selected_blocks(SP.derive("scale_1k_v2_qh", 1024))["legacy_trunk_home"]
    env = TA.sealed_scale_env({"legacy_trunk_home": lth})
    assert float(env[HOLD_ENV]) == 120.0
    assert SyncerLoopConfig.from_env(env).quorum_hold_s == 120.0
    assert TA.verify_env_against_sealed_policy({"legacy_trunk_home": lth}, env) == []
    wrong = dict(env, **{HOLD_ENV: "30.0"})
    assert any(HOLD_ENV in m for m in TA.verify_env_against_sealed_policy({"legacy_trunk_home": lth}, wrong))
    missing = {k: v for k, v in env.items() if k != HOLD_ENV}
    assert any(HOLD_ENV in m for m in TA.verify_env_against_sealed_policy({"legacy_trunk_home": lth}, missing))
    for bad in (-1.0, 601.0, float("inf")):
        with pytest.raises(ValueError):
            dc_replace(SyncerLoopConfig(), quorum_hold_s=bad)
