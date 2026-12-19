"""B18 authority-latched LR epochs: the fleet-agreed transition latch.

Review final review B18 (the b018 merge blocker): per-box grant clocks
can straddle a x0.7 LR step-down by ~a grant window per box, so the
authority — the single writer holding the true global cursor — latches
each configured token threshold as (epoch, effective_step) with the
effective step minted PAST every box's reported position. These tests
pin the authority half: latch-on-grant, durable-before-echo, restart
durability, idempotent-replay latching (the crash window), schedule-
identity refusals, and the client's feature-absent fallback surface.
The 20-client fleet-identity simulation lives in
tests/test_lr_schedule_tokens.py (it needs the trainer's schedule).
"""

import json

import pytest

from mesh.data.dynamic_shards import DynamicShardSampler
from mesh.data.shard_authority import GrantAuthority, serve_authority


@pytest.fixture(autouse=True)
def _incarnation_env(monkeypatch):
    monkeypatch.setenv("MESH_DATA_INCARNATION", "424242")
    monkeypatch.delenv("MESH_SHARD_ADOPT_LINEAGE", raising=False)


def _authority(tmp_path, **overrides):
    values = dict(
        state_path=tmp_path / "state.json",
        n_samples=200 * 16,
        shard_samples=16,  # * seq_len 32 = 512 tokens per granted shard
        seq_len=32,
        lr_thresholds=(1_024, 2_048),
        lr_epoch_horizon_steps=100,
    )
    values.update(overrides)
    return GrantAuthority(**values)


def _grant(auth, box, seq, step=-1):
    return auth.grant(
        box, seq, n_samples=200 * 16, shard_samples=16,
        completed_step=step,
    )


def test_latch_fires_at_threshold_with_max_step_plus_horizon(tmp_path):
    auth = _authority(tmp_path)
    _grant(auth, 0, 0, step=50)  # cursor 1 = 512 tokens: below
    state = auth.lr_state()
    assert state == {
        "lr_feature_version": 1,
        "lr_thresholds": [1_024, 2_048],
        "lr_epoch": 0,
        "lr_epoch_steps": [],
        "lr_epoch_token_boundaries": [],
    }
    # Grant 2 = 1024 tokens: FIRST threshold crosses; the reporting box
    # raises the fleet max to 90 in the same request, so the effective
    # step is 90 + horizon(100).
    _grant(auth, 1, 0, step=90)
    state = auth.lr_state()
    assert state["lr_epoch"] == 1
    assert state["lr_epoch_steps"] == [190]
    # Grant 3 = 1536 tokens: nothing new latches; a LOWER reported step
    # never rewinds the fleet max.
    _grant(auth, 0, 1, step=70)
    assert auth.lr_state()["lr_epoch"] == 1
    # Grant 4 = 2048 tokens: second threshold; max step grew to 120.
    _grant(auth, 1, 1, step=120)
    state = auth.lr_state()
    assert state["lr_epoch"] == 2
    assert state["lr_epoch_steps"] == [190, 220]


def test_latch_is_durable_before_first_echo(tmp_path):
    """The latch persists to the state file inside the same grant() call
    that mints it — a crash after the response can never re-derive a
    different effective step."""
    auth = _authority(tmp_path)
    for seq in range(2):
        _grant(auth, 0, seq, step=10)
    _grant(auth, 0, 2, step=10)  # crossing grant
    persisted = json.loads(auth.state_path.read_text())
    assert persisted["lr_epoch_steps"] == [110]
    assert persisted["lr_thresholds"] == [1_024, 2_048]
    assert persisted["lr_max_step"] == 10


def test_latch_survives_restart_bitwise(tmp_path):
    auth = _authority(tmp_path)
    for seq in range(8):
        _grant(auth, 0, seq, step=33)
    latched = auth.lr_state()
    assert latched["lr_epoch"] == 2
    reborn = _authority(tmp_path)
    assert reborn.lr_state() == latched
    assert reborn.lr_max_step == 33


def test_crash_between_grant_and_latch_latches_on_replayed_grant(
    tmp_path,
):
    """Crash window: the grant append is durable but the latch persist
    never ran (simulated by rebuilding from the grant LOG with a stale
    snapshot). The replayed cursor sits past the threshold; the next
    grant — an idempotent REPLAY included — latches before answering."""
    auth = _authority(tmp_path)
    _grant(auth, 0, 0, step=40)
    auth._persist()  # snapshot BEFORE the crossing
    snapshot_bytes = auth.state_path.read_bytes()
    _grant(auth, 0, 1, step=40)
    _grant(auth, 0, 2, step=40)  # crossing latched + persisted...
    auth.state_path.write_bytes(snapshot_bytes)  # ...then "lost" (crash)
    reborn = _authority(tmp_path)
    assert reborn.lr_state()["lr_epoch"] == 0  # not latched yet
    # Idempotent replay of an OLD grant still latches (cursor already
    # crossed during log replay).
    replayed = _grant(reborn, 0, 1, step=55)
    assert replayed == auth.grants[(0, 0, 1)]
    state = reborn.lr_state()
    assert state["lr_epoch"] == 1
    assert state["lr_epoch_steps"] == [155]  # fresh max step + horizon


def test_threshold_change_with_latches_refuses_without_adopt(
    tmp_path, monkeypatch
):
    auth = _authority(tmp_path)
    for seq in range(3):
        _grant(auth, 0, seq, step=5)
    assert auth.lr_state()["lr_epoch"] == 1
    with pytest.raises(ValueError, match="lr_thresholds"):
        _authority(tmp_path, lr_thresholds=(9_999,))
    # Declared adoption drops the latches (they were minted for another
    # threshold list) and re-latches from fresh state.
    monkeypatch.setenv("MESH_SHARD_ADOPT_LINEAGE", "1")
    adopted = _authority(tmp_path, lr_thresholds=(9_999,))
    assert adopted.lr_state()["lr_epoch_steps"] == []


def test_thresholds_require_seq_len_and_positive_values(tmp_path):
    with pytest.raises(ValueError, match="seq_len"):
        _authority(tmp_path, seq_len=0)
    with pytest.raises(ValueError, match="positive"):
        _authority(tmp_path, lr_thresholds=(0, 1_024))
    with pytest.raises(ValueError, match="horizon"):
        _authority(tmp_path, lr_epoch_horizon_steps=0)


def test_unconfigured_authority_echoes_versioned_empty_fields(tmp_path):
    """Review r3 merge flip 3: a CURRENT-but-unconfigured authority is no
    longer indistinguishable from a pre-feature binary — it always
    echoes ``lr_thresholds`` (an authoritative EMPTY list) plus the
    feature-version stamp, so client mismatch refusal can engage."""
    auth = _authority(tmp_path, lr_thresholds=(), seq_len=0)
    expected = {
        "lr_feature_version": 1,
        "lr_thresholds": [],
        "lr_epoch": 0,
        "lr_epoch_steps": [],
        "lr_epoch_token_boundaries": [],
    }
    assert auth.lr_state() == expected
    _grant(auth, 0, 0, step=10)
    assert auth.lr_state() == expected
    assert auth.status()["lr_feature_version"] == 1


def _make_sampler(url, *, expected=(1_024, 2_048)):
    return DynamicShardSampler(
        assign_urls=[url], box_id=0,
        n_tokens=200 * 16 * 32 + 1, seq_len=32, base_seed=7,
        ranks_per_box=2, calls_per_window=4, batch_size=2,
        expected_lr_thresholds=expected,
        completed_step_source=lambda: 12,
    )


def test_client_lr_latch_none_until_feature_echoed(tmp_path):
    """Client surface for the trainer fallback: None while no authority
    ever echoed the feature (fields ABSENT — a pre-B18 binary,
    simulated by stripping the echo); live (possibly empty) once one
    did."""
    plain = _authority(tmp_path, lr_thresholds=(), seq_len=0)
    plain.lr_state = lambda: {}  # pre-feature binary: no fields at all
    server = serve_authority(plain, host="127.0.0.1", port=0)
    url = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        sampler = _make_sampler(url)
        assert sampler.lr_epoch_latch() is None
        sampler._fetch_grant(0)  # pre-B18 echo: fields absent
        assert sampler.lr_epoch_latch() is None
    finally:
        server.shutdown()
    lr_auth = _authority(
        tmp_path, state_path=tmp_path / "lr2.json"
    )
    server = serve_authority(lr_auth, host="127.0.0.1", port=0)
    url = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        sampler = _make_sampler(url)
        sampler._fetch_grant(0)
        assert sampler.lr_epoch_latch() == ()  # live, nothing crossed
        for seq in range(1, 8):
            sampler._fetch_grant(seq)
        pairs = sampler.lr_epoch_latch()
        assert pairs is not None and len(pairs) == 2
        assert [threshold for threshold, _step in pairs] == [1_024, 2_048]
    finally:
        server.shutdown()


def test_client_refuses_unconfigured_current_authority(tmp_path):
    """Review r3 merge flip 3: a PRESENT empty threshold list is
    authoritative — a trainer that expects thresholds must refuse it
    (the old {} echo bypassed the mismatch refusal as "pre-feature"),
    while a trainer expecting none proceeds with the feature live."""
    plain = _authority(tmp_path, lr_thresholds=(), seq_len=0)
    server = serve_authority(plain, host="127.0.0.1", port=0)
    url = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        expecting = _make_sampler(url)
        with pytest.raises(SystemExit, match="threshold mismatch"):
            expecting._fetch_grant(0)
        agnostic = _make_sampler(url, expected=None)
        agnostic._fetch_grant(0)
        assert agnostic.lr_epoch_latch() == ()  # live, empty, no refusal
    finally:
        server.shutdown()


def test_max_step_reconstructed_exactly_from_grant_log(tmp_path):
    """Review r3 merge flip 1: every fsynced grant append WALs the
    acknowledged fleet max step. Kill after grants (no snapshot ran,
    nothing latched), restart: the max is reconstructed EXACTLY, so a
    relaunched authority can never latch a lower effective step."""
    auth = _authority(tmp_path)
    _grant(auth, 0, 0, step=123)  # cursor 1 = 512 tokens: below
    assert auth.lr_state()["lr_epoch"] == 0  # nothing latched/persisted
    # The startup snapshot still says 0 — the log alone carries the max.
    assert json.loads(auth.state_path.read_text())["lr_max_step"] == 0
    reborn = _authority(tmp_path)
    assert reborn.lr_max_step == 123  # exact, from the grant WAL
    # The next crossing latches from the reconstructed max, not zero
    # (step -1 = this grant reports nothing; the WAL'd 123 rules).
    _grant(reborn, 1, 0)  # cursor 2 = 1024 tokens: first threshold
    assert reborn.lr_state()["lr_epoch_steps"] == [223]
    # A restart AFTER more grants replays snapshot + log to the same max.
    _grant(reborn, 0, 1, step=140)
    reborn2 = _authority(tmp_path)
    assert reborn2.lr_max_step == 140


def test_latch_persistence_failure_fails_stop(tmp_path, monkeypatch):
    """Review r3 merge flip 2: fsync/rename failure while persisting a
    fresh latch must FAIL the grant — no echo, no in-memory latch, and
    the next grant (an idempotent replay included) retries the latch."""
    auth = _authority(tmp_path)
    _grant(auth, 0, 0, step=40)
    real_persist = auth._persist
    armed = {"on": True}

    def _bomb():
        if armed["on"]:
            raise OSError("persist bomb")
        return real_persist()

    monkeypatch.setattr(auth, "_persist", _bomb)
    with pytest.raises(OSError, match="persist bomb"):
        _grant(auth, 0, 1, step=40)  # cursor 2 = 1024 tokens: crossing
    # NOTHING volatile escaped: no in-memory latch, nothing echoed, and
    # the state file never saw a latch either.
    assert auth.lr_epoch_steps == []
    assert auth.lr_state()["lr_epoch"] == 0
    assert json.loads(auth.state_path.read_text())["lr_epoch_steps"] == []
    armed["on"] = False
    # The grant itself WAS durably appended (append-before-latch), so
    # the retry is an idempotent replay — and it latches durably now.
    replayed = _grant(auth, 0, 1, step=55)
    assert replayed == auth.grants[(0, 0, 1)]
    assert auth.lr_state()["lr_epoch"] == 1
    assert auth.lr_state()["lr_epoch_steps"] == [155]
    assert json.loads(
        auth.state_path.read_text()
    )["lr_epoch_steps"] == [155]


def test_status_includes_latch_and_max_step(tmp_path):
    auth = _authority(tmp_path)
    for seq in range(3):
        _grant(auth, 4, seq, step=61)
    status = auth.status()
    assert status["lr_thresholds"] == [1_024, 2_048]
    assert status["lr_epoch"] == 1
    assert status["lr_epoch_steps"] == [161]
    assert status["lr_max_step"] == 61
    assert status["lr_epoch_horizon_steps"] == 100


def test_duplicate_grant_max_step_advance_is_durable(tmp_path):
    """Review r4 merge blocker: a DUPLICATE grant carrying a newer
    completed_step ACKed the RAM max while the disk never saw it (the
    replay path skips _append_grant). The ms-only WAL record closes it:
    restart must reconstruct the acknowledged maximum exactly, and the
    replayed cursor must be unaffected by the extra record."""
    a = _authority(tmp_path)
    _grant(a, 1, 0, step=10)
    cur_before = a.cursor
    # Same (box, seq) — idempotent replay — with a NEWER step.
    _grant(a, 1, 0, step=777)
    assert a.lr_max_step == 777
    assert a.cursor == cur_before  # replay allocated nothing
    b = _authority(tmp_path)  # restart: replay the log
    assert b.lr_max_step == 777  # durable, not RAM-only
    assert b.cursor == cur_before  # ms-only record never moves the cursor

