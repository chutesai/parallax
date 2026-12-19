"""Authority lineage binding (Review final review B20).

The grant cursor is only meaningful under the (generation, run, corpus)
it accumulated in: with identical geometry, a prior generation's state
file — or a failover mirror serving different state — would otherwise be
inherited/consumed silently, forking both data allocation and the
token-keyed LR clock. These tests pin:

  * the state file binds generation + run_id + corpus;
  * a restart under a different lineage REFUSES (same contract as the
    geometry check), including legacy pre-lineage state files;
  * MESH_SHARD_ADOPT_LINEAGE=1 is the one declared carry-forward: the
    lineage rebinds, the cursor is preserved, and the adoption is
    durable immediately;
  * /grant and /status echo the lineage;
  * DynamicShardSampler validates the echoed generation against
    MESH_FLEET_GENERATION and refuses a mismatched authority with
    SystemExit (never retried into silence), while an empty expected
    generation (tests/dev) disables the check.
"""

import json

import pytest

from mesh.data.dynamic_shards import DynamicShardSampler
from mesh.data.shard_authority import GrantAuthority, serve_authority

GEN_A = "51e920260827b018"
GEN_B = "51e920260827b019"


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    monkeypatch.setenv("MESH_DATA_INCARNATION", "777001")
    monkeypatch.delenv("MESH_SHARD_ADOPT_LINEAGE", raising=False)
    monkeypatch.delenv("MESH_FLEET_GENERATION", raising=False)
    monkeypatch.delenv("MESH_FLEET_LAUNCH_ID", raising=False)
    monkeypatch.delenv("C24_RUN_ID", raising=False)


def _authority(tmp_path, **lineage):
    return GrantAuthority(
        state_path=tmp_path / "state.json",
        n_samples=200 * 16,
        shard_samples=16,
        **lineage,
    )


def _sampler(url, box_id=0):
    return DynamicShardSampler(
        assign_urls=[url],
        box_id=box_id,
        n_tokens=200 * 16 * 32 + 1,
        seq_len=32,
        base_seed=7,
        ranks_per_box=2,
        calls_per_window=4,
        batch_size=2,
    )


def _serve(auth):
    server = serve_authority(auth, host="127.0.0.1", port=0)
    return server, f"http://127.0.0.1:{server.server_address[1]}"


# ---------------------------------------------------------------------------
# Authority-side: persistence + refusal + declared adoption.
# ---------------------------------------------------------------------------


def test_state_file_binds_lineage(tmp_path):
    _authority(tmp_path, generation=GEN_A, run_id="p8b-x", corpus="p1full")
    state = json.loads((tmp_path / "state.json").read_text())
    assert state["generation"] == GEN_A
    assert state["run_id"] == "p8b-x"
    assert state["corpus"] == "p1full"


def test_same_lineage_restart_keeps_cursor(tmp_path):
    auth = _authority(
        tmp_path, generation=GEN_A, run_id="p8b-x", corpus="p1full"
    )
    auth.grant(0, 0, 200 * 16, 16, incarnation=1)
    auth.grant(1, 0, 200 * 16, 16, incarnation=1)
    again = _authority(
        tmp_path, generation=GEN_A, run_id="p8b-x", corpus="p1full"
    )
    assert again.cursor == 2


@pytest.mark.parametrize(
    "changed",
    [
        {"generation": GEN_B},
        {"run_id": "p8b-other"},
        {"corpus": "p2full"},
    ],
)
def test_lineage_change_refuses_like_geometry(tmp_path, changed):
    base = dict(generation=GEN_A, run_id="p8b-x", corpus="p1full")
    _authority(tmp_path, **base)
    with pytest.raises(ValueError, match="lineage"):
        _authority(tmp_path, **{**base, **changed})


def test_legacy_state_without_lineage_refuses_under_configured(tmp_path):
    # Pre-lineage state file (no keys at all) = unknown provenance: a
    # configured lineage must not silently inherit its cursor.
    _authority(tmp_path)  # writes a lineage-of-"" state
    state_path = tmp_path / "state.json"
    state = json.loads(state_path.read_text())
    for key in ("generation", "run_id", "corpus"):
        state.pop(key, None)
    state_path.write_text(json.dumps(state))
    with pytest.raises(ValueError, match="lineage"):
        _authority(tmp_path, generation=GEN_A)


def test_adopt_lineage_keeps_cursor_and_is_durable(tmp_path, monkeypatch):
    auth = _authority(
        tmp_path, generation=GEN_A, run_id="p8b-x", corpus="p1full"
    )
    auth.grant(0, 0, 200 * 16, 16, incarnation=1)
    auth.grant(0, 1, 200 * 16, 16, incarnation=1)
    monkeypatch.setenv("MESH_SHARD_ADOPT_LINEAGE", "1")
    adopted = _authority(
        tmp_path, generation=GEN_B, run_id="p8b-y", corpus="p1full"
    )
    assert adopted.cursor == 2  # corpus progress carried, not reset
    assert adopted.generation == GEN_B
    # Durable immediately: a plain restart (no adopt flag) succeeds.
    monkeypatch.delenv("MESH_SHARD_ADOPT_LINEAGE")
    again = _authority(
        tmp_path, generation=GEN_B, run_id="p8b-y", corpus="p1full"
    )
    assert again.cursor == 2


# ---------------------------------------------------------------------------
# Wire echoes.
# ---------------------------------------------------------------------------


def test_status_and_grant_echo_lineage(tmp_path):
    auth = _authority(
        tmp_path, generation=GEN_A, run_id="p8b-x", corpus="p1full"
    )
    status = auth.status()
    assert status["generation"] == GEN_A
    assert status["run_id"] == "p8b-x"
    assert status["corpus"] == "p1full"
    server, url = _serve(auth)
    try:
        import urllib.request

        with urllib.request.urlopen(
            f"{url}/grant?box=0&seq=0&samples={200 * 16}&shard=16&inc=1",
            timeout=10,
        ) as resp:
            doc = json.loads(resp.read().decode())
        assert doc["generation"] == GEN_A
        assert doc["run_id"] == "p8b-x"
        assert doc["corpus"] == "p1full"
        with urllib.request.urlopen(f"{url}/status", timeout=10) as resp:
            status_doc = json.loads(resp.read().decode())
        assert status_doc["generation"] == GEN_A
    finally:
        server.shutdown()


# ---------------------------------------------------------------------------
# Client-side refusal.
# ---------------------------------------------------------------------------


def test_client_refuses_mismatched_authority(tmp_path, monkeypatch):
    auth = _authority(tmp_path, generation=GEN_A)
    server, url = _serve(auth)
    try:
        monkeypatch.setenv("MESH_FLEET_GENERATION", GEN_B)
        sampler = _sampler(url)
        with pytest.raises(SystemExit, match="lineage mismatch"):
            sampler._fetch_grant(0)
    finally:
        server.shutdown()


def test_client_refuses_missing_echo(tmp_path, monkeypatch):
    # Pre-lineage authority binary (no echo at all) = unverifiable
    # cursor: fail-closed when the trainer knows its generation.
    auth = _authority(tmp_path)  # empty lineage -> echoes ""
    server, url = _serve(auth)
    try:
        monkeypatch.setenv("MESH_FLEET_GENERATION", GEN_A)
        sampler = _sampler(url)
        with pytest.raises(SystemExit, match="lineage mismatch"):
            sampler._fetch_grant(0)
    finally:
        server.shutdown()


def test_client_accepts_matching_authority(tmp_path, monkeypatch):
    auth = _authority(tmp_path, generation=GEN_A)
    server, url = _serve(auth)
    try:
        monkeypatch.setenv("MESH_FLEET_GENERATION", GEN_A)
        sampler = _sampler(url)
        shard, cover = sampler._fetch_grant(0)
        assert (shard, cover) == (0, 0)
        assert sampler.global_served_tokens() == 16 * 32
    finally:
        server.shutdown()


def test_client_without_generation_env_skips_validation(tmp_path):
    # Tests/dev: no fleet env, nothing to validate against — grants flow.
    auth = _authority(tmp_path, generation=GEN_A)
    server, url = _serve(auth)
    try:
        sampler = _sampler(url)
        assert sampler.expected_generation == ""
        sampler._fetch_grant(0)
    finally:
        server.shutdown()


def test_run_echo_required_when_trainer_has_run_identity(
    tmp_path, monkeypatch
):
    """Review r3 merge flip 3 (B20 residual close): when THIS trainer has
    a run identity, the authority's run echo must be PRESENT and match —
    a missing/empty echo is an unverifiable cursor and refuses exactly
    like a mismatch. Without a trainer run identity nothing changes."""
    monkeypatch.setenv("MESH_FLEET_GENERATION", GEN_A)
    # Authority WITHOUT a run id (echoes "") vs a trainer that has one.
    bare = _authority(tmp_path, generation=GEN_A)
    server, url = _serve(bare)
    try:
        monkeypatch.setenv("C24_RUN_ID", "p8b-x")
        with pytest.raises(SystemExit, match="run_id mismatch"):
            _sampler(url)._fetch_grant(0)
    finally:
        server.shutdown()
    # Mismatched echo refuses; matching echo flows.
    bound = GrantAuthority(
        state_path=tmp_path / "bound.json", n_samples=200 * 16,
        shard_samples=16, generation=GEN_A, run_id="p8b-x",
    )
    server, url = _serve(bound)
    try:
        monkeypatch.setenv("C24_RUN_ID", "p8b-other")
        with pytest.raises(SystemExit, match="run_id mismatch"):
            _sampler(url)._fetch_grant(0)
        monkeypatch.setenv("C24_RUN_ID", "p8b-x")
        assert _sampler(url)._fetch_grant(0) == (0, 0)
        # No trainer run identity: nothing to validate, grants flow.
        monkeypatch.delenv("C24_RUN_ID")
        assert _sampler(url)._fetch_grant(0) == (0, 0)
    finally:
        server.shutdown()


def test_mismatch_is_not_swallowed_by_mirror_failover(tmp_path, monkeypatch):
    # SystemExit is a BaseException: the per-mirror `except Exception`
    # ladder and the blocking retry loop in _grant must both let it
    # propagate — a wrong-lineage authority must never be "retried".
    auth = _authority(tmp_path, generation=GEN_A)
    server, url = _serve(auth)
    try:
        monkeypatch.setenv("MESH_FLEET_GENERATION", GEN_B)
        sampler = DynamicShardSampler(
            assign_urls=[url, "http://127.0.0.1:9"],  # second never tried
            box_id=0,
            n_tokens=200 * 16 * 32 + 1,
            seq_len=32,
            base_seed=7,
            ranks_per_box=2,
            calls_per_window=4,
            batch_size=2,
        )
        with pytest.raises(SystemExit, match="lineage mismatch"):
            sampler._grant(0)
    finally:
        server.shutdown()
