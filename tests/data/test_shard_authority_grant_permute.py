"""Seeded grant order (2026-09-14): with MESH_SHARD_GRANT_PERMUTE_SEED the cursor walks a fixed random permutation of
the shard ids, so the served composition is uniform along the run without rewriting the corpus file. Every shard is
still served exactly once per cover, the cursor/cover/token clock are unchanged, the permutation is reproducible from
the seed, persisted, and a restart under a different seed is refused."""
from __future__ import annotations

import json
import pathlib
import sys

import pytest

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPO_ROOT))

from mesh.data.shard_authority import GrantAuthority  # noqa: E402

N_SHARDS = 200


def _authority(tmp_path, **overrides):
    values = dict(state_path=tmp_path / "state.json", n_samples=N_SHARDS * 16, shard_samples=16, seq_len=32,
                  generation="gen-b", run_id="run-b", corpus="p1", phase_covers=1)
    values.update(overrides)
    return GrantAuthority(**values)


def _grant(auth, box, seq, step=-1):
    return auth.grant(box, seq, n_samples=N_SHARDS * 16, shard_samples=16, incarnation=424242, completed_step=step)


def test_seed_zero_is_cursor_order(tmp_path):
    auth = _authority(tmp_path)
    assert auth.status()["grant_permute_seed"] == 0
    assert [_grant(auth, 0, i)[0] for i in range(5)] == [0, 1, 2, 3, 4]


def test_seeded_order_is_a_reproducible_permutation_served_once_per_cover(tmp_path):
    for sub in ("a", "b", "c"):
        (tmp_path / sub).mkdir()
    a = _authority(tmp_path / "a", grant_permute_seed=20260914)
    b = _authority(tmp_path / "b", grant_permute_seed=20260914)
    order_a = [_grant(a, 0, i)[0] for i in range(N_SHARDS)]
    order_b = [_grant(b, 0, i)[0] for i in range(N_SHARDS)]
    assert order_a == order_b                                   # reproducible from the seed
    assert sorted(order_a) == list(range(N_SHARDS))             # every shard exactly once in the cover
    assert order_a != list(range(N_SHARDS))                     # and not cursor order
    # a real spread: no long runs of consecutive ids
    runs = sum(1 for i in range(1, N_SHARDS) if order_a[i] == order_a[i - 1] + 1)
    assert runs < N_SHARDS // 10
    # cursor, cover and the served clocks are the cursor's, not the shard's
    st = a.status()
    assert st["cursor"] == N_SHARDS and st["grant_permute_seed"] == 20260914 and st["served_samples"] == N_SHARDS * 16
    # a different seed gives a different order
    c = _authority(tmp_path / "c", grant_permute_seed=7)
    assert [_grant(c, 0, i)[0] for i in range(N_SHARDS)] != order_a


def test_seed_is_persisted_and_a_different_seed_is_refused_on_restart(tmp_path):
    auth = _authority(tmp_path, grant_permute_seed=20260914)
    first = [_grant(auth, 0, i)[0] for i in range(10)]
    auth._persist()
    assert json.loads((tmp_path / "state.json").read_text())["grant_permute_seed"] == 20260914
    again = _authority(tmp_path, grant_permute_seed=20260914)
    assert again.status()["cursor"] == 10
    assert _grant(again, 0, 10)[0] == again._shard_for_cursor(10)
    assert [again._shard_for_cursor(i) for i in range(10)] == first   # the same order after the restart
    with pytest.raises(ValueError, match="grant_permute_seed mismatch"):
        _authority(tmp_path, grant_permute_seed=99)
    with pytest.raises(ValueError, match="grant_permute_seed mismatch"):
        _authority(tmp_path)                                         # dropping the seed is refused too


def test_wal_only_recovery_refuses_a_different_seed(tmp_path):
    """Review integrated review #11: with no snapshot, the grant-log lineage record carries the seed."""
    auth = _authority(tmp_path, grant_permute_seed=20260914)
    for i in range(5):
        _grant(auth, 0, i)
    (tmp_path / "state.json").unlink(missing_ok=True)           # snapshot gone: WAL-only recovery
    again = _authority(tmp_path, grant_permute_seed=20260914)
    assert again.status()["cursor"] == 5
    with pytest.raises(ValueError):
        _authority(tmp_path, grant_permute_seed=99)


def test_adopt_lineage_never_adopts_the_seed(tmp_path, monkeypatch):
    """Review round-2 #11: MESH_SHARD_ADOPT_LINEAGE=1 carries a lineage's cursor deliberately, but the seed is
    schedule identity: the carried cursor indexes a permutation, so another seed re-serves and skips shards.
    Both recovery paths (snapshot, WAL-only) refuse under adoption."""
    monkeypatch.setenv("MESH_SHARD_ADOPT_LINEAGE", "1")
    auth = _authority(tmp_path, grant_permute_seed=20260914)
    for i in range(5):
        _grant(auth, 0, i)
    auth._persist()
    with pytest.raises(ValueError, match="grant_permute_seed"):
        _authority(tmp_path, grant_permute_seed=99)                    # snapshot recovery
    (tmp_path / "state.json").unlink()
    with pytest.raises(ValueError, match="grant_permute_seed"):
        _authority(tmp_path, grant_permute_seed=99)                    # WAL-only recovery
    with pytest.raises(ValueError, match="grant_permute_seed"):
        _authority(tmp_path)                                           # dropping the seed is refused too
    same = _authority(tmp_path, grant_permute_seed=20260914)           # the same seed still recovers
    assert same.status()["cursor"] == 5


def test_client_served_token_clock_follows_the_cursor_under_a_seed(tmp_path, monkeypatch):
    """WP10 CPU soak finding (2026-09-14): the sampler rebuilt the allocation cursor from the SHARD ID,
    so under a seeded grant order the served-token clock read the max-seen permuted id (157,696 tokens at
    step 0 in the soak). The /grant response now echoes the seed and the client inverts the permutation:
    the clock equals the cursor-based value, stays rank-deterministic, and is monotone."""
    from mesh.data.dynamic_shards import DynamicShardSampler
    from mesh.data.shard_authority import serve_authority

    monkeypatch.setenv("MESH_DATA_INCARNATION", "31337")
    auth = _authority(tmp_path, grant_permute_seed=20260914)
    server = serve_authority(auth, host="127.0.0.1", port=0)
    try:
        url = f"http://127.0.0.1:{server.server_address[1]}"

        def sampler(box):
            return DynamicShardSampler(assign_urls=[url], box_id=box, n_tokens=N_SHARDS * 16 * 32 + 1, seq_len=32,
                                       base_seed=7, ranks_per_box=2, calls_per_window=8, batch_size=1)

        a = sampler(3)
        shard, cover = a._fetch_grant(0)                      # the first grant: cursor position 0
        assert (shard, cover) == (auth._shard_for_cursor(0), 0) and shard != 0
        assert a.global_served_tokens() == 1 * 16 * 32       # NOT (shard + 1) * 16 * 32
        sampler(9)._fetch_grant(0)                           # another box advances the cursor to 2
        b = sampler(3)
        assert b._fetch_grant(0) == (shard, cover) and b.global_served_tokens() == 1 * 16 * 32   # rank-identical
        a._fetch_grant(1)                                    # cursor position 2 -> 3 shards served
        assert a.global_served_tokens() == 3 * 16 * 32
        a._fetch_grant(0)                                    # replay never rewinds
        assert a.global_served_tokens() == 3 * 16 * 32
        # the whole first cover is a permutation of the cursor positions
        seen = {a._grant_cursor_index(auth._shard_for_cursor(i), 20260914) for i in range(N_SHARDS)}
        assert seen == set(range(N_SHARDS))
    finally:
        server.shutdown()
