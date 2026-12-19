"""start023 ledger row 95 (2026-09-09): the authoritative (version, content)
read must be ONE coherent pair.

`commit_code_install` queues the bank writes on the activation stream while
the version bumps are immediate on the CPU. A reader on another stream (a
transport prepare worker, the evidence capture side stream) could read the
bumped version, gather the bank BEFORE the queued writes landed, and cache
that checksum under the new version for the version's whole life. Every
evidence row then shipped the OLD content's checksum under the NEW version
(owners rejected them as wrong-base and re-minted keyframes), and patch
prepares failed their base check.

The fix: the commit publishes an install event covering the writes and bumps
a per-expert install epoch BEFORE any version moves; the reader orders its
gather after the event and re-reads the epoch after hashing -- a change means
the read straddled an install, so the pair is discarded and read again.
"""
from __future__ import annotations

import inspect
import types

import pytest
import torch

from mesh.model import federated_relora as fr
from mesh.model.federated_relora_async import FederatedReLoRAAsyncBridge
from mesh.runtime.async_expert_state import ExpertStateKey
from mesh.runtime.federated_relora_state import federated_expert_state_checksum


# Both alpha formats the runtime can carry: per-expert alphas (`scale_rows`
# None, the sealed default) and per-row scales (FRS3, `scale_rows` = (up
# rows, down rows)). The reader hashes whichever the runtime declares, so a
# stub runtime must declare one exactly as the production property does.
_FORMATS = pytest.mark.parametrize("scale_rows", [None, (2, 2)], ids=["per_expert", "frs3"])


def _fake_world(old_codes, new_codes, *, straddle_reads: int, scale_rows=None):
    """A one-expert coordinator whose first `straddle_reads` gathers return
    the OLD bank while the CPU-side version + epoch already moved (an install
    straddling the read), then the NEW bank coherently."""
    alphas = torch.ones(1, sum(scale_rows) if scale_rows else 2, dtype=torch.float32)
    runtime = types.SimpleNamespace(
        n_experts=1,
        layer_ordinal=0,
        base_versions=torch.tensor([1], dtype=torch.int64),
        scale_versions=torch.tensor([0], dtype=torch.int64),
        install_epochs=torch.tensor([0], dtype=torch.int64),
        pack_carry_rows=lambda ids: torch.zeros(len(ids), 4, dtype=torch.float32),
        projection_names=[],
        scale_rows=scale_rows,
    )
    state = {"gathers": 0, "fences": 0}

    def _current_codes_and_alphas(items):
        state["gathers"] += 1
        if state["gathers"] <= straddle_reads:
            # The gather sees the pre-install bank ...
            codes = old_codes.clone()
            # ... while the install lands right after it was issued: epoch
            # first, then the version (commit_code_install order).
            runtime.install_epochs[0] += 1
            runtime.base_versions[0] = 2
            return codes, alphas.clone()
        return new_codes.clone(), alphas.clone()

    def install_fence():
        state["fences"] += 1

    coordinator = types.SimpleNamespace(
        runtimes=[runtime],
        _current_codes_and_alphas=_current_codes_and_alphas,
        install_fence=install_fence,
    )
    bridge = types.SimpleNamespace(coordinator=coordinator, _checksum_cache={}, _prepare_stats={})
    return bridge, runtime, state


def _read(bridge):
    return FederatedReLoRAAsyncBridge.read_authoritative_state(bridge, runtime_index=0, expert_id=0)


@_FORMATS
def test_straddled_read_is_retried_and_never_cached(monkeypatch, scale_rows):
    monkeypatch.delenv("MESH_CHECKSUM_CACHE_VERIFY_EVERY", raising=False)
    old = torch.ones(1, 2, 8, dtype=torch.int8)
    new = -torch.ones(1, 2, 8, dtype=torch.int8)
    bridge, runtime, state = _fake_world(old, new, straddle_reads=1, scale_rows=scale_rows)
    carry = torch.zeros(4)
    alphas = torch.ones(1, sum(scale_rows) if scale_rows else 2)
    old_sum = federated_expert_state_checksum(
        old, alphas, carry, scale_version=0, scale_rows=scale_rows
    )
    new_sum = federated_expert_state_checksum(
        new, alphas, carry, scale_version=0, scale_rows=scale_rows
    )
    assert old_sum != new_sum

    got = _read(bridge)

    key = ExpertStateKey(0, 0)
    assert got.base_version == 2
    assert got.checksum == new_sum, "the returned pair must be the post-install pair"
    assert bridge._checksum_cache == {(key, 2, 0): new_sum}, "the torn pair must never enter the cache"
    assert bridge._prepare_stats["checksum_torn_reads"] == 1.0
    assert state["gathers"] == 2 and state["fences"] == 2, "one retry, fenced before every gather"

    # A later fast-path read serves the coherent pair from the cache.
    version, scale, checksum = FederatedReLoRAAsyncBridge.read_authoritative_meta(
        bridge, runtime_index=0, expert_id=0
    )
    assert (version, scale, checksum) == (2, 0, new_sum)


@_FORMATS
def test_coherent_read_caches_and_does_not_retry(scale_rows):
    codes = torch.ones(1, 2, 8, dtype=torch.int8)
    bridge, runtime, state = _fake_world(codes, codes, straddle_reads=0, scale_rows=scale_rows)
    got = _read(bridge)
    assert got.base_version == 1 and state["gathers"] == 1
    assert bridge._checksum_cache == {(ExpertStateKey(0, 0), 1, 0): got.checksum}
    assert "checksum_torn_reads" not in bridge._prepare_stats
    # The cached checksum is the one the runtime's declared format produces:
    # an FRS3 runtime hashes the row-scale layout, a per-expert one does not.
    assert got.checksum == federated_expert_state_checksum(
        got.codes, got.alphas, got.carry, scale_version=0, scale_rows=scale_rows
    )
    other = federated_expert_state_checksum(
        got.codes, got.alphas, got.carry, scale_version=0, scale_rows=None if scale_rows else (1, 1)
    )
    assert got.checksum != other, "the format is part of the authoritative checksum"


@_FORMATS
def test_exhausted_straddles_serve_uncached_self_consistent_checksum(scale_rows):
    old = torch.ones(1, 2, 8, dtype=torch.int8)
    new = -torch.ones(1, 2, 8, dtype=torch.int8)
    bridge, runtime, state = _fake_world(old, new, straddle_reads=99, scale_rows=scale_rows)
    got = _read(bridge)
    assert bridge._prepare_stats["checksum_torn_reads"] == 4.0
    assert bridge._prepare_stats["checksum_torn_reads_exhausted"] == 1.0
    assert bridge._checksum_cache == {}, "nothing torn may be cached, even when giving up"
    assert got.checksum == federated_expert_state_checksum(
        got.codes, got.alphas, got.carry, scale_version=got.scale_version, scale_rows=scale_rows
    ), "the served checksum describes the served content"


def test_commit_publishes_event_and_bumps_epoch_before_versions_move():
    src = inspect.getsource(fr.FederatedReLoRACoordinator.commit_code_install)
    i_event = src.index("self._last_install_event = _install_event")
    i_epoch = src.index("_epochs[item.expert_id] += 1")
    i_base = src.index("runtime.base_versions[item.expert_id] = new_base")
    i_listener = src.index("for listener in self._install_listeners:")
    assert i_event < i_epoch < i_base < i_listener, (
        "install event, then epoch, then versions, then the cache-pop listeners"
    )
    # The event is recorded on the commit stream AFTER every member's bank
    # write was queued (the write loop precedes it).
    assert src.index("state.refresh_dequant_rows(_lids)") < i_event


def test_install_fence_is_a_no_op_without_cuda_or_event():
    fake = types.SimpleNamespace(
        _last_install_event=None,
        runtimes=[types.SimpleNamespace(state=types.SimpleNamespace(device=torch.device("cpu")))],
    )
    fr.FederatedReLoRACoordinator.install_fence(fake)  # no event: returns
    fake._last_install_event = object()
    fr.FederatedReLoRACoordinator.install_fence(fake)  # CPU bank: returns without touching CUDA


def test_runtime_carries_install_epochs_next_to_versions():
    src = inspect.getsource(fr)
    i = src.index("self.install_epochs = torch.zeros(")
    assert src.index("self.scale_versions = torch.zeros(") < i < src.index("self.reset_rows(list(range(self.n_experts)), increment_epoch=False)")
