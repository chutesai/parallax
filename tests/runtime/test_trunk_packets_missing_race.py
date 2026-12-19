"""Failing-first regression test for Item 3 (F3: packets_missing after merge).

Reproduces the exact race that caused four merged closes to be refused at commit
with ``packets_missing`` in the 1,024-learner run:
  1. Home relay receives ``submit_envelope`` with envelope replication enabled.
  2. While peer replication is in-flight, the syncer calls ``pull_envelopes``.
  3. Peer replication then fails (``replicas < min_env_replicas``) and the
     offer is rejected with ``replica_unavailable``.

Before the fix, ``trunk_env_append`` ran BEFORE peer replication, so
``pull_envelopes`` returned the un-replicated offer to the syncer, and the
subsequent ``trunk_env_drop`` deleted its row + packets before ``stage_record``
ran, causing ``packets_missing`` and dropping the entire merged cohort.

After the fix, peer replication completes BEFORE ``trunk_env_append`` exposes
the row to ``pull_envelopes``, so an un-replicated offer is NEVER visible to
the syncer and ``stage_record`` NEVER fails with ``packets_missing``.
"""
from __future__ import annotations

import threading
from pathlib import Path

from mesh.runtime.backbone import trunk_home as th
from mesh.runtime.backbone.store import BackboneStore, BlobStore
from mesh.runtime.trunk_home_map import home_map_binding


def _sample_offer(relays: list[str], offer_id: str, node_id: int = 10) -> tuple[dict, list[tuple[str, str, bytes]]]:
    fresh = b"fresh-bytes-" + offer_id.encode("utf-8")
    debt = b"debt-bytes-" + offer_id.encode("utf-8")
    env = {
        **home_map_binding(0, relays=relays),
        "run_epoch": 0,
        "term": 1,
        "fragment_id": 0,
        "version": 0,
        "base_digest": "0" * 32,
        "node_id": int(node_id),
        "incarnation": 1,
        "offer_id": offer_id,
        "c_tokens": 4096,
        "c_steps": 1,
        "lanes": [
            {
                "cls": "rda",
                "fresh_cid": BlobStore.cid_of(fresh),
                "debt_cid": BlobStore.cid_of(debt),
                "fresh_bytes": len(fresh),
                "debt_bytes": len(debt),
                "g_norm": 1.0,
                "e_norm": 0.1,
            }
        ],
    }
    return env, [("rda", "fresh", fresh), ("rda", "debt", debt)]


def test_unreplicated_offer_never_visible_to_pull_envelopes(tmp_path: Path, monkeypatch):
    """A concurrent TrunkPullEnvelopes during slow/failing peer replication
    MUST NOT observe an offer that has not yet been durably replicated."""
    monkeypatch.setenv("MESH_TRUNK_DYNAMIC_HOMES", "1")
    monkeypatch.setenv("MESH_TRUNK_ENVELOPE_REPLICATE", "1")
    monkeypatch.setenv("MESH_TRUNK_ENV_MIN_REPLICAS", "1")
    monkeypatch.setenv("MESH_TRUNK_HOME_VERIFY_CSRC", "0")

    relays = ["127.0.0.1:10001", "127.0.0.1:10002"]
    store = BackboneStore(str(tmp_path / "r0.sqlite"))
    try:
        repl_entered = threading.Event()
        release_repl = threading.Event()

        class _SlowFailingPeer:
            def TrunkSubmitEnvelope(self, frames, timeout=None, metadata=None):
                list(frames)
                repl_entered.set()
                release_repl.wait(timeout=5.0)
                raise RuntimeError("simulated peer replication timeout")

        home = th.TrunkHome(
            store=store,
            relays=relays,
            self_relay=relays[0],
            peer_stub=lambda _ep: _SlowFailingPeer(),
            verify_csrc=False,
        )
        run_id = "run-packets-missing-race"
        env, pkts = _sample_offer(relays, "offer-race-1", node_id=101)

        ack_holder: dict = {}

        def _submit():
            ack_holder["ack"] = home.submit_envelope(run_id, env, pkts)

        t = threading.Thread(target=_submit, daemon=True)
        t.start()
        assert repl_entered.wait(timeout=5.0), "peer replication was never entered"

        # While peer replication is in-flight, syncer pulls envelopes:
        pulled_during_repl = home.pull_envelopes(run_id, {0: 0})

        release_repl.set()
        t.join(timeout=5.0)

        assert ack_holder["ack"]["accepted"] is False
        assert ack_holder["ack"]["reason"] == "replica_unavailable"
        # CRITICAL INVARIANT: the syncer MUST NOT have seen the un-replicated offer!
        assert pulled_during_repl == [], (
            f"Syncer pulled un-replicated offer before replication succeeded "
            f"(causes packets_missing at commit!): {pulled_during_repl}"
        )
        assert store.trunk_env_lookup(run_id, offer_id="offer-race-1") is None
    finally:
        store.close()


def test_replicated_offer_visible_only_after_peer_ack(tmp_path: Path, monkeypatch):
    """When peer replication succeeds, the offer becomes visible to pull_envelopes
    ONLY after peer ack, and its packets remain intact for stage_record."""
    monkeypatch.setenv("MESH_TRUNK_DYNAMIC_HOMES", "1")
    monkeypatch.setenv("MESH_TRUNK_ENVELOPE_REPLICATE", "1")
    monkeypatch.setenv("MESH_TRUNK_ENV_MIN_REPLICAS", "1")
    monkeypatch.setenv("MESH_TRUNK_HOME_VERIFY_CSRC", "0")

    relays = ["127.0.0.1:10001", "127.0.0.1:10002"]
    store = BackboneStore(str(tmp_path / "r0_ok.sqlite"))
    try:
        repl_entered = threading.Event()
        release_repl = threading.Event()

        class _SlowSuccessPeer:
            def TrunkSubmitEnvelope(self, frames, timeout=None, metadata=None):
                list(frames)
                repl_entered.set()
                release_repl.wait(timeout=5.0)
                return type("_Ack", (), {"accepted": True, "reason": "accepted"})()

        home = th.TrunkHome(
            store=store,
            relays=relays,
            self_relay=relays[0],
            peer_stub=lambda _ep: _SlowSuccessPeer(),
            verify_csrc=False,
        )
        run_id = "run-packets-ok"
        env, pkts = _sample_offer(relays, "offer-ok-1", node_id=102)

        ack_holder: dict = {}

        def _submit():
            ack_holder["ack"] = home.submit_envelope(run_id, env, pkts)

        t = threading.Thread(target=_submit, daemon=True)
        t.start()
        assert repl_entered.wait(timeout=5.0)
        pulled_before_ack = home.pull_envelopes(run_id, {0: 0})
        release_repl.set()
        t.join(timeout=5.0)

        assert pulled_before_ack == []
        assert ack_holder["ack"]["accepted"] is True
        pulled_after_ack = home.pull_envelopes(run_id, {0: 0})
        assert len(pulled_after_ack) == 1
        assert pulled_after_ack[0]["envelope"]["offer_id"] == "offer-ok-1"
    finally:
        store.close()
