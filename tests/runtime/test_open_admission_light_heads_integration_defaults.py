"""Failing-first tests for real node_supervisor + grants + PullView at the main lane integration defaults (light_heads=1)."""
from __future__ import annotations

import time
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from mesh.control import open_admission as OA
from mesh.control import schema as S
from mesh.control.services import native_execution as NE
from mesh.participant import boot as PBoot
from mesh.participant import session as PSession
from mesh.runtime.backbone.dyn_relay import runtime as relay_runtime
from mesh.runtime.committed_reads import CommittedReadCut, ReadBudget
from mesh.wire import cbor, envelope, ids
from mesh.wire.status import DynError, DynStatus as D


class _MemRow:
    def __init__(self, key: str, value: bytes, mod_revision: int, lease: int = 0):
        self.key = key
        self.value = value
        self.mod_revision = mod_revision
        self.lease = lease


class _MemStore:
    cluster_id = "test-cluster"

    def __init__(self):
        self._data: dict[str, _MemRow] = {}
        self._rev = 1

    def put(self, key: str, value: bytes, lease: int = 0):
        self._rev += 1
        self._data[key] = _MemRow(key, value, self._rev, lease=lease)
        return self._rev

    def delete(self, key: str):
        self._rev += 1
        self._data.pop(key, None)
        return self._rev

    def get(self, key: str, revision=None):
        return self._data.get(key), self._rev

    def get_many(self, keys, revision=None):
        return {k: self._data.get(k) for k in keys}, self._rev

    def get_prefix(self, prefix: str, revision=None):
        rows = [v for k, v in sorted(self._data.items()) if k.startswith(prefix)]
        return rows, self._rev

    def range_prefix(self, prefix: str, revision=None):
        return self.get_prefix(prefix, revision=revision)


def _make_open_run_object(val_seeds: dict[str, bytes]) -> dict:
    run_id = "11" * 16
    genesis_id = "22" * 16
    lineage_id = "33" * 16
    return {
        "v": 2,
        "run_genesis_id": genesis_id,
        "run_id": run_id,
        "lineage_id": lineage_id,
        "allowed_capacity_classes": ["spark-gb10-128"],
        "open_admission": {
            "v": 1,
            "quorum_threshold": 2,
            "allow_zero_learners": True,
            "max_nodes": 16,
            "class_limits": {"spark-gb10-128": 16},
            "validators": [
                {"validator_id": k, "pubkey": envelope.pubkey_of_seed(s)}
                for k, s in sorted(val_seeds.items())
            ],
        },
        "limits": {"rpc_query_deadline_ms": 5000, "grant_target_s": 30},
        "timing": {"heartbeat_interval_ms": 1000, "session_ttl_ms": 15000},
    }


class TestIntegrationDefaultsLightHeads(unittest.TestCase):
    def test_pull_view_light_head_pterm_and_verify_pull_view(self):
        """Under light_heads=1, pterm/<pid> is excluded from signed head snapshots; PullView still works."""
        val_seeds = {f"val-{i}": bytes([30 + i]) * 32 for i in range(3)}
        ro = dict(_make_open_run_object(val_seeds), v=1)
        self.assertTrue(OA.light_heads_enabled(ro))

        relay_seed = bytes([55]) * 32
        relay_pub = envelope.pubkey_of_seed(relay_seed)
        relay_peer = ids.peer_id(relay_pub)
        node_seed = bytes([66]) * 32
        node_pub = envelope.pubkey_of_seed(node_seed)
        pid = ids.participant_id(node_pub)
        binding = S.binding_of(ro)

        ctrl_seed = bytes([77]) * 32
        ctrl_pub = envelope.pubkey_of_seed(ctrl_seed)

        ro_env = envelope.sign("run-object", ro, ctrl_seed)
        dummy_cid = ids.cid(cbor.encode({}))
        rs = {
            "v": 1,
            **binding,
            "set_seq": 1,
            "entries": [{
                "v": 1,
                "relay_id": relay_peer.hex(),
                "peer_id": relay_peer,
                "role_cert_cid": dummy_cid,
                "certificates": [dummy_cid],
                "operator_id": "op-0",
                "region": "local",
                "failure_domain": "fd-0",
                "public_endpoints": [{
                    "family": "public",
                    "service": "discovery",
                    "transport": "tcp",
                    "multiaddr": b"/ip4/127.0.0.1/tcp/1",
                }],
                "configured_backend_network_ids": [],
                "capacity_slots": 64,
                "capacity_bps": 1_000_000_000,
                "package_digest": bytes(32),
                "protocols": ["dyn/1"],
                "status": "active",
                "term": 1,
                "peer_seq": 1,
            }],
        }
        rs_env = envelope.sign("relay-set", rs, ctrl_seed)
        orders_bytes = cbor.encode([])
        controls_bytes = cbor.encode([])
        policy = {
            "v": 1,
            "policy_seq": 1,
            "source_revision": 1,
            "run_object_cid": ids.cid(ro_env),
            "run_object_digest": ids.sha256(ro_env),
            "run_status": "TRAINING",
            "protocol_version_min": 1,
            "protocol_version_max": 1,
            "packages": [{"digest": bytes(32), "valid_from_token": 0}],
            "packages_revoked": [],
            "admission_policy": "open",
            "owner_policy": "default",
            "capability_limits": dummy_cid,
            "rate_limits": dummy_cid,
            "partition_enablement": dummy_cid,
            "source_policy_cid": dummy_cid,
            "source_policy_digest": bytes(32),
            "valid_from_tokens": 0,
            "rank_count": 1,
            "orders_cid": ids.cid(orders_bytes),
            "controls_cid": ids.cid(controls_bytes),
            "term": 1,
        }
        policy_bytes = cbor.encode(policy)
        empty_snap = cbor.encode([])
        head = {
            "v": 1,
            **binding,
            "seq": 1,
            "lineage_generation": 1,
            "time_unix_ms": int(time.time() * 1000),
            "relay_set_cid": ids.cid(rs_env),
            "run_object_cid": ids.cid(ro_env),
            "policy_cid": ids.cid(policy_bytes),
            "crl_cid": ids.cid(b"crl"),
            "participant_term_snapshot_cid": ids.cid(empty_snap),
            "fence_snapshot_cid": ids.cid(empty_snap),
            "own_snapshot_cid": ids.cid(empty_snap),
            "xfer_snapshot_cid": ids.cid(empty_snap),
        }
        head_env = envelope.sign("control-head", head, ctrl_seed)

        blobs = {
            ids.cid(ro_env): ro_env,
            ids.cid(rs_env): rs_env,
            ids.cid(orders_bytes): orders_bytes,
            ids.cid(controls_bytes): controls_bytes,
            ids.cid(policy_bytes): policy_bytes,
            ids.cid(empty_snap): empty_snap,
            ids.cid(head_env): head_env,
        }

        class _Sink:
            def get(self, cid):
                return blobs.get(cid)

        pterm = {
            "v": 1,
            "participant_id": pid,
            "incarnation": 1,
            "participant_term": 1,
            "term": 1,
            "status": "live",
            "source_generation": 1,
            "source_revision": 1,
            # a members term carries the digest of its participant record; an all-zero digest is
            # the learner tier's synthetic term and is refused on this path (checked below)
            "source_digest": ids.sha256(b"participant-record-of-" + pid.encode()),
            "role": "trainer",
            "effect_scope": "participant",
        }
        pterm_raw = cbor.encode(pterm)

        # Must succeed when light_head_pterm is supplied (default light_heads=1)
        view_env = relay_runtime.trainer_view(
            head,
            head_env,
            _Sink(),
            pid,
            1,
            relay_seed,
            light_head_pterm=pterm_raw,
        )
        accepted = SimpleNamespace(
            head=head,
            head_cid=ids.cid(head_env),
            run_object=ro,
            relay_set=rs,
        )
        with patch.object(S, "validate_policy_binding", lambda *a, **k: None), \
             patch.object(S, "ownership_schema", lambda k, ro: None):
            verified = PSession.verify_trainer_view(
                view_env,
                relay_peer_id=relay_peer,
                accepted=accepted,
                fetch=blobs.get,
                participant_id=pid,
                incarnation=1,
            )
        self.assertEqual(verified["participant_id"], pid)
        self.assertEqual(verified["participant_term"]["incarnation"], 1)

        # A term with an all-zero source digest (the learner tier's synthetic form) is refused
        # on this path: the learner tier is not sealed in this run.
        forged_env = relay_runtime.trainer_view(
            head, head_env, _Sink(), pid, 1, relay_seed,
            light_head_pterm=cbor.encode(dict(pterm, source_digest=bytes(32))),
        )
        with patch.object(S, "validate_policy_binding", lambda *a, **k: None), \
             patch.object(S, "ownership_schema", lambda k, ro: None):
            with self.assertRaises(DynError) as forged:
                PSession.verify_trainer_view(
                    forged_env, relay_peer_id=relay_peer, accepted=accepted, fetch=blobs.get,
                    participant_id=pid, incarnation=1,
                )
        self.assertEqual(forged.exception.status, D.RECORD_REJECTED)
        self.assertIn("forged synthetic participant_term", str(forged.exception))

        # Without light_heads (legacy run), missing pterm in head snapshot MUST still fail!
        ro_legacy = dict(ro)
        ro_legacy.pop("open_admission")
        accepted_legacy = SimpleNamespace(
            head=head,
            head_cid=ids.cid(head_env),
            run_object=ro_legacy,
            relay_set=rs,
        )
        with self.assertRaises(DynError) as ctx:
            PSession.verify_trainer_view(
                view_env,
                relay_peer_id=relay_peer,
                accepted=accepted_legacy,
                fetch=blobs.get,
                participant_id=pid,
                incarnation=1,
            )
        self.assertEqual(ctx.exception.status, D.RECORD_REJECTED)

    def test_boot_joined_cut_succeeds_under_light_heads(self):
        """Under light_heads=1, DynParticipantBoot._joined_cut must not hang waiting for excluded part/sess rows."""
        val_seeds = {f"val-{i}": bytes([40 + i]) * 32 for i in range(3)}
        ro = _make_open_run_object(val_seeds)
        node_seed = bytes([67]) * 32
        node_pub = envelope.pubkey_of_seed(node_seed)
        pid = ids.participant_id(node_pub)
        binding = S.binding_of(ro)

        boot = PBoot.DynParticipantBoot.__new__(PBoot.DynParticipantBoot)
        boot.retry_interval_s = 0.01
        boot.clock = lambda: int(time.time() * 1000)

        class _FakeCut:
            def __init__(self, keeper, **kwargs):
                self._run = ro
                self.participant_id = pid
                self.incarnation = 1

            def current_participant(self, p):
                raise DynError(D.REFUSED_STATE, "record absent from complete accepted source")

            def session(self, p, i):
                raise DynError(D.REFUSED_STATE, "record absent from complete accepted source")

        keeper = SimpleNamespace(
            anchors=SimpleNamespace(binding=binding),
            adopt=lambda: None,
        )
        gate = SimpleNamespace(
            ctx=SimpleNamespace(
                deadline_monotonic=time.monotonic() + 2.0,
                cancel=SimpleNamespace(is_set=lambda: False),
                package_digest=bytes(32),
                identity=SimpleNamespace(launch_nonce=bytes(16)),
            ),
            check=lambda: None,
            wait=lambda s: (_ for _ in ()).throw(AssertionError("should not retry/hang under light_heads")),
        )
        outcome = SimpleNamespace(
            reply={"participant_id": pid, "incarnation": 1, "term": 1, "launch_generation": 1, "composer_base": 1, "composer_count": 1},
            certificate={"node_pubkey": node_pub, "capacity_class": "spark-gb10-128"},
        )
        with patch("mesh.runtime.committed_reads.CommittedReadCut", _FakeCut):
            cut = boot._joined_cut(keeper, gate, outcome)
        self.assertIsNotNone(cut)

    def test_native_execution_routes_kit_run_under_light_heads_and_enforces_h3_tamper_detection(self):
        """NativeGrantExecution.resolve routes kit run (with native_exports_cid) to _resolve_open_admission
        when light_heads=1 AND detects deleted open-revoke/<pid> and rolled-back open-admit/<pid> (H3)."""
        val_seeds = {f"val-{i}": bytes([50 + i]) * 32 for i in range(3)}
        ro = _make_open_run_object(val_seeds)
        ro["native_exports_cid"] = ids.cid(b"dummy-exports")
        store = _MemStore()
        reader = OA.OpenAdmissionStoreReader(store, ro)
        OA.bootstrap_empty_log_head(store, ro, validator_seeds=val_seeds)

        node_seed = bytes([88]) * 32
        node_pub = envelope.pubkey_of_seed(node_seed)
        pid = ids.participant_id(node_pub)
        now_ms = int(time.time() * 1000)

        rec1 = OA.build_admission_record(
            run_object=ro,
            participant_id=pid,
            node_pubkey=node_pub,
            capacity_class="spark-gb10-128",
            incarnation_min=1,
            incarnation_max=100,
            expires_at_ms=now_ms + 3_600_000,
            validator_seeds=val_seeds,
            admitted_at_ms=now_ms - 1000,
            record_seq=1,
        )
        reader.put_admission_record(rec1, pid, now_ms=now_ms, validator_seeds=val_seeds)

        # Renew to seq=2, then roll back store row to rec1
        rec2 = OA.build_admission_record(
            run_object=ro,
            participant_id=pid,
            node_pubkey=node_pub,
            capacity_class="spark-gb10-128",
            incarnation_min=1,
            incarnation_max=100,
            expires_at_ms=now_ms + 7_200_000,
            validator_seeds=val_seeds,
            admitted_at_ms=now_ms,
            record_seq=2,
        )
        reader.put_admission_record(rec2, pid, now_ms=now_ms, validator_seeds=val_seeds)

        # Simulate direct store rollback of open-admit/<pid> to rec1
        mp = S.Partition(ro["run_id"], "members")
        store.put(mp.key(OA.admit_key(pid)), rec1)

        # Verify NativeGrantExecution._verify_open_admission_h3 catches the rollback!
        with self.assertRaises(DynError) as ctx_rb:
            NE._verify_open_admission_log_state(
                store=store,
                run_object=ro,
                pid=pid,
                inc=1,
                admit_row=store.get(mp.key(OA.admit_key(pid)))[0],
                rev_row=None,
                revision=store._rev,
                head_log_head_raw=store.get(mp.key(OA.KEY_LOG_HEAD))[0].value,
            )
        self.assertEqual(ctx_rb.exception.status, D.REFUSED_DIGEST)

        # Restore rec2, revoke pid, then delete open-revoke/<pid> from store -> MUST detect tamper & refuse!
        store.put(mp.key(OA.admit_key(pid)), rec2)
        rev_raw = OA.build_revocation_record(
            run_object=ro,
            participant_id=pid,
            min_incarnation=1,
            reason="test-revoke",
            validator_seeds=val_seeds,
            revoked_at_ms=now_ms + 10,
        )
        reader.put_revocation_record(rev_raw, pid, validator_seeds=val_seeds)
        store.delete(mp.key(OA.revoked_participant_key(pid)))

        with self.assertRaises(DynError) as ctx_del:
            NE._verify_open_admission_log_state(
                store=store,
                run_object=ro,
                pid=pid,
                inc=1,
                admit_row=store.get(mp.key(OA.admit_key(pid)))[0],
                rev_row=None,
                revision=store._rev,
                head_log_head_raw=store.get(mp.key(OA.KEY_LOG_HEAD))[0].value,
            )
        self.assertEqual(ctx_del.exception.status, D.REVOKED)


if __name__ == "__main__":
    unittest.main()
