"""Failing-first regression test for transient RETRY_UNAVAILABLE in fleet_native_faa.rank_version.

During WAN reconnects, relay failover, or rolling relay upgrades, a relay
target in NativeFaaTarget / NativeFaaSnapshot can return RETRY_UNAVAILABLE.
rank_version must retry within its ReadBudget instead of crashing the rank.
"""
from __future__ import annotations

import threading
import time
from types import SimpleNamespace
import unittest

from mesh.runtime import fleet_native_faa
from mesh.wire.status import DynError, DynStatus as D


class FleetNativeFaaRetryUnavailableTest(unittest.TestCase):
    def test_refresh_query_retries_transient_retry_unavailable(self) -> None:
        calls: list[str] = []

        def fake_request(op: str, body: dict, *, deadline: float):
            calls.append(op)
            if op == "NativeFaaSnapshot" and len(calls) == 1:
                raise DynError(D.HEAD_BELOW_FLOOR, "floor moved")
            if op == "NativeFaaTarget" and calls.count("NativeFaaTarget") == 1:
                raise DynError(D.RETRY_UNAVAILABLE, "relay restarting")
            # Second NativeFaaTarget returns a valid-looking refreshed target with a
            # different record_cid so refresh_query cleanly returns False (stopping get
            # with the original HEAD_BELOW_FLOOR instead of crashing on RETRY_UNAVAILABLE).
            if op == "NativeFaaTarget":
                return {
                    "name": "router",
                    "source_head_cid": b"\x01\x55\x12\x20" + bytes([2]) * 32,
                    "record_cid": b"\x01\x55\x12\x20" + bytes([3]) * 32,
                    "peer_id": bytes([4]) * 38,
                }
            raise AssertionError(f"unexpected op {op}")

        cancel = threading.Event()
        fleet = SimpleNamespace(
            run={"native_initialization": {"v": 1}},
            client=SimpleNamespace(
                request=fake_request,
                endpoint=SimpleNamespace(cancel=cancel),
                control_key=bytes(32),
            ),
        )
        query = {
            "name": "router",
            "source_head_cid": b"\x01\x55\x12\x20" + bytes([1]) * 32,
            "record_cid": b"\x01\x55\x12\x20" + bytes([1]) * 32,
            "peer_id": bytes([4]) * 38,
        }
        with self.assertRaises(DynError) as cm:
            fleet_native_faa.rank_version(
                fleet, query, deadline=time.monotonic() + 5.0
            )
        # Must NOT die on RETRY_UNAVAILABLE — it must retry NativeFaaTarget!
        self.assertEqual(cm.exception.status, D.HEAD_BELOW_FLOOR)
        self.assertEqual(calls.count("NativeFaaTarget"), 2)

    def test_faa_install_current_targets_retries_transient_retry_unavailable(self) -> None:
        """fleet_native_faa_install.install must retry transient RETRY_UNAVAILABLE in current_targets."""
        from unittest import mock
        from mesh.runtime import fleet_native_faa_install

        attempts = {"n": 0}
        cid = b"\x01\x55\x12\x20" + bytes([7]) * 32

        def fake_targets(_client, *, deadline, paired=False):
            attempts["n"] += 1
            if attempts["n"] == 1:
                raise DynError(D.RETRY_UNAVAILABLE, "127.0.0.3:25177: UNAVAILABLE")
            # On retry 2, raise REFUSED_POLICY (non-retryable) so we prove retry happened
            raise DynError(D.REFUSED_POLICY, "sentinel_after_retry")

        cancel = threading.Event()
        fleet = SimpleNamespace(
            client=SimpleNamespace(endpoint=SimpleNamespace(cancel=cancel)),
        )
        bootstrap = SimpleNamespace(
            _active=True,
            _end=time.monotonic() + 5.0,
            inputs=SimpleNamespace(run_object={"native_initialization": {"v": 1}}),
            fleet=fleet,
            check=lambda: None,
        )
        backend = SimpleNamespace(_bootstrap=bootstrap)
        with mock.patch.object(fleet_native_faa_install, "validate", return_value={"states": {}}), \
             mock.patch.object(fleet_native_faa_install, "targets", side_effect=fake_targets):
            with self.assertRaises(DynError) as cm:
                fleet_native_faa_install.install(bootstrap, backend)
        self.assertEqual(cm.exception.status, D.REFUSED_POLICY)
        self.assertEqual(attempts["n"], 2)


if __name__ == "__main__":
    unittest.main()
