"""Failing-first tests for sealed RunObject transport_security (no silent plaintext fallback)."""
from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from mesh.control import schema as S
from mesh.runtime.backbone import tls as btls
from mesh.wire.status import DynError


class TestSealedTransportSecurity(unittest.TestCase):
    def tearDown(self) -> None:
        if hasattr(btls, "reset_sealed_transport_security"):
            btls.reset_sealed_transport_security()

    def test_schema_validates_transport_security_field(self) -> None:
        self.assertIn("transport_security", {f.name for f in S.RUN_OBJECT_V2.fields})
        self.assertIn("transport_security", S.V2_POLICY_INPUTS)
        # Valid sealed TLS policy
        S._transport_security_policy_check(
            {"transport_security": {"v": 1, "tls_required": True, "run_ca_sha256": bytes([0xAB]) * 32, "mtls_control": True}}
        )
        # tls_required=True without run_ca_sha256 must be refused
        with self.assertRaises(DynError):
            S._transport_security_policy_check({"transport_security": {"v": 1, "tls_required": True}})
        # Wrong run_ca_sha256 length refused
        with self.assertRaises(DynError):
            S._transport_security_policy_check(
                {"transport_security": {"v": 1, "tls_required": True, "run_ca_sha256": b"short"}}
            )

    def test_sealed_tls_required_has_no_silent_plaintext_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            gid = bytes([0x42]) * 32
            ca = btls.generate_run_ca(td, run_genesis_id=gid)
            ro = {
                "transport_security": {
                    "v": 1,
                    "tls_required": True,
                    "run_ca_sha256": bytes.fromhex(ca["ca_sha256_hex"]),
                    "mtls_control": True,
                }
            }
            btls.set_sealed_transport_security(ro)
            # Even with MESH_GRPC_TLS completely UNSET, grpc_tls_enabled must be True
            with mock.patch.dict(os.environ, {}, clear=False):
                os.environ.pop("MESH_GRPC_TLS", None)
                os.environ.pop("MESH_GRPC_TLS_CA", None)
                self.assertTrue(btls.grpc_tls_enabled())
                # Attempting to open a gRPC channel without CA must FAIL CLOSED, never plaintext
                with self.assertRaises(RuntimeError) as cm:
                    btls.make_grpc_channel("127.0.0.1:21001")
                self.assertIn("REFUSED_TLS_CONFIG", str(cm.exception))

            # Explicit MESH_GRPC_TLS=0 against a TLS-sealed run must be REFUSED
            with mock.patch.dict(os.environ, {"MESH_GRPC_TLS": "0"}, clear=False):
                with self.assertRaises(RuntimeError) as cm2:
                    btls.grpc_tls_enabled()
                self.assertIn("REFUSED_TLS_REQUIRED", str(cm2.exception))

            # Explicit tls_override=False must be REFUSED
            with self.assertRaises(RuntimeError) as cm3:
                btls.grpc_tls_enabled(False)
            self.assertIn("REFUSED_TLS_REQUIRED", str(cm3.exception))

            # Plaintext http:// etcd and canon endpoints must be REFUSED
            from mesh.control.client import EtcdControlStore
            with self.assertRaises(RuntimeError) as cm4:
                EtcdControlStore(["http://127.0.0.1:2379"])
            self.assertIn("REFUSED_TLS_REQUIRED", str(cm4.exception))

            from mesh.data.canon_stream import CanonHttpClient
            with self.assertRaises(RuntimeError) as cm5:
                CanonHttpClient(["http://127.0.0.1:24000"])
            self.assertIn("REFUSED_TLS_REQUIRED", str(cm5.exception))

            # Wrong Run CA certificate must be REFUSED by CA pin
            other_dir = Path(td) / "other_ca"
            other_ca = btls.generate_run_ca(other_dir, run_genesis_id=bytes([0x99]) * 32)
            with mock.patch.dict(os.environ, {"MESH_GRPC_TLS_CA": other_ca["ca_cert_path"]}, clear=False):
                os.environ.pop("MESH_GRPC_TLS", None)
                with self.assertRaises(RuntimeError) as cm6:
                    btls.make_grpc_channel("127.0.0.1:21001")
                self.assertIn("REFUSED_TLS_CA_PIN", str(cm6.exception))

    def test_absent_transport_security_preserves_589306942_plaintext_default(self) -> None:
        btls.set_sealed_transport_security({})
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("MESH_GRPC_TLS", None)
            self.assertFalse(btls.grpc_tls_enabled())


if __name__ == "__main__":
    unittest.main()
