"""Failing-first test: pxp2p schema worker validation must NOT pull torch into memory.

pxp2p enforces a 3-second schema batch deadline on cold start. Importing torch (~1.7-2.5s
under load, ~300 MiB RSS) inside mesh.discovery.source_schemas.bindings() causes spurious
RETRY_UNAVAILABLE: local closure schema exits on busy hosts.
"""
from __future__ import annotations

import subprocess
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]


class TestSchemaWorkerNoTorchImport(unittest.TestCase):
    def test_source_schemas_bindings_does_not_import_torch(self) -> None:
        code = (
            "import sys; "
            "from mesh.discovery import records, source_schemas; "
            "rows = source_schemas.bindings(); "
            "assert len(rows) > 10; "
            "assert 'torch' not in sys.modules, 'torch must not be imported by pxp2p schema worker'"
        )
        res = subprocess.run(
            [sys.executable, "-c", code],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            timeout=30.0,
        )
        self.assertEqual(
            res.returncode,
            0,
            f"source_schemas.bindings() imported torch:\nSTDOUT: {res.stdout}\nSTDERR: {res.stderr}",
        )


if __name__ == "__main__":
    unittest.main()
