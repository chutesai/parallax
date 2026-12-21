"""The Mac application's OLD entry module. The application now starts the release bundle's one launcher
(``bin/mesh-learner``: the same start as the Spark image's), which verifies the bundle through THE protected
start (mesh.participant.protect.start), joins and replaces itself with the node supervisor.

Kept as a thin entry for a payload whose ``payload.json`` still names ``-m mesh.participant.macapp``: it finds
the bundle this module was imported from and runs that launcher. It loads no library and makes no attestor
itself: the protection library belongs to the protected start alone, and the attestor that asks the guard
over the inherited descriptor is made where the attestation client needs it (mesh.participant.attest.client,
``"attestor": "mac-guard"``).
"""

from __future__ import annotations

import runpy
import sys
from pathlib import Path


def bundle_launcher() -> Path:
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "bin" / "mesh-learner").is_file() and (parent / "RELEASE_MANIFEST.json").is_file():
            return parent / "bin" / "mesh-learner"
    raise SystemExit("mesh.participant.macapp: not running from a release bundle (no bin/mesh-learner above this module)")


def main() -> int:
    launcher = bundle_launcher()
    sys.argv = [str(launcher)] + sys.argv[1:]
    runpy.run_path(str(launcher), run_name="__main__")
    return 0


if __name__ == "__main__":
    sys.exit(main())
