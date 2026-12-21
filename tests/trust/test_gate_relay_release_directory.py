"""The launch tooling gives its RELAYS the operator's release directory (item 7 of unpublished engineering notes:
only the simulator kit did; a protected learner started by the production launcher could be admitted, by
signers that had the directory since the last shift, and then could not RENEW with a library proof at any
relay: the relay had no verify library and no library secret to release).

Three things, each of which was missing: (1) the launcher's relay environment names the directory, by the
one rule the signers follow (``<work>/attestation_releases``; nothing without it); (2) a relay PROCESS's
configuration, read from exactly that environment, holds it; (3) the name is a host-local path in the
sealed profile's allow list, so a relay started this way is not "running from more than the sealed run
object" in the document's process-environment audit.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "ops" / "launch" / "fine3"))


def test_the_launchers_relay_environment_names_the_operators_release_directory(tmp_path):
    import launch_common as LC

    work = tmp_path / "work"
    work.mkdir()
    assert LC.relay_attestation_env(work) == {}                       # nothing placed: nothing changes
    assert LC.attestation_release_dir_of(work) is None
    (work / "attestation_releases" / "release").mkdir(parents=True)
    env = LC.relay_attestation_env(work)
    assert env == {"MESH_DYN_ATTEST_RELEASE_DIR": str((work / "attestation_releases").resolve())}
    assert LC.attestation_release_dir_of(work) == env["MESH_DYN_ATTEST_RELEASE_DIR"]     # the signers' rule
    # the relay start of the launcher uses it (the one place a relay's environment is assembled)
    src = (ROOT / "ops" / "launch" / "fine3" / "launch_common.py").read_text()
    start = src.index("renv = _child_env(")
    assert "renv.update(relay_attestation_env(work))" in src[start:start + 6000]


def test_a_relay_process_reads_the_directory_from_that_environment(tmp_path):
    work = tmp_path / "work"
    (work / "attestation_releases").mkdir(parents=True)
    probe = (
        "import json, os, sys\n"
        "sys.path.insert(0, sys.argv[1]); sys.path.insert(0, sys.argv[1] + '/ops/launch/fine3')\n"
        "import launch_common as LC\n"
        "from mesh.runtime.backbone.dyn_relay.config import RelayConfig\n"
        "env = {'MESH_DYN_RUN_DIR': sys.argv[2], 'MESH_DYN_NODE_VOLUME': sys.argv[2], 'MESH_DYN_ETCD_ENDPOINTS': 'http://127.0.0.1:1',\n"
        "       'MESH_DYN_BLOB_DIR': sys.argv[2], 'MESH_DYN_LISTEN_HOST': '127.0.0.1', 'MESH_DYN_PUBLIC_IP': '127.0.0.1',\n"
        "       'MESH_DYN_PXP2P_PORT': '1', 'MESH_DYN_PXP2P': '/bin/true', 'MESH_DYN_ENABLE': '1'}\n"
        "env.update(LC.relay_attestation_env(sys.argv[3]))\n"
        "cfg = RelayConfig.from_env(env)\n"
        "print(json.dumps({'dir': str(cfg.attestation_release_dir) if cfg.attestation_release_dir else None}))\n")
    res = subprocess.run([sys.executable, "-c", probe, str(ROOT), str(tmp_path), str(work)], capture_output=True, text=True,
                         env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}, timeout=120)
    assert res.returncode == 0, res.stderr[-1500:]
    assert json.loads(res.stdout.strip().splitlines()[-1]) == {"dir": str((work / "attestation_releases").resolve())}


def test_the_name_is_a_host_local_path_of_the_sealed_profile():
    from mesh.control import scale_profile as SP

    assert SP.is_governed("MESH_DYN_ATTEST_RELEASE_DIR")
    assert SP.is_allow_listed("MESH_DYN_ATTEST_RELEASE_DIR")
    kept = SP.scrub_inherited({"MESH_DYN_ATTEST_RELEASE_DIR": "/x", "MESH_HEAD_PUBLISH_FAST_PATH": "1"}, log_dropped=False)
    assert kept == {"MESH_DYN_ATTEST_RELEASE_DIR": "/x"}              # a path stays; a behaviour switch does not
    doc = SP.classify_process_env({}, "relay", {"MESH_DYN_ATTEST_RELEASE_DIR": "/x"})
    assert doc["unexplained"] == {} and doc["allow_listed"] == ["MESH_DYN_ATTEST_RELEASE_DIR"]
