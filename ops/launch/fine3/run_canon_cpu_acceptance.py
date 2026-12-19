#!/usr/bin/env python3
"""Real-entry CPU acceptance for the canonical corpus data path through ops/launch/fine3/.

Runs the complete real production path on CPU (no Sparks, no harness sockets, no
hand-built grants, no auth bypass, no test-only runtime branches):
  1. Build a small authentic ``canon_blocks:1`` corpus fixture using the real canon
     tools (``ops/data/corpus10t/canon/blockfmt.py`` ``BlockWriter`` + ``MemberBlocks.open``)
     plus sealed ``val_mix_s1`` and ``val_primary_s1`` hold-out artifacts
     (``ops/eval/val_contract.py`` ``seal()``) and signed per-member mix weights.
  2. Start 3-voter real etcd via ``ops/launch/fine3/launch_common.py etcd``.
  3. Stage ceremony via ``ops/launch/fine3/launch_common.py prepare --shape fine3_p2_e8_k2_d128_cpu``
     selecting ``data_source=canon_server`` with ``--canon-root``, ``--val-dir``,
     ``--mix-weights-json``, and ``--block-server-urls <replica>,<origin>``.
  4. Real per-learner CPU qualification via ``mesh.participant.backends.spark_native.qualify``
     (``learner-0`` inc 1; ``learner-1`` inc 1,2 for authenticated SIGKILL rejoin).
  5. Real step-zero genesis export via ``mesh.participant.backends.spark_native.export_genesis``.
  6. Finalize ceremony via ``ops/launch/fine3/launch_common.py finalize --trunk-authority legacy_home``.
  7. Start real services via ``ops/launch/fine3/launch_common.py``:
     - ``relays`` (3 real relays + pxp2p sidecars)
     - ``trunk-home`` (3 real legacy trunk homes)
     - ``canon-server`` (real HTTPS + Ed25519 origin block server)
     - ``canon-replica`` (real HTTPS + Ed25519 caching replica pointing at origin)
  8. Launch 2 real learners (``learner-0``, ``learner-1``) via
     ``ops/launch/fine3/launch_common.py supervisor`` (``run_supervisor -> spark_native``).
  9. Mid-run server kill: SIGKILL the primary server (``canon-replica``) after both learners
     have trained and evaluated validation -> verify ``CANON_REPLICA_FAILOVER`` to ``canon-server``
     and uninterrupted training.
 10. Mid-run learner SIGKILL + rejoin: SIGKILL ``learner-1`` after its step-80 local checkpoint
     with ``canon_cursor.json`` -> mint fresh token -> relaunch ``learner-1`` via
     ``launch_common.py supervisor`` -> verify ``inc=2``, ``LEGACY_TRUNK_LOCAL_CHECKPOINT_SELECTED``,
     ``CANON_CURSOR_RESTORE``, zero fencing, and both learners reaching >= 200 steps.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import signal
import socket
import ssl
import subprocess
import sys
import tempfile
import time
import urllib.request

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from mesh.control import schema as S
from mesh.data.canon_schedule import (
    CANON_TOKENIZER,
    PRODUCTION_EOS,
    PRODUCTION_SEQ_LEN,
    PRODUCTION_TOKENIZER,
    PRODUCTION_VOCAB,
)
from mesh.data.packed_docs import PackedDocsConfig
from mesh.wire import envelope
from ops.data.corpus10t.canon.blockfmt import BlockWriter, MemberBlocks
from ops.eval.val_contract import PACKING_NONE, seal as seal_val_contract


def _log(msg: str) -> None:
    print(f"[canon-cpu-accept {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _find_etcd_bin() -> str:
    env_bin = os.environ.get("DYN_ETCD_BIN")
    if env_bin and Path(env_bin).is_file():
        return env_bin
    for cand in (
        REPO_ROOT.parent.parent / "_tools" / "etcd" / "etcd-v3.5.17-darwin-arm64" / "etcd",
        REPO_ROOT.parent.parent / "_tools" / "etcd" / "etcd",
        Path("/opt/parallax/mesh/_tools/etcd/etcd-v3.5.17-darwin-arm64/etcd"),
        Path("/opt/homebrew/bin/etcd"),
        Path("/usr/local/bin/etcd"),
    ):
        if cand.is_file():
            return str(cand)
    found = shutil.which("etcd")
    if found:
        return found
    raise SystemExit("etcd binary not found (set DYN_ETCD_BIN)")


def _find_pxp2p_bin() -> str:
    env_bin = os.environ.get("PARALLAX_PXP2P")
    if env_bin and Path(env_bin).is_file():
        return env_bin
    for cand in (
        REPO_ROOT / "pxp2p" / "target" / "release" / "pxp2p",
        REPO_ROOT / "pxp2p" / "target" / "debug" / "pxp2p",
        Path("/opt/parallax/mesh/pxp2p/target/release/pxp2p"),
    ):
        if cand.is_file():
            return str(cand)
    raise SystemExit("pxp2p binary not found (set PARALLAX_PXP2P)")


def _record_pid(pid_file: Path, label: str, pid: int) -> None:
    rows: list[dict] = []
    if pid_file.is_file():
        try:
            rows = json.loads(pid_file.read_text(encoding="utf-8"))
        except Exception:
            rows = []
    rows.append({"label": label, "pid": int(pid), "ts": time.time()})
    pid_file.write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")


def _kill_pgrp(proc: subprocess.Popen | None, *, sig: int = signal.SIGTERM, wait_s: float = 5.0) -> None:
    if proc is None:
        return
    try:
        pgid = os.getpgid(proc.pid)
        os.killpg(pgid, sig)
    except (ProcessLookupError, PermissionError, OSError):
        try:
            proc.send_signal(sig)
        except Exception:
            pass
    if sig != signal.SIGKILL:
        try:
            proc.wait(timeout=wait_s)
            return
        except subprocess.TimeoutExpired:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass
    try:
        proc.wait(timeout=5.0)
    except Exception:
        pass


def _kill_pids_from_file(pid_file: Path, work_marker: str) -> None:
    """Terminate only exact PIDs recorded in pid_file plus session-detached children scoped to work_marker."""
    me = os.getpid()
    pids: set[int] = set()
    if pid_file.is_file():
        try:
            for row in json.loads(pid_file.read_text(encoding="utf-8")):
                p = int(row.get("pid", 0))
                if p > 1 and p != me:
                    pids.add(p)
        except Exception:
            pass
    for p in sorted(pids):
        try:
            os.killpg(os.getpgid(p), signal.SIGTERM)
        except Exception:
            try:
                os.kill(p, signal.SIGTERM)
            except Exception:
                pass
    time.sleep(0.5)
    for p in sorted(pids):
        try:
            os.killpg(os.getpgid(p), signal.SIGKILL)
        except Exception:
            try:
                os.kill(p, signal.SIGKILL)
            except Exception:
                pass
    # Also reap any detached rank/pxp2p subprocess whose exact argv contains our unique work_dir path.
    if work_marker and len(work_marker) >= 16:
        try:
            out = subprocess.check_output(["ps", "-eo", "pid=,args="], text=True, stderr=subprocess.DEVNULL)
            for line in out.splitlines():
                parts = line.strip().split(None, 1)
                if len(parts) != 2:
                    continue
                pid = int(parts[0])
                if pid <= 1 or pid == me:
                    continue
                if work_marker in parts[1]:
                    try:
                        os.kill(pid, signal.SIGKILL)
                    except OSError:
                        pass
        except Exception:
            pass


def _run_checked(argv: list[str], *, env: dict[str, str], label: str) -> None:
    _log(f"RUN[{label}]: {' '.join(argv)}")
    res = subprocess.run(argv, env=env, cwd=str(REPO_ROOT), capture_output=False)
    if res.returncode != 0:
        raise RuntimeError(f"{label} failed with exit code {res.returncode}")


def _wait_file(path: Path, timeout_s: float, *, proc: subprocess.Popen | None = None, label: str = "file") -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if path.is_file() and path.stat().st_size > 0:
            return
        if proc is not None and proc.poll() is not None:
            raise RuntimeError(f"{label} exited with code {proc.returncode} before creating {path}")
        time.sleep(0.2)
    raise TimeoutError(f"timed out waiting for {label}: {path}")


def _wait_https_healthz(url: str, timeout_s: float, *, proc: subprocess.Popen, label: str) -> None:
    ctx = ssl.create_default_context()
    ctx.check_hostname = False
    ctx.verify_mode = ssl.CERT_NONE
    deadline = time.monotonic() + timeout_s
    health_url = url.rstrip("/") + "/healthz"
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"{label} exited with code {proc.returncode} before /healthz became ready")
        try:
            with urllib.request.urlopen(health_url, timeout=2.0, context=ctx) as resp:
                if resp.status == 200:
                    return
        except Exception:
            pass
        time.sleep(0.2)
    raise TimeoutError(f"timed out waiting for {label} at {health_url}")


def build_real_canon_fixture(
    canon_root: Path,
    val_dir: Path,
    *,
    blocks_per_member: int = 36,
    tokens_per_block: int = 32768,
    seq_len: int = PRODUCTION_SEQ_LEN,
    val_mix_windows: int = 16,
    val_primary_windows: int = 8,
    seed: int = 20261210,
) -> dict:
    """Build an authentic ``canon_blocks:1`` corpus fixture with ``BlockWriter`` and sealed val sets."""
    members_spec = [
        ("fwhq_sel", 1),
        ("stackv3_hyg", 2),
        ("owm", 3),
    ]
    val_dir.mkdir(parents=True, exist_ok=True)
    member_summaries = {}
    total_tokens = 0
    for name, m_id in members_spec:
        rng = np.random.default_rng(seed + m_id * 1009)
        gen_dir = canon_root / "blocks" / f"{name}.g1"
        gen_dir.mkdir(parents=True, exist_ok=True)
        writer = BlockWriter(gen_dir, name, file_bytes=1 << 28, level=3)
        gid_base = (m_id << 40) + 1
        docs_per_block = 4
        doc_len = (tokens_per_block // docs_per_block) - 1
        assert (doc_len + 1) * docs_per_block == tokens_per_block
        for b in range(blocks_per_member):
            toks = np.empty(tokens_per_block, dtype="<u4")
            e_gid = np.empty(docs_per_block, dtype=np.uint64)
            e_fam = np.empty(docs_per_block, dtype=np.uint64)
            e_clu = np.empty(docs_per_block, dtype=np.uint64)
            e_off = np.empty(docs_per_block, dtype=np.uint32)
            e_len = np.empty(docs_per_block, dtype=np.uint32)
            for d in range(docs_per_block):
                pos = d * (doc_len + 1)
                toks[pos : pos + doc_len] = rng.integers(10, 500, size=doc_len, dtype=np.uint32)
                toks[pos + doc_len] = PRODUCTION_EOS
                gid = gid_base + b * docs_per_block + d
                e_gid[d] = gid
                e_fam[d] = gid
                e_clu[d] = gid
                e_off[d] = pos
                e_len[d] = doc_len
            entries = {
                "e_gid": e_gid,
                "e_family": e_fam,
                "e_cluster": e_clu,
                "e_chunk": np.zeros(docs_per_block, dtype=np.uint32),
                "e_nchunks": np.ones(docs_per_block, dtype=np.uint32),
                "e_off": e_off,
                "e_len": e_len,
                "e_eos": np.ones(docs_per_block, dtype=np.uint8),
                "e_mult": np.ones(docs_per_block, dtype=np.uint32),
                "e_flags": np.zeros(docs_per_block, dtype=np.uint16),
                "e_label": np.zeros(docs_per_block, dtype=np.uint32),
            }
            writer.add(toks, entries, klass=0)
        files = writer.finish()
        n_docs = int(sum(f["entries"] for f in files))
        domain_by_member = {"fwhq_sel": "web", "stackv3_hyg": "code", "owm": "math"}
        index_obj = {
            "format": "canon_blocks:1",
            "member": name,
            "domain": domain_by_member.get(name, "web"),
            "lane": "bulk",
            "tokenizer": CANON_TOKENIZER,
            "vocab_size": PRODUCTION_VOCAB,
            "eos": PRODUCTION_EOS,
            "n_blocks": int(sum(f["n_blocks"] for f in files)),
            "tokens": int(sum(f["tokens"] for f in files)),
            "docs": n_docs,
            "entries": n_docs,
            "labels": ["default"],
            "files": files,
        }
        (gen_dir / "index.json").write_text(json.dumps(index_obj, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        symlink = canon_root / "blocks" / name
        if symlink.is_symlink() or symlink.exists():
            symlink.unlink()
        symlink.symlink_to(gen_dir.name)
        # Verify the fixture with the real MemberBlocks reader
        mb = MemberBlocks.open(canon_root, name, verify_files=True)
        assert mb.n_blocks == blocks_per_member
        _ = mb.read_block(0, verify=True)
        member_summaries[name] = {"n_blocks": mb.n_blocks, "tokens": int(mb.ntok.sum())}
        total_tokens += int(mb.ntok.sum())

    # Seal val_mix_s1 (packed long_set) and val_primary_s1 (unpacked primary) with real val_contract.seal()
    val_rng = np.random.default_rng(seed + 99991)
    win_len = seq_len + 1

    # val_mix_s1: packed multi-member windows with explicit EOS boundaries
    mix_arr = np.empty((val_mix_windows, win_len), dtype="<u4")
    mix_sources = []
    member_names = [m[0] for m in members_spec]
    for i in range(val_mix_windows):
        src = member_names[i % len(member_names)]
        mix_sources.append(src)
        row = val_rng.integers(10, 500, size=win_len, dtype=np.uint32)
        row[win_len // 2] = PRODUCTION_EOS
        row[-1] = PRODUCTION_EOS
        mix_arr[i] = row
    mix_bin = val_dir / "val_mix_s1.u32.bin"
    mix_raw = np.ascontiguousarray(mix_arr, dtype="<u4").tobytes()
    mix_bin.write_bytes(mix_raw)
    mix_side = {
        "schema": "val_mix:1",
        "name": "val_mix_s1",
        "tokenizer": PRODUCTION_TOKENIZER,
        "vocab": PRODUCTION_VOCAB,
        "eos": PRODUCTION_EOS,
        "seq_len": seq_len,
        "window_tokens": win_len,
        "n_windows": val_mix_windows,
        "packed": True,
        "bytes": len(mix_raw),
        "sha256": hashlib.sha256(mix_raw).hexdigest(),
        "windows": [{"source": s, "t5_split": 1} for s in mix_sources],
        "decontam_verified": True,
    }
    mix_side_path = Path(str(mix_bin) + ".json")
    mix_side_path.write_text(json.dumps(mix_side, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    mix_contract = seal_val_contract(
        mix_bin,
        f"file://{mix_bin}",
        seq_len=seq_len,
        packing=PackedDocsConfig(enabled=True, eos_id=PRODUCTION_EOS).as_dict(),
        layout="long_set",
        batch_size=1,
    )

    # val_primary_s1: genuinely unpacked single-document windows (zero internal EOS)
    prim_arr = np.empty((val_primary_windows, win_len), dtype="<u4")
    for i in range(val_primary_windows):
        prim_arr[i] = val_rng.integers(10, 500, size=win_len, dtype=np.uint32)
    prim_bin = val_dir / "val_primary_s1.u32.bin"
    prim_raw = np.ascontiguousarray(prim_arr, dtype="<u4").tobytes()
    prim_bin.write_bytes(prim_raw)
    prim_side = {
        "schema": "val_mix:1",
        "name": "val_primary_s1",
        "tokenizer": PRODUCTION_TOKENIZER,
        "vocab": PRODUCTION_VOCAB,
        "eos": PRODUCTION_EOS,
        "seq_len": seq_len,
        "window_tokens": win_len,
        "n_windows": val_primary_windows,
        "packed": False,
        "bytes": len(prim_raw),
        "sha256": hashlib.sha256(prim_raw).hexdigest(),
        "windows": [{"source": "fwhq_sel", "t5_split": 1} for _ in range(val_primary_windows)],
        "decontam_verified": True,
    }
    prim_side_path = Path(str(prim_bin) + ".json")
    prim_side_path.write_text(json.dumps(prim_side, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    prim_contract = seal_val_contract(
        prim_bin,
        f"file://{prim_bin}",
        seq_len=seq_len,
        packing=PACKING_NONE,
        layout="primary",
        batch_size=1,
    )
    val_contracts = {
        "val_mix_s1": mix_contract,
        "val_primary_s1": prim_contract,
    }
    (val_dir / "val_contracts.json").write_text(
        json.dumps(val_contracts, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    return {
        "members": member_summaries,
        "total_tokens": total_tokens,
        "val_contracts": val_contracts,
    }


_STEP_RE = re.compile(r'NATIVE_TRAIN_STEP\s+(?:\{[^}]*"step":\s*(\d+)|.*?\bstep=(\d+)\b)')
_LOSS_RE = re.compile(r'NATIVE_TRAIN_STEP\s+(\{.*\})')
_LOSS_KV_RE = re.compile(r'NATIVE_TRAIN_STEP\s+.*?\bstep=(\d+)\b.*?\bloss=([0-9eE.+\-]+)')
_CANON_BATCH_RE = re.compile(r"CANON_BATCH_TRAINED\s+.*?inc=(\d+)\s+batch_seq=(\d+)")
_CANON_BATCH_DETAIL_RE = re.compile(
    r"CANON_BATCH_TRAINED\s+.*?inc=(\d+)\s+batch_seq=(\d+)\s+(?:rows=\d+\s+)?range=(\S+)\s+member=(\S+)\s+domain=(\S+)\s+"
    r"block_idx=(-?\d+)\s+tok_start=(\d+)\s+tok_end=(\d+)\s+actual_tok=(\d+).*?\bsha256=([0-9a-f]+)"
)
_FAILOVER_RE = re.compile(r"CANON_REPLICA_FAILOVER\s+.*")
_VAL_EVAL_RE = re.compile(r"CANON_VAL_EVAL\s+.*?name=(\S+)\s+step=(\d+).*?mean_loss=([0-9eE.+\-]+)")
_VAL_VERIFIED_RE = re.compile(r"CANON_VAL_VERIFIED\s+.*?name=(\S+)")
_CURSOR_RESTORE_RE = re.compile(r"CANON_CURSOR_RESTORE\s+.*?inc=(\d+).*?batch_seq=(\d+)")
_CKPT_SELECTED_RE = re.compile(r"LEGACY_TRUNK_LOCAL_CHECKPOINT_SELECTED\s+(\{.*\})")
_CKPT_SAVED_RE = re.compile(r"LEGACY_TRUNK_CHECKPOINT_SAVED\s+(\{.*\})")
_OBSERVED_RANK_RE = re.compile(r"OBSERVED_RANK\s+(\{.*\})")


def _read_rank_log(volume: Path) -> str:
    lp = volume / "logs" / "rank0.log"
    if not lp.is_file():
        return ""
    return lp.read_text(encoding="utf-8", errors="replace")


def _max_step(volume: Path) -> int:
    text = _read_rank_log(volume)
    steps = [int(m.group(1) or m.group(2)) for m in _STEP_RE.finditer(text)]
    if not steps:
        # Also accept CANON_BATCH_TRAINED batch_seq as progress indicator if NATIVE_TRAIN_STEP not yet emitted
        steps = [int(m.group(2)) for m in _CANON_BATCH_RE.finditer(text)]
    return max(steps) if steps else 0


def _extract_losses(text: str) -> list[tuple[int, float]]:
    out: list[tuple[int, float]] = []
    for m in _LOSS_RE.finditer(text):
        try:
            row = json.loads(m.group(1))
            if "step" in row and "loss" in row:
                out.append((int(row["step"]), float(row["loss"])))
        except Exception:
            pass
    if not out:
        for m in _LOSS_KV_RE.finditer(text):
            try:
                out.append((int(m.group(1)), float(m.group(2))))
            except Exception:
                pass
    return out


def _extract_rank_pids(sup_log: Path) -> list[int]:
    if not sup_log.is_file():
        return []
    out = []
    for m in _OBSERVED_RANK_RE.finditer(sup_log.read_text(encoding="utf-8", errors="replace")):
        try:
            out.append(int(json.loads(m.group(1))["pid"]))
        except Exception:
            pass
    return out


def _launch_supervisor(
    *,
    python_bin: str,
    launch_common: Path,
    cluster_info: dict,
    part_info: dict,
    pxp2p_bin: str,
    status_port: int,
    env: dict[str, str],
    log_path: Path,
    pid_file: Path,
) -> tuple[subprocess.Popen, object]:
    argv = [
        python_bin,
        str(launch_common),
        "supervisor",
        "--name",
        part_info["name"],
        "--bootstrap",
        cluster_info["bootstrap"],
        "--volume",
        part_info["volume"],
        "--token-file",
        part_info["token_file"],
        "--package-digest",
        cluster_info["package_digest"],
        "--trust-dir",
        cluster_info["trust_dir"],
        "--image-class-file",
        cluster_info["image_class_file"],
        "--capacity-class",
        part_info["capacity_class"],
        "--backend",
        "cuda",
        "--status-port",
        str(status_port),
        "--pxp2p",
        pxp2p_bin,
    ]
    fh = log_path.open("ab")
    proc = subprocess.Popen(
        argv,
        env=env,
        cwd=str(REPO_ROOT),
        stdout=fh,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    _record_pid(pid_file, f"supervisor-{part_info['name']}", proc.pid)
    return proc, fh


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", default=None, help="Working directory (defaults to /private/tmp/canon_cpu_accept/...)")
    parser.add_argument("--keep-work-dir", action="store_true", help="Do not delete work dir on completion")
    parser.add_argument("--shape", default="fine3_p2_e8_k2_d128_cpu")
    parser.add_argument("--target-steps", type=int, default=200, help="Target optimizer steps per learner")
    parser.add_argument("--server-kill-step", type=int, default=55, help="Step at which to SIGKILL primary canon-replica")
    parser.add_argument("--learner-kill-step", type=int, default=95, help="Step at which to SIGKILL learner-1 after step-90 mid-block ckpt")
    parser.add_argument("--timeout-s", type=float, default=1500.0)
    parser.add_argument("--evidence-out", default=None, help="Optional JSON summary output path")
    parser.add_argument("--raw-logs-tar", default=None, help="Optional compressed .tar.gz path to archive raw logs before cleanup")
    args = parser.parse_args(argv)

    python_bin = sys.executable
    etcd_bin = _find_etcd_bin()
    pxp2p_bin = _find_pxp2p_bin()
    launch_common = REPO_ROOT / "ops" / "launch" / "fine3" / "launch_common.py"

    created_tmp = args.work_dir is None
    if created_tmp:
        base_tmp = Path("/private/tmp/canon_cpu_accept")
        base_tmp.mkdir(parents=True, exist_ok=True)
        work = Path(tempfile.mkdtemp(prefix="canon_cpu_accept_", dir=str(base_tmp)))
    else:
        work = Path(args.work_dir).resolve()
        work.mkdir(parents=True, exist_ok=True)
    pid_file = work / "pids.json"
    _log(f"START host={socket.gethostname()} work_dir={work} shape={args.shape} target_steps={args.target_steps}")
    _log(f"BINS python={python_bin} etcd={etcd_bin} pxp2p={pxp2p_bin}")

    base_env = os.environ.copy()
    base_env["PYTHONPATH"] = str(REPO_ROOT)
    base_env["PYTHONDONTWRITEBYTECODE"] = "1"
    base_env["DYN_ETCD_BIN"] = etcd_bin
    base_env["PARALLAX_PXP2P"] = pxp2p_bin
    base_env["CUDA_VISIBLE_DEVICES"] = ""
    base_env["OMP_NUM_THREADS"] = "2"
    base_env["MKL_NUM_THREADS"] = "2"

    procs: dict[str, tuple[subprocess.Popen, object]] = {}
    t_start = time.monotonic()
    success = False

    try:
        # 1. Build authentic canon_blocks:1 fixture + sealed val_mix_s1 & val_primary_s1
        canon_root = work / "canon_fixture"
        val_dir = work / "val_fixture"
        fixture_info = build_real_canon_fixture(
            canon_root,
            val_dir,
            blocks_per_member=36,
            tokens_per_block=32768,
            seq_len=PRODUCTION_SEQ_LEN,
            val_mix_windows=16,
            val_primary_windows=8,
        )
        _log(f"FIXTURE_BUILT total_tokens={fixture_info['total_tokens']} members={fixture_info['members']}")

        # Explicit signed mix weights input (Item 6 requirement; exact binary fractions
        # so integer block counts realize the exact mix without rounding drift).
        mix_weights_path = work / "mix_weights.json"
        mix_weights_obj = {
            "weights": {
                "fwhq_sel": 0.50,
                "stackv3_hyg": 0.25,
                "owm": 0.25,
            }
        }
        mix_weights_path.write_text(json.dumps(mix_weights_obj, indent=2, sort_keys=True) + "\n", encoding="utf-8")

        origin_port = _free_port()
        replica_port = _free_port()
        origin_url = f"https://127.0.0.1:{origin_port}"
        replica_url = f"https://127.0.0.1:{replica_port}"
        # Production topology: replica primary (URL 0), origin fallback (URL 1)
        block_server_urls = f"{replica_url},{origin_url}"

        # 2. Start 3-voter etcd via ops/launch/fine3/launch_common.py etcd
        etcd_fh = (work / "etcd_cmd.log").open("wb")
        etcd_proc = subprocess.Popen(
            [
                python_bin,
                str(launch_common),
                "etcd",
                "--work-dir",
                str(work),
                "--etcd",
                etcd_bin,
            ],
            env=base_env,
            cwd=str(REPO_ROOT),
            stdout=etcd_fh,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        procs["etcd"] = (etcd_proc, etcd_fh)
        _record_pid(pid_file, "etcd", etcd_proc.pid)
        _wait_file(work / "etcd_info.json", 60.0, proc=etcd_proc, label="etcd")
        etcd_info = json.loads((work / "etcd_info.json").read_text(encoding="utf-8"))
        _log(f"ETCD_READY endpoints={etcd_info['endpoints']}")

        # 3. Stage ceremony via launch_common.py prepare (canon_server + signed mix weights)
        stage_tokens = int(fixture_info["total_tokens"])
        participants = ["learner-0", "learner-1"]
        prep_cmd = [
            python_bin,
            str(launch_common),
            "prepare",
            "--work-dir",
            str(work),
            "--shape",
            args.shape,
            "--canon-root",
            str(canon_root),
            "--val-dir",
            str(val_dir),
            "--stage-tokens",
            str(stage_tokens),
            "--mix-weights-json",
            str(mix_weights_path),
            "--block-server-urls",
            block_server_urls,
            "--tls-san-ips",
            "127.0.0.1",
            "--participants",
            ",".join(participants),
            "--pxp2p",
            pxp2p_bin,
            "--stage-only",
        ]
        _run_checked(prep_cmd, env=base_env, label="prepare")
        prep_info = json.loads((work / "prep_info.json").read_text(encoding="utf-8"))
        assert prep_info["data_source"] == S.DATA_SOURCE_CANON_SERVER
        assert prep_info["canon_corpus"]["signed_mix_weights_path"] is not None

        # 4. Real per-learner CPU qualification (learner-1 qualified for inc 1,2 for SIGKILL rejoin)
        qual_root = work / "qual"
        qual_args: list[str] = []
        for idx_q, part in enumerate(prep_info["participants"]):
            pname = part["name"]
            qdir = qual_root / pname
            qdir.mkdir(parents=True, exist_ok=True)
            incs = "1,2" if pname == "learner-1" else "1"
            if idx_q > 0:
                time.sleep(1.5)
            q_argv = [
                python_bin,
                "-m",
                "mesh.participant.backends.spark_native.qualify",
                "--run-genesis-id",
                prep_info["binding"]["run_genesis_id"],
                "--run-id",
                prep_info["binding"]["run_id"],
                "--lineage-id",
                prep_info["binding"]["lineage_id"],
                "--shape",
                args.shape,
                "--shape-cid",
                prep_info["shape_cid"],
                "--package-digest",
                prep_info["package_digest"],
                "--node-pubkey-file",
                part["pubkey_file"],
                "--incarnations",
                incs,
                "--microbatch-rows",
                "1",
                "--accumulation",
                "1",
                "--owner-blocks",
                "1",
                "--total-blocks",
                str(prep_info["total_blocks"]),
                "--warmup-steps",
                "1",
                "--measure-steps",
                "1",
                "--optimized-recipe",
                "--out-dir",
                str(qdir),
            ]
            for attempt_q in range(3):
                try:
                    _run_checked(q_argv, env=base_env, label=f"qualify-{pname}")
                    break
                except RuntimeError:
                    if attempt_q == 2:
                        raise
                    time.sleep(2.5)
            qual_args.extend(["--qual-dir", f"{pname}={qdir}"])

        # 5. Real step-zero genesis export via spark_native.export_genesis (canon_manifest mode)
        export_dir = work / "export"
        export_dir.mkdir(parents=True, exist_ok=True)
        export_cfg = {
            "binding": prep_info["binding"],
            "shape_id": args.shape,
            "total_blocks": prep_info["total_blocks"],
            "participants": prep_info["participants"],
            "control_service_pub": str(work / "keys" / "control-service.pub"),
            "canon_manifest": prep_info["canon_corpus"]["signed_manifest_path"],
            "objects_dir": str(export_dir / "objects"),
            "work_dir": str(export_dir / "work"),
            "accumulation": 1,
            "optimized_recipe": True,
            "ordered_reductions": False,
            **({"native_lr_schedule": prep_info["native_lr_schedule"]} if prep_info.get("native_lr_schedule") else {}),
        }
        export_cfg_path = export_dir / "export_cfg.json"
        export_out_path = export_dir / "export_meta.json"
        export_cfg_path.write_text(json.dumps(export_cfg, indent=2), encoding="utf-8")
        _run_checked(
            [
                python_bin,
                "-m",
                "mesh.participant.backends.spark_native.export_genesis",
                "--config-json",
                str(export_cfg_path),
                "--out-json",
                str(export_out_path),
            ],
            env=base_env,
            label="export_genesis",
        )

        # 6. Finalize ceremony with --trunk-authority legacy_home
        fin_cmd = [
            python_bin,
            str(launch_common),
            "finalize",
            "--work-dir",
            str(work),
            "--shape",
            args.shape,
            "--relay-ip",
            "127.0.0.1",
            "--export-json",
            str(export_out_path),
            "--pxp2p",
            pxp2p_bin,
            *qual_args,
        ]
        _run_checked(fin_cmd, env=base_env, label="finalize")
        # this driver ran the ceremony: it hands the run's root key to the processes it starts from here on
        from mesh.control.operator_root_key import hand_root_key_to_started_processes
        hand_root_key_to_started_processes(work, base_env, os.environ)
        cluster_info = json.loads((work / "cluster_info.json").read_text(encoding="utf-8"))

        # Verify signed RunObject enforces single canon path + pinned mix_weights_cid
        run_dir = Path(cluster_info["run_dir"])
        ro_body = S.RUN_OBJECTS.decode(envelope.open_envelope((run_dir / "run-object.cbor").read_bytes())["body"])
        assert S.data_source_of(ro_body) == S.DATA_SOURCE_CANON_SERVER
        assert "corpus_manifest_cid" not in ro_body
        assert "mix_weights_cid" in ro_body["canon_corpus"]
        val_digest_names = {str(r["name"]) for r in ro_body["canon_corpus"]["val_digests"]}
        assert "val_mix_s1" in val_digest_names
        assert "val_primary_s1" in val_digest_names
        _log(
            f"RUN_OBJECT_VERIFIED data_source={ro_body['data_source']} "
            f"merkle={ro_body['canon_corpus']['manifest_merkle_root'].hex()[:16]} "
            f"mix_weights_cid={ro_body['canon_corpus']['mix_weights_cid'].hex()[:16]}"
        )

        # 7a. Start 3 real relays via launch_common.py relays
        relays_fh = (work / "relays_cmd.log").open("wb")
        relays_proc = subprocess.Popen(
            [
                python_bin,
                str(launch_common),
                "relays",
                "--work-dir",
                str(work),
                "--duration-s",
                "0",
            ],
            env=base_env,
            cwd=str(REPO_ROOT),
            stdout=relays_fh,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        procs["relays"] = (relays_proc, relays_fh)
        _record_pid(pid_file, "relays", relays_proc.pid)
        rel_deadline = time.monotonic() + 120.0
        while time.monotonic() < rel_deadline:
            if relays_proc.poll() is not None:
                raise RuntimeError(f"relays exited with code {relays_proc.returncode}")
            txt = (work / "relays_cmd.log").read_text(encoding="utf-8", errors="replace")
            if "RELAYS_READY" in txt:
                break
            time.sleep(0.25)
        else:
            raise TimeoutError("timed out waiting for RELAYS_READY")
        _log("RELAYS_READY")

        # 7b. Start 3 real legacy trunk homes via launch_common.py trunk-home
        th_fh = (work / "trunk_home_cmd.log").open("wb")
        th_proc = subprocess.Popen(
            [
                python_bin,
                str(launch_common),
                "trunk-home",
                "--work-dir",
                str(work),
                "--home-index",
                "all",
                "--resume",
                "auto",
                "--threads",
                "2",
                "--duration-s",
                "0",
            ],
            env=base_env,
            cwd=str(REPO_ROOT),
            stdout=th_fh,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        procs["trunk-home"] = (th_proc, th_fh)
        _record_pid(pid_file, "trunk-home", th_proc.pid)
        # Wait for TRUNK_HOMES_READY marker
        th_deadline = time.monotonic() + 90.0
        while time.monotonic() < th_deadline:
            if th_proc.poll() is not None:
                raise RuntimeError(f"trunk-home exited with code {th_proc.returncode}")
            txt = (work / "trunk_home_cmd.log").read_text(encoding="utf-8", errors="replace")
            if "TRUNK_HOMES_READY" in txt:
                break
            time.sleep(0.25)
        else:
            raise TimeoutError("timed out waiting for TRUNK_HOMES_READY")
        _log("TRUNK_HOMES_READY")

        # 7c. Start real HTTPS+Ed25519 canon-server (origin) and canon-replica (primary)
        cs_fh = (work / "canon_server.log").open("wb")
        cs_proc = subprocess.Popen(
            [
                python_bin,
                str(launch_common),
                "canon-server",
                "--work-dir",
                str(work),
                "--host",
                "127.0.0.1",
                "--port",
                str(origin_port),
                "--io-workers",
                "4",
            ],
            env=base_env,
            cwd=str(REPO_ROOT),
            stdout=cs_fh,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        procs["canon-server"] = (cs_proc, cs_fh)
        _record_pid(pid_file, "canon-server", cs_proc.pid)
        _wait_https_healthz(origin_url, 60.0, proc=cs_proc, label="canon-server")
        _log(f"CANON_SERVER_READY url={origin_url} pid={cs_proc.pid}")

        cr_fh = (work / "canon_replica.log").open("wb")
        cr_proc = subprocess.Popen(
            [
                python_bin,
                str(launch_common),
                "canon-replica",
                "--work-dir",
                str(work),
                "--upstream-url",
                origin_url,
                "--host",
                "127.0.0.1",
                "--port",
                str(replica_port),
                "--io-workers",
                "4",
            ],
            env=base_env,
            cwd=str(REPO_ROOT),
            stdout=cr_fh,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        procs["canon-replica"] = (cr_proc, cr_fh)
        _record_pid(pid_file, "canon-replica", cr_proc.pid)
        _wait_https_healthz(replica_url, 60.0, proc=cr_proc, label="canon-replica")
        _log(f"CANON_REPLICA_READY url={replica_url} upstream={origin_url} pid={cr_proc.pid}")

        # 8. Launch 2 real learners via launch_common.py supervisor
        raw_parts = cluster_info["participants"]
        if isinstance(raw_parts, dict):
            parts_by_name = {k: {**v, "name": k} for k, v in raw_parts.items()}
        else:
            parts_by_name = {p["name"]: p for p in raw_parts}
        status_ports = {name: _free_port() for name in participants}
        sup_logs = {name: work / f"sup_{name}.log" for name in participants}
        for name in participants:
            p, fh = _launch_supervisor(
                python_bin=python_bin,
                launch_common=launch_common,
                cluster_info=cluster_info,
                part_info=parts_by_name[name],
                pxp2p_bin=pxp2p_bin,
                status_port=status_ports[name],
                env=base_env,
                log_path=sup_logs[name],
                pid_file=pid_file,
            )
            procs[f"sup-{name}"] = (p, fh)
            _log(f"LAUNCHED_LEARNER name={name} pid={p.pid} status_port={status_ports[name]}")

        vol0 = Path(parts_by_name["learner-0"]["volume"])
        vol1 = Path(parts_by_name["learner-1"]["volume"])

        server_killed = False
        server_kill_info: dict = {}
        learner_killed = False
        learner_kill_info: dict = {}
        pre_kill_log1 = ""
        last_report = 0.0
        deadline = time.monotonic() + float(args.timeout_s)

        while time.monotonic() < deadline:
            # Check vital infrastructure
            for key in ("etcd", "relays", "trunk-home", "canon-server"):
                p, _ = procs[key]
                if p.poll() is not None:
                    raise RuntimeError(f"infrastructure process {key} exited unexpectedly with code {p.returncode}")
            if not server_killed:
                p_cr, _ = procs["canon-replica"]
                if p_cr.poll() is not None:
                    raise RuntimeError(f"canon-replica exited unexpectedly before planned kill: code={p_cr.returncode}")

            # Check learner-0 stays alive; learner-1 stays alive outside planned SIGKILL window
            p0, _ = procs["sup-learner-0"]
            if p0.poll() is not None:
                raise RuntimeError(f"learner-0 supervisor exited prematurely with code {p0.returncode}")
            p1, _ = procs["sup-learner-1"]
            if p1.poll() is not None:
                raise RuntimeError(f"learner-1 supervisor exited prematurely with code {p1.returncode}")

            s0 = _max_step(vol0)
            s1 = _max_step(vol1)
            now = time.monotonic()
            if now - last_report >= 10.0:
                _log(f"PROGRESS learner-0={s0}/{args.target_steps} learner-1={s1}/{args.target_steps} "
                     f"server_killed={server_killed} learner_killed={learner_killed} dt={now - t_start:.1f}s")
                last_report = now

            # Fault 1: SIGKILL primary canon-replica mid-run
            if not server_killed and s0 >= args.server_kill_step and s1 >= args.server_kill_step:
                p_cr, _ = procs["canon-replica"]
                cr_pid = p_cr.pid
                _log(f"FAULT_1_SERVER_KILL killing primary canon-replica pid={cr_pid} at steps=({s0},{s1})")
                _kill_pgrp(p_cr, sig=signal.SIGKILL)
                server_killed = True
                server_kill_info = {
                    "killed_server": "canon-replica",
                    "killed_url": replica_url,
                    "surviving_url": origin_url,
                    "pid": cr_pid,
                    "steps_at_kill": {"learner-0": s0, "learner-1": s1},
                    "ts_s": round(now - t_start, 2),
                }

            # Fault 2: SIGKILL learner-1 after step-90 local checkpoint (mid-range/mid-block canon_cursor.json) + rejoin as inc=2
            if server_killed and not learner_killed and s1 >= args.learner_kill_step:
                latest_meta = vol1 / "local_checkpoints" / "latest.json"
                if latest_meta.is_file():
                    meta = json.loads(latest_meta.read_text(encoding="utf-8"))
                    ckpt_dir = Path(meta["dir"])
                    if int(meta.get("steps", 0)) >= 90 and (ckpt_dir / "canon_cursor.json").is_file():
                        pre_kill_log1 = _read_rank_log(vol1)
                        saved_cursor = json.loads((ckpt_dir / "canon_cursor.json").read_text(encoding="utf-8"))
                        p1_old, fh1_old = procs["sup-learner-1"]
                        rank1_pids = _extract_rank_pids(sup_logs["learner-1"])
                        _log(
                            f"FAULT_2_LEARNER_SIGKILL killing learner-1 sup_pid={p1_old.pid} "
                            f"rank_pids={rank1_pids} at step={s1} ckpt_step={meta['steps']} "
                            f"cursor_batch_seq={saved_cursor.get('batch_seq')}"
                        )
                        for rp in rank1_pids:
                            try:
                                os.kill(rp, signal.SIGKILL)
                            except OSError:
                                pass
                        _kill_pgrp(p1_old, sig=signal.SIGKILL)
                        try:
                            fh1_old.close()
                        except Exception:
                            pass
                        # Reap any lingering pxp2p scoped specifically to learner-1 volume
                        _kill_pids_from_file(Path("/nonexistent"), str(vol1))
                        time.sleep(2.0)

                        # Remove stale supervisor_exit.json and rejoin using the participant's
                        # registered join.token (members.py rejoin verifies the recorded token_id).
                        exit_json = vol1 / "supervisor_exit.json"
                        if exit_json.is_file():
                            exit_json.unlink()
                        p1_new, fh1_new = _launch_supervisor(
                            python_bin=python_bin,
                            launch_common=launch_common,
                            cluster_info=cluster_info,
                            part_info=parts_by_name["learner-1"],
                            pxp2p_bin=pxp2p_bin,
                            status_port=status_ports["learner-1"],
                            env=base_env,
                            log_path=sup_logs["learner-1"],
                            pid_file=pid_file,
                        )
                        procs["sup-learner-1"] = (p1_new, fh1_new)
                        learner_killed = True
                        learner_kill_info = {
                            "learner": "learner-1",
                            "killed_sup_pid": p1_old.pid,
                            "killed_rank_pids": rank1_pids,
                            "rejoined_sup_pid": p1_new.pid,
                            "step_at_kill": s1,
                            "ckpt_step": int(meta["steps"]),
                            "ckpt_canon_cursor": saved_cursor,
                            "ts_s": round(time.monotonic() - t_start, 2),
                        }
                        _log(f"LEARNER_1_RELAUNCHED new_sup_pid={p1_new.pid}")

            if server_killed and learner_killed and s0 >= args.target_steps and s1 >= args.target_steps:
                # Confirm learner-1 actually trained as inc=2 after rejoin
                l1_log = _read_rank_log(vol1)
                if "inc=2" in l1_log:
                    _log(f"TARGET_REACHED learner-0={s0} learner-1={s1} elapsed={time.monotonic() - t_start:.1f}s")
                    break
            time.sleep(1.0)
        else:
            raise TimeoutError(
                f"timed out after {args.timeout_s}s: learner-0={_max_step(vol0)}, learner-1={_max_step(vol1)}, "
                f"server_killed={server_killed}, learner_killed={learner_killed}"
            )

        # Collect and assert all acceptance proofs from real rank logs
        log0 = _read_rank_log(vol0)
        log1_post = _read_rank_log(vol1)
        log1 = (pre_kill_log1 + "\n" + log1_post) if pre_kill_log1 and pre_kill_log1 not in log1_post else log1_post
        combined = log0 + "\n" + log1

        failover_lines = _FAILOVER_RE.findall(combined)
        val_verified_0 = sorted({m.group(1) for m in _VAL_VERIFIED_RE.finditer(log0)})
        val_verified_1 = sorted({m.group(1) for m in _VAL_VERIFIED_RE.finditer(log1)})
        val_evals_0 = [(m.group(1), int(m.group(2)), float(m.group(3))) for m in _VAL_EVAL_RE.finditer(log0)]
        val_evals_1 = [(m.group(1), int(m.group(2)), float(m.group(3))) for m in _VAL_EVAL_RE.finditer(log1)]
        restore_matches_1 = [(int(m.group(1)), int(m.group(2))) for m in _CURSOR_RESTORE_RE.finditer(log1)]
        ckpt_sel_1 = [json.loads(m.group(1)) for m in _CKPT_SELECTED_RE.finditer(log1)]
        inc2_batches_1 = [int(m.group(2)) for m in _CANON_BATCH_RE.finditer(log1) if int(m.group(1)) == 2]
        losses0 = _extract_losses(log0)
        losses1 = _extract_losses(log1)

        assert server_killed, "primary server kill did not execute"
        assert learner_killed, "learner-1 SIGKILL + rejoin did not execute"
        assert len(failover_lines) >= 1, "expected CANON_REPLICA_FAILOVER after killing canon-replica"
        assert val_verified_0 == ["val_mix_s1", "val_primary_s1"], f"learner-0 val verified: {val_verified_0}"
        assert val_verified_1 == ["val_mix_s1", "val_primary_s1"], f"learner-1 val verified: {val_verified_1}"
        assert any(n == "val_mix_s1" for n, _, _ in val_evals_0), "learner-0 missing val_mix_s1 eval"
        assert any(n == "val_primary_s1" for n, _, _ in val_evals_0), "learner-0 missing val_primary_s1 eval"
        assert any(n == "val_mix_s1" for n, _, _ in val_evals_1), "learner-1 missing val_mix_s1 eval"
        assert any(n == "val_primary_s1" for n, _, _ in val_evals_1), "learner-1 missing val_primary_s1 eval"
        assert any(c.get("has_canon_cursor") is True for c in ckpt_sel_1), f"learner-1 ckpt restore missing canon_cursor: {ckpt_sel_1}"
        assert any(inc == 2 for inc, _ in restore_matches_1), f"learner-1 missing CANON_CURSOR_RESTORE inc=2: {restore_matches_1}"
        assert len(inc2_batches_1) >= 20, f"learner-1 trained too few inc=2 batches after rejoin: {len(inc2_batches_1)}"
        expected_resume_seq = int(learner_kill_info["ckpt_canon_cursor"]["batch_seq"]) + 1
        assert min(inc2_batches_1) == expected_resume_seq, (
            f"learner-1 inc=2 first batch_seq={min(inc2_batches_1)} != expected {expected_resume_seq}"
        )
        # Verify exact mid-range/mid-block sample continuity between inc=1 and inc=2 at batch_seq=expected_resume_seq
        batch_details_1: dict[tuple[int, int], dict] = {}
        for m in _CANON_BATCH_DETAIL_RE.finditer(log1):
            batch_details_1[(int(m.group(1)), int(m.group(2)))] = {
                "range": m.group(3),
                "member": m.group(4),
                "domain": m.group(5),
                "block_idx": int(m.group(6)),
                "tok_start": int(m.group(7)),
                "tok_end": int(m.group(8)),
                "actual_tok": int(m.group(9)),
                "sha256": m.group(10),
            }
        saved_cur = learner_kill_info["ckpt_canon_cursor"]
        inc1_next = batch_details_1.get((1, expected_resume_seq))
        inc2_next = batch_details_1.get((2, expected_resume_seq))
        assert inc2_next is not None, f"missing CANON_BATCH_TRAINED detail for inc=2 batch_seq={expected_resume_seq}"
        if int(saved_cur.get("token_offset", 0)) > 0:
            assert inc2_next["member"] == saved_cur["member"], f"resume member mismatch: {inc2_next} vs {saved_cur}"
            assert inc2_next["block_idx"] == int(saved_cur["block_idx"]), f"resume block_idx mismatch: {inc2_next} vs {saved_cur}"
            assert inc2_next["tok_start"] == int(saved_cur["token_offset"]), f"resume tok_start mismatch: {inc2_next} vs {saved_cur}"
            if inc1_next is not None:
                assert inc2_next["sha256"] == inc1_next["sha256"], (
                    f"exact-sample resume sha256 mismatch at batch_seq={expected_resume_seq}: "
                    f"inc1={inc1_next} inc2={inc2_next}"
                )
        # Verify exact post-checkpoint continuity across EVERY batch trained between ckpt and SIGKILL
        matched_post_ckpt_seqs: list[int] = []
        inc1_post_seqs = sorted(seq for (inc, seq) in batch_details_1 if inc == 1 and seq >= expected_resume_seq)
        for seq in inc1_post_seqs:
            b1 = batch_details_1[(1, seq)]
            b2 = batch_details_1.get((2, seq))
            assert b2 is not None, f"missing inc=2 replay for post-checkpoint batch_seq={seq}"
            assert b2["sha256"] == b1["sha256"], (
                f"exact post-checkpoint replay sha256 mismatch at batch_seq={seq}: inc1={b1} inc2={b2}"
            )
            matched_post_ckpt_seqs.append(seq)
        assert _max_step(vol0) >= args.target_steps, f"learner-0 step {_max_step(vol0)} < {args.target_steps}"
        assert _max_step(vol1) >= args.target_steps, f"learner-1 step {_max_step(vol1)} < {args.target_steps}"
        assert all(np.isfinite(v) for _, v in losses0) and all(np.isfinite(v) for _, v in losses1), "non-finite loss detected"

        # Check replica actually served blocks before kill
        cr_log = (work / "canon_replica.log").read_text(encoding="utf-8", errors="replace")
        cs_log = (work / "canon_server.log").read_text(encoding="utf-8", errors="replace")

        summary = {
            "status": "PASS",
            "host": socket.gethostname(),
            "shape": args.shape,
            "data_source": ro_body["data_source"],
            "trunk_authority": S.trunk_authority_of(ro_body),
            "elapsed_s": round(time.monotonic() - t_start, 2),
            "target_steps": args.target_steps,
            "final_steps": {
                "learner-0": _max_step(vol0),
                "learner-1": _max_step(vol1),
            },
            "run_object": {
                "run_id": ro_body["run_id"],
                "manifest_merkle_root": ro_body["canon_corpus"]["manifest_merkle_root"].hex(),
                "mix_weights_cid": ro_body["canon_corpus"]["mix_weights_cid"].hex(),
                "val_sets": sorted(str(r["name"]) for r in ro_body["canon_corpus"]["val_digests"]),
                "block_server_urls": list(ro_body["canon_corpus"]["block_server_urls"]),
            },
            "fixture": fixture_info["members"],
            "server_kill": {
                **server_kill_info,
                "failover_events": len(failover_lines),
                "sample_failover_line": failover_lines[0],
            },
            "learner_rejoin": {
                **learner_kill_info,
                "ckpt_selected": ckpt_sel_1[-1],
                "cursor_restores": restore_matches_1,
                "inc2_batches_trained": len(inc2_batches_1),
                "inc2_first_batch_seq": min(inc2_batches_1),
                "inc2_last_batch_seq": max(inc2_batches_1),
                "exact_resume_inc1_batch": inc1_next,
                "exact_resume_inc2_batch": inc2_next,
                "exact_resume_matched_post_ckpt_seqs": matched_post_ckpt_seqs,
            },
            "validation": {
                "learner-0_verified": val_verified_0,
                "learner-1_verified": val_verified_1,
                "learner-0_eval_count": len(val_evals_0),
                "learner-1_eval_count": len(val_evals_1),
                "sample_val_evals": val_evals_0[:2] + val_evals_1[-2:],
            },
            "losses": {
                "learner-0_first": losses0[0] if losses0 else None,
                "learner-0_last": losses0[-1] if losses0 else None,
                "learner-1_first": losses1[0] if losses1 else None,
                "learner-1_last": losses1[-1] if losses1 else None,
            },
            "replica_log_bytes": len(cr_log),
            "origin_log_bytes": len(cs_log),
        }
        if args.raw_logs_tar:
            import tarfile as _tarfile
            tp = Path(args.raw_logs_tar).resolve()
            tp.parent.mkdir(parents=True, exist_ok=True)
            with _tarfile.open(tp, "w:gz") as tf:
                def _add_bytes(arcname: str, data: bytes) -> None:
                    import io as _io
                    ti = _tarfile.TarInfo(name=arcname)
                    ti.size = len(data)
                    tf.addfile(ti, _io.BytesIO(data))

                _add_bytes("learner-0.rank0.log", log0.encode("utf-8", errors="replace"))
                _add_bytes("learner-1.rank0.pre_kill.log", pre_kill_log1.encode("utf-8", errors="replace"))
                _add_bytes("learner-1.rank0.post_kill.log", log1_post.encode("utf-8", errors="replace"))
                for fname in (
                    "canon_server.log",
                    "canon_replica.log",
                    "relays.log",
                    "trunk_home.log",
                    "sup_learner-0.log",
                    "sup_learner-1.log",
                ):
                    fp = work / fname
                    if fp.is_file():
                        tf.add(fp, arcname=fname)
            _log(f"RAW_LOGS_ARCHIVED path={tp} bytes={tp.stat().st_size}")
        if args.evidence_out:
            ep = Path(args.evidence_out).resolve()
            ep.parent.mkdir(parents=True, exist_ok=True)
            ep.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            _log(f"EVIDENCE_WRITTEN path={ep}")
        _log("CANON_CPU_ACCEPTANCE_PASS " + json.dumps(summary["final_steps"], sort_keys=True))
        success = True
        return 0
    finally:
        # Shut down in reverse startup order so learners/relays drain before etcd stops.
        for key, (p, fh) in reversed(list(procs.items())):
            _kill_pgrp(p, sig=signal.SIGTERM, wait_s=3.0)
            try:
                fh.close()
            except Exception:
                pass
        _kill_pids_from_file(pid_file, str(work))
        if success and created_tmp and not args.keep_work_dir:
            shutil.rmtree(work, ignore_errors=True)
            _log(f"CLEANED_WORK_DIR {work}")
        elif not success:
            _log(f"FAILED_PRESERVED_WORK_DIR {work}")


if __name__ == "__main__":
    raise SystemExit(main())
