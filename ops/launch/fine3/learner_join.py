"""Untrusted learner onboarding: identity gen, TLS-pinned public params, admission, reboot-surviving supervisor.

Supports Linux arm64 (DGX Spark / GPU, systemd user unit) and macOS arm64
(Apple Silicon, launchd user agent), with strictly outbound-only relay dialing
(``MESH_PX_LISTEN=0``, zero inbound ports, zero run private keys on the learner).

Admission calls ``join_fleet`` from the admission lane (``the admit lane``) when
present, or runs behind an explicit ``--admission-stub`` / ``MESH_ADMISSION_STUB=1``
flag (or pre-issued ``--join-token-file``) until ``the admit lane`` is merged.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import plistlib
import shutil
import subprocess
import sys
import tarfile
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

from nacl.signing import SigningKey

from mesh.identity.keys import _atomic_write, _encode_node_key, _prepare_volume
from mesh.wire import cbor, ids
from ops.launch.fine3.public_params import fetch_and_verify_public_params


REPO_ROOT = Path(__file__).resolve().parents[3]
ENV_ADMISSION_STUB = "MESH_ADMISSION_STUB"



def refuse_admit_reply_without_record(open_admission_sealed: bool, record_b64) -> None:
    """With open admission sealed, a reply to the admission request that says ok MUST carry the
    validator-signed admission record: the join verifies it before it writes anything. A reply without
    one (a misconfigured or impersonated endpoint) is refused here, not later when the learner starts."""
    if open_admission_sealed and not (isinstance(record_b64, str) and record_b64.strip()):
        raise RuntimeError("REFUSED_ADMISSION: the admission reply carries no admission record (record_b64) "
                           "and this run seals open admission; nothing was written")

def _chmod_0600(path: Path) -> None:
    try:
        os.chmod(path, 0o600)
    except OSError:
        pass


def unpack_verified_bundle(bundle_tar: Path | str, dest_dir: Path | str) -> Path:
    """Safely unpack a stamped learner/release tarball refusing path traversal or symlinks."""
    dest = Path(dest_dir).resolve()
    dest.mkdir(parents=True, exist_ok=True)
    with tarfile.open(str(bundle_tar), "r:*") as tf:
        for member in tf.getmembers():
            if member.issym() or member.islnk():
                raise RuntimeError(f"REFUSED_BUNDLE: symlink/hardlink forbidden in release tar: {member.name}")
            target = (dest / member.name).resolve()
            if not target.is_relative_to(dest):
                raise RuntimeError(f"REFUSED_BUNDLE: path traversal detected in tar: {member.name}")
        tf.extractall(path=str(dest), filter="data")
    manifest_path = dest / "source_manifest.json"
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        for rel, expected_sha in (manifest.get("files") or {}).items():
            fp = (dest / rel).resolve()
            if not fp.is_relative_to(dest) or not fp.is_file():
                raise RuntimeError(f"REFUSED_BUNDLE: missing manifest file {rel}")
            actual = hashlib.sha256(fp.read_bytes()).hexdigest()
            if actual != str(expected_sha):
                raise RuntimeError(f"REFUSED_BUNDLE: sha256 mismatch for {rel}")
    return dest


def ensure_local_identity(volume_dir: Path | str) -> dict[str, Any]:
    """Generate (or reuse) a local Ed25519 learner identity inside ``volume_dir`` (0600).

    Private key material never leaves this host.
    """
    vol = Path(volume_dir).resolve()
    node_key_path = vol / "node.key"
    if node_key_path.is_file():
        from mesh.node_supervisor.node_key import open_node_key
        opened = open_node_key(vol)
        pub = bytes(opened.public_key)
        peer = ids.peer_id(pub)
        pid = ids.participant_id(pub)
        _chmod_0600(node_key_path)
        return {
            "volume": str(vol),
            "participant_id": pid,
            "node_pubkey_hex": pub.hex(),
            "peer_id_hex": peer.hex(),
            "created": False,
        }

    vol = _prepare_volume(vol)
    seed = os.urandom(32)
    pub = bytes(SigningKey(seed).verify_key)
    peer = ids.peer_id(pub)
    pid = ids.participant_id(pub)
    _atomic_write(vol / "node.key", _encode_node_key(seed))
    _chmod_0600(vol / "node.key")
    _atomic_write(vol / "node.seq", cbor.encode({"peer_id": peer, "last_seq": 1}))
    _atomic_write(vol / "launch_generation", b"1")
    _atomic_write(vol / "join.seq", cbor.encode({"peer_id": peer, "sequences": {}}))
    return {
        "volume": str(vol),
        "participant_id": pid,
        "node_pubkey_hex": pub.hex(),
        "peer_id_hex": peer.hex(),
        "created": True,
    }


def _find_join_fleet_callable():
    """Import ``prepare_join_fleet`` / ``join_fleet`` from the admission lane if merged on this branch."""
    for mod_name, attr in (
        ("mesh.control.open_admission_cli", "prepare_join_fleet"),
        ("mesh.control.open_admission", "join_fleet"),
        ("mesh.runtime.open_admission_client", "join_fleet"),
        ("ops.launch.fine3.open_admission", "join_fleet"),
    ):
        try:
            mod = __import__(mod_name, fromlist=[attr])
            fn = getattr(mod, attr, None)
            if callable(fn):
                return attr, fn
        except ImportError:
            continue
    return None, None


def _post_admit(req, ssl_ctx, *, timeout_s: float = 15.0, budget_s: float | None = None) -> dict:
    """The ``/admit`` request of the join.  The admission coordinator answers 429 (or 503) to a request
    it has NOT processed when the caller's address is over its admission rate or its workers are busy:
    that answer is waited out and the request made again (the rule and the budget of the join command,
    ``mesh.control.open_admission_cli.call_with_admission_retry``: a wait that doubles, with jitter, a
    wait the service names honoured, 300 s in total).  Any other HTTP error raises as before; a 429 or
    503 that outlasts the budget raises ``RuntimeError("REFUSED_ADMISSION: ...")``."""
    import urllib.error
    import urllib.request

    from mesh.control import open_admission_cli as _oac

    def _once():
        try:
            with urllib.request.urlopen(req, timeout=float(timeout_s), context=ssl_ctx) as resp:
                return int(resp.status), json.loads(resp.read().decode("utf-8")), None
        except urllib.error.HTTPError as err:
            if int(err.code) not in _oac.ADMIT_RETRY_STATUSES:
                raise
            raw = err.read().decode("utf-8", errors="replace")
            try:
                body = json.loads(raw)
                if not isinstance(body, dict):
                    body = {"error": raw[:200]}
            except ValueError:
                body = {"error": raw[:200]}
            return int(err.code), body, _oac.retry_after_seconds(err.headers, body)

    def _note(code: int, calls: int, wait: float) -> None:
        print(json.dumps({"stage": "admission_retry", "http": code, "attempt": calls, "wait_s": round(wait, 2)},
                         sort_keys=True), file=sys.stderr, flush=True)

    code, body, calls = _oac.call_with_admission_retry(
        _once, on_retry=_note, **({} if budget_s is None else {"budget_s": float(budget_s)}))
    if int(code) in _oac.ADMIT_RETRY_STATUSES:
        raise RuntimeError(f"REFUSED_ADMISSION: HTTP {code} after {calls} calls: {str(body)[:200]}")
    return body



def request_admission(
    *,
    participant_id: str,
    node_pubkey_hex: str,
    capacity_class: str,
    relay_urls: Sequence[str],
    trust_dir: Path,
    cluster_public: Mapping[str, Any],
    attestation_digest_hex: str = "",
    join_token_file: Path | str | None = None,
    admission_url: str | None = None,
    admission_stub: bool = False,
    admit_retry_budget_s: float | None = None,
) -> dict[str, Any]:
    """Request fleet admission via ``join_fleet`` (+ optional live TLS ``/admit``), or stub / pre-issued token."""
    env_stub = os.environ.get(ENV_ADMISSION_STUB, "0").strip().lower() in ("1", "true", "yes")
    if admission_stub or env_stub:
        ro_path_chk = trust_dir / "run-object.cbor"
        if ro_path_chk.is_file():
            from mesh.wire import cbor as _cbor_chk, envelope as _env_chk
            try:
                _ro_body_chk = _env_chk.open_envelope(ro_path_chk.read_bytes())["body"]
                _ro_doc_chk = _cbor_chk.decode(_ro_body_chk) if isinstance(_ro_body_chk, (bytes, bytearray)) else _ro_body_chk
            except Exception as _exc_chk:
                # a run object that cannot be read is not evidence of a proof run
                raise RuntimeError(
                    "REFUSED_POLICY: --admission-stub / MESH_ADMISSION_STUB: the run object in the trust directory "
                    f"cannot be read ({type(_exc_chk).__name__}), so the run cannot be shown to be a proof run"
                ) from None
            if isinstance(_ro_doc_chk, Mapping) and bool(_ro_doc_chk.get("production_launch")):
                raise RuntimeError(
                    "REFUSED_POLICY: --admission-stub and MESH_ADMISSION_STUB are FORBIDDEN on production runs (G7)"
                )

    if join_token_file:
        tp = Path(join_token_file).resolve()
        if not tp.is_file():
            raise RuntimeError(f"REFUSED_ADMISSION: --join-token-file not found: {tp}")
        return {
            "mode": "preissued_token",
            "token_file": str(tp),
            "participant_id": participant_id,
            "capacity_class": capacity_class,
        }

    eff_admit_url = (admission_url or str(cluster_public.get("admission_url") or "")).strip()
    attr_name, join_fleet_fn = _find_join_fleet_callable()
    if join_fleet_fn is not None and not admission_stub:
        att = bytes.fromhex(attestation_digest_hex) if attestation_digest_hex else hashlib.sha256(
            f"{participant_id}:{node_pubkey_hex}".encode("ascii")
        ).digest()
        if attr_name == "prepare_join_fleet":
            from mesh.wire import envelope as _env
            ro_body = _env.open_envelope((trust_dir / "run-object.cbor").read_bytes())["body"]
            from mesh.wire import cbor as _cbor
            ro_doc = _cbor.decode(ro_body) if isinstance(ro_body, (bytes, bytearray)) else ro_body
            req_path = trust_dir.parent / "admission_request.cbor"
            res = join_fleet_fn(
                run_object=ro_doc,
                volume_dir=trust_dir.parent / "volume",
                capacity_class=capacity_class,
                attestation_digest=att,
                request_out=req_path,
            )
            out: dict[str, Any] = {"mode": "join_fleet", "callable": attr_name, "result": res, "participant_id": participant_id}
            if eff_admit_url:
                import base64
                import ssl
                import urllib.request

                ca_file = trust_dir / "tls_ca.crt"
                ssl_ctx = ssl.create_default_context(cafile=str(ca_file)) if ca_file.is_file() else None
                req_raw = req_path.read_bytes()
                payload = json.dumps({
                    "admission_request_b64": base64.b64encode(req_raw).decode("ascii"),
                }).encode("utf-8")
                req = urllib.request.Request(
                    eff_admit_url.rstrip("/") + "/admit",
                    data=payload,
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                admit_reply = _post_admit(req, ssl_ctx, budget_s=admit_retry_budget_s)
                if not admit_reply.get("ok"):
                    raise RuntimeError(f"REFUSED_ADMISSION: {admit_reply}")
                tok_b64 = admit_reply.get("join_token_b64")
                rec_b64 = admit_reply.get("record_b64")
                from mesh.control import open_admission as _OA
                refuse_admit_reply_without_record(_OA.is_enabled(ro_doc), rec_b64)
                if rec_b64:
                    rec_raw = base64.b64decode(rec_b64)
                    if _OA.is_enabled(ro_doc):
                        _OA.verify_admission_record(
                            rec_raw,
                            run_object=ro_doc,
                            participant_id=participant_id,
                            node_pubkey=bytes.fromhex(node_pubkey_hex),
                            capacity_class=capacity_class,
                        )
                    rec_path = trust_dir.parent / "admission_record.cbor"
                    rec_path.write_bytes(rec_raw)
                    (trust_dir.parent / "volume" / "admit-record.cbor").write_bytes(rec_raw)
                    out["record_file"] = str(rec_path)
                if tok_b64:
                    tok_path = trust_dir.parent / "volume" / "join.token"
                    tok_path.write_bytes(base64.b64decode(tok_b64))
                    _chmod_0600(tok_path)
                    out["token_file"] = str(tok_path)
                out["admission_url"] = eff_admit_url
                out["record_id"] = admit_reply.get("record_id", "")
                out["expiry_unix_ms"] = admit_reply.get("expiry_unix_ms", 0)
            return out
        else:
            res = join_fleet_fn(
                participant_id=participant_id,
                node_pubkey=bytes.fromhex(node_pubkey_hex),
                capacity_class=capacity_class,
                attestation_digest=att,
                relay_urls=list(relay_urls),
                tls_ca_path=str(trust_dir / "tls_ca.crt"),
                run_id=str(cluster_public["run_id"]),
                run_genesis_id=str(cluster_public["run_genesis_id"]),
            )
            return {"mode": "join_fleet", "callable": attr_name, "result": res, "participant_id": participant_id}

    if not (admission_stub or env_stub):
        raise RuntimeError(
            "REFUSED_ADMISSION: admission lane join_fleet() is not merged on this branch; "
            "pass --join-token-file <path> or opt into --admission-stub (MESH_ADMISSION_STUB=1) explicitly"
        )

    att_hex = attestation_digest_hex or hashlib.sha256(
        f"stub-attestation:{participant_id}:{node_pubkey_hex}".encode("ascii")
    ).hexdigest()
    stub_record = {
        "mode": "stub",
        "stub_warning": "Placeholder until the admit lane join_fleet lands; not accepted by live relays without validator-signed admission",
        "run_id": cluster_public["run_id"],
        "run_genesis_id": cluster_public["run_genesis_id"],
        "participant_id": participant_id,
        "node_pubkey_hex": node_pubkey_hex,
        "capacity_class": capacity_class,
        "attestation_digest_hex": att_hex,
        "requested_at_unix_ms": int(time.time() * 1000),
    }
    return stub_record


def _build_supervisor_argv_and_env(
    *,
    name: str,
    work_dir: Path,
    trust_dir: Path,
    volume_dir: Path,
    token_file: Path,
    image_class_file: Path,
    cluster_public: Mapping[str, Any],
    capacity_class: str,
    backend: str,
    python_bin: str,
    repo_root: Path,
    pxp2p_bin: str,
    cpu_mode: bool = False,
) -> tuple[list[str], dict[str, str]]:
    bootstraps = list(cluster_public.get("bootstraps") or [])
    if not bootstraps:
        raise RuntimeError("cluster_public.json contains no relay bootstrap addresses")
    primary = bootstraps[0]
    fallbacks = bootstraps[1:]

    root_pin = str(cluster_public.get("root_pub_sha256") or "").strip().lower()
    argv = [
        python_bin,
        "-u",
        str(repo_root / "ops" / "launch" / "fine3" / "launch_common.py"),
        "supervisor",
        "--name", name,
        "--bootstrap", primary,
        "--volume", str(volume_dir),
        "--token-file", str(token_file),
        "--package-digest", str(cluster_public["package_digest"]),
        "--trust-dir", str(trust_dir),
        *(["--trust-root-sha256", root_pin] if root_pin else []),
        "--image-class-file", str(image_class_file),
        "--capacity-class", capacity_class,
        "--backend", backend,
        "--pxp2p", pxp2p_bin,
        "--status-port", "0",
    ]
    for fb in fallbacks:
        argv.extend(["--bootstrap-fallback", fb])

    tls_ca = str(trust_dir / "tls_ca.crt")
    env = {
        "PYTHONPATH": str(repo_root),
        "PYTHONDONTWRITEBYTECODE": "1",
        "MESH_PX_LISTEN": "0",  # Strict INV-2: zero inbound ports on untrusted learners
        "MESH_GRPC_TLS": "1",
        "MESH_GRPC_TLS_CA": tls_ca,
        "MESH_CANON_TLS_CA": tls_ca,
        "MESH_MULTI_BOOTSTRAP": "1",
        "PARALLAX_BOOTSTRAP_FALLBACKS": ",".join(fallbacks),
        "MESH_TRUNK_AUTH_REQUIRED": "1",
        **({"PARALLAX_TRUST_ROOT_SHA256": root_pin} if root_pin else {}),
    }
    if cpu_mode:
        env["PARALLAX_CPU"] = "1"
        env["MESH_SPARK_NATIVE_CPU_ONLY"] = "1"
    return argv, env


def render_systemd_unit(
    *,
    service_name: str,
    argv: Sequence[str],
    env: Mapping[str, str],
    work_dir: Path,
) -> str:
    """Render a reboot-surviving systemd --user unit with Restart=always and zero inbound ports."""
    import shlex

    exec_start = " ".join(shlex.quote(str(a)) for a in argv)
    env_lines = "\n".join(f'Environment="{k}={v}"' for k, v in sorted(env.items()))
    return (
        "[Unit]\n"
        f"Description=Mesh Learner Supervisor ({service_name})\n"
        "After=network-online.target\n"
        "Wants=network-online.target\n\n"
        "[Service]\n"
        "Type=simple\n"
        f"WorkingDirectory={work_dir}\n"
        f"{env_lines}\n"
        f"ExecStart={exec_start}\n"
        "Restart=always\n"
        "RestartSec=5\n"
        "NoNewPrivileges=true\n"
        f"StandardOutput=append:{work_dir / 'learner_stdout.log'}\n"
        f"StandardError=append:{work_dir / 'learner_stderr.log'}\n\n"
        "[Install]\n"
        "WantedBy=default.target\n"
    )


def render_launchd_plist(
    *,
    label: str,
    argv: Sequence[str],
    env: Mapping[str, str],
    work_dir: Path,
) -> bytes:
    """Render a reboot-surviving macOS launchd user agent plist."""
    doc = {
        "Label": label,
        "ProgramArguments": [str(a) for a in argv],
        "WorkingDirectory": str(work_dir),
        "EnvironmentVariables": {str(k): str(v) for k, v in sorted(env.items())},
        "RunAtLoad": True,
        "KeepAlive": True,
        "ThrottleInterval": 5,
        "StandardOutPath": str(work_dir / "learner_stdout.log"),
        "StandardErrorPath": str(work_dir / "learner_stderr.log"),
    }
    return plistlib.dumps(doc, fmt=plistlib.FMT_XML, sort_keys=True)


def detect_learner_defaults() -> tuple[str, str]:
    """Detect (capacity_class, backend) for the local host (Apple silicon macOS or Linux arm64 GPU)."""
    sys_name = platform.system().lower()
    if sys_name == "darwin":
        return "m5max-128", "mlx-metal"
    return "spark-gb10-128", "cuda"


def learner_join_prepare(
    *,
    name: str,
    work_dir: Path | str,
    relay_urls: Sequence[str],
    trust_root_sha256: str,
    tls_ca_sha256: str | None = None,
    capacity_class: str | None = None,
    backend: str | None = None,
    bundle_tar: Path | str | None = None,
    repo_root: Path | str | None = None,
    python_bin: str | None = None,
    pxp2p_bin: str | None = None,
    join_token_file: Path | str | None = None,
    admission_url: str | None = None,
    attestation_digest_hex: str = "",
    admission_stub: bool = False,
    admit_retry_budget_s: float | None = None,
    cpu_mode: bool = False,
    stage_service_dir: Path | str | None = None,
    install_service: bool = False,
    platform_override: str = "auto",
) -> dict[str, Any]:
    """Execute untrusted learner onboarding steps 1-5 cleanly and fail-closed."""
    wdir = Path(work_dir).resolve()
    wdir.mkdir(parents=True, exist_ok=True)

    # 1. Install or unpack stamped bundle if provided
    eff_repo = Path(repo_root).resolve() if repo_root else REPO_ROOT
    if bundle_tar:
        eff_repo = unpack_verified_bundle(bundle_tar, wdir / "release")

    # 2. Generate local Ed25519 identity (0600, never leaves host)
    vol_dir = wdir / "volume"
    ident = ensure_local_identity(vol_dir)

    # 3. Fetch & verify run public parameters over pinned TLS
    trust_dir = wdir / "trust"
    fetched = fetch_and_verify_public_params(
        relay_urls,
        trust_root_sha256=trust_root_sha256,
        tls_ca_sha256=tls_ca_sha256,
        out_trust_dir=trust_dir,
    )
    cluster_public = fetched["cluster_public"]
    from mesh.control import bootstrap_record as _boot_rec
    _boot_rec.write_onboarding_bundle(trust_dir, cluster_public)   # only when the operator published locations

    det_class, det_backend = detect_learner_defaults()
    eff_class = capacity_class or det_class
    eff_backend = backend or det_backend

    # 4. Request admission (join_fleet or stub / pre-issued token)
    admission = request_admission(
        participant_id=ident["participant_id"],
        node_pubkey_hex=ident["node_pubkey_hex"],
        capacity_class=eff_class,
        relay_urls=relay_urls,
        trust_dir=trust_dir,
        cluster_public=cluster_public,
        attestation_digest_hex=attestation_digest_hex,
        join_token_file=join_token_file,
        admission_url=admission_url,
        admission_stub=admission_stub,
        admit_retry_budget_s=admit_retry_budget_s,
    )
    (wdir / "admission.json").write_text(json.dumps(admission, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    token_path = vol_dir / "join.token"
    if join_token_file:
        src_tok = Path(join_token_file).resolve()
        if src_tok != token_path.resolve():
            shutil.copy2(src_tok, token_path)
        _chmod_0600(token_path)
    elif admission.get("mode") == "stub" and not token_path.exists():
        # Placeholder token marker only in explicit stub mode
        token_path.write_text(json.dumps(admission, sort_keys=True), encoding="utf-8")
        _chmod_0600(token_path)

    image_class_file = wdir / "IMAGE_CLASS"
    image_class_file.write_text("prod\n", encoding="utf-8")

    # 5. Render reboot-surviving supervisor service definition (zero inbound ports)
    eff_python = python_bin or sys.executable
    eff_pxp2p = pxp2p_bin or os.environ.get("PARALLAX_PXP2P", "/opt/parallax/bin/pxp2p")
    argv, env = _build_supervisor_argv_and_env(
        name=name,
        work_dir=wdir,
        trust_dir=trust_dir,
        volume_dir=vol_dir,
        token_file=token_path,
        image_class_file=image_class_file,
        cluster_public=cluster_public,
        capacity_class=eff_class,
        backend=eff_backend,
        python_bin=eff_python,
        repo_root=eff_repo,
        pxp2p_bin=eff_pxp2p,
        cpu_mode=cpu_mode,
    )

    plat = platform_override.lower()
    if plat == "auto":
        plat = "macos" if platform.system().lower() == "darwin" else "linux"

    service_files: dict[str, str] = {}
    safe_name = "".join(c if (c.isalnum() or c in "-_") else "-" for c in name)
    stage_dir = Path(stage_service_dir).resolve() if stage_service_dir else (wdir / "service")
    stage_dir.mkdir(parents=True, exist_ok=True)

    if plat in ("linux", "both"):
        unit_name = f"mesh-learner-{safe_name}.service"
        unit_text = render_systemd_unit(service_name=safe_name, argv=argv, env=env, work_dir=wdir)
        out_u = stage_dir / unit_name
        out_u.write_text(unit_text, encoding="utf-8")
        service_files["systemd"] = str(out_u)
        if install_service:
            user_dir = Path.home() / ".config" / "systemd" / "user"
            user_dir.mkdir(parents=True, exist_ok=True)
            dst = user_dir / unit_name
            dst.write_text(unit_text, encoding="utf-8")
            service_files["systemd_installed"] = str(dst)

    if plat in ("macos", "both"):
        label = f"com.mesh.learner.{safe_name}"
        plist_bytes = render_launchd_plist(label=label, argv=argv, env=env, work_dir=wdir)
        out_p = stage_dir / f"{label}.plist"
        out_p.write_bytes(plist_bytes)
        service_files["launchd"] = str(out_p)
        if install_service:
            agents_dir = Path.home() / "Library" / "LaunchAgents"
            agents_dir.mkdir(parents=True, exist_ok=True)
            dst = agents_dir / f"{label}.plist"
            dst.write_bytes(plist_bytes)
            service_files["launchd_installed"] = str(dst)

    summary = {
        "name": name,
        "work_dir": str(wdir),
        "identity": ident,
        "public_params_source": fetched["source_url"],
        "run_id": cluster_public["run_id"],
        "run_genesis_id": cluster_public["run_genesis_id"],
        "capacity_class": eff_class,
        "backend": eff_backend,
        "admission": admission,
        "supervisor_argv": argv,
        "supervisor_env": env,
        "service_files": service_files,
        "inbound_ports": [],
    }
    (wdir / "learner_join_summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Single-command untrusted learner onboarding")
    parser.add_argument("--name", required=True, help="Logical learner name on this host")
    parser.add_argument("--work-dir", required=True, help="Local learner state directory")
    parser.add_argument("--relay-url", action="append", required=True, help="Relay public-params HTTPS URL (repeatable)")
    parser.add_argument("--trust-root-sha256", required=True, help="Pinned SHA-256 hex digest of trust/root.pub")
    parser.add_argument("--tls-ca-sha256", default=None, help="Pinned SHA-256 hex digest of Run CA DER")
    parser.add_argument("--capacity-class", default=None)
    parser.add_argument("--backend", default=None)
    parser.add_argument("--bundle-tar", default=None, help="Optional stamped release tarball to unpack & verify")
    parser.add_argument("--repo-root", default=None)
    parser.add_argument("--python-bin", default=None)
    parser.add_argument("--pxp2p", default=None)
    parser.add_argument("--join-token-file", default=None, help="Pre-issued join.token file (for live runs before the admit lane)")
    parser.add_argument("--admission-url", default=None, help="Optional validator admission HTTPS base URL (overrides cluster_public.json)")
    parser.add_argument("--attestation-digest-hex", default="")
    parser.add_argument("--admission-stub", action="store_true", help="Stub join_fleet until the admit lane lands")
    parser.add_argument("--admit-retry-budget-s", type=float, default=None, help="Total retry budget in seconds for HTTP 429/503 admission responses")
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--platform", default="auto", choices=("auto", "linux", "macos", "both"))
    parser.add_argument("--stage-service-dir", default=None)
    parser.add_argument("--install-service", action="store_true", help="Install systemd user unit or launchd plist")
    parser.add_argument("--start-service", action="store_true", help="Enable & start installed user service")
    parser.add_argument("--run-foreground", action="store_true", help="Run supervisor directly in foreground")
    args = parser.parse_args(argv)

    res = learner_join_prepare(
        name=args.name,
        work_dir=args.work_dir,
        relay_urls=args.relay_url,
        trust_root_sha256=args.trust_root_sha256,
        tls_ca_sha256=args.tls_ca_sha256,
        capacity_class=args.capacity_class,
        backend=args.backend,
        bundle_tar=args.bundle_tar,
        repo_root=args.repo_root,
        python_bin=args.python_bin,
        pxp2p_bin=args.pxp2p,
        join_token_file=args.join_token_file,
        admission_url=args.admission_url,
        attestation_digest_hex=args.attestation_digest_hex,
        admission_stub=args.admission_stub,
        admit_retry_budget_s=args.admit_retry_budget_s,
        cpu_mode=args.cpu,
        stage_service_dir=args.stage_service_dir,
        install_service=args.install_service,
        platform_override=args.platform,
    )
    print(
        f"[learner-join] READY name={args.name} pid={res['identity']['participant_id'][:16]}... "
        f"run_id={res['run_id']} admission={res['admission']['mode']} services={list(res['service_files'])}",
        flush=True,
    )
    if args.start_service and args.install_service:
        if "systemd_installed" in res["service_files"]:
            unit = Path(res["service_files"]["systemd_installed"]).name
            subprocess.run(["systemctl", "--user", "daemon-reload"], check=True)
            subprocess.run(["systemctl", "--user", "enable", "--now", unit], check=True)
        elif "launchd_installed" in res["service_files"]:
            plist = res["service_files"]["launchd_installed"]
            subprocess.run(["launchctl", "load", "-w", plist], check=True)
    if args.run_foreground:
        env = dict(os.environ)
        env.update(res["supervisor_env"])
        proc = subprocess.run(res["supervisor_argv"], env=env)
        return int(proc.returncode)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
