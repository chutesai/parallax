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

from mesh.node_supervisor import volunteer_says as _volunteer_says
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


def admitted_attestation_class(run_object, volume_dir, attested_digest) -> str:
    """The attestation class of the admission this join was just given, for the join's own report (the
    packaged start's ``MESH_LEARNER_JOINED`` line printed an empty class for a learner the control store held
    as ``software``). The validators admitted the request that named this envelope, so the class is the one
    the volume's attestation config asked with; a join that attested nothing was admitted as ``none``; a run
    that does not seal attestation has no classes ("")."""
    from mesh.control import attestation as _A
    from mesh.participant.attest.client import volume_config as _volume_config
    if _A.optional(run_object) is None:
        return ""
    cfg = _volume_config(volume_dir, run_object) if attested_digest else None
    return str((cfg or {}).get("kind") or _A.CLASS_NONE)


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


def _post_admit(req, ssl_ctx, *, timeout_s: float = 15.0, budget_s: float | None = None, pinned: bool = False,
                fresh_request=None) -> dict:
    """The ``/admit`` request of the join.  The admission coordinator answers 429 (or 503) to a request
    it has NOT processed when the caller's address is over its admission rate or its workers are busy:
    that answer is waited out and the request made again (the rule and the budget of the join command,
    ``mesh.control.open_admission_cli.call_with_admission_retry``: a wait that doubles, with jitter, a
    wait the service names honoured, 300 s in total).  Any other HTTP error raises as before; a 429 or
    503 that outlasts the budget raises ``RuntimeError("REFUSED_ADMISSION: ...")``.

    ``fresh_request()`` (the join gives it) signs the request again with a new nonce. It is used after a
    503 whose status is RETRY_UNAVAILABLE: that request DID reach the coordinator and some validators
    (they keep its nonce and refuse the same bytes as a replay); it was not judged because others could
    not be reached. What is asked again is a new signed request of the same learner."""
    import urllib.error
    import urllib.request

    from mesh.control import open_admission_cli as _oac

    held = {"req": req, "renew": False}

    def _once():
        if held["renew"] and fresh_request is not None:
            held["req"] = fresh_request()
        held["renew"] = False
        req = held["req"]
        try:
            with urllib.request.urlopen(req, timeout=float(timeout_s), context=ssl_ctx) as resp:
                return int(resp.status), json.loads(resp.read().decode("utf-8")), None
        except urllib.error.HTTPError as err:
            if int(err.code) not in _oac.ADMIT_RETRY_STATUSES:
                # a refusal is an answer: it is not asked again, and what the service said goes with it
                try:
                    said = json.loads(err.read().decode("utf-8", errors="replace"))
                    err.msg = f"{err.msg}: {said.get('status', '')}: {str(said.get('error', ''))[:300]}"
                except Exception:  # noqa: BLE001 - an answer that is not the service's JSON: the code alone
                    pass
                raise
            raw = err.read().decode("utf-8", errors="replace")
            try:
                body = json.loads(raw)
                if not isinstance(body, dict):
                    body = {"error": raw[:200]}
            except ValueError:
                body = {"error": raw[:200]}
            held["renew"] = str(body.get("status") or "") == "RETRY_UNAVAILABLE"
            return int(err.code), body, _oac.retry_after_seconds(err.headers, body)
        except urllib.error.URLError as err:
            if pinned:
                _oac.refuse_unpinned_admission_server(err, req.full_url)
            raise

    def _note(code: int, calls: int, wait: float) -> None:
        print(json.dumps({"stage": "admission_retry", "http": code, "attempt": calls, "wait_s": round(wait, 2)},
                         sort_keys=True), file=sys.stderr, flush=True)

    code, body, calls = _oac.call_with_admission_retry(
        _once, on_retry=_note, **({} if budget_s is None else {"budget_s": float(budget_s)}))
    if int(code) in _oac.ADMIT_RETRY_STATUSES:
        raise RuntimeError(f"REFUSED_ADMISSION: HTTP {code} after {calls} calls: {str(body)[:500]}")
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
            # sealed attestation only: attest first (challenge, envelope, evidence); the request then names
            # the envelope the validators verified. A volume with no attestation config asks as class none.
            from mesh.participant.attest.client import join_digest as _join_digest
            attested = _join_digest(ro_doc, trust_dir.parent / "volume", eff_admit_url, trust_dir / "tls_ca.crt")
            att = attested or att
            res = join_fleet_fn(
                run_object=ro_doc,
                volume_dir=trust_dir.parent / "volume",
                capacity_class=capacity_class,
                attestation_digest=att,
                request_out=req_path,
            )
            out: dict[str, Any] = {"mode": "join_fleet", "callable": attr_name, "result": res, "participant_id": participant_id,
                                   "attestation_class": admitted_attestation_class(ro_doc, trust_dir.parent / "volume", attested)}
            if eff_admit_url:
                import base64
                import ssl
                import urllib.request

                ca_file = trust_dir / "tls_ca.crt"
                # sealed tls_required: https only, and only the run CA the run object pins
                from mesh.control import open_admission_cli as _oac_tls
                _pinned_ctx = _oac_tls.admission_tls_context(eff_admit_url, ro_doc, ca_file=ca_file)
                ssl_ctx = _pinned_ctx if _pinned_ctx is not None else (
                    ssl.create_default_context(cafile=str(ca_file)) if ca_file.is_file() else None)
                # The admission request (node key, attestation digest) goes out only on a link
                # under the sealed transport_security.pq_kex of the run object this join holds.
                from mesh.runtime.backbone import pq_kex as _pq_kex
                _kex_mode = _pq_kex.mode_from_run_object(ro_doc)
                if ssl_ctx is not None:
                    _pq_kex.apply_to_context(ssl_ctx, mode=_kex_mode, what="admission request")
                elif _kex_mode != "off" and eff_admit_url.lower().startswith("https://"):
                    ssl_ctx = _pq_kex.apply_to_context(
                        ssl.create_default_context(), mode=_kex_mode, what="admission request")
                def _admit_http_request(again: bool = False):
                    if again:
                        # the same learner, the same digest, a NEW nonce and signature
                        join_fleet_fn(run_object=ro_doc, volume_dir=trust_dir.parent / "volume",
                                      capacity_class=capacity_class, attestation_digest=att, request_out=req_path)
                    req_raw = req_path.read_bytes()
                    payload = json.dumps({
                        "admission_request_b64": base64.b64encode(req_raw).decode("ascii"),
                    }).encode("utf-8")
                    return urllib.request.Request(
                        eff_admit_url.rstrip("/") + "/admit",
                        data=payload,
                        headers={"Content-Type": "application/json"},
                        method="POST",
                    )

                # Sealed relay_tier_policy.wide_area.admit_connect_retry_s (latency lane; 0 when not sealed: one
                # request, as before): a request that got NO answer is followed by a freshly signed one (the
                # service refuses a repeated request as a replay), after pauses doubling from 1 s.
                import time as _time
                import urllib.error as _urlerr
                from mesh.control import wide_area as _wide_area
                _retry_until = _time.monotonic() + float(_wide_area.value(ro_doc, "admit_connect_retry_s") or 0)
                _pause = 1.0
                _signed_again = False
                while True:
                    try:
                        admit_reply = _post_admit(_admit_http_request(_signed_again), ssl_ctx, budget_s=admit_retry_budget_s,
                                                  pinned=_pinned_ctx is not None,
                                                  fresh_request=lambda: _admit_http_request(True))
                        break
                    except (_urlerr.URLError, OSError) as _exc:
                        if isinstance(_exc, _urlerr.HTTPError) or _time.monotonic() + _pause > _retry_until:
                            raise
                        _time.sleep(_pause)
                        _pause = min(30.0, _pause * 2.0)
                        _signed_again = True      # the next request is signed again (a new nonce) where it is built
                if not admit_reply.get("ok"):
                    raise RuntimeError(f"REFUSED_ADMISSION: {admit_reply}")
                tok_b64 = admit_reply.get("join_token_b64")
                rec_b64 = admit_reply.get("record_b64")
                from mesh.control import open_admission as _OA
                refuse_admit_reply_without_record(_OA.is_enabled(ro_doc), rec_b64)
                _links_b64 = admit_reply.get("validator_set_links_b64")
                if isinstance(_links_b64, list) and _links_b64:
                    # A run that seals validator rotation: the record may be signed by a validator set later
                    # than the sealed one. The coordinator hands the signed links from the sealed set on; each
                    # is verified here from the sealed set (the coordinator is not trusted for them), and they
                    # are kept beside the record for this learner's own starts.
                    from mesh.control import validator_set as _VS
                    _links = [base64.b64decode(x) for x in _links_b64[:1024] if isinstance(x, str)]
                    _VS.feed_links(ro_doc, _links)
                    _chain = _VS.chain_for(ro_doc)
                    if _chain is not None and _chain.links():
                        (trust_dir.parent / "volume").mkdir(parents=True, exist_ok=True)
                        _VS.write_links_file(trust_dir.parent / "volume" / _VS.LINKS_FILE, _chain.links())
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
        # Coordinator 17:59Z ruling 1: every child of node_supervisor/supervisor.py is fork+exec (never a bare
        # fork child inheriting gRPC channels); disabling gRPC fork handlers avoids WorkStealingThreadPool
        # PrepareFork() deadlocks on macOS (10/12 batches deadlocked before; 0/1000 on Mac and ds with 0).
        "GRPC_ENABLE_FORK_SUPPORT": "0",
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
    blob_mirror_urls: Sequence[str] = (),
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
    # The run object is verified and the connection that carried it was judged (first-contact
    # rule in fetch_and_verify_public_params): from here on every TLS link of this process is
    # under the sealed transport_security.pq_kex (nothing changes without the key).
    from mesh.runtime.backbone import tls as _btls
    _btls.adopt_sealed_pq_kex(fetched["run_object_body"])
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

    if blob_mirror_urls:
        # A learner-local choice, not a run parameter: untrusted static servers of content-addressed blobs (the
        # learner checks every blob against its id). Written to the learner's own options file in its volume;
        # without the flag nothing is written.
        from mesh.participant import local_options as _local_options
        _local_options.write(vol_dir, {**_local_options.load(vol_dir), "blob_mirror_urls": [str(u) for u in blob_mirror_urls]})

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


def run_supervisor_foreground(argv: list[str], env: dict[str, str]) -> int:
    """Run the supervisor as this process's child until it ends and return its exit code. SIGTERM and SIGINT
    to this process are passed on to the supervisor (which stops its sidecar and its training process) and
    this process then waits for it: a learner stopped by the pid of its join client is stopped, not orphaned."""
    import signal

    try:
        vol_idx = argv.index("--volume")
    except ValueError:
        vol_idx = -1
    if vol_idx >= 0 and vol_idx + 1 < len(argv):
        (Path(argv[vol_idx + 1]) / "supervisor_exit.json").unlink(missing_ok=True)

    proc = subprocess.Popen(argv, env=env)

    def _pass_on(signum, _frame):
        try:
            proc.send_signal(signum)
        except OSError:
            pass

    old = {sig: signal.signal(sig, _pass_on) for sig in (signal.SIGTERM, signal.SIGINT)}
    try:
        while True:
            try:
                return int(proc.wait())
            except KeyboardInterrupt:
                continue
    finally:
        for sig, handler in old.items():
            signal.signal(sig, handler)


# Choices a learner makes for its own machine about its own local checkpoint (the same four the hardware
# driver's `join-node` has): none is sealed, none changes what a trusted host commits. Flag -> the variable the
# learner's checkpoint writer reads.
LOCAL_CHECKPOINT_SWITCHES = {
    "local_fast_restore": "MESH_CKPT_FAST_RESTORE",
    "local_ckpt_deferred_sync": "MESH_CKPT_NONBLOCKING_WRITE",
    "local_ckpt_hardlink": "MESH_CKPT_INCREMENTAL_HARDLINK",
    "local_ckpt_row_checksum_cache": "MESH_CKPT_WRITE_ROW_CHECKSUM_CACHE",
}


def local_checkpoint_environment(args: argparse.Namespace) -> dict[str, str]:
    """The environment additions of the learner's own checkpoint choices; empty without a flag."""
    return {name: "1" for attr, name in LOCAL_CHECKPOINT_SWITCHES.items() if getattr(args, attr, False)}


def local_checkpoint_options(args: argparse.Namespace) -> dict[str, Any]:
    """The learner-local options (mesh/participant/local_options.py) of the checkpoint flags; empty without a flag."""
    options: dict[str, Any] = {}
    if getattr(args, "reuse_verified_expert_banks", False):
        options["reuse_verified_expert_banks"] = True
    if getattr(args, "local_ckpt_link_unchanged_banks", False):
        options["ckpt_link_unchanged_banks"] = True
    audit_every = int(getattr(args, "local_ckpt_reuse_audit_every", 0) or 0)
    if audit_every:
        if not options.get("ckpt_link_unchanged_banks"):
            raise SystemExit("--local-ckpt-reuse-audit-every needs --local-ckpt-link-unchanged-banks")
        options["ckpt_reuse_audit_every"] = audit_every
    queue_mib = int(getattr(args, "local_ckpt_write_queue_mib", 0) or 0)
    if queue_mib:
        options["ckpt_write_queue_mib"] = queue_mib
    if getattr(args, "local_ckpt_mlx_chunked", False):
        options["ckpt_mlx_chunked"] = True
    if getattr(args, "local_ckpt_fallback_previous", False):
        options["ckpt_fallback_previous"] = True
    deferred_mib = int(getattr(args, "local_ckpt_deferred_hash_mib", 0) or 0)
    if deferred_mib:
        options["ckpt_deferred_hash_mib"] = deferred_mib
    # the learner's own choices for a join that has to fetch its checkpoint (the same options, written the
    # same way, as the hardware driver's join-node flags of these names)
    if getattr(args, "construct_from_checkpoint", False):
        options["construct_from_checkpoint"] = True
    if getattr(args, "join_derive_coordinator_banks", False):
        options["join_derive_coordinator_banks"] = True
    if getattr(args, "join_spill_dir", ""):
        options["join_spill_dir"] = str(Path(args.join_spill_dir).resolve())
    parallel = int(getattr(args, "source_read_parallelism", 0) or 0)
    if parallel:
        options["source_read_parallelism"] = parallel
    return options


def build_arg_parser() -> argparse.ArgumentParser:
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
    parser.add_argument("--local-fast-restore", action="store_true",
                        help="learner's own choice: restore a local checkpoint in one verified pass and skip the genesis fetch")
    parser.add_argument("--local-ckpt-deferred-sync", action="store_true",
                        help="learner's own choice: batch the disk syncs of local checkpoint chunks")
    parser.add_argument("--local-ckpt-hardlink", action="store_true",
                        help="learner's own choice: hard-link local checkpoint chunks that did not change since the last one")
    parser.add_argument("--local-ckpt-row-checksum-cache", action="store_true", help="learner's own choice")
    parser.add_argument("--blob-mirror-url", action="append", default=[],
                        help="Untrusted HTTP mirror of content-addressed blobs (repeatable); every blob is checked against its id")
    # Learner-local options: written to learner_local_options.json in the learner's volume when a flag is
    # given (the file then holds exactly the flags of this command); without a flag the file is not touched.
    parser.add_argument("--reuse-verified-expert-banks", action="store_true",
                        help="learner's own choice: an expert bank the last checkpoint already proved is not derived again "
                             "(restore read-back and capture)")
    parser.add_argument("--local-ckpt-link-unchanged-banks", action="store_true",
                        help="learner's own choice: a capture places the chunk files of an unchanged expert bank from the "
                             "previous local checkpoint instead of deriving, reading or hashing them again")
    parser.add_argument("--local-ckpt-reuse-audit-every", type=int, default=0,
                        help="with --local-ckpt-link-unchanged-banks: every N-th capture derives every bank and compares "
                             "(default: every 8th)")
    parser.add_argument("--local-ckpt-write-queue-mib", type=int, default=0,
                        help="learner's own choice: MiB of packed checkpoint chunks that may wait in memory for the disk "
                             "before training is held (default: 256)")
    parser.add_argument("--local-ckpt-deferred-hash-mib", type=int, default=0,
                        help="learner's own choice: MiB of copied state that may wait in memory to be hashed after "
                             "training has gone on (default: the training thread is held for the hashing)")
    parser.add_argument("--local-ckpt-fallback-previous", action="store_true",
                        help="learner's own choice: a newest local checkpoint this learner cannot load is set aside "
                             "and the start goes on from the one before it (default: such a start ends)")
    parser.add_argument("--local-ckpt-mlx-chunked", action="store_true",
                        help="learner's own choice (native Mac learner): write the local checkpoint as content-addressed chunks")
    parser.add_argument("--construct-from-checkpoint", action="store_true",
                        help="learner's own choice: do not fetch the genesis initializer; the verified checkpoint restore "
                             "fills the model")
    parser.add_argument("--join-derive-coordinator-banks", action="store_true",
                        help="learner's own choice, a fetched restore: do not download the coordinator's copy of the expert "
                             "banks; re-code it from the bank objects and use it only if every chunk has the digest the "
                             "manifest lists (otherwise the chunks are fetched)")
    parser.add_argument("--join-spill-dir", default="",
                        help="learner's own choice, a fetched restore: keep chunks the manifest names more than once in this "
                             "directory instead of fetching them again (emptied when the restore ends)")
    parser.add_argument("--source-read-parallelism", type=int, default=0,
                        help="learner's own choice: concurrent export reads between the training process and its supervisor")
    return parser


@_volunteer_says.join_failures_said   # operations lane: the plain line beside an error; the error is unchanged
def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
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
        blob_mirror_urls=args.blob_mirror_url,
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
    local_options = local_checkpoint_options(args)
    if local_options:
        from mesh.participant import local_options as LOCAL_OPTIONS
        sup_argv = list(res["supervisor_argv"])
        # the file holds exactly the flags of this command: the checkpoint choices, and the blob mirrors this
        # same command named (written while the volume was prepared; this write replaced them)
        mirrors = [str(u) for u in (getattr(args, "blob_mirror_url", None) or ())]
        LOCAL_OPTIONS.write(Path(sup_argv[sup_argv.index("--volume") + 1]),
                            {**({"blob_mirror_urls": mirrors} if mirrors else {}), **local_options})
        print(f"[learner-join] LEARNER_LOCAL_CHOICES name={args.name} options={json.dumps(local_options, sort_keys=True)}",
              flush=True)
    if args.run_foreground:
        env = dict(os.environ)
        env.update(res["supervisor_env"])
        local = local_checkpoint_environment(args)
        if local:
            print(f"[learner-join] LEARNER_LOCAL_CHOICES name={args.name} env={json.dumps(local, sort_keys=True)}", flush=True)
            env.update(local)
        return run_supervisor_foreground(res["supervisor_argv"], env)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
