#!/usr/bin/env python3
"""Every key and certificate of a run, with its expiry and what renews it.

    python -m ops.launch.fine3.opswatch.inventory --work-dir W [--pin-dir P] [--learner-work L ...]
                                                  [--json] [--warn-days N]

It walks the run's work directory (and the pin directory and the operator's own learner directories when
given) and prints one row per credential it finds:

* X.509 certificates (the run CA and every leaf): the expiry is the certificate's own notAfter;
* the project's signed documents (control-service certificate, operator certificate, role certificates,
  admission records, join tokens, the bootstrap source document, ...): the expiry is the field the document
  itself carries; the signature is NOT verified here (this is an inventory, not a trust decision);
* private keys and seeds and public key files: named, never opened, no expiry of their own;
* the leases and short-lived records that are not files (control head, relay session, home lease, ...): the
  lifetime the code gives them and who renews them, so that the table is complete.

No key material is ever printed.  Exit codes: 0 nothing expires inside the warning window; 1 something does;
2 something has expired; 3 a file that was expected could not be read (the rest is still printed).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Optional

DAY_S = 86400.0

# What renews each kind.  ``auto`` rows are renewed by a running role; the others need the operator.
RENEWAL = {
    "tls-ca": "nothing renews it: a new CA means new learner trust pins, in effect a new run (365 days from prepare; "
              "mesh/runtime/backbone/tls.py generate_run_ca validity_days=365)",
    "tls-leaf": "operator: re-issue with the run CA key (mesh.runtime.backbone.tls.issue_run_cert, 365 days) and "
                "restart the role; no automatic renewal",
    "control-service-cert": "operator: re-sign with the OFFLINE root seed before it lapses, then restart the relays "
                            "(180 days at most; 1 day on a proof template); no automatic renewal",
    "operator-cert": "operator: re-sign with the OFFLINE root seed (180 days at most; 1 day on a proof template); "
                     "no automatic renewal",
    "role-cert": "operator: re-certify the relay with the operator seed (`fleet_ops.py relay certify`, then restart "
                 "the relay) before it lapses: 30 days is the PROTOCOL cap, 1 day on a proof template; no automatic "
                 "renewal",
    "admission-record": "the learner: run its `learner_join.py` command again with the same --work-dir before it "
                        "lapses (7 days by default, 30 at most); nothing renews it in the background",
    "join-token": "operator/validators: mint or admit again (30 days at most)",
    "join-cert": "issued per join by the control service; a new join gets a new one",
    "bootstrap-source": "the relay launcher refreshes it at relay start ONLY when the root seed is on that host; "
                        "otherwise the `source_reissue` validators' re-issue (not started by the production-shape "
                        "document): a relay restarted after it lapsed, with neither, does not boot (24 hours)",
    "owner-qualification": "operator: qualify again (30 days at most by launch policy)",
    "peer-record": "auto: the relay's sidecar renews its own peer record (600 s); EXPIRED in a relay's volume means that "
                   "relay is not renewing (stopped, or without its authority)",
    "admission-asn": "operator: issued at the ceremony with the operator key, with the lifetime of the role certificates; "
                     "no automatic renewal found in the tree",
    "signed-document": "see the document's issuer",
    "private-key": "no expiry; cannot be rotated inside a run unless its row says so",
    "public-key": "no expiry (the public half of a key of this run)",
}

# Credentials that are not files: lifetime from the code, and who renews.  (kind, name, lifetime, renewed by, where)
LEASES = [
    ("lease", "control head (ControlHead)", "60 s (timing.T_stale)", "auto: the heads leader among the relays, every publication; "
     "a lapse past T_stale + max_skew is a blackout that only the root-signed `authorize-blackout-resume` ends",
     "mesh/control/heads.py"),
    ("lease", "relay control-store session (relay-auth / relay-sess)", "30 s",
     "auto: the relay's lease keeper every 10 s; after a lapse a NEW session only when relay_tier_policy."
     "relay_session_recovery is sealed (else the relay stays alive and refuses every caller)", "mesh/control/lease.py"),
    ("lease", "relay peer record", "600 s", "auto: the relay's sidecar (dyn_relay/sidecar.py _renew_our_peer)",
     "mesh/discovery/records.py"),
    ("lease", "relay health record", "15 s", "auto: the relay runtime", "mesh/discovery/records.py"),
    ("lease", "learner-tier session / vouch", "the sealed learner_tier policy: 20 s by default, 5 to 60 s",
     "auto: learner heartbeats and the relay's vouch loop",
     "mesh/control/learner_tier.py"),
    ("lease", "trunk home lease", "300 s", "auto: the home's tick loop; another home takes over at term+1 after it lapses",
     "mesh/runtime/backbone/trunk_home.py"),
    ("lease", "expert owner host liveness", "15 s", "auto: the owner host; the assigners move its slots when it lapses",
     "mesh/runtime/expert_owner_hosts.py"),
    ("lease", "distribution mirror list", "120 s", "auto: the director (only when dist_mirrors is sealed)",
     "mesh/runtime/trunk_syncer/dist.py"),
]

_EXPIRY_FIELDS = ("not_after_unix_ms", "expires_at_ms", "expiry_unix_ms", "valid_until_unix_ms", "expires_unix_ms",
                  "expiry_ms", "expiry")
_START_FIELDS = ("not_before_unix_ms", "admitted_at_ms", "issued_at_ms", "time_ms", "issued_unix_ms")
_SKIP_DIRS = {"blobs", "checkpoints", "ckpt", "member", "snap", "wal", "__pycache__", "logs", "genesis", "export",
              "canon_fixture", "val_fixture", "cidx", "trunk_home_state", "owner_state_shared", "reference_spool",
              "node_modules", "target"}
_KEY_SUFFIXES = (".key", ".seed", ".sk")
_PUB_SUFFIXES = (".pub", ".pub.json", ".pubkey")


def _x509_rows(path: Path) -> list[dict]:
    from cryptography import x509

    from mesh.runtime.backbone.tls import _validity_window_utc

    data = path.read_bytes()
    rows = []
    certs = x509.load_pem_x509_certificates(data) if b"-----BEGIN CERTIFICATE-----" in data else [x509.load_der_x509_certificate(data)]
    for cert in certs:
        try:
            is_ca = bool(cert.extensions.get_extension_for_class(x509.BasicConstraints).value.ca)
        except x509.ExtensionNotFound:
            is_ca = False
        not_before, not_after = _validity_window_utc(cert)  # also on the certificate library before 42
        na, nb = not_after.timestamp(), not_before.timestamp()
        try:
            cn = cert.subject.get_attributes_for_oid(x509.NameOID.COMMON_NAME)[0].value
        except Exception:  # noqa: BLE001
            cn = cert.subject.rfc4514_string()[:60]
        rows.append({"kind": "tls-ca" if is_ca else "tls-leaf", "name": str(cn)[:80], "path": str(path),
                     "not_before": nb, "expires": na})
    return rows


def _classify_document(path: Path, body: dict) -> str:
    name = path.name.lower()
    keys = set(body)
    if "peer-record" in name or "peer_record" in name:
        return "peer-record"
    if "admission-asn" in name or ("prefixes" in keys and "operator_certificate_cid" in keys):
        return "admission-asn"
    if "role" in keys and "subject_peer_id" in keys:
        return "role-cert"
    if "lineage_id" in keys and "caps" in keys and "subject_pubkey" in keys:
        return "control-service-cert"
    if "operator_id" in keys and "caps" in keys and "subject_pubkey" in keys:
        return "operator-cert"
    if "admitted_at_ms" in keys or ("expires_at_ms" in keys and "admit" in name):
        return "admission-record"
    if "bootstrap" in name or "sources" in keys or "source_list" in keys:
        return "bootstrap-source"
    if "token" in name:
        return "join-token"
    if "join" in name and "cert" in name:
        return "join-cert"
    if "qualif" in name or "capability" in name:
        return "owner-qualification"
    return "signed-document"


def _document_row(path: Path) -> Optional[dict]:
    """A row for a signed CBOR document that carries an expiry; None when it carries none (or is not one)."""
    from mesh.wire import cbor, envelope

    data = path.read_bytes()
    top: Any = None
    try:
        top = envelope.open_envelope(data).get("_body")
    except Exception:  # noqa: BLE001 - not an envelope: maybe a bare map or a wrapper of envelopes
        try:
            top = cbor.decode(data)
        except Exception:  # noqa: BLE001
            return None

    def candidates(obj: Any, depth: int):
        if isinstance(obj, (bytes, bytearray)) and 2 < len(obj) < (1 << 20) and depth > 0:
            try:
                obj = cbor.decode(bytes(obj))
            except Exception:  # noqa: BLE001
                return
        if isinstance(obj, dict):
            yield obj
            if depth > 0:
                for v in obj.values():
                    yield from candidates(v, depth - 1)

    body = next((c for c in candidates(top, 3) if any(type(c.get(f)) is int for f in _EXPIRY_FIELDS)), None)
    if body is None:
        return None
    exp = next((body[f] for f in _EXPIRY_FIELDS if type(body.get(f)) is int), None)
    if exp is None:
        return None
    start = next((body[f] for f in _START_FIELDS if type(body.get(f)) is int), None)
    kind = _classify_document(path, body)
    label = kind
    if kind == "role-cert":
        label = f"role-cert role={body.get('role')} serial={body.get('serial')}"
    elif kind in ("operator-cert", "control-service-cert"):
        label = f"{kind} serial={body.get('serial')}"
    ident = kind
    if kind == "role-cert":
        ident = f"role-cert:{bytes(body.get('subject_pubkey') or b'').hex()[:16]}:{body.get('role')}"
    elif kind in ("operator-cert", "control-service-cert"):
        ident = f"{kind}:{bytes(body.get('subject_pubkey') or b'').hex()[:16]}"
    elif kind == "peer-record":
        pid = body.get("peer_id") or body.get("peer") or b""
        ident = f"peer-record:{bytes(pid).hex()[-16:] if isinstance(pid, (bytes, bytearray)) else str(pid)[-16:]}"
    elif kind == "admission-record":
        ident = f"admission-record:{body.get('participant_id')}"
    if path.name not in (f"{kind}.cbor",) and kind in ("control-service-cert", "operator-cert") and "cert" not in path.name:
        label += f" (inside {path.name})"
    return {"kind": kind, "name": label, "path": str(path), "not_before": None if start is None else start / 1000.0,
            "expires": exp / 1000.0, "ident": ident}


def _key_row(path: Path) -> dict:
    name = path.name.lower()
    pub = name.endswith(_PUB_SUFFIXES)
    return {"kind": "public-key" if pub else "private-key", "name": _key_purpose(path), "path": str(path),
            "not_before": None, "expires": None}


def _key_purpose(path: Path) -> str:
    p = str(path).lower()
    for token, what in (("root", "root key (signs the control-service and operator certificates and the blackout re-entry)"),
                        ("halt-resume", "operator key that resumes a halted trunk fragment"),
                        ("halt_resume", "operator key that resumes a halted trunk fragment"),
                        ("validator_keys", "validator key (admission, ownership, owner map)"),
                        ("admission_coordinator", "admission coordinator key"),
                        ("revocation", "revocation operator key"),
                        ("trunk_home_keys", "trunk home key (signs fragment records)"),
                        ("home-", "trunk home key (signs fragment records)"),
                        ("owner_host", "expert owner host key"),
                        ("etcd_voters", "control store voter TLS key"),
                        ("control_client", "control store client TLS key"),
                        ("relays", "relay TLS key"), ("canon", "corpus server TLS key"),
                        ("tls_ca", "run CA key (issues every TLS certificate of the run)"),
                        ("operator", "operator key"), ("control", "control service key"),
                        ("learner", "learner identity key"), ("node", "node identity key")):
        if token in p:
            return what
    return "key"


def scan(roots: list[Path], *, max_depth: int = 6, max_files: int = 20000) -> tuple[list[dict], list[str]]:
    rows: list[dict] = []
    unreadable: list[str] = []
    seen = 0
    for root in roots:
        root = Path(root)
        if not root.exists():
            unreadable.append(f"{root}: does not exist")
            continue
        base_depth = len(root.parts)
        for dirpath, dirnames, filenames in os.walk(root):
            depth = len(Path(dirpath).parts) - base_depth
            dirnames[:] = sorted(d for d in dirnames if d not in _SKIP_DIRS and not d.startswith(".")) if depth < max_depth else []
            for fn in sorted(filenames):
                seen += 1
                if seen > max_files:
                    unreadable.append(f"{root}: more than {max_files} files; the scan stopped (give narrower directories)")
                    return rows, unreadable
                path = Path(dirpath) / fn
                low = fn.lower()
                try:
                    if low.endswith((".crt", ".pem", ".cer")):
                        head = path.read_bytes()[:64]
                        if b"PRIVATE KEY" in head:
                            rows.append(_key_row(path))
                        else:
                            rows.extend(_x509_rows(path))
                    elif low.endswith(".cbor") or low.endswith(".record") or low.endswith(".cert"):
                        if path.stat().st_size <= (1 << 20):
                            row = _document_row(path)
                            if row is not None:
                                rows.append(row)
                    elif low.endswith(_KEY_SUFFIXES) or low.endswith(_PUB_SUFFIXES):
                        rows.append(_key_row(path))
                except Exception as exc:  # noqa: BLE001 - the row is reported unreadable, the scan goes on
                    unreadable.append(f"{path}: {type(exc).__name__}: {str(exc)[:100]}")
    return rows, unreadable


AUTO_RENEWED = ("peer-record",)


def judge(rows: list[dict], *, now: float, warn_days: float) -> list[dict]:
    """States: ok / EXPIRES-SOON / EXPIRED count for the exit code.  ``older-copy``: the same document exists
    with a later expiry (a ceremony output that the run has since re-issued): shown, not counted.
    ``auto-renewed``: a record its owner renews by itself, still valid: shown, not counted (EXPIRED counts:
    its owner has stopped renewing)."""
    newest: dict[str, float] = {}
    for r in rows:
        if r.get("expires") is not None and r.get("ident"):
            newest[r["ident"]] = max(newest.get(r["ident"], 0.0), float(r["expires"]))
    for r in rows:
        r["renews"] = RENEWAL.get(r["kind"], "")
        exp = r.get("expires")
        if exp is None:
            r["left_s"], r["state"] = None, "no-expiry"
            continue
        left = float(exp) - now
        r["left_s"] = left
        if r.get("ident") and float(exp) < newest.get(r["ident"], 0.0) - 1.0:
            r["state"] = "older-copy"
        elif left <= 0:
            r["state"] = "EXPIRED"
        elif r["kind"] in AUTO_RENEWED:
            r["state"] = "auto-renewed"
        else:
            r["state"] = "EXPIRES-SOON" if left < warn_days * DAY_S else "ok"
    return rows


def inventory(work_dir: Any, *, pin_dir: Any = None, learner_works: Optional[list] = None, extra: Optional[list] = None,
              warn_days: float = 7.0, now: Optional[float] = None) -> dict:
    now = time.time() if now is None else float(now)
    roots = [Path(work_dir)] + ([Path(pin_dir)] if pin_dir else []) + [Path(p) for p in (learner_works or [])] \
        + [Path(p) for p in (extra or [])]
    rows, unreadable = scan(roots)
    rows = judge(rows, now=now, warn_days=warn_days)
    rows.sort(key=lambda r: (r["expires"] is None, r["expires"] or 0.0, r["path"]))
    states = [r["state"] for r in rows]
    code = 2 if "EXPIRED" in states else (1 if "EXPIRES-SOON" in states else 0)
    if unreadable and code == 0:
        code = 3
    soonest = next((r for r in rows if r["expires"] is not None and r["state"] in ("ok", "EXPIRES-SOON", "EXPIRED")), None)
    return {"schema": "opswatch-inventory-v1", "checked_at": now, "warn_days": warn_days, "roots": [str(r) for r in roots],
            "rows": rows, "leases": [dict(zip(("kind", "name", "lifetime", "renews", "where"), l)) for l in LEASES],
            "unreadable": unreadable, "exit_code": code,
            "soonest": None if soonest is None else {k: soonest[k] for k in ("kind", "name", "path", "expires", "left_s", "state")},
            "counts": {s: states.count(s) for s in sorted(set(states))}}


def _left(seconds: Optional[float]) -> str:
    if seconds is None:
        return "-"
    s = float(seconds)
    sign = "-" if s < 0 else ""
    s = abs(s)
    if s < 7200:
        return f"{sign}{s / 60:.0f}m"
    if s < 172800:
        return f"{sign}{s / 3600:.1f}h"
    return f"{sign}{s / 86400:.1f}d"


def render(doc: dict, *, relative_to: Optional[str] = None) -> str:
    out = [f"CREDENTIAL INVENTORY  (warning window {doc['warn_days']:g} days)  roots: {', '.join(doc['roots'])}", ""]
    out.append(f"{'STATE':<13}{'LEFT':>8}  {'EXPIRES (UTC)':<20}  {'KIND':<21} NAME / PATH")
    for r in doc["rows"]:
        exp = "-" if r["expires"] is None else time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(r["expires"]))
        path = r["path"]
        if relative_to and path.startswith(relative_to):
            path = "<work>" + path[len(relative_to):]
        out.append(f"{r['state']:<13}{_left(r['left_s']):>8}  {exp:<20}  {r['kind']:<21} {r['name']}  [{path}]")
    out.append("")
    out.append("WHAT RENEWS EACH KIND FOUND")
    for kind in sorted({r["kind"] for r in doc["rows"]}):
        out.append(f"  {kind}: {RENEWAL.get(kind, '')}")
    out.append("")
    out.append("LEASES AND SHORT-LIVED RECORDS (not files; lifetime from the code)")
    for l in doc["leases"]:
        out.append(f"  {l['name']}: {l['lifetime']}; {l['renews']}  [{l['where']}]")
    if doc["unreadable"]:
        out.append("")
        out.append("NOT READ")
        out.extend("  " + u for u in doc["unreadable"])
    out.append("")
    s = doc.get("soonest")
    if s:
        out.append(f"SOONEST EXPIRY: {s['kind']} {s['name']} in {_left(s['left_s'])} [{s['path']}]")
    out.append(f"RESULT exit={doc['exit_code']} " + " ".join(f"{k}={v}" for k, v in doc["counts"].items())
               + (f" unreadable={len(doc['unreadable'])}" if doc["unreadable"] else ""))
    return "\n".join(out)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--work-dir", required=True)
    ap.add_argument("--pin-dir")
    ap.add_argument("--learner-work", action="append", default=[])
    ap.add_argument("--also", action="append", default=[], help="another directory to scan (a relay volume, a key directory)")
    ap.add_argument("--warn-days", type=float, default=7.0)
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)
    doc = inventory(a.work_dir, pin_dir=a.pin_dir, learner_works=a.learner_work, extra=a.also, warn_days=a.warn_days)
    if a.json:
        print(json.dumps(doc, indent=1, sort_keys=True))
    else:
        print(render(doc, relative_to=str(Path(a.work_dir).resolve())))
    return int(doc["exit_code"])


if __name__ == "__main__":
    sys.exit(main())
