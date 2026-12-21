#!/usr/bin/env python3
"""Production launch preflight gates, off-host key backup verification, and manifest writer.

Shared by ``ops/launch/fine3/start_production.sh``, ``ops/launch/fine3/restart_production.sh``,
and ``ops/launch/fine3/run_two_spark_acceptance.sh`` so production runs execute the exact same
launch code path as acceptance (never a fork).
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import hmac
import json
import os
from pathlib import Path
import secrets
import shlex
import shutil
import subprocess
import sys
import time
from typing import Any, Mapping

from mesh.control import credential_validity as CV, native_lr_schedule as NLS, schema as S
from mesh.wire import cbor, ed25519, envelope, ids
from nacl.signing import SigningKey

REPO_ROOT = Path(__file__).resolve().parents[3]
TEMPLATES_DIR = REPO_ROOT / "ops" / "launch" / "fine3" / "templates"

REQUIRED_SEED_FILES: tuple[str, ...] = (
    "root.seed",
    "control-service.seed",
    "operator.seed",
    "qualifier.seed",
)
REQUIRED_CONTINUITY_FILES: tuple[str, ...] = (
    "control-service-cert.cbor",
)
EPHEMERAL_PATH_PREFIXES: tuple[str, ...] = (
    "/tmp",
    "/private/tmp",
    "/var/tmp",
    "/private/var/tmp",
    "/dev/shm",
    "/run",
    "/private/var/folders",
)
EPHEMERAL_FSTYPES: frozenset[str] = frozenset({"tmpfs", "ramfs", "devtmpfs"})
EXPECTED_INCARNATIONS: tuple[int, ...] = tuple(range(1, 201))
EXPECTED_TRUNK_HOMES_HOST: str = "spark-1"
EXPECTED_MICROBATCH_ROWS: int = 1
EXPECTED_ACCUM_ROWS: int = 16
EXPECTED_USE_BLOB_CACHE: int = 1
EXPECTED_JOURNAL_VERIFY: str = "independent"
VALID_JOURNAL_VERIFY_MODES: tuple[str, ...] = ("independent", "compare")
VALID_CORPUS_MODES: tuple[str, ...] = ("canon", "looped")
PRODUCTION_DEFAULT_RUN_DAYS: float = 30.0
_MANIFEST_SIG_DOMAIN_TAG = b"fine3-production-manifest-v1"
ALLOWED_PRODUCTION_PASSTHROUGH_FLAGS: frozenset[str] = frozenset({
    "--checkpoint-every-steps",
    "--min-start-steps",
    "--stall-timeout-s",
})
FORBIDDEN_PRODUCTION_FLAGS: tuple[str, ...] = (
    "--test-sigkill",
    "--test-relay-kill",
    "--steps",
    "--production-mode",
    "--production-action",
    "--keep-running",
    "--skip-prep",
    "--allow-wipe-etcd-on-restart",
)
_HANDSHAKE_DOMAIN_TAG = b"fine3-production-preflight-handshake-v1"


class PreflightRefusal(RuntimeError):
    """Raised when any production preflight gate fails."""


def resolve_journal_verify(
    flag_value: str | None,
    template: dict[str, Any] | None = None,
) -> str:
    """Resolve ``--journal-verify``: explicit ``compare`` only; everything else is ``independent``.

    Templates can never select ``compare`` even if they carry ``live_digest_compare: true``.
    """
    _ = template
    if flag_value is not None and str(flag_value).strip():
        val = str(flag_value).strip().lower()
        if val not in VALID_JOURNAL_VERIFY_MODES:
            raise PreflightRefusal(
                f"REFUSED_JOURNAL_VERIFY: invalid --journal-verify={flag_value!r} "
                f"(expected one of {VALID_JOURNAL_VERIFY_MODES})"
            )
        return val
    return EXPECTED_JOURNAL_VERIFY


def journal_verify_from_run_object(ro: dict[str, Any]) -> str:
    ro_lth = ro.get("legacy_trunk_home") if isinstance(ro.get("legacy_trunk_home"), dict) else {}
    return "compare" if bool(ro_lth.get("live_digest_compare", False)) else "independent"


def check_forbidden_production_flags(
    extra_args: list[str] | tuple[str, ...] | None,
    *,
    accum_rows: int = 1,
) -> None:
    """Enforce the production pass-through ALLOWLIST and require --min-start-steps >= 1 (X6)."""
    items = [str(x).strip() for x in (extra_args or ())]
    i = 0
    while i < len(items):
        tok = items[i]
        if tok not in ALLOWED_PRODUCTION_PASSTHROUGH_FLAGS:
            raise PreflightRefusal(
                f"REFUSED_FORBIDDEN_PRODUCTION_FLAG: {tok!r} is not in the production pass-through allowlist "
                f"({', '.join(sorted(ALLOWED_PRODUCTION_PASSTHROUGH_FLAGS))})"
            )
        if i + 1 >= len(items):
            raise PreflightRefusal(
                f"REFUSED_FORBIDDEN_PRODUCTION_FLAG: {tok!r} requires an integer value"
            )
        val_raw = items[i + 1]
        try:
            val_int = int(val_raw)
        except ValueError as exc:
            if tok == "--min-start-steps":
                raise PreflightRefusal(
                    f"REFUSED_MIN_START_STEPS: --min-start-steps must be an integer >= 1 in production (got {val_raw!r})"
                ) from exc
            raise PreflightRefusal(
                f"REFUSED_FORBIDDEN_PRODUCTION_FLAG: {tok} requires an integer value (got {val_raw!r})"
            ) from exc
        if tok == "--min-start-steps" and val_int < 1:
            raise PreflightRefusal(
                f"REFUSED_MIN_START_STEPS: --min-start-steps must be >= 1 in production (got {val_int})"
            )
        if tok == "--checkpoint-every-steps" and val_int < 0:
            raise PreflightRefusal(
                f"REFUSED_FORBIDDEN_PRODUCTION_FLAG: --checkpoint-every-steps must be >= 0 (got {val_int})"
            )
        if tok == "--stall-timeout-s":
            if val_int < 1:
                raise PreflightRefusal(
                    f"REFUSED_FORBIDDEN_PRODUCTION_FLAG: --stall-timeout-s must be >= 1 (got {val_int})"
                )
            if int(accum_rows) > 1 and val_int < 120:
                raise PreflightRefusal(
                    f"REFUSED_STALL_TIMEOUT: --stall-timeout-s must be >= 120 when --accum-rows={int(accum_rows)} > 1 (got {val_int})"
                )
        i += 2


def _manifest_signing_preimage(manifest: dict[str, Any]) -> bytes:
    canonical = json.dumps(
        {k: v for k, v in manifest.items() if k != "manifest_signature"},
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return _MANIFEST_SIG_DOMAIN_TAG + b"\x00" + canonical


def _sign_production_manifest(manifest: dict[str, Any], work_dir: Path) -> dict[str, str] | None:
    seed_path = Path(work_dir).resolve() / "keys" / "operator.seed"
    if not seed_path.is_file() or seed_path.stat().st_size != 32:
        return None
    sk = SigningKey(seed_path.read_bytes())
    sig = sk.sign(_manifest_signing_preimage(manifest)).signature
    return {
        "alg": "ed25519",
        "signer": "operator",
        "pubkey_hex": bytes(sk.verify_key).hex(),
        "sig_hex": bytes(sig).hex(),
    }


def verify_production_manifest_signature(manifest: dict[str, Any], work_dir: Path) -> None:
    sig_obj = manifest.get("manifest_signature")
    if sig_obj is None:
        raise PreflightRefusal(
            "REFUSED_MANIFEST_SIGNATURE: production_manifest.json is missing required manifest_signature block"
        )
    if not isinstance(sig_obj, dict) or sig_obj.get("alg") != "ed25519":
        raise PreflightRefusal("REFUSED_MANIFEST_SIGNATURE: malformed manifest_signature block")
    try:
        sig_bytes = bytes.fromhex(str(sig_obj.get("sig_hex") or ""))
        pub_hex = str(sig_obj.get("pubkey_hex") or "")
        pub_bytes = bytes.fromhex(pub_hex)
    except ValueError as exc:
        raise PreflightRefusal(f"REFUSED_MANIFEST_SIGNATURE: invalid hex in manifest_signature: {exc}") from exc
    if len(sig_bytes) != 64 or len(pub_bytes) != 32:
        raise PreflightRefusal("REFUSED_MANIFEST_SIGNATURE: invalid Ed25519 key or signature length")
    wdir = Path(work_dir).resolve()
    seed_path = wdir / "keys" / "operator.seed"
    pub_path = wdir / "keys" / "operator.pub"
    expected_pub: bytes | None = None
    if seed_path.is_file() and seed_path.stat().st_size == 32:
        expected_pub = bytes(SigningKey(seed_path.read_bytes()).verify_key)
    elif pub_path.is_file() and pub_path.stat().st_size == 32:
        expected_pub = pub_path.read_bytes()
    if expected_pub is None:
        raise PreflightRefusal(
            "REFUSED_MANIFEST_SIGNATURE: missing 32-byte keys/operator.seed or keys/operator.pub to verify manifest signer"
        )
    if not hmac.compare_digest(expected_pub, pub_bytes):
        raise PreflightRefusal("REFUSED_MANIFEST_SIGNATURE: manifest pubkey does not match operator key")
    try:
        ed25519.verify(pub_bytes, _manifest_signing_preimage(manifest), sig_bytes)
    except Exception as exc:
        raise PreflightRefusal(f"REFUSED_MANIFEST_SIGNATURE: Ed25519 verification failed: {exc}") from exc


def _handshake_integrity_digest(payload: dict[str, Any]) -> str:
    canonical = json.dumps(
        {k: v for k, v in payload.items() if k != "integrity_digest"},
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(_HANDSHAKE_DOMAIN_TAG + b"\x00" + canonical).hexdigest()


def load_canon_corpus_spec(
    canon_manifest_path: Path,
    canon_mix_path: Path | None = None,
) -> dict[str, Any]:
    """Load and verify a canon corpus manifest (.cbor signed envelope or .json) + optional mix file.

    Returns exact cryptographic digests (``manifest_digest``, ``manifest_file_sha256``,
    ``manifest_merkle_root``, ``mix_digest``) and the schedule token budget derived directly
    from the manifest and mix (never from a template constant).
    """
    from mesh.data.canon_schedule import verify_manifest

    mp = Path(canon_manifest_path).resolve()
    if not mp.is_file():
        raise PreflightRefusal(f"REFUSED_CANON_MANIFEST_MISSING: canon manifest not found: {mp}")
    raw_manifest = mp.read_bytes()
    manifest_file_sha256 = hashlib.sha256(raw_manifest).hexdigest()
    manifest_format = "json"
    signed_envelope_cid: str | None = None
    try:
        manifest = json.loads(raw_manifest.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        try:
            env_doc = cbor.decode(raw_manifest)
            if not isinstance(env_doc, dict) or str(env_doc.get("kind") or "") != "canon-manifest":
                raise ValueError(f"envelope kind={env_doc.get('kind') if isinstance(env_doc, dict) else type(env_doc).__name__!r} != 'canon-manifest'")
            body_raw = env_doc.get("body")
            body = cbor.decode(body_raw) if isinstance(body_raw, (bytes, bytearray)) else body_raw
            mjson = body.get("manifest_json") if isinstance(body, dict) else None
            if not isinstance(mjson, (bytes, bytearray)):
                raise ValueError("missing manifest_json bytes")
            manifest = json.loads(bytes(mjson).decode("utf-8"))
        except Exception as exc:
            raise PreflightRefusal(
                f"REFUSED_CANON_MANIFEST_INVALID: {mp} is neither valid JSON nor a valid signed CBOR envelope: {exc}"
            ) from exc
        manifest_format = "signed_cbor"
        signed_envelope_cid = ids.cid(raw_manifest).hex()
    if not isinstance(manifest, dict):
        raise PreflightRefusal(f"REFUSED_CANON_MANIFEST_INVALID: {mp} did not decode to a JSON object")
    try:
        verify_manifest(manifest)
    except Exception as exc:
        raise PreflightRefusal(f"REFUSED_CANON_MANIFEST_INVALID: manifest verification failed for {mp}: {exc}") from exc

    stage = str(manifest.get("stage") or "").strip()
    if stage not in NLS.FINE3_STAGE_SHARES:
        raise PreflightRefusal(
            f"REFUSED_CANON_MANIFEST_INVALID: unsupported stage {stage!r} in {mp} "
            f"(expected one of {sorted(NLS.FINE3_STAGE_SHARES)})"
        )
    members = list(manifest.get("members") or [])
    if not members:
        raise PreflightRefusal(f"REFUSED_CANON_MANIFEST_INVALID: {mp} has 0 active members")
    sum_quota = sum(int(m["stage_quota_tokens"]) for m in members)
    manifest_stage_tokens = int(manifest.get("stage_tokens", 0) or 0)
    if sum_quota <= 0 or sum_quota != manifest_stage_tokens:
        raise PreflightRefusal(
            f"REFUSED_CANON_MANIFEST_INVALID: {mp} stage_tokens ({manifest_stage_tokens}) != "
            f"sum(member.stage_quota_tokens) ({sum_quota})"
        )
    manifest_digest = str(manifest.get("manifest_sha256") or "").strip().lower()
    manifest_merkle_root = str(manifest.get("manifest_merkle_root") or "").strip().lower()
    if len(manifest_digest) != 64:
        raise PreflightRefusal(f"REFUSED_CANON_MANIFEST_INVALID: {mp} missing 64-hex manifest_sha256")

    mix_file_sha256: str | None = None
    mix_path_str: str | None = None
    mix_source = "manifest_embedded"
    explicit_total_tokens: int | None = None
    if canon_mix_path is not None:
        mxp = Path(canon_mix_path).resolve()
        if not mxp.is_file():
            raise PreflightRefusal(f"REFUSED_CANON_MIX_MISSING: canon mix file not found: {mxp}")
        # Review A F3: A pre-sealed manifest (without mix_weights_cid) or raw JSON mix file cannot
        # override the sealed manifest's member weights in the scheduler; refuse the combination so
        # revised weights are never attested in signed launch evidence while silently ignored.
        pinned_mix_cid = str(manifest.get("mix_weights_cid") or "").strip().lower()
        if not pinned_mix_cid:
            raise PreflightRefusal(
                f"REFUSED_CANON_MIX_WITH_PRESEALED_MANIFEST: cannot combine --canon-mix ({mxp}) with "
                f"pre-sealed --canon-manifest ({mp}) that has no mix_weights_cid; the scheduler always "
                f"uses the sealed manifest's embedded member weights (omit --canon-mix to use the sealed "
                f"manifest weights, or rebuild the manifest from the mix file)."
            )
        raw_mix = mxp.read_bytes()
        mix_file_sha256 = hashlib.sha256(raw_mix).hexdigest()
        mix_path_str = str(mxp)
        mix_source = "mix_file"
        try:
            mix_env = cbor.decode(raw_mix)
            if not isinstance(mix_env, dict) or str(mix_env.get("kind") or "") != "canon-mix-weights":
                raise ValueError(
                    f"envelope kind={mix_env.get('kind') if isinstance(mix_env, dict) else type(mix_env).__name__!r} != 'canon-mix-weights'"
                )
            mb_raw = mix_env.get("body")
            mix_doc = cbor.decode(mb_raw) if isinstance(mb_raw, (bytes, bytearray)) else mb_raw
        except Exception as exc:
            raise PreflightRefusal(
                f"REFUSED_CANON_MIX_WITH_PRESEALED_MANIFEST: {mxp} must be the exact signed "
                f"canon-mix-weights CBOR envelope pinned by manifest mix_weights_cid ({pinned_mix_cid[:16]}...): {exc}"
            ) from exc
        if ids.cid(raw_mix).hex() != pinned_mix_cid:
            raise PreflightRefusal(
                f"REFUSED_CANON_MIX_DIGEST: {mxp} CID differs from manifest mix_weights_cid"
            )
        if not isinstance(mix_doc, dict):
            raise PreflightRefusal(f"REFUSED_CANON_MIX_INVALID: {mxp} must decode to a CBOR object")
        if mix_doc.get("stage") and str(mix_doc["stage"]).strip() != stage:
            raise PreflightRefusal(
                f"REFUSED_CANON_MIX_MISMATCH: mix stage={mix_doc['stage']!r} != manifest stage={stage!r}"
            )
        if mix_doc.get("stage_tokens") is not None:
            mx_st = int(mix_doc["stage_tokens"])
            if mx_st != manifest_stage_tokens:
                raise PreflightRefusal(
                    f"REFUSED_CANON_MIX_MISMATCH: mix stage_tokens={mx_st} != manifest stage_tokens={manifest_stage_tokens}"
                )
        if mix_doc.get("total_tokens") is not None:
            explicit_total_tokens = int(mix_doc["total_tokens"])
            if explicit_total_tokens < manifest_stage_tokens:
                raise PreflightRefusal(
                    f"REFUSED_CANON_MIX_MISMATCH: mix total_tokens={explicit_total_tokens} < manifest stage_tokens={manifest_stage_tokens}"
                )
        weights_raw = mix_doc.get("weights")
        if isinstance(weights_raw, list):
            mix_w_clean = {
                str(row["member"]): int(row["weight_int"])
                for row in weights_raw
                if isinstance(row, dict) and "member" in row and "weight_int" in row
            }
        elif isinstance(weights_raw, dict):
            mix_w_clean = {str(k): float(v) for k, v in weights_raw.items()}
        else:
            mix_w_clean = {
                str(k): float(v)
                for k, v in mix_doc.items()
                if k not in ("v", "stage", "stage_tokens", "total_tokens", "weight_scale", "run_id", "run_genesis_id", "lineage_id")
            }
        man_w_int = {str(m["member"]): int(m["weight_int"]) for m in members}
        if set(mix_w_clean.keys()) != set(man_w_int.keys()):
            raise PreflightRefusal(
                f"REFUSED_CANON_MIX_MISMATCH: mix members {sorted(mix_w_clean)} != manifest members {sorted(man_w_int)}"
            )
        mix_w_sum = sum(mix_w_clean.values())
        man_w_sum = sum(man_w_int.values())
        if mix_w_sum <= 0 or man_w_sum <= 0:
            raise PreflightRefusal("REFUSED_CANON_MIX_INVALID: non-positive total mix weight")
        if all(type(v) is int for v in mix_w_clean.values()) and int(mix_w_sum) == int(man_w_sum):
            diffs = [
                f"{mname}: mix={int(mix_w_clean[mname])} != manifest={man_w_int[mname]}"
                for mname in sorted(mix_w_clean)
                if int(mix_w_clean[mname]) != man_w_int[mname]
            ]
            if diffs:
                raise PreflightRefusal(
                    f"REFUSED_CANON_MIX_MISMATCH: realised manifest weight_int differs from mix: {'; '.join(diffs[:8])}"
                )
        else:
            for mname, mw in sorted(mix_w_clean.items()):
                rel_mix = float(mw) / float(mix_w_sum)
                rel_man = man_w_int[mname] / man_w_sum
                if abs(rel_mix - rel_man) > 1e-5:
                    raise PreflightRefusal(
                        f"REFUSED_CANON_MIX_MISMATCH: member {mname!r} mix weight {rel_mix:.6f} "
                        f"!= sealed manifest weight {rel_man:.6f}"
                    )

    domain_shares = compute_manifest_domain_shares(manifest)
    embedded_pairs = [
        [str(m["member"]), int(m["weight_int"]), int(m["stage_quota_tokens"])]
        for m in sorted(members, key=lambda r: str(r["member"]))
    ]
    mix_digest = hashlib.sha256(
        cbor.encode({"stage": stage, "stage_tokens": manifest_stage_tokens, "members": embedded_pairs})
    ).hexdigest()

    from mesh.data.canon_trust import manifest_content_digest, manifest_mix_content_digest
    manifest_content_sha256 = manifest_content_digest(manifest).hex()
    mix_content_sha256 = manifest_mix_content_digest(manifest).hex()

    stage_share = float(NLS.FINE3_STAGE_SHARES[stage])
    # Corpus stage quota is distinct from the LR decay horizon (F2): the LR schedule horizon
    # is always planned run tokens (measured_tok_s * run_days * 86400), bounded above by stage_tokens.
    corpus_total_tokens = int(explicit_total_tokens) if explicit_total_tokens is not None else int(manifest_stage_tokens)
    budget_source = "canon_mix_total_tokens" if explicit_total_tokens is not None else "canon_manifest_stage_quota"

    return {
        "mode": "canon",
        "stage": stage,
        "revision": int(manifest.get("revision", 0) or 0),
        "active_members": len(members),
        "stage_tokens": manifest_stage_tokens,
        "stage_share": stage_share,
        "total_tokens": corpus_total_tokens,
        "target_stage_tokens": int(manifest.get("target_stage_tokens", manifest_stage_tokens) or manifest_stage_tokens),
        "budget_source": budget_source,
        "manifest_path": str(mp),
        "manifest_format": manifest_format,
        "manifest_digest": manifest_digest,
        "manifest_content_digest": manifest_content_sha256,
        "manifest_file_sha256": manifest_file_sha256,
        "manifest_merkle_root": manifest_merkle_root,
        "signed_envelope_cid": signed_envelope_cid,
        "mix_source": mix_source,
        "mix_path": mix_path_str,
        "mix_digest": mix_digest,
        "mix_content_digest": mix_content_sha256,
        "mix_file_sha256": mix_file_sha256,
        "mix_weights_cid": str(manifest.get("mix_weights_cid") or "") or None,
        "domain_shares": domain_shares,
    }


_MIX_JSON_META_KEYS = frozenset({
    "v", "stage", "stage_tokens", "total_tokens", "weight_scale",
    "run_id", "run_genesis_id", "lineage_id", "schema", "notes", "domain_shares",
})


def compute_manifest_domain_shares(manifest: Mapping[str, Any]) -> dict[str, float]:
    """Return realised domain percentage shares (summing to ~100.0) from manifest members' weight_int."""
    members = manifest.get("members") or []
    totals: dict[str, int] = {}
    grand = 0
    for m in members:
        wi = int(m.get("weight_int", 0) or 0)
        if wi <= 0:
            continue
        dom = str(m.get("plan_domain") or m.get("domain") or "unknown").strip() or "unknown"
        totals[dom] = totals.get(dom, 0) + wi
        grand += wi
    if grand <= 0:
        return {}
    return {dom: round(100.0 * float(val) / float(grand), 4) for dom, val in sorted(totals.items())}


def _is_json_mix_path(mix_path: Path) -> bool:
    """Return True if mix_path is a UTF-8 JSON mix-weights file (as opposed to a signed CBOR envelope)."""
    mxp = Path(mix_path).resolve()
    if not mxp.is_file():
        raise PreflightRefusal(f"REFUSED_CANON_MIX_MISSING: canon mix file not found: {mxp}")
    if mxp.suffix.lower() == ".json":
        return True
    try:
        doc = json.loads(mxp.read_bytes().decode("utf-8"))
        return isinstance(doc, dict)
    except (UnicodeDecodeError, json.JSONDecodeError):
        return False


def normalize_mix_weights_json(mix_path: Path, *, weight_scale: int = 10**9) -> dict[str, Any]:
    """Load and deterministically normalize a JSON mix-weights file to exact integer weight_int summing to weight_scale."""
    mxp = Path(mix_path).resolve()
    if not mxp.is_file():
        raise PreflightRefusal(f"REFUSED_CANON_MIX_MISSING: canon mix file not found: {mxp}")
    raw_bytes = mxp.read_bytes()
    file_sha = hashlib.sha256(raw_bytes).hexdigest()
    try:
        doc = json.loads(raw_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise PreflightRefusal(f"REFUSED_CANON_MIX_INVALID: {mxp} is not valid UTF-8 JSON: {exc}") from exc
    if not isinstance(doc, dict):
        raise PreflightRefusal(f"REFUSED_CANON_MIX_INVALID: {mxp} must decode to a JSON object")
    if isinstance(doc.get("weights"), dict):
        raw_map = dict(doc["weights"])
    else:
        raw_map = {k: v for k, v in doc.items() if k not in _MIX_JSON_META_KEYS and not str(k).startswith("_")}
    if not raw_map:
        raise PreflightRefusal(f"REFUSED_CANON_MIX_INVALID: {mxp} contains no member weights")
    items: list[tuple[str, float]] = []
    all_int = True
    for name, raw_w in sorted(raw_map.items()):
        if not isinstance(name, str) or not name or len(name) > 128:
            raise PreflightRefusal(f"REFUSED_CANON_MIX_INVALID: invalid member name {name!r} in {mxp}")
        if type(raw_w) is not int:
            all_int = False
        try:
            val = float(raw_w)
        except (TypeError, ValueError) as exc:
            raise PreflightRefusal(f"REFUSED_CANON_MIX_INVALID: non-numeric weight for {name!r} in {mxp}") from exc
        if not (val > 0.0 and val == val and val != float("inf")):
            raise PreflightRefusal(f"REFUSED_CANON_MIX_INVALID: non-positive weight for {name!r} in {mxp}")
        items.append((name, val))
    ws = int(doc.get("weight_scale") or weight_scale)
    if all_int and sum(int(v) for _, v in items) == ws:
        int_weights = {name: int(v) for name, v in items}
    else:
        total = sum(v for _, v in items)
        raw_scaled = [(name, (v / total) * ws) for name, v in items]
        floors = {name: max(1, int(val)) for name, val in raw_scaled}
        rem = ws - sum(floors.values())
        if rem > 0:
            order = sorted(raw_scaled, key=lambda kv: (kv[1] - int(kv[1]), kv[0]), reverse=True)
            for idx in range(rem):
                floors[order[idx % len(order)][0]] += 1
        elif rem < 0:
            order = sorted(raw_scaled, key=lambda kv: (kv[1] - int(kv[1]), kv[0]))
            need = -rem
            for name, _ in order:
                if need <= 0:
                    break
                if floors[name] > 1:
                    dec = min(need, floors[name] - 1)
                    floors[name] -= dec
                    need -= dec
            if need != 0:
                raise PreflightRefusal(f"REFUSED_CANON_MIX_INVALID: cannot normalize weights in {mxp} to {ws}")
        int_weights = floors
    return {
        "path": str(mxp),
        "sha256": file_sha,
        "stage": str(doc["stage"]).strip() if doc.get("stage") else None,
        "stage_tokens": int(doc["stage_tokens"]) if doc.get("stage_tokens") is not None else None,
        "total_tokens": int(doc["total_tokens"]) if doc.get("total_tokens") is not None else None,
        "weight_scale": ws,
        "weights_int": int_weights,
    }


def verify_manifest_matches_mix_weights(
    manifest: Mapping[str, Any],
    expected_weights_int: Mapping[str, int],
) -> dict[str, float]:
    """Compare EVERY member's realised weight_int in manifest against expected_weights_int; refuse on ANY difference."""
    members = manifest.get("members") or []
    realised = {str(m["member"]): int(m["weight_int"]) for m in members}
    missing = sorted(set(expected_weights_int) - set(realised))
    extra = sorted(set(realised) - set(expected_weights_int))
    if missing or extra:
        raise PreflightRefusal(
            f"REFUSED_CANON_MIX_MISMATCH: manifest members differ from mix file "
            f"(missing={missing[:10]}, extra={extra[:10]})"
        )
    diffs = [
        f"{m}: mix={int(expected_weights_int[m])} != realised={realised[m]}"
        for m in sorted(expected_weights_int)
        if int(expected_weights_int[m]) != realised[m]
    ]
    if diffs:
        raise PreflightRefusal(
            f"REFUSED_CANON_MIX_MISMATCH: {len(diffs)} member(s) realised weight_int differs from mix file "
            f"(likely repetition-cap clamping): {'; '.join(diffs[:10])}"
        )
    return compute_manifest_domain_shares(manifest)


def _discover_val_contracts(val_dir: Path) -> dict[str, Any]:
    vdir = Path(val_dir).resolve()
    val_contracts_file = vdir / "val_contracts.json"
    if val_contracts_file.is_file():
        return json.loads(val_contracts_file.read_text(encoding="utf-8"))
    val_contracts: dict[str, Any] = {}
    for sidecar in sorted(vdir.glob("*.u32.bin.json")):
        vname = sidecar.name[:-len(".u32.bin.json")]
        raw_side = sidecar.read_bytes()
        row = json.loads(raw_side.decode("utf-8"))
        row.setdefault("sidecar_sha256", hashlib.sha256(raw_side).hexdigest())
        val_contracts[vname] = row
    if not val_contracts:
        raise PreflightRefusal(
            f"REFUSED_VAL_DIR_MISSING: no val_contracts.json or *.u32.bin.json sidecars found in {vdir}"
        )
    return val_contracts


def build_canon_corpus_spec_from_mix(
    canon_root: Path,
    val_dir: Path,
    mix_json_path: Path | None,
    *,
    cidx_cache_dir: Path | None = None,
    stage: str = "S1",
    stage_tokens: int | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build and seal a stage manifest via the exact launch_common.py prepare path, verify mix weights, and return (spec, manifest)."""
    from mesh.data.canon_schedule import S1_ADMITTED_STAGE_TOKENS, build_stage_manifest
    from mesh.data.canon_trust import (
        manifest_content_digest,
        manifest_mix_content_digest,
        sign_mix_weights,
    )

    croot = Path(canon_root).resolve()
    if not croot.is_dir():
        raise PreflightRefusal(f"REFUSED_CANON_ROOT_MISSING: --canon-root directory not found: {croot}")
    val_contracts = _discover_val_contracts(Path(val_dir))

    mix_info: dict[str, Any] | None = None
    signed_mix_env: bytes | None = None
    ctrl_pub: bytes | None = None
    ephemeral_binding: dict[str, str] | None = None
    eff_stage = str(stage or "S1")
    eff_stage_tokens = int(stage_tokens or S1_ADMITTED_STAGE_TOKENS)

    if mix_json_path is not None:
        mix_info = normalize_mix_weights_json(Path(mix_json_path))
        if mix_info["stage"]:
            eff_stage = mix_info["stage"]
        if mix_info["stage_tokens"] is not None:
            eff_stage_tokens = int(mix_info["stage_tokens"])
        ephemeral_seed = hashlib.sha256(b"fine3-preflight-mix-preview").digest()
        ctrl_pub = envelope.pubkey_of_seed(ephemeral_seed)
        ephemeral_binding = {
            "run_genesis_id": hashlib.sha256(b"fine3-preflight-gen").hexdigest()[:32],
            "run_id": hashlib.sha256(b"fine3-preflight-run").hexdigest()[:32],
            "lineage_id": hashlib.sha256(b"fine3-preflight-lin").hexdigest()[:32],
        }
        signed_mix_env = sign_mix_weights(
            mix_info["weights_int"],
            binding=ephemeral_binding,
            stage=eff_stage,
            stage_tokens=eff_stage_tokens,
            seed=ephemeral_seed,
            weight_scale=mix_info["weight_scale"],
        )

    try:
        manifest = build_stage_manifest(
            croot,
            stage=eff_stage,
            target_stage_tokens=eff_stage_tokens,
            val_contracts=val_contracts,
            seal_block_merkle=True,
            merkle_cache_dir=Path(cidx_cache_dir).resolve() if cidx_cache_dir is not None else None,
            allow_planned_late_reservation=(signed_mix_env is None),
            signed_mix_weights_env=signed_mix_env,
            control_pubkey=ctrl_pub,
            expected_binding=ephemeral_binding,
        )
    except Exception as exc:
        raise PreflightRefusal(f"REFUSED_CANON_MIX_MISMATCH: failed to build stage manifest from mix: {exc}") from exc

    if mix_info is not None:
        domain_shares = verify_manifest_matches_mix_weights(manifest, mix_info["weights_int"])
    else:
        domain_shares = compute_manifest_domain_shares(manifest)

    members = manifest.get("members") or []
    manifest_stage_tokens = int(manifest.get("stage_tokens", 0) or 0)
    embedded_pairs = [
        [str(m["member"]), int(m["weight_int"]), int(m["stage_quota_tokens"])]
        for m in sorted(members, key=lambda r: str(r["member"]))
    ]
    mix_digest = hashlib.sha256(
        cbor.encode({"stage": eff_stage, "stage_tokens": manifest_stage_tokens, "members": embedded_pairs})
    ).hexdigest()
    manifest_content_sha256 = manifest_content_digest(manifest).hex()
    mix_content_sha256 = manifest_mix_content_digest(manifest).hex()
    explicit_total = mix_info["total_tokens"] if (mix_info and mix_info.get("total_tokens") is not None) else None
    corpus_total_tokens = int(explicit_total) if explicit_total is not None else manifest_stage_tokens

    spec = {
        "mode": "canon",
        "stage": eff_stage,
        "revision": int(manifest.get("revision", 0) or 0),
        "active_members": len(members),
        "stage_tokens": manifest_stage_tokens,
        "stage_share": float(NLS.FINE3_STAGE_SHARES[eff_stage]),
        "total_tokens": corpus_total_tokens,
        "target_stage_tokens": int(manifest.get("target_stage_tokens", manifest_stage_tokens) or manifest_stage_tokens),
        "budget_source": "canon_mix_total_tokens" if explicit_total is not None else "canon_manifest_stage_quota",
        "manifest_path": None,
        "manifest_format": "built_from_mix" if mix_info is not None else "built_default_planner",
        "manifest_digest": str(manifest.get("manifest_sha256") or ""),
        "manifest_content_digest": manifest_content_sha256,
        "manifest_file_sha256": None,
        "manifest_merkle_root": str(manifest.get("manifest_merkle_root") or ""),
        "signed_envelope_cid": None,
        "mix_source": "mix_weights_json" if mix_info is not None else "default_planner",
        "mix_path": mix_info["path"] if mix_info is not None else None,
        "mix_digest": mix_digest,
        "mix_content_digest": mix_content_sha256,
        "mix_file_sha256": mix_info["sha256"] if mix_info is not None else None,
        "mix_weights_cid": str(manifest.get("mix_weights_cid") or "") or None,
        "domain_shares": domain_shares,
    }
    return spec, manifest


def _load_manifest_dict(manifest_path: Path) -> dict[str, Any]:
    raw = Path(manifest_path).resolve().read_bytes()
    try:
        return json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        env_doc = cbor.decode(raw)
        body = cbor.decode(env_doc["body"]) if isinstance(env_doc.get("body"), (bytes, bytearray)) else env_doc.get("body")
        return json.loads(bytes(body["manifest_json"]).decode("utf-8"))


def copy_canon_file_roots(
    file_roots_from: Path,
    cidx_cache_dir: Path,
    *,
    member_names: list[str] | tuple[str, ...] | None = None,
) -> int:
    """Copy pre-sealed ``<member>.file_roots.json`` files from ``file_roots_from`` into ``cidx_cache_dir``."""
    src_dir = Path(file_roots_from).resolve()
    if not src_dir.is_dir():
        raise PreflightRefusal(
            f"REFUSED_CANON_FILE_ROOTS_SOURCE_MISSING: --file-roots-from directory not found: {src_dir}"
        )
    dst_dir = Path(cidx_cache_dir).resolve()
    dst_dir.mkdir(parents=True, exist_ok=True)
    copied = 0
    if member_names is not None:
        sources = [src_dir / f"{m}.file_roots.json" for m in sorted(set(str(x) for x in member_names))]
    else:
        sources = sorted(src_dir.glob("*.file_roots.json"))
    for src_file in sources:
        if not src_file.is_file():
            continue
        dst_file = dst_dir / src_file.name
        tmp = dst_dir / f".{src_file.name}.{os.getpid()}.tmp"
        shutil.copy2(src_file, tmp)
        os.replace(tmp, dst_file)
        copied += 1
    return copied


def verify_canon_file_roots(
    manifest: Mapping[str, Any],
    canon_root: Path,
    cidx_cache_dir: Path | None,
    *,
    file_roots_from: Path | None = None,
) -> dict[str, Any]:
    """Verify every manifest member has ``<member>.file_roots.json`` in ``cidx_cache_dir`` matching ``blocks_merkle_root``."""
    from mesh.data.canon_trust import MerkleTree

    members = list(manifest.get("members") or [])
    member_names = [str(m["member"]) for m in members]
    if cidx_cache_dir is None:
        raise PreflightRefusal(
            "REFUSED_CANON_FILE_ROOTS_MISSING: --cidx-cache-dir is required for canon production so "
            "every manifest member's <member>.file_roots.json can be verified (pass --file-roots-from <DIR> "
            "e.g. ~/work/canon_sealed_s1/file_roots to copy them in)"
        )
    cidx_p = Path(cidx_cache_dir).resolve()
    copied = 0
    if file_roots_from is not None:
        copied = copy_canon_file_roots(Path(file_roots_from), cidx_p, member_names=member_names)

    croot = Path(canon_root).resolve()
    missing: list[str] = []
    mismatched: list[str] = []
    for m in sorted(members, key=lambda r: str(r["member"])):
        name = str(m["member"])
        fr_path = cidx_p / f"{name}.file_roots.json"
        if not fr_path.is_file():
            missing.append(name)
            continue
        try:
            fr_map = json.loads(fr_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError):
            mismatched.append(f"{name}(unreadable_json)")
            continue
        if not isinstance(fr_map, dict):
            mismatched.append(f"{name}(not_dict)")
            continue
        gen_rel = str(m.get("gen_dir") or "").strip()
        idx_path = (croot / gen_rel / "index.json") if gen_rel else (croot / name / "index.json")
        if not idx_path.is_file():
            mismatched.append(f"{name}(missing_index_json)")
            continue
        try:
            idx_meta = json.loads(idx_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError):
            mismatched.append(f"{name}(unreadable_index_json)")
            continue
        files = idx_meta.get("files") or []
        if not files:
            mismatched.append(f"{name}(empty_files)")
            continue
        roots: list[bytes] = []
        bad_entry = False
        for f in files:
            s_sha = str(f.get("sidecar_sha256") or "")
            hx = fr_map.get(s_sha)
            if not isinstance(hx, str) or len(hx) != 64:
                bad_entry = True
                break
            try:
                roots.append(bytes.fromhex(hx))
            except ValueError:
                bad_entry = True
                break
        if bad_entry or len(roots) != len(files):
            mismatched.append(f"{name}(incomplete_sidecar_roots)")
            continue
        want_root = str(m.get("blocks_merkle_root") or "").strip().lower()
        got_root = MerkleTree(roots).root.hex()
        if want_root and got_root != want_root:
            mismatched.append(f"{name}(root_mismatch)")
            continue

    if missing:
        shown = ", ".join(missing[:30])
        suffix = f" (+{len(missing) - 30} more)" if len(missing) > 30 else ""
        raise PreflightRefusal(
            f"REFUSED_CANON_FILE_ROOTS_MISSING: {len(missing)}/{len(members)} manifest member(s) missing "
            f"<member>.file_roots.json in {cidx_p}: {shown}{suffix}; pass --file-roots-from <DIR> "
            "(e.g. ~/work/canon_sealed_s1/file_roots) to copy them in and avoid rebuilding ~156 GiB of indexes at boot"
        )
    if mismatched:
        shown = ", ".join(mismatched[:30])
        suffix = f" (+{len(mismatched) - 30} more)" if len(mismatched) > 30 else ""
        raise PreflightRefusal(
            f"REFUSED_CANON_FILE_ROOTS_MISMATCH: {len(mismatched)}/{len(members)} manifest member(s) have "
            f"<member>.file_roots.json content in {cidx_p} that does not match the sealed manifest: {shown}{suffix}"
        )
    return {
        "cidx_cache_dir": str(cidx_p),
        "verified_members": len(members),
        "copied_from": str(Path(file_roots_from).resolve()) if file_roots_from is not None else None,
        "copied_count": copied,
    }


def write_preflight_handshake(
    *,
    out_path: Path,
    preflight_result: dict[str, Any],
    work_dir: Path,
) -> dict[str, Any]:
    """Mint a preflight handshake file proving production_launch.py preflight + confirmation ran (X3)."""
    work = Path(work_dir).resolve()
    pm_path = work / "production_manifest.json"
    existing_manifest_sha256 = _sha256_file(pm_path) if pm_path.is_file() else ""
    run_id = ""
    sro = preflight_result.get("signed_run_object")
    if isinstance(sro, dict) and sro.get("run_id"):
        run_id = str(sro["run_id"])
    elif pm_path.is_file():
        try:
            pm = json.loads(pm_path.read_text(encoding="utf-8"))
            run_id = str((pm.get("binding") or {}).get("run_id") or "")
        except (OSError, json.JSONDecodeError):
            pass
    token = secrets.token_hex(24)
    mode = str(preflight_result.get("mode") or "")
    topo = preflight_result.get("topology") if isinstance(preflight_result.get("topology"), dict) else {}
    hs_acc = int(topo["accum_rows"]) if "accum_rows" in topo and topo["accum_rows"] is not None else None
    hs_jv = str(preflight_result.get("journal_verify") or topo.get("journal_verify") or EXPECTED_JOURNAL_VERIFY)
    payload: dict[str, Any] = {
        "v": 1,
        "token": token,
        "action": mode,
        "work_dir": str(work),
        "shape": str(preflight_result.get("shape") or ""),
        "incarnations": str(preflight_result.get("incarnations") or ""),
        "accum_rows": hs_acc,
        "journal_verify": hs_jv,
        "corpus": str(preflight_result.get("corpus") or "looped"),
        "corpus_manifest_digest": preflight_result.get("corpus_manifest_digest"),
        "corpus_mix_digest": preflight_result.get("corpus_mix_digest"),
        "lr_schedule_digest": str(preflight_result.get("lr_schedule_digest") or ""),
        "schedule_digest_confirmed": bool(mode == "start" and preflight_result.get("lr_schedule_digest")),
        "measured_tok_s": preflight_result.get("measured_tok_s"),
        "acceptance_evidence": preflight_result.get("acceptance_evidence"),
        "existing_manifest_sha256": existing_manifest_sha256,
        "run_id": run_id,
        "issued_unix": time.time(),
    }
    payload["integrity_digest"] = _handshake_integrity_digest(payload)
    target = Path(out_path).resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(str(target), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(json.dumps(payload, sort_keys=True).encode("utf-8"))
            fh.flush()
            os.fsync(fh.fileno())
    except Exception:
        try:
            os.close(fd)
        except OSError:
            pass
        raise
    return payload


def verify_preflight_handshake(
    *,
    handshake_file: Path,
    token: str,
    work_dir: Path,
    action: str,
    shape: str,
    expected_lr_digest: str | None = None,
    expected_accum_rows: int | None = None,
    expected_journal_verify: str | None = None,
    max_age_s: float = 600.0,
) -> dict[str, Any]:
    """Verify the wrapper-provided preflight handshake against work_dir, action, shape, LR digest, and manifest (X3)."""
    hf = Path(handshake_file)
    if not hf.is_file():
        raise PreflightRefusal(f"REFUSED_INVALID_PRODUCTION_HANDSHAKE: handshake file missing: {hf}")
    try:
        payload = json.loads(hf.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise PreflightRefusal(f"REFUSED_INVALID_PRODUCTION_HANDSHAKE: unreadable handshake file: {exc}") from exc
    if not isinstance(payload, dict) or payload.get("v") != 1:
        raise PreflightRefusal("REFUSED_INVALID_PRODUCTION_HANDSHAKE: malformed handshake payload")
    stored_tok = str(payload.get("token") or "")
    if len(stored_tok) < 32 or not hmac.compare_digest(stored_tok, str(token or "")):
        raise PreflightRefusal("REFUSED_INVALID_PRODUCTION_HANDSHAKE: handshake token mismatch")
    stored_sig = str(payload.get("integrity_digest") or "")
    expected_sig = _handshake_integrity_digest(payload)
    if not stored_sig or not hmac.compare_digest(stored_sig, expected_sig):
        raise PreflightRefusal("REFUSED_INVALID_PRODUCTION_HANDSHAKE: handshake integrity digest mismatch")
    try:
        issued = float(payload["issued_unix"])
    except (KeyError, TypeError, ValueError) as exc:
        raise PreflightRefusal("REFUSED_INVALID_PRODUCTION_HANDSHAKE: missing issued_unix") from exc
    age = time.time() - issued
    if age < -30.0 or age > float(max_age_s):
        raise PreflightRefusal(f"REFUSED_INVALID_PRODUCTION_HANDSHAKE: handshake expired (age={age:.1f}s > {max_age_s}s)")
    work = Path(work_dir).resolve()
    if str(payload.get("action") or "") != str(action):
        raise PreflightRefusal(
            f"REFUSED_INVALID_PRODUCTION_HANDSHAKE: action mismatch ({payload.get('action')!r} != {action!r})"
        )
    if str(payload.get("work_dir") or "") != str(work):
        raise PreflightRefusal(
            f"REFUSED_INVALID_PRODUCTION_HANDSHAKE: work_dir mismatch ({payload.get('work_dir')!r} != {str(work)!r})"
        )
    if str(payload.get("shape") or "") != str(shape):
        raise PreflightRefusal(
            f"REFUSED_INVALID_PRODUCTION_HANDSHAKE: shape mismatch ({payload.get('shape')!r} != {shape!r})"
        )
    raw_hs_accum = payload.get("accum_rows")
    hs_accum_rows = int(raw_hs_accum) if raw_hs_accum is not None else None
    if expected_accum_rows is not None and hs_accum_rows is not None and hs_accum_rows != int(expected_accum_rows):
        raise PreflightRefusal(
            f"REFUSED_INVALID_PRODUCTION_HANDSHAKE: accum_rows mismatch ({hs_accum_rows} != {int(expected_accum_rows)})"
        )
    raw_hs_jv = payload.get("journal_verify")
    hs_jv = str(raw_hs_jv).strip().lower() if raw_hs_jv is not None and str(raw_hs_jv).strip() else None
    if expected_journal_verify is not None and str(expected_journal_verify).strip():
        exp_jv = resolve_journal_verify(expected_journal_verify)
        if hs_jv is not None and hs_jv != exp_jv:
            raise PreflightRefusal(
                f"REFUSED_INVALID_PRODUCTION_HANDSHAKE: journal_verify mismatch ({hs_jv!r} != {exp_jv!r})"
            )
    hs_lr = str(payload.get("lr_schedule_digest") or "").strip().lower()
    if action == "start":
        if not payload.get("schedule_digest_confirmed") or not hs_lr:
            raise PreflightRefusal(
                "REFUSED_INVALID_PRODUCTION_HANDSHAKE: start handshake missing confirmed LR schedule digest"
            )
    if expected_lr_digest is not None and str(expected_lr_digest).strip():
        if hs_lr != str(expected_lr_digest).strip().lower():
            raise PreflightRefusal(
                f"REFUSED_INVALID_PRODUCTION_HANDSHAKE: lr_schedule_digest mismatch ({hs_lr!r} != {expected_lr_digest!r})"
            )
    pm_path = work / "production_manifest.json"
    if pm_path.is_file():
        actual_pm_sha = _sha256_file(pm_path)
        expected_pm_sha = str(payload.get("existing_manifest_sha256") or "")
        if not expected_pm_sha or not hmac.compare_digest(expected_pm_sha, actual_pm_sha):
            raise PreflightRefusal(
                "REFUSED_INVALID_PRODUCTION_HANDSHAKE: production_manifest.json does not match preflight handshake"
            )
        try:
            pm = json.loads(pm_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise PreflightRefusal(
                f"REFUSED_INVALID_PRODUCTION_HANDSHAKE: unreadable production_manifest.json: {exc}"
            ) from exc
        pm_wd = str((pm.get("paths") or {}).get("work_dir") or "")
        if pm_wd and Path(pm_wd).resolve() != work:
            raise PreflightRefusal(
                f"REFUSED_INVALID_PRODUCTION_HANDSHAKE: manifest work_dir {pm_wd!r} != {str(work)!r}"
            )
        pm_rid = str((pm.get("binding") or {}).get("run_id") or "")
        hs_rid = str(payload.get("run_id") or "")
        if pm_rid and hs_rid and pm_rid != hs_rid:
            raise PreflightRefusal(
                f"REFUSED_INVALID_PRODUCTION_HANDSHAKE: manifest run_id {pm_rid!r} != handshake run_id {hs_rid!r}"
            )
    elif action == "restart" and str(payload.get("existing_manifest_sha256") or ""):
        raise PreflightRefusal(
            "REFUSED_INVALID_PRODUCTION_HANDSHAKE: production_manifest.json disappeared after preflight"
        )
    return {
        "ok": True,
        "action": action,
        "work_dir": str(work),
        "shape": shape,
        "accum_rows": hs_accum_rows,
        "journal_verify": hs_jv,
        "lr_schedule_digest": hs_lr,
        "measured_tok_s": payload.get("measured_tok_s"),
        "acceptance_evidence": payload.get("acceptance_evidence"),
        "integrity_digest": stored_sig,
    }


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            chunk = fh.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def parse_incarnations_spec(spec: str) -> tuple[int, ...]:
    """Parse ``1..200`` or comma-separated incarnation numbers into a sorted tuple."""
    raw = str(spec or "").strip()
    if not raw:
        return ()
    out: set[int] = set()
    for token in raw.split(","):
        tok = token.strip()
        if not tok:
            continue
        if ".." in tok:
            parts = tok.split("..", 1)
            if len(parts) != 2 or not parts[0].isdigit() or not parts[1].isdigit():
                raise PreflightRefusal(f"invalid incarnation range: {tok!r}")
            lo, hi = int(parts[0]), int(parts[1])
            if lo < 1 or hi < lo or hi > 10_000:
                raise PreflightRefusal(f"invalid incarnation bounds: {tok!r}")
            out.update(range(lo, hi + 1))
        else:
            if not tok.isdigit():
                raise PreflightRefusal(f"invalid incarnation value: {tok!r}")
            val = int(tok)
            if val < 1:
                raise PreflightRefusal(f"invalid incarnation value: {tok!r}")
            out.add(val)
    return tuple(sorted(out))


def _filesystem_type_for_path(path: Path, *, proc_mounts: Path = Path("/proc/mounts")) -> str | None:
    if not proc_mounts.is_file():
        return None
    resolved = str(Path(path).resolve())
    best_mp = ""
    best_fs: str | None = None
    try:
        for line in proc_mounts.read_text(encoding="utf-8", errors="replace").splitlines():
            parts = line.split()
            if len(parts) < 3:
                continue
            mp, fstype = parts[1], parts[2]
            if resolved == mp or resolved.startswith(mp.rstrip("/") + "/") or mp == "/":
                if len(mp) > len(best_mp):
                    best_mp = mp
                    best_fs = fstype
    except OSError:
        return None
    return best_fs


def check_durable_path(
    label: str,
    path: Path,
    *,
    proc_mounts: Path = Path("/proc/mounts"),
    allow_tmp_path: bool = False,
) -> dict[str, Any]:
    """Refuse ephemeral paths (/tmp, /dev/shm, tmpfs, ramfs)."""
    resolved = Path(path).resolve()
    raw_str = str(path)
    res_str = str(resolved)
    if not allow_tmp_path:
        for candidate in (raw_str, res_str):
            for bad in EPHEMERAL_PATH_PREFIXES:
                if candidate == bad or candidate.startswith(bad + "/"):
                    raise PreflightRefusal(
                        f"REFUSED_EPHEMERAL_PATH: {label}={path} (resolved {resolved}) is under ephemeral prefix {bad}"
                    )
    fstype = _filesystem_type_for_path(resolved, proc_mounts=proc_mounts)
    if fstype is not None and fstype.lower() in EPHEMERAL_FSTYPES:
        raise PreflightRefusal(
            f"REFUSED_EPHEMERAL_FS: {label}={resolved} resides on non-durable filesystem type {fstype!r}"
        )
    return {"label": label, "path": str(resolved), "fstype": fstype or "unknown"}


def check_work_dir_empty_for_start(work_dir: Path) -> None:
    """Refuse first production start if ``work_dir`` already exists and is non-empty.

    Production start NEVER runs ``rm -rf`` on an existing work directory; to resume an
    existing run use ``ops/launch/fine3/restart_production.sh``.
    """
    wdir = Path(work_dir).resolve()
    if wdir.exists():
        if not wdir.is_dir():
            raise PreflightRefusal(
                f"REFUSED_NONEMPTY_WORKDIR: work_dir={wdir} exists and is not a directory"
            )
        entries = list(wdir.iterdir())
        if entries:
            sample = [e.name for e in sorted(entries)[:5]]
            raise PreflightRefusal(
                f"REFUSED_NONEMPTY_WORKDIR: work_dir={wdir} is non-empty ({len(entries)} entries, e.g. {sample}); "
                "start_production.sh refuses to overwrite or delete an existing run. "
                "Use ops/launch/fine3/restart_production.sh to restart an existing run, or choose a fresh --work-dir."
            )


def check_swappiness(*, proc_swappiness: Path = Path("/proc/sys/vm/swappiness")) -> int:
    """Require Linux vm.swappiness == 1."""
    if not proc_swappiness.is_file():
        raise PreflightRefusal(
            f"REFUSED_SWAPPINESS: {proc_swappiness} not found (production launch requires Linux with vm.swappiness=1)"
        )
    raw = proc_swappiness.read_text(encoding="utf-8", errors="replace").strip()
    if raw != "1":
        raise PreflightRefusal(f"REFUSED_SWAPPINESS: vm.swappiness={raw!r}, required '1'")
    return 1


def check_ram_avail_gib(
    *,
    min_ram_avail_gib: float,
    proc_meminfo: Path = Path("/proc/meminfo"),
) -> float:
    """Require host MemAvailable >= min_ram_avail_gib."""
    if not proc_meminfo.is_file():
        raise PreflightRefusal(
            f"REFUSED_RAM_CHECK: {proc_meminfo} not found (cannot verify available RAM floor)"
        )
    avail_kib = None
    for line in proc_meminfo.read_text(encoding="utf-8", errors="replace").splitlines():
        if line.startswith("MemAvailable:"):
            parts = line.split()
            if len(parts) >= 2 and parts[1].isdigit():
                avail_kib = int(parts[1])
                break
    if avail_kib is None:
        raise PreflightRefusal(f"REFUSED_RAM_CHECK: MemAvailable missing in {proc_meminfo}")
    avail_gib = round(avail_kib / float(1024 * 1024), 2)
    if avail_gib < float(min_ram_avail_gib):
        raise PreflightRefusal(
            f"REFUSED_LOW_RAM: available RAM {avail_gib:.2f} GiB < floor {float(min_ram_avail_gib):.2f} GiB"
        )
    return avail_gib


def check_disk_free_gib(label: str, path: Path, *, min_free_gib: float) -> float:
    probe = Path(path).resolve()
    while not probe.exists() and probe.parent != probe:
        probe = probe.parent
    free_gib = round(shutil.disk_usage(probe).free / float(1 << 30), 2)
    if free_gib < float(min_free_gib):
        raise PreflightRefusal(
            f"REFUSED_LOW_DISK: {label} ({probe}) has {free_gib:.2f} GiB free < floor {float(min_free_gib):.2f} GiB"
        )
    return free_gib


def _device_id_for_path(path: Path) -> int:
    probe = Path(path).resolve()
    while not probe.exists() and probe.parent != probe:
        probe = probe.parent
    return int(os.stat(probe).st_dev)


def check_offhost_backup_mount(
    work_dir: Path,
    backup_dir: Path,
    *,
    proc_mounts: Path = Path("/proc/mounts"),
    mount_point: Path | None = None,
    allow_same_device: bool = False,
    allow_tmp_path: bool = False,
) -> dict[str, Any]:
    """Verify key backup path is durable and on a distinct mounted device from work_dir (off-host/NAS)."""
    info = check_durable_path(
        "key_backup_dir", backup_dir, proc_mounts=proc_mounts, allow_tmp_path=allow_tmp_path
    )
    w_dev = _device_id_for_path(work_dir)
    b_dev = _device_id_for_path(backup_dir)
    if not allow_same_device:
        if w_dev == b_dev:
            raise PreflightRefusal(
                f"REFUSED_KEY_BACKUP_SAME_DEVICE: key_backup_dir={backup_dir} shares st_dev={b_dev} with "
                f"work_dir={work_dir}; place seed backup on an off-host mount (e.g. /mnt/nas/fine3_run/keys_backup)"
            )
        if mount_point is not None:
            mp = Path(mount_point).resolve()
            if not mp.is_dir() or not os.path.ismount(mp):
                raise PreflightRefusal(
                    f"REFUSED_KEY_BACKUP_UNMOUNTED: expected mount point {mp} is not mounted"
                )
            mp_dev = int(os.stat(mp).st_dev)
            if b_dev != mp_dev:
                raise PreflightRefusal(
                    f"REFUSED_KEY_BACKUP_WRONG_MOUNT: key_backup_dir={backup_dir} st_dev={b_dev} != mount {mp} st_dev={mp_dev}"
                )
    info["distinct_device"] = (w_dev != b_dev)
    info["work_dev"] = w_dev
    info["backup_dev"] = b_dev
    return info


def _collect_additional_secret_files(work_dir: Path | None, keys_dir: Path) -> list[tuple[str, Path]]:
    """Collect extra runtime seeds/keys needed to survive total spark-0 loss."""
    extras: list[tuple[str, Path]] = []
    if keys_dir.is_dir():
        for child in sorted(keys_dir.iterdir()):
            if child.is_file() and child.name.endswith(".seed") and child.name not in REQUIRED_SEED_FILES:
                extras.append((child.name, child))
    if work_dir is not None:
        wdir = Path(work_dir).resolve()
        # Note: nas.key is an ephemeral per-boot local Unix-socket secret regenerated by
        # launch_common.py relays on every startup, so it is intentionally NOT treated as
        # a static ceremony secret.
        thk = wdir / "trunk_home_keys"
        if thk.is_dir():
            for child in sorted(thk.iterdir()):
                if child.is_file() and child.name.endswith(".key") and child.stat().st_size > 0:
                    extras.append((f"trunk_home_keys/{child.name}", child))
        # F12: Back up canon TLS key/cert (cert hash is pinned in the signed RunObject, so losing
        # work_dir/tls/ would make the canon server unrecoverable for that run).
        tls_dir = wdir / "tls"
        if tls_dir.is_dir():
            for child in sorted(tls_dir.iterdir()):
                if child.is_file() and child.suffix in (".key", ".crt", ".pem") and child.stat().st_size > 0:
                    extras.append((f"tls/{child.name}", child))
    return extras


def namespace_nas_path(base_dir: Path, run_id: str) -> Path:
    """Namespace a NAS path by ``run_id`` idempotently (no double-nesting)."""
    rid = str(run_id).strip()
    if not rid or "/" in rid or "\\" in rid or rid in (".", ".."):
        raise PreflightRefusal(f"REFUSED_INVALID_RUN_ID: invalid run_id {run_id!r} for NAS namespacing")
    p = Path(base_dir)
    if rid in p.parts:
        return p
    return p / rid


def _resolve_run_identity(work_dir: Path | None, run_dir: Path | None) -> dict[str, str]:
    """Read ``run_id`` and ``run_genesis_id`` from signed run-object, prep_info, or cluster_info."""
    candidates: list[Path] = []
    if run_dir is not None:
        candidates.append(Path(run_dir) / "run-object.cbor")
    if work_dir is not None:
        candidates.append(Path(work_dir) / "run" / "run-object.cbor")
    from mesh.control import production_policy as _PP

    for ro_path in candidates:
        if ro_path.is_file():
            try:
                ro = _PP.verify_and_enforce_run_object_file(
                    ro_path, where="production_launch:resolve_run_identity", as_system_exit=False
                )
                return {
                    "run_id": str(ro["run_id"]),
                    "run_genesis_id": str(ro["run_genesis_id"]),
                }
            except Exception:
                pass
    if work_dir is not None:
        for fname in ("prep_info.json", "cluster_info.json"):
            fp = Path(work_dir) / fname
            if fp.is_file():
                try:
                    data = json.loads(fp.read_text(encoding="utf-8"))
                    binding = data.get("binding") if isinstance(data.get("binding"), dict) else data
                    rid = str(binding.get("run_id") or "").strip()
                    rgid = str(binding.get("run_genesis_id") or "").strip()
                    if rid:
                        return {"run_id": rid, "run_genesis_id": rgid}
                except (OSError, json.JSONDecodeError):
                    pass
    return {}


def _write_backup_file(src: Path, dst: Path) -> dict[str, Any]:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.parent / f".{dst.name}.{os.getpid()}.tmp"
    raw = src.read_bytes()
    with open(tmp, "wb") as fh:
        fh.write(raw)
        fh.flush()
        os.fsync(fh.fileno())
    try:
        os.chmod(tmp, 0o600)
    except OSError:
        pass
    os.replace(tmp, dst)
    return {"sha256": hashlib.sha256(raw).hexdigest(), "size": len(raw)}


def sync_and_verify_key_backup(
    *,
    keys_dir: Path,
    backup_dir: Path,
    run_dir: Path | None = None,
    work_dir: Path | None = None,
    lr_schedule_json: Path | None = None,
    proc_mounts: Path = Path("/proc/mounts"),
    mount_point: Path | None = None,
    allow_same_device: bool = False,
    allow_tmp_path: bool = False,
) -> dict[str, Any]:
    """Copy required ceremony seeds, runtime seeds/keys, continuity cert, and LR schedule JSON off-host and verify SHA-256."""
    kdir = Path(keys_dir).resolve()
    bdir = Path(backup_dir).resolve()
    if work_dir is not None:
        check_offhost_backup_mount(
            work_dir,
            bdir,
            proc_mounts=proc_mounts,
            mount_point=mount_point,
            allow_same_device=allow_same_device,
            allow_tmp_path=allow_tmp_path,
        )
    else:
        check_durable_path("key_backup_dir", bdir, proc_mounts=proc_mounts, allow_tmp_path=allow_tmp_path)

    run_ident = _resolve_run_identity(work_dir, run_dir)
    local_root_seed = kdir / "root.seed"
    if not local_root_seed.is_file() or local_root_seed.stat().st_size == 0:
        raise PreflightRefusal(f"REFUSED_KEY_MISSING: local seed missing or empty: {local_root_seed}")
    local_root_sha = _sha256_file(local_root_seed)

    # F4: NEVER overwrite an existing different run's key vault seeds!
    existing_manifest_path = bdir / "key_backup_manifest.json"
    if existing_manifest_path.is_file():
        try:
            existing_m = json.loads(existing_manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            existing_m = {}
        existing_rid = str(existing_m.get("run_id") or "").strip()
        existing_rgid = str(existing_m.get("run_genesis_id") or "").strip()
        if existing_rid and run_ident.get("run_id") and existing_rid != run_ident["run_id"]:
            raise PreflightRefusal(
                f"REFUSED_DIFFERENT_RUN_KEY_BACKUP: {bdir} belongs to run_id={existing_rid}, "
                f"refusing to overwrite with run_id={run_ident['run_id']}"
            )
        if existing_rgid and run_ident.get("run_genesis_id") and existing_rgid != run_ident["run_genesis_id"]:
            raise PreflightRefusal(
                f"REFUSED_DIFFERENT_RUN_KEY_BACKUP: {bdir} belongs to run_genesis_id={existing_rgid}, "
                f"refusing to overwrite with run_genesis_id={run_ident['run_genesis_id']}"
            )
    existing_root_seed = bdir / "root.seed"
    if existing_root_seed.is_file() and _sha256_file(existing_root_seed) != local_root_sha:
        raise PreflightRefusal(
            f"REFUSED_DIFFERENT_RUN_KEY_BACKUP: {existing_root_seed} already contains a different run's root.seed; "
            "namespace --key-backup-dir by run_id"
        )

    bdir.mkdir(parents=True, exist_ok=True)
    try:
        os.chmod(bdir, 0o700)
    except OSError:
        pass
    records: dict[str, dict[str, Any]] = {}

    for fname in REQUIRED_SEED_FILES:
        src = kdir / fname
        if not src.is_file() or src.stat().st_size == 0:
            raise PreflightRefusal(f"REFUSED_KEY_MISSING: local seed missing or empty: {src}")
        records[fname] = _write_backup_file(src, bdir / fname)

    for relname, src in _collect_additional_secret_files(work_dir, kdir):
        records[relname] = _write_backup_file(src, bdir / relname)

    if run_dir is not None:
        rdir = Path(run_dir).resolve()
        for cname in REQUIRED_CONTINUITY_FILES:
            src = rdir / cname
            if src.is_file() and src.stat().st_size > 0:
                records[cname] = _write_backup_file(src, bdir / cname)

    # P3: Back up the explicit LR schedule JSON to the NAS key vault AND persist a canonical copy in work_dir
    # so total spark-0 loss can restart with the exact signed schedule without manual recreation.
    lr_src: Path | None = None
    if lr_schedule_json is not None:
        lr_p = Path(lr_schedule_json).resolve()
        if not lr_p.is_file() or lr_p.stat().st_size == 0:
            raise PreflightRefusal(f"REFUSED_LR_SCHEDULE_MISSING: schedule file missing or empty: {lr_p}")
        lr_src = lr_p
    elif work_dir is not None and (Path(work_dir).resolve() / "lr_schedule.json").is_file():
        lr_src = Path(work_dir).resolve() / "lr_schedule.json"
    if lr_src is not None:
        records["lr_schedule.json"] = _write_backup_file(lr_src, bdir / "lr_schedule.json")
        if work_dir is not None:
            w_lr = Path(work_dir).resolve() / "lr_schedule.json"
            if w_lr != lr_src:
                _write_backup_file(lr_src, w_lr)

    manifest = {
        "v": 2,
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "run_id": run_ident.get("run_id", ""),
        "run_genesis_id": run_ident.get("run_genesis_id", ""),
        "source_keys_dir": str(kdir),
        "backup_dir": str(bdir),
        "security_note": (
            "On CIFS/SMB mounts chmod 0600 may not be enforced by the server; protect this directory "
            "via share ACLs or mirror an encrypted archive to an offline vault (owner decision)."
        ),
        "files": records,
    }
    mpath = bdir / "key_backup_manifest.json"
    tmp_m = bdir / f".key_backup_manifest.{os.getpid()}.tmp"
    with open(tmp_m, "wb") as fh:
        fh.write(json.dumps(manifest, indent=2, sort_keys=True).encode("utf-8"))
        fh.flush()
        os.fsync(fh.fileno())
    try:
        os.chmod(tmp_m, 0o600)
    except OSError:
        pass
    os.replace(tmp_m, mpath)

    return verify_key_backup(
        keys_dir=kdir,
        backup_dir=bdir,
        run_dir=run_dir,
        work_dir=work_dir,
        lr_schedule_json=lr_src,
        proc_mounts=proc_mounts,
        mount_point=mount_point,
        allow_same_device=allow_same_device,
        allow_tmp_path=allow_tmp_path,
    )


def verify_key_backup(
    *,
    keys_dir: Path,
    backup_dir: Path,
    run_dir: Path | None = None,
    work_dir: Path | None = None,
    lr_schedule_json: Path | None = None,
    proc_mounts: Path = Path("/proc/mounts"),
    mount_point: Path | None = None,
    allow_same_device: bool = False,
    allow_tmp_path: bool = False,
) -> dict[str, Any]:
    """Verify off-host copies of ceremony & runtime seeds match local files by SHA-256."""
    kdir = Path(keys_dir).resolve()
    bdir = Path(backup_dir).resolve()
    if work_dir is not None:
        check_offhost_backup_mount(
            work_dir,
            bdir,
            proc_mounts=proc_mounts,
            mount_point=mount_point,
            allow_same_device=allow_same_device,
            allow_tmp_path=allow_tmp_path,
        )
    else:
        check_durable_path("key_backup_dir", bdir, proc_mounts=proc_mounts, allow_tmp_path=allow_tmp_path)

    if not bdir.is_dir():
        raise PreflightRefusal(f"REFUSED_KEY_BACKUP_MISSING: off-host backup directory does not exist: {bdir}")

    verified: dict[str, str] = {}
    for fname in REQUIRED_SEED_FILES:
        bfile = bdir / fname
        if not bfile.is_file() or bfile.stat().st_size == 0:
            raise PreflightRefusal(f"REFUSED_KEY_BACKUP_MISSING: missing off-host seed backup {bfile}")
        b_sha = _sha256_file(bfile)
        lfile = kdir / fname
        if lfile.is_file():
            l_sha = _sha256_file(lfile)
            if l_sha != b_sha:
                raise PreflightRefusal(
                    f"REFUSED_KEY_BACKUP_MISMATCH: {fname} local sha256={l_sha[:16]} != backup sha256={b_sha[:16]}"
                )
        verified[fname] = b_sha

    for relname, lfile in _collect_additional_secret_files(work_dir, kdir):
        bfile = bdir / relname
        if not bfile.is_file() or bfile.stat().st_size == 0:
            raise PreflightRefusal(f"REFUSED_KEY_BACKUP_MISSING: missing off-host runtime key backup {bfile}")
        l_sha = _sha256_file(lfile)
        b_sha = _sha256_file(bfile)
        if l_sha != b_sha:
            raise PreflightRefusal(
                f"REFUSED_KEY_BACKUP_MISMATCH: {relname} local sha256={l_sha[:16]} != backup sha256={b_sha[:16]}"
            )
        verified[relname] = b_sha

    if run_dir is not None:
        rdir = Path(run_dir).resolve()
        for cname in REQUIRED_CONTINUITY_FILES:
            lfile = rdir / cname
            bfile = bdir / cname
            if lfile.is_file():
                if not bfile.is_file():
                    raise PreflightRefusal(f"REFUSED_KEY_BACKUP_MISSING: missing off-host continuity cert {bfile}")
                if _sha256_file(lfile) != _sha256_file(bfile):
                    raise PreflightRefusal(f"REFUSED_KEY_BACKUP_MISMATCH: {cname} differs from off-host backup")
                verified[cname] = _sha256_file(bfile)

    if lr_schedule_json is not None:
        lfile = Path(lr_schedule_json).resolve()
        if not lfile.is_file() or lfile.stat().st_size == 0:
            raise PreflightRefusal(f"REFUSED_LR_SCHEDULE_MISSING: schedule file missing or empty: {lfile}")
        bfile = bdir / "lr_schedule.json"
        if not bfile.is_file() or bfile.stat().st_size == 0:
            raise PreflightRefusal(f"REFUSED_KEY_BACKUP_MISSING: missing off-host LR schedule backup {bfile}")
        l_sha = _sha256_file(lfile)
        b_sha = _sha256_file(bfile)
        if l_sha != b_sha:
            raise PreflightRefusal(
                f"REFUSED_KEY_BACKUP_MISMATCH: lr_schedule.json local sha256={l_sha[:16]} != backup sha256={b_sha[:16]}"
            )
        verified["lr_schedule.json"] = b_sha

    mpath = bdir / "key_backup_manifest.json"
    if mpath.is_file():
        manifest = json.loads(mpath.read_text(encoding="utf-8"))
        mfiles = manifest.get("files") or {}
        for fname, sha in verified.items():
            if fname in mfiles and mfiles[fname].get("sha256") != sha:
                raise PreflightRefusal(
                    f"REFUSED_KEY_BACKUP_MANIFEST_MISMATCH: {fname} backup digest disagrees with key_backup_manifest.json"
                )

    return {"backup_dir": str(bdir), "verified_files": verified}


def check_remote_host(
    ssh_host: str,
    *,
    remote_work_dir: str,
    min_free_gib: float,
    min_ram_avail_gib: float,
    require_empty_work_dir: bool = False,
) -> dict[str, Any]:
    """Verify vm.swappiness=1, durable path, disk floor, RAM floor, and optional empty work_dir on remote host."""
    py_code = (
        'import json, pathlib, shutil, sys\n'
        'sw = pathlib.Path("/proc/sys/vm/swappiness").read_text().strip()\n'
        'avail_kib = None\n'
        'for line in pathlib.Path("/proc/meminfo").read_text().splitlines():\n'
        '    if line.startswith("MemAvailable:"):\n'
        '        avail_kib = int(line.split()[1]); break\n'
        'wd = pathlib.Path(sys.argv[1]).resolve()\n'
        'orig = str(wd)\n'
        'wd_nonempty = wd.exists() and (not wd.is_dir() or any(wd.iterdir()))\n'
        'probe = wd\n'
        'while not probe.exists() and probe.parent != probe:\n'
        '    probe = probe.parent\n'
        'free_gib = round(shutil.disk_usage(probe).free / float(1 << 30), 2)\n'
        'avail_gib = round((avail_kib or 0) / float(1024 * 1024), 2)\n'
        'print(json.dumps({"swappiness": sw, "free_gib": free_gib, "avail_ram_gib": avail_gib, "resolved": orig, "work_dir_nonempty": wd_nonempty}))\n'
    )
    script = f"python3 -c {shlex.quote(py_code)} {shlex.quote(str(remote_work_dir))}"
    try:
        res = subprocess.run(
            ["ssh", "-o", "ConnectTimeout=10", "-o", "BatchMode=yes", ssh_host, script],
            capture_output=True,
            text=True,
            timeout=20,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise PreflightRefusal(f"REFUSED_REMOTE_HOST: cannot reach {ssh_host}: {exc}") from exc
    if res.returncode != 0:
        raise PreflightRefusal(f"REFUSED_REMOTE_HOST: preflight failed on {ssh_host}: {res.stderr.strip()}")
    info = json.loads(res.stdout.strip())
    if info["swappiness"] != "1":
        raise PreflightRefusal(f"REFUSED_SWAPPINESS: {ssh_host} vm.swappiness={info['swappiness']!r}, required '1'")
    for bad in EPHEMERAL_PATH_PREFIXES:
        if info["resolved"] == bad or info["resolved"].startswith(bad + "/"):
            raise PreflightRefusal(f"REFUSED_EPHEMERAL_PATH: {ssh_host} work_dir={info['resolved']} under {bad}")
    if require_empty_work_dir and info.get("work_dir_nonempty"):
        raise PreflightRefusal(
            f"REFUSED_NONEMPTY_WORKDIR: remote host {ssh_host} already has non-empty work_dir={info['resolved']}; "
            "use restart_production.sh to resume an existing run"
        )
    if float(info["free_gib"]) < float(min_free_gib):
        raise PreflightRefusal(
            f"REFUSED_LOW_DISK: {ssh_host} has {info['free_gib']} GiB free < floor {min_free_gib} GiB"
        )
    if float(info["avail_ram_gib"]) < float(min_ram_avail_gib):
        raise PreflightRefusal(
            f"REFUSED_LOW_RAM: {ssh_host} has {info['avail_ram_gib']} GiB RAM < floor {min_ram_avail_gib} GiB"
        )
    return info


def load_explicit_lr_schedule(lr_schedule_json: Path) -> tuple[dict[str, Any], str]:
    """Load and validate an explicit production LR schedule JSON file and return ``(cfg, sha256_hex)``."""
    p = Path(lr_schedule_json)
    if not p.is_file():
        raise PreflightRefusal(f"REFUSED_LR_SCHEDULE_MISSING: schedule file not found: {p}")
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise PreflightRefusal(f"REFUSED_LR_SCHEDULE_INVALID: cannot parse {p}: {exc}") from exc
    try:
        cfg = NLS.validate_config(NLS.strip_template_comments(raw))
    except Exception as exc:
        raise PreflightRefusal(f"REFUSED_LR_SCHEDULE_INVALID: {p} failed validation: {exc}") from exc
    if NLS.is_unscaled_lambda_placeholder(cfg):
        raise PreflightRefusal(
            f"REFUSED_LR_SCHEDULE_PLACEHOLDER: {p} matches the unscaled 900B lambda placeholder"
        )
    if not NLS.is_fine3_production_schedule(cfg):
        raise PreflightRefusal(
            f"REFUSED_LR_SCHEDULE: {p} is not a valid fine-3 WSD + 1-sqrt production schedule: {cfg!r}"
        )
    return cfg, NLS.schedule_digest(cfg)


def format_schedule_summary(cfg: dict[str, Any], digest: str) -> dict[str, Any]:
    """Build a human- and machine-readable summary of a validated fine-3 LR schedule."""
    params = NLS.to_runtime_params(cfg)
    boundaries = list(params["ladder_boundaries"])
    total_tokens = int(params["anneal_end_tokens"])
    stage_boundaries: dict[str, int] = {"end_tokens": total_tokens}
    if len(boundaries) >= 1:
        stage_boundaries["S2_start_tokens"] = int(boundaries[0])
    if len(boundaries) >= 2:
        stage_boundaries["S3a_start_tokens"] = int(boundaries[1])
    if len(boundaries) >= 3:
        stage_boundaries["S3b_start_tokens"] = int(boundaries[2])
    return {
        "peak_lr": float(params["peak_lr"]),
        "warmup_tokens": int(params["warmup_tokens"]),
        "total_tokens": total_tokens,
        "stage_boundaries": stage_boundaries,
        "rung_lrs": list(cfg.get("rung_lrs") or []),
        "anneal_shape": str(params["anneal_shape"]),
        "anneal_min_ratio": float(params["anneal_min_ratio"]),
        "schedule_digest": str(digest),
    }


def _git_is_ancestor(ancestor: str, descendant: str, repo_root: Path) -> bool:
    if not ancestor or not descendant:
        return False
    try:
        r_obj = subprocess.run(
            ["git", "cat-file", "-e", f"{ancestor}^{{commit}}"],
            cwd=str(repo_root),
            capture_output=True,
            timeout=10,
        )
        if r_obj.returncode != 0:
            return False
        r_anc = subprocess.run(
            ["git", "merge-base", "--is-ancestor", ancestor, descendant],
            cwd=str(repo_root),
            capture_output=True,
            timeout=10,
        )
        return r_anc.returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


def verify_acceptance_evidence(
    evidence_path: Path,
    *,
    shape: str,
    microbatch_rows: int,
    accum_rows: int,
    measured_tok_s: float | None = None,
    corpus: str | None = None,
    canon_spec: Mapping[str, Any] | None = None,
    repo_root: Path = REPO_ROOT,
) -> dict[str, Any]:
    """Verify an acceptance_report.json file binds shape, commit lineage, microbatch_rows, accum_rows, and median tok/s."""
    p = Path(evidence_path)
    if not p.is_file():
        raise PreflightRefusal(f"REFUSED_ACCEPTANCE_EVIDENCE_MISSING: acceptance evidence file not found: {p}")
    try:
        ev = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise PreflightRefusal(f"REFUSED_ACCEPTANCE_EVIDENCE_INVALID: cannot parse {p}: {exc}") from exc
    if not isinstance(ev, dict):
        raise PreflightRefusal(f"REFUSED_ACCEPTANCE_EVIDENCE_INVALID: {p} is not a JSON object")
    if ev.get("passed") is not True:
        raise PreflightRefusal(
            f"REFUSED_ACCEPTANCE_EVIDENCE: {p} did not pass acceptance (passed={ev.get('passed')!r})"
        )

    ev_shape = str(ev.get("shape") or "").strip()
    if ev_shape != str(shape):
        raise PreflightRefusal(
            f"REFUSED_ACCEPTANCE_EVIDENCE_MISMATCH: evidence shape={ev_shape!r} != launch shape={shape!r}"
        )

    if ev.get("microbatch_rows") is None or ev.get("accum_rows") is None:
        raise PreflightRefusal(
            f"REFUSED_ACCEPTANCE_EVIDENCE_INVALID: {p} missing microbatch_rows or accum_rows"
        )
    try:
        ev_mb = int(ev["microbatch_rows"])
        ev_acc = int(ev["accum_rows"])
    except (TypeError, ValueError) as exc:
        raise PreflightRefusal(f"REFUSED_ACCEPTANCE_EVIDENCE_INVALID: invalid row counts in {p}: {exc}") from exc
    if ev_mb != int(microbatch_rows):
        raise PreflightRefusal(
            f"REFUSED_ACCEPTANCE_EVIDENCE_MISMATCH: evidence microbatch_rows={ev_mb} != launch microbatch_rows={int(microbatch_rows)}"
        )
    if ev_acc != int(accum_rows):
        raise PreflightRefusal(
            f"REFUSED_ACCEPTANCE_EVIDENCE_MISMATCH: evidence accum_rows={ev_acc} != launch accum_rows={int(accum_rows)}"
        )

    try:
        ev_seq_len = int(ev.get("seq_len") or 4096)
        ev_tpu = int(ev.get("tokens_per_update", 0) or 0)
    except (TypeError, ValueError) as exc:
        raise PreflightRefusal(f"REFUSED_ACCEPTANCE_EVIDENCE_INVALID: invalid tokens_per_update/seq_len in {p}: {exc}") from exc
    expected_rows = int(microbatch_rows) * int(accum_rows)
    expected_tpu = expected_rows * ev_seq_len
    if ev_seq_len <= 0 or ev_tpu <= (expected_rows - 1) * ev_seq_len or ev_tpu > expected_tpu:
        raise PreflightRefusal(
            f"REFUSED_ACCEPTANCE_EVIDENCE_INVALID: tokens_per_update={ev_tpu} inconsistent with "
            f"microbatch_rows({ev_mb}) * accum_rows({ev_acc}) * seq_len({ev_seq_len}) = {expected_tpu}"
        )

    # Require equality with values observed directly in the learners' NATIVE_TRAIN_STEP logs.
    obs_logs = ev.get("observed_from_logs")
    if not isinstance(obs_logs, dict):
        raise PreflightRefusal(
            f"REFUSED_ACCEPTANCE_EVIDENCE_INVALID: {p} missing observed_from_logs "
            "(regenerate acceptance_report.json with current verify_acceptance.py)"
        )
    try:
        logs_mb = int(obs_logs["microbatch_rows"])
        logs_acc = int(obs_logs["accum_rows"])
        logs_rows = int(obs_logs["rows_per_update"])
        logs_tpu = int(obs_logs["tokens_per_update"])
    except (KeyError, TypeError, ValueError) as exc:
        raise PreflightRefusal(
            f"REFUSED_ACCEPTANCE_EVIDENCE_INVALID: incomplete observed_from_logs in {p}: {exc}"
        ) from exc
    if logs_mb != int(microbatch_rows) or logs_acc != int(accum_rows) or logs_rows != expected_rows:
        raise PreflightRefusal(
            f"REFUSED_ACCEPTANCE_EVIDENCE_MISMATCH: observed_from_logs "
            f"(mb={logs_mb}, accum={logs_acc}, rows={logs_rows}) != launch "
            f"(mb={int(microbatch_rows)}, accum={int(accum_rows)}, rows={expected_rows})"
        )
    if logs_tpu <= (expected_rows - 1) * ev_seq_len or logs_tpu > expected_tpu:
        raise PreflightRefusal(
            f"REFUSED_ACCEPTANCE_EVIDENCE_MISMATCH: observed_from_logs tokens_per_update={logs_tpu} "
            f"inconsistent with {expected_rows} rows * seq_len {ev_seq_len} (expected <= {expected_tpu})"
        )

    # Require equality with values recorded in the acceptance run's signed RunObject.
    obs_ro = ev.get("observed_from_run_object")
    if not isinstance(obs_ro, dict) or obs_ro.get("present") is not True:
        raise PreflightRefusal(
            f"REFUSED_ACCEPTANCE_EVIDENCE_INVALID: {p} missing observed_from_run_object with present=True"
        )
    try:
        ro_mb = int(obs_ro["microbatch_rows"])
        ro_acc = int(obs_ro["accum_rows"])
        ro_tpu = int(obs_ro["tokens_per_update"])
    except (KeyError, TypeError, ValueError) as exc:
        raise PreflightRefusal(
            f"REFUSED_ACCEPTANCE_EVIDENCE_INVALID: incomplete observed_from_run_object in {p}: {exc}"
        ) from exc
    ro_shape = str(obs_ro.get("shape") or "").strip()
    if ro_shape and ro_shape != str(shape):
        raise PreflightRefusal(
            f"REFUSED_ACCEPTANCE_EVIDENCE_MISMATCH: observed_from_run_object shape={ro_shape!r} != launch shape={shape!r}"
        )
    if ro_mb != int(microbatch_rows) or ro_acc != int(accum_rows) or ro_tpu != expected_tpu:
        raise PreflightRefusal(
            f"REFUSED_ACCEPTANCE_EVIDENCE_MISMATCH: observed_from_run_object "
            f"(mb={ro_mb}, accum={ro_acc}, tpu={ro_tpu}) != launch "
            f"(mb={int(microbatch_rows)}, accum={int(accum_rows)}, tpu={expected_tpu})"
        )

    ev_commit = str(ev.get("git_commit") or "").strip()
    if len(ev_commit) < 7:
        raise PreflightRefusal(f"REFUSED_ACCEPTANCE_EVIDENCE_COMMIT: {p} missing git_commit")
    head_commit = _git_info(repo_root).get("commit", "")
    if not head_commit:
        raise PreflightRefusal(f"REFUSED_ACCEPTANCE_EVIDENCE_COMMIT: cannot determine git HEAD in {repo_root}")
    if ev_commit != head_commit and not _git_is_ancestor(ev_commit, head_commit, repo_root):
        raise PreflightRefusal(
            f"REFUSED_ACCEPTANCE_EVIDENCE_COMMIT: evidence git_commit={ev_commit!r} is not in HEAD lineage ({head_commit!r})"
        )

    tp = ev.get("main_train_throughput")
    if not isinstance(tp, dict):
        raise PreflightRefusal(f"REFUSED_ACCEPTANCE_EVIDENCE_INVALID: {p} missing main_train_throughput")
    try:
        s0_med = float(tp["spark0_median_tok_s"])
        s1_med = float(tp["spark1_median_tok_s"])
        fleet_med = float(tp["fleet_median_tok_s"])
    except (KeyError, TypeError, ValueError) as exc:
        raise PreflightRefusal(
            f"REFUSED_ACCEPTANCE_EVIDENCE_INVALID: incomplete main_train_throughput in {p}: {exc}"
        ) from exc
    for label, val in (("spark0_median_tok_s", s0_med), ("spark1_median_tok_s", s1_med), ("fleet_median_tok_s", fleet_med)):
        if not (val > 0.0) or val != val or val == float("inf"):
            raise PreflightRefusal(f"REFUSED_ACCEPTANCE_EVIDENCE_INVALID: {label}={val!r} must be finite > 0")
    if abs((s0_med + s1_med) - fleet_med) > 0.01 * max(1.0, fleet_med):
        raise PreflightRefusal(
            f"REFUSED_ACCEPTANCE_EVIDENCE_INVALID: fleet_median_tok_s={fleet_med} != "
            f"spark0_median_tok_s({s0_med}) + spark1_median_tok_s({s1_med})"
        )
    if measured_tok_s is not None:
        mtok = float(measured_tok_s)
        if abs(fleet_med - mtok) > 0.01 * max(1.0, fleet_med):
            raise PreflightRefusal(
                f"REFUSED_MEASURED_TOK_S_MISMATCH: --measured-tok-s {mtok} disagrees with "
                f"acceptance evidence {p} fleet_median_tok_s={fleet_med}"
            )

    ev_corpus_kind = str(ev.get("corpus_kind") or "").strip().lower() or None
    logs_corpus_kind = str(obs_logs.get("corpus_kind") or "").strip().lower() or None
    ro_corpus_kind = str(obs_ro.get("corpus_kind") or "").strip().lower() or None
    cr = ev.get("canon_runtime") if isinstance(ev.get("canon_runtime"), dict) else None

    ev_content_digest = (
        str(ev.get("canon_manifest_content_digest") or "").strip()
        or str(obs_ro.get("canon_manifest_content_digest") or "").strip()
        or (str(cr.get("manifest_content_digest") or "").strip() if cr else "")
        or None
    )
    ev_merkle_root = (
        str(ev.get("canon_manifest_merkle_root") or "").strip()
        or str(obs_ro.get("canon_manifest_merkle_root") or "").strip()
        or (str(cr.get("manifest_merkle_root") or "").strip() if cr else "")
        or None
    )
    ev_mix_digest = (
        str(ev.get("canon_mix_digest") or "").strip()
        or str(obs_ro.get("canon_mix_digest") or "").strip()
        or (str(cr.get("mix_digest") or "").strip() if cr else "")
        or None
    )
    if str(corpus or "").strip().lower() == "canon":
        if (
            ev_corpus_kind != "canon"
            or logs_corpus_kind != "canon"
            or ro_corpus_kind != "canon"
            or not isinstance(cr, dict)
            or cr.get("passed") is not True
        ):
            raise PreflightRefusal(
                f"REFUSED_ACCEPTANCE_EVIDENCE_CORPUS_MISMATCH: canon production start requires passing canon "
                f"acceptance evidence (top corpus_kind={ev_corpus_kind!r}, logs={logs_corpus_kind!r}, "
                f"run_object={ro_corpus_kind!r}, canon_runtime.passed={cr.get('passed') if isinstance(cr, dict) else None!r}); "
                "a looped-slice report cannot qualify a canon start"
            )
        if canon_spec is not None:
            want_cd = str(canon_spec.get("manifest_content_digest") or "").strip()
            want_mr = str(canon_spec.get("manifest_merkle_root") or "").strip()
            want_mix = str(canon_spec.get("mix_content_digest") or "").strip()
            if not ev_content_digest or (want_cd and ev_content_digest != want_cd):
                raise PreflightRefusal(
                    f"REFUSED_ACCEPTANCE_EVIDENCE_CORPUS_MISMATCH: evidence canon_manifest_content_digest="
                    f"{ev_content_digest!r} != launch manifest content digest {want_cd!r}"
                )
            if not ev_merkle_root or (want_mr and ev_merkle_root != want_mr):
                raise PreflightRefusal(
                    f"REFUSED_ACCEPTANCE_EVIDENCE_CORPUS_MISMATCH: evidence canon_manifest_merkle_root="
                    f"{ev_merkle_root!r} != launch manifest merkle root {want_mr!r}"
                )
            if not ev_mix_digest or (want_mix and ev_mix_digest != want_mix):
                raise PreflightRefusal(
                    f"REFUSED_ACCEPTANCE_EVIDENCE_CORPUS_MISMATCH: evidence canon_mix_digest="
                    f"{ev_mix_digest!r} != launch mix content digest {want_mix!r}"
                )

    return {
        "path": str(p.resolve()),
        "sha256": _sha256_file(p),
        "shape": ev_shape,
        "git_commit": ev_commit,
        "head_commit": head_commit,
        "microbatch_rows": ev_mb,
        "accum_rows": ev_acc,
        "tokens_per_update": ev_tpu,
        "spark0_median_tok_s": s0_med,
        "spark1_median_tok_s": s1_med,
        "fleet_median_tok_s": fleet_med,
        "corpus_kind": ev_corpus_kind,
        "canon_manifest_content_digest": ev_content_digest,
        "canon_manifest_merkle_root": ev_merkle_root,
        "canon_mix_digest": ev_mix_digest,
    }


def write_lr_schedule_file(
    *,
    out_path: Path,
    measured_tok_s: float | None = None,
    run_days: float = PRODUCTION_DEFAULT_RUN_DAYS,
    warmup_hours: float = NLS.FINE3_DEFAULT_WARMUP_HOURS,
    peak_lr: float = NLS.FINE3_PEAK_LR,
    min_ratio: float = NLS.FINE3_DEFAULT_MIN_RATIO,
    s3b_step_factor: float = NLS.FINE3_S3B_STEP_FACTOR,
    acceptance_evidence_json: Path | None = None,
    shape: str | None = None,
    microbatch_rows: int | None = None,
    accum_rows: int | None = None,
    canon_manifest: Path | None = None,
    canon_mix: Path | None = None,
    canon_root: Path | None = None,
    val_dir: Path | None = None,
    cidx_cache_dir: Path | None = None,
    repo_root: Path = REPO_ROOT,
) -> dict[str, Any]:
    """Generate and persist an explicit production LR schedule file with its canonical digest."""
    canon_spec: dict[str, Any] | None = None
    if canon_manifest is not None:
        canon_spec = load_canon_corpus_spec(Path(canon_manifest), Path(canon_mix) if canon_mix else None)
    elif canon_mix is not None and canon_root is not None and val_dir is not None:
        canon_spec, _ = build_canon_corpus_spec_from_mix(
            Path(canon_root),
            Path(val_dir),
            Path(canon_mix),
            cidx_cache_dir=Path(cidx_cache_dir) if cidx_cache_dir else None,
        )

    ev_info: dict[str, Any] | None = None
    if acceptance_evidence_json is not None:
        p_ev = Path(acceptance_evidence_json)
        raw_ev = json.loads(p_ev.read_text(encoding="utf-8")) if p_ev.is_file() else {}
        ev_shape = shape or str(raw_ev.get("shape") or "")
        ev_mb = microbatch_rows if microbatch_rows is not None else int(raw_ev.get("microbatch_rows", 1))
        ev_acc = accum_rows if accum_rows is not None else int(raw_ev.get("accum_rows", 1))
        ev_info = verify_acceptance_evidence(
            p_ev,
            shape=ev_shape,
            microbatch_rows=ev_mb,
            accum_rows=ev_acc,
            measured_tok_s=measured_tok_s,
            corpus=("canon" if canon_spec is not None else None),
            canon_spec=canon_spec,
            repo_root=repo_root,
        )
        if measured_tok_s is None:
            measured_tok_s = float(ev_info["fleet_median_tok_s"])
    if measured_tok_s is None:
        raise PreflightRefusal("REFUSED_MEASURED_TOK_S_REQUIRED: pass --measured-tok-s or --acceptance-evidence-json")

    cfg = NLS.build_fine3_production_schedule(
        measured_fleet_tok_s=float(measured_tok_s),
        run_days=run_days,
        warmup_hours=warmup_hours,
        peak_lr=peak_lr,
        min_ratio=min_ratio,
        s3b_step_factor=s3b_step_factor,
        total_tokens=None,
    )
    planned_run_tokens = int(cfg["anneal_end_tokens"])
    if canon_spec is not None:
        stage_tokens = int(canon_spec["stage_tokens"])
        if planned_run_tokens > stage_tokens:
            raise PreflightRefusal(
                f"REFUSED_CANON_SCHEDULE_EXCEEDS_STAGE_TOKENS: planned LR horizon {planned_run_tokens} tokens "
                f"(measured_tok_s={float(measured_tok_s)} x run_days={float(run_days)}) exceeds canon manifest "
                f"stage_tokens={stage_tokens} (stage={canon_spec['stage']})"
            )
    digest = NLS.schedule_digest(cfg)
    summary = format_schedule_summary(cfg, digest)
    derivation: dict[str, Any] = {
        "measured_fleet_tok_s": float(measured_tok_s),
        "run_days": float(run_days),
        "planned_run_tokens": planned_run_tokens,
        "horizon_source": "measured_fleet_tok_s_x_run_days",
        "warmup_hours": float(warmup_hours),
        "peak_lr": float(peak_lr),
        "min_ratio": float(min_ratio),
        "s3b_step_factor": float(s3b_step_factor),
        "schedule_digest": digest,
    }
    if canon_spec is not None:
        derivation["canon_corpus"] = {
            "stage": canon_spec["stage"],
            "stage_tokens": canon_spec["stage_tokens"],
            "total_tokens": canon_spec["total_tokens"],
            "budget_source": canon_spec["budget_source"],
            "manifest_digest": canon_spec["manifest_digest"],
            "manifest_file_sha256": canon_spec["manifest_file_sha256"],
            "manifest_merkle_root": canon_spec["manifest_merkle_root"],
            "mix_digest": canon_spec["mix_digest"],
            "mix_source": canon_spec["mix_source"],
        }
    if ev_info is not None:
        derivation.update({
            "shape": ev_info["shape"],
            "git_commit": ev_info["git_commit"],
            "microbatch_rows": int(ev_info["microbatch_rows"]),
            "accum_rows": int(ev_info["accum_rows"]),
            "tokens_per_update": int(ev_info["tokens_per_update"]),
            "spark0_median_tok_s": float(ev_info["spark0_median_tok_s"]),
            "spark1_median_tok_s": float(ev_info["spark1_median_tok_s"]),
            "acceptance_evidence_path": ev_info["path"],
            "acceptance_evidence_sha256": ev_info["sha256"],
        })
    else:
        if shape is not None:
            derivation["shape"] = str(shape)
        if microbatch_rows is not None:
            derivation["microbatch_rows"] = int(microbatch_rows)
        if accum_rows is not None:
            derivation["accum_rows"] = int(accum_rows)

    payload = {
        "_plan_citations": [
            "reports/next_model/DATA_MIX_PLAN.md:22-32,614-623 (60/30/7/3 shares, x0.7/x0.7 + 1-sqrt decay, S3b x0.7 + rescaled 1-sqrt to floor)",
            "reports/next_model/FINE3_PLAN_2026-10-16.md:191,332,341,409 & FINE3_CHANGES_LEDGER.md:136-138,354 (OP-1/OP-2/OP-3; OP-16 peak LR open owner decision, default keeps 6e-4)",
        ],
        "_derivation": derivation,
        **cfg,
    }
    target = Path(out_path).resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.parent / f".{target.name}.{os.getpid()}.tmp"
    with open(tmp, "wb") as fh:
        fh.write(json.dumps(payload, indent=2, sort_keys=True).encode("utf-8"))
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, target)
    return {
        "path": str(target),
        "schedule_digest": digest,
        "schedule": cfg,
        "native_lr_schedule": cfg,
        "derivation": derivation,
        "summary": summary,
        "acceptance_evidence": ev_info,
        "canon_corpus": canon_spec,
    }


def verify_signed_run_object(
    work_dir: Path,
    *,
    expected_lr_schedule_digest: str | None = None,
    expected_accum_rows: int | None = None,
    expected_journal_verify: str | None = None,
    allow_shape: str | None = None,
    adopt_acceptance_run: bool = False,
    allow_looped_slice_rehearsal: bool = False,
    rehearsal_flags: bool = False,
) -> dict[str, Any]:
    """Verify the signed RunObject at ``<work_dir>/run/run-object.cbor`` carries production policy.

    Checks LR schedule identity by canonical SHA-256 digest (not shape alone), checks
    ``trunk_authority == 'legacy_home'``, checks shape eligibility (or explicit driver-only
    rehearsal shape), and checks 30-day credentials in production mode.
    """
    ro_path = Path(work_dir).resolve() / "run" / "run-object.cbor"
    if not ro_path.is_file():
        raise PreflightRefusal(f"REFUSED_MISSING_RUN_OBJECT: {ro_path} not found")
    from mesh.control import production_policy as _PP, trunk_authority as _TA
    from mesh.wire.status import DynError as _DynError

    # Resolve pinned control-service public key outside work_dir/run (env, keys/, or seed).
    ctrl_pub: bytes | None = None
    keys_dir = Path(work_dir).resolve() / "keys"
    if (keys_dir / "control-service.pub").is_file():
        raw_pk = (keys_dir / "control-service.pub").read_bytes()
        ctrl_pub = raw_pk if len(raw_pk) == 32 else bytes.fromhex(raw_pk.decode("utf-8").strip())
    elif (keys_dir / "control-service.seed").is_file():
        ctrl_pub = envelope.pubkey_of_seed((keys_dir / "control-service.seed").read_bytes())
    try:
        # ``rehearsal_flags``: the caller's own rehearsal mode (run_preflight: a temporary path, a key backup on
        # the same device, skipped host checks, a rehearsal incarnation range). Those flags are refused at the
        # command line for a production run object, so with them the object here is a rehearsal's: it is held to
        # "no proof-only key", as with the three switches before, and not to the REQUIRED rows of a public
        # production run. A production object is always held to the whole table (the condition below).
        rehearsal_mode = bool(adopt_acceptance_run or allow_shape is not None or allow_looped_slice_rehearsal
                              or rehearsal_flags)
        ro = _PP.verify_and_enforce_run_object_file(
            ro_path,
            control_pubkey=ctrl_pub,
            env=os.environ,
            require_production=(not rehearsal_mode),
            where="verify_signed_run_object",
            as_system_exit=False,
        )
        if not rehearsal_mode or ro.get("production_launch") is True:
            _PP.enforce_run_object_policy(ro, production=True, where="verify_signed_run_object")
        else:
            _PP.enforce_no_proof_only_keys(ro, where="verify_signed_run_object")
    except (_DynError, ValueError, _PP.ProductionPolicyError) as exc:
        raise PreflightRefusal(str(exc)) from None
    shape_id = str((ro.get("model") or {}).get("shape_id", ""))
    rehearsal_shape = (allow_shape is not None and shape_id == allow_shape)
    if not S.is_production_launch_eligible(shape_id) and not rehearsal_shape:
        raise PreflightRefusal(f"REFUSED_SHAPE: signed RunObject shape {shape_id!r} is not production-eligible")
    trunk_auth = str(ro.get("trunk_authority") or "")
    if trunk_auth != "legacy_home":
        raise PreflightRefusal(
            f"REFUSED_TRUNK_AUTHORITY: signed RunObject trunk_authority={trunk_auth!r}, required 'legacy_home'"
        )
    ro_lth = ro.get("legacy_trunk_home") if isinstance(ro.get("legacy_trunk_home"), dict) else {}
    ro_accum_rows = int(ro_lth.get("accum_rows", 1) or 1)
    ro_microbatch_rows = int(ro_lth.get("microbatch_rows", 1) or 1)
    ro_journal_verify = journal_verify_from_run_object(ro)
    if expected_accum_rows is not None and ro_accum_rows != int(expected_accum_rows):
        raise PreflightRefusal(
            f"REFUSED_ACCUM_ROWS_MISMATCH: signed RunObject legacy_trunk_home.accum_rows={ro_accum_rows} "
            f"!= requested --accum-rows {int(expected_accum_rows)}"
        )
    if expected_journal_verify is not None and str(expected_journal_verify).strip():
        exp_jv = resolve_journal_verify(expected_journal_verify)
        if ro_journal_verify != exp_jv:
            raise PreflightRefusal(
                f"REFUSED_JOURNAL_VERIFY_MISMATCH: signed RunObject legacy_trunk_home.live_digest_compare="
                f"{bool(ro_lth.get('live_digest_compare', False))} (journal_verify={ro_journal_verify!r}) "
                f"!= requested --journal-verify {exp_jv!r}"
            )
    lr_cfg = NLS.optional(ro)
    unscheduled = (lr_cfg is None or NLS.is_unscaled_lambda_placeholder(lr_cfg))
    adopted = False
    if unscheduled:
        if not adopt_acceptance_run:
            raise PreflightRefusal(
                f"REFUSED_LR_SCHEDULE: signed RunObject native_lr_schedule missing or unscaled placeholder: {lr_cfg!r}"
            )
        actual_digest = None
        adopted = True
    else:
        actual_digest = NLS.schedule_digest(lr_cfg)
        if not expected_lr_schedule_digest:
            raise PreflightRefusal(
                "REFUSED_LR_SCHEDULE_REQUIRED: signed RunObject carries a production LR schedule; "
                "pass --lr-schedule-json / --expected-lr-digest to verify its digest"
            )
        if actual_digest != str(expected_lr_schedule_digest).strip().lower():
            raise PreflightRefusal(
                f"REFUSED_LR_SCHEDULE_DIGEST: signed RunObject schedule digest {actual_digest} "
                f"!= expected {expected_lr_schedule_digest}"
            )
    cv = CV.optional(ro)
    jc_cap = int(ro.get("join_cert_max_lifetime_ms", 0) or 0)
    if not rehearsal_shape:
        if cv is None or int(cv.get("role_ttl_ms", 0)) < 25 * 86_400_000:
            raise PreflightRefusal(
                f"REFUSED_CREDENTIAL_VALIDITY: signed RunObject credential_validity too short for multi-week run: {cv!r}"
            )
        if jc_cap < 25 * 86_400_000:
            raise PreflightRefusal(
                f"REFUSED_JOIN_CERT_CAP: signed RunObject join_cert_max_lifetime_ms={jc_cap} < 25 days"
            )
    return {
        "shape_id": shape_id,
        "trunk_authority": trunk_auth,
        "accum_rows": ro_accum_rows,
        "microbatch_rows": ro_microbatch_rows,
        "journal_verify": ro_journal_verify,
        "binding": S.binding_of(ro),
        "native_lr_schedule": lr_cfg,
        "lr_schedule_digest": actual_digest,
        "credential_validity": cv,
        "join_cert_max_lifetime_ms": jc_cap,
        "rehearsal_shape": rehearsal_shape,
        "adopted_acceptance_run": adopted,
    }


def run_preflight(
    *,
    mode: str = "start",
    shape: str,
    incarnations: str,
    work_dir: Path,
    keys_dir: Path | None = None,
    checkpoints_dir: Path | None = None,
    key_backup_dir: Path | None = None,
    nas_dir: Path | None = None,
    nas_mount_point: Path | None = None,
    lr_schedule_json: Path | None = None,
    expected_lr_digest: str | None = None,
    measured_tok_s: float | None = None,
    acceptance_evidence_json: Path | None = None,
    confirm_schedule_digest: str | None = None,
    trunk_homes_host: str = EXPECTED_TRUNK_HOMES_HOST,
    microbatch_rows: int = EXPECTED_MICROBATCH_ROWS,
    accum_rows: int | None = None,
    journal_verify: str | None = None,
    allow_unverified_trunk_installs: bool = False,
    use_blob_cache: int = EXPECTED_USE_BLOB_CACHE,
    extra_args: list[str] | tuple[str, ...] | None = None,
    min_work_free_gib: float = 100.0,
    min_nas_free_gib: float = 100.0,
    min_ram_avail_gib: float = 16.0,
    remote_host: str | None = None,
    template_path: Path | None = None,
    proc_swappiness: Path = Path("/proc/sys/vm/swappiness"),
    proc_meminfo: Path = Path("/proc/meminfo"),
    proc_mounts: Path = Path("/proc/mounts"),
    rehearsal_allow_shape: str | None = None,
    rehearsal_allow_incarnations: str | None = None,
    rehearsal_allow_tmp_path: bool = False,
    rehearsal_allow_same_device_backup: bool = False,
    rehearsal_skip_linux_host_checks: bool = False,
    adopt_acceptance_run: bool = False,
    corpus: str | None = None,
    canon_manifest: Path | None = None,
    canon_mix: Path | None = None,
    canon_root: Path | None = None,
    val_dir: Path | None = None,
    cidx_cache_dir: Path | None = None,
    file_roots_from: Path | None = None,
    allow_looped_slice_rehearsal: bool = False,
    allow_default_planner_mix: bool = False,
    repo_root: Path = REPO_ROOT,
) -> dict[str, Any]:
    """Run ALL production launch preflight gates; raise ``PreflightRefusal`` on the first failure."""
    if mode not in ("start", "restart"):
        raise PreflightRefusal(f"REFUSED_MODE: invalid production mode {mode!r} (expected 'start' or 'restart')")
    if adopt_acceptance_run and mode != "restart":
        raise PreflightRefusal("REFUSED_MODE: --adopt-acceptance-run is only valid in restart mode")

    # 0. Refuse acceptance-only test flags (--test-sigkill, --test-relay-kill, --steps) in production mode.
    adopt_inherit_accum = bool(mode == "restart" and adopt_acceptance_run and accum_rows is None)
    acc_rows = EXPECTED_ACCUM_ROWS if accum_rows is None else int(accum_rows)
    if acc_rows < 1 or acc_rows > 256:
        raise PreflightRefusal(f"REFUSED_TOPOLOGY: invalid --accum-rows={acc_rows} (expected 1..256)")
    if journal_verify is not None and str(journal_verify).strip():
        resolve_journal_verify(journal_verify)
    check_forbidden_production_flags(extra_args, accum_rows=(1 if adopt_inherit_accum else acc_rows))

    rehearsal_shape = (rehearsal_allow_shape is not None and shape == rehearsal_allow_shape)
    rehearsal_mode = bool(
        rehearsal_shape
        or rehearsal_allow_incarnations is not None
        or rehearsal_allow_tmp_path
        or rehearsal_allow_same_device_backup
        or rehearsal_skip_linux_host_checks
    )

    # 0b. Passed p12/p20 topology gate: --trunk-homes-host spark-1 --microbatch-rows 1 --use-blob-cache 1.
    th_host = str(trunk_homes_host or "").strip()
    if th_host not in ("spark-0", "spark-1"):
        raise PreflightRefusal(
            f"REFUSED_TOPOLOGY: invalid --trunk-homes-host={th_host!r} (expected 'spark-1' or 'spark-0')"
        )
    mb_rows = int(microbatch_rows)
    blob_cache = int(use_blob_cache)
    if mb_rows < 1:
        raise PreflightRefusal(f"REFUSED_TOPOLOGY: invalid --microbatch-rows={mb_rows}")
    if blob_cache not in (0, 1):
        raise PreflightRefusal(f"REFUSED_TOPOLOGY: invalid --use-blob-cache={blob_cache} (expected 0 or 1)")
    if not rehearsal_mode:
        if th_host != EXPECTED_TRUNK_HOMES_HOST:
            raise PreflightRefusal(
                f"REFUSED_TOPOLOGY: production requires --trunk-homes-host {EXPECTED_TRUNK_HOMES_HOST} "
                f"(got {th_host!r}; trunk homes off spark-0 balances UMA RAM 50/50)"
            )
        if mb_rows != EXPECTED_MICROBATCH_ROWS:
            raise PreflightRefusal(
                f"REFUSED_TOPOLOGY: production requires --microbatch-rows {EXPECTED_MICROBATCH_ROWS} (got {mb_rows})"
            )
        if blob_cache != EXPECTED_USE_BLOB_CACHE:
            raise PreflightRefusal(
                f"REFUSED_TOPOLOGY: production requires --use-blob-cache {EXPECTED_USE_BLOB_CACHE} (got {blob_cache})"
            )

    # 1. Production-eligible shape (or explicit driver-only rehearsal shape).
    if not S.is_production_launch_eligible(shape) and not rehearsal_shape:
        raise PreflightRefusal(
            f"REFUSED_SHAPE: shape {shape!r} is NOT production-eligible "
            f"(allowed: {sorted(set(S.OPTIMIZED_PRODUCTION_SHAPES) - S.NON_PRODUCTION_SHAPES)})"
        )
    tpath = Path(template_path) if template_path is not None else (TEMPLATES_DIR / f"{shape}.json")
    if not tpath.is_file():
        raise PreflightRefusal(f"REFUSED_TEMPLATE: shape template missing: {tpath}")
    template = json.loads(tpath.read_text(encoding="utf-8"))
    if not rehearsal_shape and template.get("production_eligible") is not True:
        raise PreflightRefusal(f"REFUSED_TEMPLATE: template {tpath} does not set production_eligible=true")
    if str(template.get("trunk_authority") or "") != "legacy_home":
        raise PreflightRefusal(
            f"REFUSED_TRUNK_AUTHORITY: template {tpath} trunk_authority={template.get('trunk_authority')!r}, required 'legacy_home'"
        )
    adopt_inherit_jv = bool(
        mode == "restart"
        and adopt_acceptance_run
        and (journal_verify is None or not str(journal_verify).strip())
    )
    resolved_jv = resolve_journal_verify(journal_verify, template)
    if resolved_jv == "compare" and not allow_unverified_trunk_installs:
        raise PreflightRefusal(
            "REFUSED_UNVERIFIED_TRUNK_INSTALLS: --journal-verify compare skips independent hash verification "
            "of installed trunk bytes; pass --allow-unverified-trunk-installs to explicitly acknowledge"
        )

    # 2. Incarnations 1..200 (or explicit rehearsal range in driver args).
    parsed_inc = parse_incarnations_spec(incarnations)
    expected_inc = (
        parse_incarnations_spec(rehearsal_allow_incarnations)
        if rehearsal_allow_incarnations is not None
        else EXPECTED_INCARNATIONS
    )
    if not parsed_inc or parsed_inc != expected_inc:
        raise PreflightRefusal(
            f"REFUSED_INCARNATIONS: launch requires exact incarnations {rehearsal_allow_incarnations or '1..200'} "
            f"(got {len(parsed_inc)} entries from {incarnations!r})"
        )

    # 3. Durable paths + start/restart work_dir state gate (NEVER wipe an existing run).
    wdir = Path(work_dir).resolve()
    kdir = Path(keys_dir).resolve() if keys_dir is not None else (wdir / "keys")
    cdir = Path(checkpoints_dir).resolve() if checkpoints_dir is not None else (wdir / "participants")
    durable_checks = [
        check_durable_path("work_dir", wdir, proc_mounts=proc_mounts, allow_tmp_path=rehearsal_allow_tmp_path),
        check_durable_path("keys_dir", kdir, proc_mounts=proc_mounts, allow_tmp_path=rehearsal_allow_tmp_path),
        check_durable_path("checkpoints_dir", cdir, proc_mounts=proc_mounts, allow_tmp_path=rehearsal_allow_tmp_path),
    ]
    if nas_dir is not None:
        durable_checks.append(
            check_durable_path("nas_dir", Path(nas_dir), proc_mounts=proc_mounts, allow_tmp_path=rehearsal_allow_tmp_path)
        )

    if mode == "start":
        check_work_dir_empty_for_start(wdir)
    else:
        if not (wdir / "run" / "run-object.cbor").is_file() or not (kdir / "root.seed").is_file():
            raise PreflightRefusal(
                f"REFUSED_MISSING_EXISTING_RUN: restart requires existing {wdir}/run/run-object.cbor and {kdir}/root.seed"
            )

    # 3b. Corpus mode gate: canon is required for production; looped slice is REFUSED unless explicitly opted in.
    corpus_raw = str(corpus).strip().lower() if corpus is not None and str(corpus).strip() else ""
    if corpus_raw and corpus_raw not in VALID_CORPUS_MODES:
        raise PreflightRefusal(
            f"REFUSED_CORPUS_MODE: invalid --corpus={corpus!r} (expected one of {VALID_CORPUS_MODES})"
        )
    existing_ro_canon = False
    existing_ro_canon_policy: dict[str, Any] | None = None
    if mode == "restart" and (wdir / "run" / "run-object.cbor").is_file():
        try:
            from mesh.control import production_policy as _PP

            _existing_ro = _PP.verify_and_enforce_run_object_file(
                wdir / "run" / "run-object.cbor",
                where="production_launch:preflight_restart",
                as_system_exit=False,
            )
            if S.data_source_of(_existing_ro) == S.DATA_SOURCE_CANON_SERVER:
                existing_ro_canon = True
                existing_ro_canon_policy = dict(_existing_ro.get("canon_corpus") or {})
        except Exception as exc:
            raise PreflightRefusal(
                f"REFUSED_CORRUPT_RUN_OBJECT: failed to verify/decode {wdir}/run/run-object.cbor: {exc}"
            ) from exc
    if corpus_raw:
        effective_corpus = corpus_raw
    elif canon_manifest is not None or canon_root is not None or existing_ro_canon:
        effective_corpus = "canon"
    else:
        effective_corpus = "looped"

    canon_spec: dict[str, Any] | None = None
    if effective_corpus != "canon":
        if mode == "start" and not allow_looped_slice_rehearsal:
            raise PreflightRefusal(
                "REFUSED_LOOPED_SLICE_IN_PRODUCTION: refusing to start production on the looped slice; "
                "pass --corpus canon --canon-manifest <PATH> --canon-root <DIR> --val-dir <DIR> "
                "(or pass --allow-looped-slice-rehearsal for an explicit non-production rehearsal)"
            )
        if mode == "restart" and not allow_looped_slice_rehearsal:
            raise PreflightRefusal(
                "REFUSED_LOOPED_SLICE_IN_PRODUCTION: refusing to restart a looped-slice run without "
                "--allow-looped-slice-rehearsal (--adopt-acceptance-run does not bypass the looped-slice refusal)"
            )
    else:
        if mode == "start":
            croot = Path(canon_root).resolve() if canon_root is not None else Path("/mnt/nas/canon/.gen")
            if not croot.is_dir():
                raise PreflightRefusal(f"REFUSED_CANON_ROOT_MISSING: --canon-root directory not found: {croot}")
            if val_dir is None or not Path(val_dir).resolve().is_dir():
                raise PreflightRefusal(
                    f"REFUSED_VAL_DIR_MISSING: --corpus canon requires an existing --val-dir directory (got {val_dir!r})"
                )
            cidx_p: Path | None = None
            if cidx_cache_dir is not None:
                cidx_p = Path(cidx_cache_dir).resolve()
                if cidx_p == wdir or wdir in cidx_p.parents:
                    raise PreflightRefusal(
                        f"REFUSED_CIDX_CACHE_IN_WORK_DIR: --cidx-cache-dir ({cidx_p}) must lie outside --work-dir ({wdir})"
                    )
            if canon_mix is None and not allow_default_planner_mix:
                raise PreflightRefusal(
                    "REFUSED_CANON_MIX_REQUIRED: canon production start requires --mix-weights-json <PATH> "
                    "(pass --allow-default-planner-mix to explicitly accept default planner weights)"
                )
            if cidx_p is None:
                raise PreflightRefusal(
                    "REFUSED_CANON_FILE_ROOTS_MISSING: --cidx-cache-dir is required for canon production start "
                    "so pre-sealed <member>.file_roots.json files can be verified (pass --file-roots-from <DIR> "
                    "e.g. ~/work/canon_sealed_s1/file_roots to copy them in)"
                )
            if file_roots_from is not None:
                copy_canon_file_roots(Path(file_roots_from), cidx_p)
            if canon_manifest is not None:
                canon_spec = load_canon_corpus_spec(Path(canon_manifest), Path(canon_mix) if canon_mix else None)
                _manifest_for_roots = _load_manifest_dict(Path(canon_manifest))
            else:
                # Verify all expected members ALREADY have <member>.file_roots.json in cidx_p BEFORE
                # calling build_stage_manifest (never silently scan NAS / write file_roots in preflight!).
                if canon_mix is not None:
                    _mix_pre = normalize_mix_weights_json(Path(canon_mix))
                    _expected_members = sorted(_mix_pre["weights_int"].keys())
                else:
                    from mesh.data.canon_schedule import _discover_index_files
                    _expected_members = sorted(_discover_index_files(croot).keys())
                _pre_missing = [m for m in _expected_members if not (cidx_p / f"{m}.file_roots.json").is_file()]
                if _pre_missing:
                    _shown = ", ".join(_pre_missing[:30])
                    _suf = f" (+{len(_pre_missing) - 30} more)" if len(_pre_missing) > 30 else ""
                    raise PreflightRefusal(
                        f"REFUSED_CANON_FILE_ROOTS_MISSING: {len(_pre_missing)}/{len(_expected_members)} member(s) "
                        f"missing <member>.file_roots.json in {cidx_p}: {_shown}{_suf}; pass --file-roots-from <DIR> "
                        "(e.g. ~/work/canon_sealed_s1/file_roots) to copy them in"
                    )
                canon_spec, _manifest_for_roots = build_canon_corpus_spec_from_mix(
                    croot,
                    Path(val_dir),
                    Path(canon_mix) if canon_mix is not None else None,
                    cidx_cache_dir=cidx_p,
                )
            file_roots_info = verify_canon_file_roots(
                _manifest_for_roots,
                croot,
                cidx_p,
                file_roots_from=None,
            )
            canon_spec["file_roots"] = file_roots_info
            if canon_spec.get("domain_shares"):
                print(
                    f"CANON_MIX_DOMAIN_SHARES {json.dumps(canon_spec['domain_shares'], sort_keys=True)}",
                    flush=True,
                )
        else:
            if not existing_ro_canon:
                raise PreflightRefusal(
                    "REFUSED_CORPUS_MISMATCH: --corpus canon requested on restart, but existing signed RunObject is not canon_server"
                )
            # F8: Load the authoritative bound manifest pinned by the signed RunObject so we can
            # compare binding-independent content and mix digests whether or not --canon-manifest was passed.
            bound_cbor_path = wdir / "run" / "canon-manifest.cbor"
            staged_json_path = wdir / "canon_stage" / "canon-manifest.json"
            existing_bound_spec: dict[str, Any] | None = None
            if bound_cbor_path.is_file():
                existing_bound_spec = load_canon_corpus_spec(bound_cbor_path, None)
            elif staged_json_path.is_file():
                existing_bound_spec = load_canon_corpus_spec(staged_json_path, None)
            else:
                raise PreflightRefusal(
                    f"REFUSED_CANON_MANIFEST_MISSING: canon restart requires {bound_cbor_path} or {staged_json_path}"
                )

            if existing_ro_canon_policy is not None:
                ro_cid = existing_ro_canon_policy.get("manifest_cid")
                ro_cid_hex = ro_cid.hex() if isinstance(ro_cid, (bytes, bytearray)) else str(ro_cid or "")
                ro_md = existing_ro_canon_policy.get("manifest_digest")
                ro_md_hex = ro_md.hex() if isinstance(ro_md, (bytes, bytearray)) else str(ro_md or "")
                ro_mr = existing_ro_canon_policy.get("manifest_merkle_root")
                ro_mr_hex = ro_mr.hex() if isinstance(ro_mr, (bytes, bytearray)) else str(ro_mr or "")
                if bound_cbor_path.is_file() and ro_cid_hex and existing_bound_spec.get("signed_envelope_cid") != ro_cid_hex:
                    raise PreflightRefusal(
                        f"REFUSED_CANON_MANIFEST_MISMATCH: {bound_cbor_path} CID {existing_bound_spec.get('signed_envelope_cid')} "
                        f"!= signed RunObject canon_corpus.manifest_cid {ro_cid_hex}"
                    )
                if ro_md_hex and existing_bound_spec["manifest_digest"] != ro_md_hex:
                    raise PreflightRefusal(
                        f"REFUSED_CANON_MANIFEST_MISMATCH: bound manifest digest {existing_bound_spec['manifest_digest']} "
                        f"!= signed RunObject canon_corpus.manifest_digest {ro_md_hex}"
                    )
                if ro_mr_hex and existing_bound_spec["manifest_merkle_root"] != ro_mr_hex:
                    raise PreflightRefusal(
                        f"REFUSED_CANON_MANIFEST_MISMATCH: bound manifest merkle root {existing_bound_spec['manifest_merkle_root']} "
                        f"!= signed RunObject canon_corpus.manifest_merkle_root {ro_mr_hex}"
                    )

            # Verify staged JSON (if present alongside bound CBOR) matches the bound manifest content + mix.
            if bound_cbor_path.is_file() and staged_json_path.is_file():
                staged_spec = load_canon_corpus_spec(staged_json_path, None)
                if (
                    staged_spec["manifest_content_digest"] != existing_bound_spec["manifest_content_digest"]
                    or staged_spec["manifest_merkle_root"] != existing_bound_spec["manifest_merkle_root"]
                ):
                    raise PreflightRefusal(
                        f"REFUSED_CANON_MANIFEST_MISMATCH: {staged_json_path} content digest "
                        f"{staged_spec['manifest_content_digest']} != bound run manifest {existing_bound_spec['manifest_content_digest']}"
                    )
                if staged_spec["mix_content_digest"] != existing_bound_spec["mix_content_digest"]:
                    raise PreflightRefusal(
                        f"REFUSED_CANON_MIX_MISMATCH: {staged_json_path} mix content digest "
                        f"{staged_spec['mix_content_digest']} != bound run manifest {existing_bound_spec['mix_content_digest']}"
                    )

            _is_json_mix_restart = canon_mix is not None and _is_json_mix_path(Path(canon_mix))
            if canon_manifest is not None:
                canon_spec = load_canon_corpus_spec(
                    Path(canon_manifest),
                    None if _is_json_mix_restart else (Path(canon_mix) if canon_mix else None),
                )
                if (
                    canon_spec["manifest_content_digest"] != existing_bound_spec["manifest_content_digest"]
                    or canon_spec["manifest_merkle_root"] != existing_bound_spec["manifest_merkle_root"]
                ):
                    raise PreflightRefusal(
                        f"REFUSED_CANON_MANIFEST_MISMATCH: --canon-manifest content digest {canon_spec['manifest_content_digest']} "
                        f"(merkle_root={canon_spec['manifest_merkle_root']}) != existing run manifest "
                        f"{existing_bound_spec['manifest_content_digest']} (merkle_root={existing_bound_spec['manifest_merkle_root']})"
                    )
                if canon_spec["mix_content_digest"] != existing_bound_spec["mix_content_digest"]:
                    raise PreflightRefusal(
                        f"REFUSED_CANON_MIX_MISMATCH: --canon-manifest mix content digest {canon_spec['mix_content_digest']} "
                        f"!= existing run manifest mix content digest {existing_bound_spec['mix_content_digest']}"
                    )
            else:
                canon_spec = load_canon_corpus_spec(
                    bound_cbor_path if bound_cbor_path.is_file() else staged_json_path,
                    None if _is_json_mix_restart else (Path(canon_mix) if canon_mix else None),
                )

            # Also verify against previously signed production_manifest.json corpus content/mix digests if present.
            _pm_restart_path = wdir / "production_manifest.json"
            _pm_prev: dict[str, Any] = {}
            if _pm_restart_path.is_file():
                try:
                    _pm_loaded = json.loads(_pm_restart_path.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError) as exc:
                    raise PreflightRefusal(
                        f"REFUSED_MANIFEST_INVALID: unreadable {_pm_restart_path}: {exc}"
                    ) from exc
                if isinstance(_pm_loaded, dict):
                    verify_production_manifest_signature(_pm_loaded, wdir)
                    _pm_prev = _pm_loaded
                _pm_corpus = _pm_prev.get("corpus") if isinstance(_pm_prev, dict) else None
                if isinstance(_pm_corpus, dict) and _pm_corpus.get("mode") == "canon":
                    prev_cd = _pm_corpus.get("manifest_content_digest")
                    if prev_cd and str(prev_cd) != canon_spec["manifest_content_digest"]:
                        raise PreflightRefusal(
                            f"REFUSED_CANON_MANIFEST_MISMATCH: manifest_content_digest {canon_spec['manifest_content_digest']} "
                            f"!= production_manifest.json {prev_cd}"
                        )
                    prev_mr = _pm_corpus.get("manifest_merkle_root")
                    if prev_mr and str(prev_mr) != canon_spec["manifest_merkle_root"]:
                        raise PreflightRefusal(
                            f"REFUSED_CANON_MANIFEST_MISMATCH: manifest_merkle_root {canon_spec['manifest_merkle_root']} "
                            f"!= production_manifest.json {prev_mr}"
                        )
                    prev_mcd = _pm_corpus.get("mix_content_digest")
                    if prev_mcd and str(prev_mcd) != canon_spec["mix_content_digest"]:
                        raise PreflightRefusal(
                            f"REFUSED_CANON_MIX_MISMATCH: mix_content_digest {canon_spec['mix_content_digest']} "
                            f"!= production_manifest.json {prev_mcd}"
                        )
                    if canon_mix is not None and not _is_json_mix_restart:
                        prev_md = _pm_corpus.get("mix_digest")
                        if prev_md and str(prev_md) != canon_spec["mix_digest"]:
                            raise PreflightRefusal(
                                f"REFUSED_CANON_MIX_MISMATCH: --canon-mix digest {canon_spec['mix_digest']} "
                                f"!= production_manifest.json {prev_md}"
                            )

            if _is_json_mix_restart:
                _mix_info_rst = normalize_mix_weights_json(Path(canon_mix))
                _pm_corpus_rst = _pm_prev.get("corpus") if isinstance(_pm_prev, dict) else None
                if _pm_restart_path.is_file():
                    prev_mf_sha = (
                        str(_pm_corpus_rst.get("mix_file_sha256") or "").strip().lower()
                        if isinstance(_pm_corpus_rst, dict)
                        else ""
                    )
                    if not prev_mf_sha:
                        raise PreflightRefusal(
                            "REFUSED_CANON_MIX_MISMATCH: signed production_manifest.json has no bound "
                            "mix_file_sha256 (run was not started with --mix-weights-json); omit "
                            "--mix-weights-json on restart"
                        )
                    if _mix_info_rst["sha256"].lower() != prev_mf_sha:
                        raise PreflightRefusal(
                            f"REFUSED_CANON_MIX_MISMATCH: --mix-weights-json content digest "
                            f"{_mix_info_rst['sha256']} != signed production_manifest.json "
                            f"mix_file_sha256 {prev_mf_sha}"
                        )
                _bound_m_dict = _load_manifest_dict(
                    bound_cbor_path if bound_cbor_path.is_file() else staged_json_path
                )
                if _mix_info_rst["stage"] and _mix_info_rst["stage"] != str(_bound_m_dict.get("stage") or ""):
                    raise PreflightRefusal(
                        f"REFUSED_CANON_MIX_MISMATCH: --mix-weights-json stage={_mix_info_rst['stage']!r} "
                        f"!= bound manifest stage={_bound_m_dict.get('stage')!r}"
                    )
                if _mix_info_rst["stage_tokens"] is not None and int(_mix_info_rst["stage_tokens"]) != int(
                    _bound_m_dict.get("stage_tokens") or 0
                ):
                    raise PreflightRefusal(
                        f"REFUSED_CANON_MIX_MISMATCH: --mix-weights-json stage_tokens="
                        f"{_mix_info_rst['stage_tokens']} != bound manifest stage_tokens="
                        f"{_bound_m_dict.get('stage_tokens')}"
                    )
                verify_manifest_matches_mix_weights(_bound_m_dict, _mix_info_rst["weights_int"])
                canon_spec["mix_source"] = "mix_weights_json"
                canon_spec["mix_path"] = _mix_info_rst["path"]
                canon_spec["mix_file_sha256"] = _mix_info_rst["sha256"]

            # Verify file_roots on restart too when cidx_cache_dir and canon_root are known and accessible.
            _rst_cidx = Path(cidx_cache_dir).resolve() if cidx_cache_dir is not None else None
            _rst_croot = Path(canon_root).resolve() if canon_root is not None else None
            if (_rst_cidx is None or _rst_croot is None) and _pm_restart_path.is_file():
                try:
                    _pm_r = json.loads(_pm_restart_path.read_text(encoding="utf-8"))
                    _pc = _pm_r.get("corpus") if isinstance(_pm_r, dict) else None
                    if isinstance(_pc, dict):
                        if _rst_cidx is None and _pc.get("cidx_cache_dir"):
                            _rst_cidx = Path(str(_pc["cidx_cache_dir"])).resolve()
                        if _rst_croot is None and _pc.get("canon_root"):
                            _rst_croot = Path(str(_pc["canon_root"])).resolve()
                except Exception:
                    pass
            if _rst_cidx is not None and _rst_croot is not None and _rst_croot.is_dir():
                _bound_m_path = bound_cbor_path if bound_cbor_path.is_file() else staged_json_path
                canon_spec["file_roots"] = verify_canon_file_roots(
                    _load_manifest_dict(_bound_m_path),
                    _rst_croot,
                    _rst_cidx,
                    file_roots_from=Path(file_roots_from) if file_roots_from is not None else None,
                )

    # 4. vm.swappiness=1 and RAM floor (Linux host checks).
    if rehearsal_skip_linux_host_checks:
        swappiness = None
        ram_avail = None
    else:
        swappiness = check_swappiness(proc_swappiness=proc_swappiness)
        ram_avail = check_ram_avail_gib(min_ram_avail_gib=min_ram_avail_gib, proc_meminfo=proc_meminfo)

    # 5. Free disk floors.
    work_free = check_disk_free_gib("work_dir", wdir, min_free_gib=min_work_free_gib)
    nas_free = (
        check_disk_free_gib("nas_dir", Path(nas_dir), min_free_gib=min_nas_free_gib)
        if nas_dir is not None
        else None
    )

    remote_info = None
    if remote_host and remote_host not in ("none", "local"):
        remote_info = check_remote_host(
            remote_host,
            remote_work_dir=str(wdir),
            min_free_gib=min_work_free_gib,
            min_ram_avail_gib=min_ram_avail_gib,
            require_empty_work_dir=(mode == "start"),
        )
        remote_info["trunk_homes_on_remote"] = (th_host == "spark-1")
        if th_host == "spark-1":
            remote_info["trunk_home_state_dir"] = str(Path(remote_info["resolved"]) / "trunk_home_state")

    # 6. Off-host key backup mount check + SHA-256 verification on restart.
    if key_backup_dir is None:
        raise PreflightRefusal(
            "REFUSED_KEY_BACKUP: --key-backup-dir is required for off-host seed backup "
            "(root/control-service/operator/qualifier seeds)"
        )
    backup_mount = check_offhost_backup_mount(
        wdir,
        Path(key_backup_dir),
        proc_mounts=proc_mounts,
        mount_point=nas_mount_point,
        allow_same_device=rehearsal_allow_same_device_backup,
        allow_tmp_path=rehearsal_allow_tmp_path,
    )
    if mode == "start":
        kb_p = Path(key_backup_dir).resolve()
        if (kb_p / "root.seed").exists() or (kb_p / "key_backup_manifest.json").exists():
            raise PreflightRefusal(
                f"REFUSED_DIFFERENT_RUN_KEY_BACKUP: {kb_p} directly contains an existing run's key vault; "
                "pass a shared parent directory (auto-namespaced by run_id) or a new directory"
            )
        if nas_dir is not None:
            nd_p = Path(nas_dir).resolve()
            if (nd_p / "latest.json").exists() or (nd_p / "run_identity.json").exists():
                raise PreflightRefusal(
                    f"REFUSED_DIFFERENT_RUN_NAS: {nd_p} directly contains an existing run's snapshots; "
                    "pass a shared parent directory (auto-namespaced by run_id) or a new directory"
                )
    backup_verified = None
    key_backup_pending_adopt = False
    if mode == "restart" or (kdir / "root.seed").is_file():
        kb_p = Path(key_backup_dir).resolve()
        if adopt_acceptance_run and mode == "restart" and not (kb_p / "root.seed").is_file():
            # First-time adoption of a run started via run_two_spark_acceptance.sh:
            # backup-keys will populate and SHA-256-verify this run-ID-namespaced vault.
            key_backup_pending_adopt = True
        else:
            backup_verified = verify_key_backup(
                keys_dir=kdir,
                backup_dir=Path(key_backup_dir),
                run_dir=(wdir / "run") if (wdir / "run").is_dir() else None,
                work_dir=wdir,
                proc_mounts=proc_mounts,
                mount_point=nas_mount_point,
                allow_same_device=rehearsal_allow_same_device_backup,
                allow_tmp_path=rehearsal_allow_tmp_path,
            )

    # 7. Explicit production LR schedule file + acceptance evidence + measured_tok_s + summary + operator digest confirmation.
    lr_cfg = None
    lr_digest = None
    schedule_summary = None
    acceptance_evidence: dict[str, Any] | None = None
    bound_measured_tok_s: float | None = None
    if mode == "start":
        if measured_tok_s is None:
            raise PreflightRefusal(
                "REFUSED_MEASURED_TOK_S_REQUIRED: --measured-tok-s <RATE> is required for production start "
                "(no default; must match acceptance evidence fleet_median_tok_s for the exact shape, commit lineage, microbatch_rows, and accum_rows)"
            )
        try:
            mtok = float(measured_tok_s)
        except (TypeError, ValueError) as exc:
            raise PreflightRefusal(f"REFUSED_MEASURED_TOK_S_REQUIRED: invalid --measured-tok-s={measured_tok_s!r}") from exc
        if not (mtok > 0.0) or mtok != mtok or mtok == float("inf"):
            raise PreflightRefusal(f"REFUSED_MEASURED_TOK_S_REQUIRED: --measured-tok-s must be finite > 0, got {measured_tok_s!r}")
        if acceptance_evidence_json is None:
            raise PreflightRefusal(
                "REFUSED_ACCEPTANCE_EVIDENCE_REQUIRED: --acceptance-evidence-json <PATH> is required for production start "
                "(must be an acceptance_report.json whose shape, commit lineage, microbatch_rows, and accum_rows equal the launch values)"
            )
        acceptance_evidence = verify_acceptance_evidence(
            Path(acceptance_evidence_json),
            shape=shape,
            microbatch_rows=mb_rows,
            accum_rows=acc_rows,
            measured_tok_s=mtok,
            corpus=effective_corpus,
            canon_spec=canon_spec,
            repo_root=repo_root,
        )
        bound_measured_tok_s = mtok
    if lr_schedule_json is None:
        if not (adopt_acceptance_run and mode == "restart"):
            raise PreflightRefusal(
                "REFUSED_LR_SCHEDULE_REQUIRED: --lr-schedule-json <PATH> is required for production start/restart "
                "(generate one with: python3 -m ops.launch.fine3.production_launch write-lr-schedule --acceptance-evidence-json <EVIDENCE> --run-days 30 --out <PATH>)"
            )
    else:
        lr_cfg, lr_digest = load_explicit_lr_schedule(Path(lr_schedule_json))
        schedule_summary = format_schedule_summary(lr_cfg, lr_digest)
        if mode == "start":
            # Verify --measured-tok-s and topology match schedule derivation when recorded.
            try:
                raw_lr = json.loads(Path(lr_schedule_json).read_text(encoding="utf-8"))
                deriv = raw_lr.get("_derivation") if isinstance(raw_lr, dict) else None
            except Exception:
                deriv = None
            if isinstance(deriv, dict):
                deriv_tok = deriv.get("measured_fleet_tok_s")
                if deriv_tok is not None and measured_tok_s is not None:
                    dtok = float(deriv_tok)
                    mtok = float(measured_tok_s)
                    if abs(dtok - mtok) > 0.01 * max(1.0, dtok):
                        raise PreflightRefusal(
                            f"REFUSED_MEASURED_TOK_S_MISMATCH: --measured-tok-s {mtok} disagrees with "
                            f"{lr_schedule_json} _derivation.measured_fleet_tok_s={dtok}; regenerate the schedule file"
                        )
                if deriv.get("accum_rows") is not None and int(deriv["accum_rows"]) != acc_rows:
                    raise PreflightRefusal(
                        f"REFUSED_ACCUM_ROWS_MISMATCH: {lr_schedule_json} _derivation.accum_rows={deriv['accum_rows']} "
                        f"!= launch --accum-rows {acc_rows}; regenerate the schedule from N={acc_rows} acceptance evidence"
                    )
                if deriv.get("microbatch_rows") is not None and int(deriv["microbatch_rows"]) != mb_rows:
                    raise PreflightRefusal(
                        f"REFUSED_MICROBATCH_ROWS_MISMATCH: {lr_schedule_json} _derivation.microbatch_rows={deriv['microbatch_rows']} "
                        f"!= launch --microbatch-rows {mb_rows}"
                    )
                if deriv.get("shape") and str(deriv["shape"]) != str(shape):
                    raise PreflightRefusal(
                        f"REFUSED_ACCEPTANCE_EVIDENCE_MISMATCH: {lr_schedule_json} _derivation.shape={deriv['shape']!r} != {shape!r}"
                    )
                if (
                    acceptance_evidence is not None
                    and deriv.get("acceptance_evidence_sha256")
                    and str(deriv["acceptance_evidence_sha256"]) != str(acceptance_evidence["sha256"])
                ):
                    raise PreflightRefusal(
                        f"REFUSED_ACCEPTANCE_EVIDENCE_MISMATCH: {lr_schedule_json} was derived from a different "
                        "acceptance evidence file than --acceptance-evidence-json"
                    )
            print(f"PRODUCTION_LR_SCHEDULE_SUMMARY {json.dumps(schedule_summary, sort_keys=True)}", flush=True)
            if not confirm_schedule_digest or not str(confirm_schedule_digest).strip():
                raise PreflightRefusal(
                    "REFUSED_SCHEDULE_DIGEST_CONFIRMATION_REQUIRED: review PRODUCTION_LR_SCHEDULE_SUMMARY above "
                    f"(peak_lr={schedule_summary['peak_lr']}, warmup_tokens={schedule_summary['warmup_tokens']}, "
                    f"total_tokens={schedule_summary['total_tokens']}, stage_boundaries={schedule_summary['stage_boundaries']}) "
                    f"and re-run with --confirm-schedule-digest {lr_digest}"
                )
            if str(confirm_schedule_digest).strip().lower() != lr_digest:
                raise PreflightRefusal(
                    f"REFUSED_LR_SCHEDULE_DIGEST: --confirm-schedule-digest {confirm_schedule_digest} != schedule digest {lr_digest}"
                )
            if effective_corpus == "canon" and canon_spec is not None:
                sched_total = int(lr_cfg.get("anneal_end_tokens", 0) or 0)
                stage_tokens = int(canon_spec["stage_tokens"])
                if sched_total <= 0 or sched_total > stage_tokens:
                    raise PreflightRefusal(
                        f"REFUSED_CANON_SCHEDULE_EXCEEDS_STAGE_TOKENS: {lr_schedule_json} anneal_end_tokens={sched_total} "
                        f"exceeds canon manifest stage_tokens={stage_tokens} (stage={canon_spec['stage']}); "
                        "LR horizon must be planned run tokens (measured_tok_s * run_days * 86400) <= corpus stage_tokens"
                    )
        if expected_lr_digest is not None and lr_digest != str(expected_lr_digest).strip().lower():
            raise PreflightRefusal(
                f"REFUSED_LR_SCHEDULE_DIGEST: {lr_schedule_json} digest {lr_digest} != expected {expected_lr_digest}"
            )

    signed_ro_info = None
    if mode == "restart":
        signed_ro_info = verify_signed_run_object(
            wdir,
            expected_lr_schedule_digest=lr_digest,
            expected_accum_rows=(None if adopt_inherit_accum else acc_rows),
            expected_journal_verify=(None if adopt_inherit_jv else resolved_jv),
            allow_shape=rehearsal_allow_shape,
            adopt_acceptance_run=adopt_acceptance_run,
            allow_looped_slice_rehearsal=allow_looped_slice_rehearsal,
            rehearsal_flags=rehearsal_mode,
        )
        if adopt_inherit_accum:
            acc_rows = int(signed_ro_info.get("accum_rows", 1) or 1)
            check_forbidden_production_flags(extra_args, accum_rows=acc_rows)
        if adopt_inherit_jv:
            resolved_jv = str(signed_ro_info.get("journal_verify") or EXPECTED_JOURNAL_VERIFY)
            if resolved_jv == "compare" and not allow_unverified_trunk_installs:
                raise PreflightRefusal(
                    "REFUSED_UNVERIFIED_TRUNK_INSTALLS: adopted signed RunObject uses journal_verify='compare' "
                    "(skips independent hash verification of installed trunk bytes); pass "
                    "--allow-unverified-trunk-installs to explicitly acknowledge"
                )
        pm_path = wdir / "production_manifest.json"
        if pm_path.is_file():
            try:
                pm_existing = json.loads(pm_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                raise PreflightRefusal(f"REFUSED_MANIFEST_INVALID: unreadable {pm_path}: {exc}") from exc
            verify_production_manifest_signature(pm_existing, wdir)
            pm_topo = pm_existing.get("topology") if isinstance(pm_existing.get("topology"), dict) else {}
            pm_accum = int(pm_topo.get("accum_rows", 1) or 1)
            if pm_accum != acc_rows:
                raise PreflightRefusal(
                    f"REFUSED_ACCUM_ROWS_MISMATCH: production_manifest.json topology.accum_rows={pm_accum} "
                    f"!= requested --accum-rows {acc_rows}"
                )
            pm_mb = int(pm_topo.get("microbatch_rows", mb_rows) or mb_rows)
            if pm_mb != mb_rows:
                raise PreflightRefusal(
                    f"REFUSED_MICROBATCH_ROWS_MISMATCH: production_manifest.json topology.microbatch_rows={pm_mb} "
                    f"!= requested --microbatch-rows {mb_rows}"
                )
            pm_jv_raw = pm_existing.get("journal_verify") or pm_topo.get("journal_verify")
            if pm_jv_raw is not None and str(pm_jv_raw).strip():
                pm_jv = resolve_journal_verify(str(pm_jv_raw))
                if pm_jv != resolved_jv:
                    raise PreflightRefusal(
                        f"REFUSED_JOURNAL_VERIFY_MISMATCH: production_manifest.json journal_verify={pm_jv!r} "
                        f"!= requested --journal-verify {resolved_jv!r}"
                    )
            pm_ev = pm_existing.get("acceptance_evidence")
            if isinstance(pm_ev, dict):
                if pm_ev.get("shape") and str(pm_ev["shape"]) != str(shape):
                    raise PreflightRefusal(
                        f"REFUSED_ACCEPTANCE_EVIDENCE_MISMATCH: signed manifest acceptance_evidence.shape={pm_ev['shape']!r} != {shape!r}"
                    )
                if pm_ev.get("accum_rows") is not None and int(pm_ev["accum_rows"]) != acc_rows:
                    raise PreflightRefusal(
                        f"REFUSED_ACCEPTANCE_EVIDENCE_MISMATCH: signed manifest acceptance_evidence.accum_rows={pm_ev['accum_rows']} != {acc_rows}"
                    )
                if pm_ev.get("microbatch_rows") is not None and int(pm_ev["microbatch_rows"]) != mb_rows:
                    raise PreflightRefusal(
                        f"REFUSED_ACCEPTANCE_EVIDENCE_MISMATCH: signed manifest acceptance_evidence.microbatch_rows={pm_ev['microbatch_rows']} != {mb_rows}"
                    )
                acceptance_evidence = pm_ev
            pm_tok = pm_existing.get("measured_tok_s")
            if pm_tok is None and isinstance(pm_ev, dict):
                pm_tok = pm_ev.get("fleet_median_tok_s")
            if pm_tok is not None:
                bound_measured_tok_s = float(pm_tok)
                if measured_tok_s is not None:
                    mtok = float(measured_tok_s)
                    if abs(bound_measured_tok_s - mtok) > 0.01 * max(1.0, bound_measured_tok_s):
                        raise PreflightRefusal(
                            f"REFUSED_MEASURED_TOK_S_MISMATCH: restart --measured-tok-s {mtok} disagrees with "
                            f"signed manifest bound measured_tok_s={bound_measured_tok_s}"
                        )

    return {
        "ok": True,
        "mode": mode,
        "adopted_acceptance_run": bool(adopt_acceptance_run),
        "key_backup_pending_adopt": bool(key_backup_pending_adopt),
        "rehearsal_mode": rehearsal_mode,
        "shape": shape,
        "incarnations": incarnations,
        "journal_verify": resolved_jv,
        "corpus": effective_corpus,
        "corpus_manifest_digest": (canon_spec["manifest_digest"] if canon_spec is not None else None),
        "corpus_manifest_content_digest": (canon_spec["manifest_content_digest"] if canon_spec is not None else None),
        "corpus_manifest_merkle_root": (canon_spec["manifest_merkle_root"] if canon_spec is not None else None),
        "corpus_mix_digest": (canon_spec["mix_digest"] if canon_spec is not None else None),
        "corpus_mix_content_digest": (canon_spec["mix_content_digest"] if canon_spec is not None else None),
        "canon_corpus": canon_spec,
        "topology": {
            "trunk_homes_host": th_host,
            "microbatch_rows": mb_rows,
            "accum_rows": acc_rows,
            "use_blob_cache": blob_cache,
            "reclaim_enabled": True,
        },
        "durable_paths": durable_checks,
        "vm_swappiness": swappiness,
        "work_free_gib": work_free,
        "nas_free_gib": nas_free,
        "ram_avail_gib": ram_avail,
        "remote_host": remote_info,
        "key_backup": backup_mount,
        "key_backup_verified": backup_verified,
        "measured_tok_s": bound_measured_tok_s,
        "acceptance_evidence": acceptance_evidence,
        "lr_schedule": lr_cfg,
        "lr_schedule_digest": lr_digest,
        "schedule_summary": schedule_summary,
        "signed_run_object": signed_ro_info,
    }


def _git_info(repo_root: Path) -> dict[str, Any]:
    def _run(args: list[str]) -> str:
        try:
            return subprocess.check_output(args, cwd=str(repo_root), text=True, stderr=subprocess.DEVNULL).strip()
        except (OSError, subprocess.SubprocessError):
            return ""
    commit = _run(["git", "rev-parse", "HEAD"])
    branch = _run(["git", "rev-parse", "--abbrev-ref", "HEAD"])
    dirty = bool(_run(["git", "status", "--porcelain"]))
    return {"commit": commit, "branch": branch, "dirty": dirty}


def _read_pid_file(path: Path) -> list[int]:
    if not path.is_file():
        return []
    out: list[int] = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        tok = line.strip()
        if tok.isdigit():
            out.append(int(tok))
    return out


def _snapshot_evidence_metadata(evidence_path: Path) -> dict[str, Any]:
    """Read-only, non-refusing metadata snapshot for manifest recording after preflight already verified evidence (R4)."""
    p = Path(evidence_path)
    snap: dict[str, Any] = {"path": str(p.resolve()) if p.exists() else str(p)}
    if not p.is_file():
        snap["missing_after_preflight"] = True
        return snap
    try:
        ev = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        snap["unreadable_after_preflight"] = True
        return snap
    if not isinstance(ev, dict):
        return snap
    try:
        snap["sha256"] = _sha256_file(p)
    except OSError:
        pass
    for key in ("shape", "git_commit", "microbatch_rows", "accum_rows", "tokens_per_update"):
        if key in ev and ev[key] is not None:
            snap[key] = ev[key]
    tp = ev.get("main_train_throughput")
    if isinstance(tp, dict):
        for key in ("spark0_median_tok_s", "spark1_median_tok_s", "fleet_median_tok_s"):
            if key in tp and tp[key] is not None:
                try:
                    snap[key] = float(tp[key])
                except (TypeError, ValueError):
                    pass
    return snap


def derive_pace_baseline_meta(
    *,
    incarnations: dict[str, int] | None,
    measured_tok_s: float | None,
    run_object: dict[str, Any] | None = None,
    min_fleet_learners: int | None = None,
) -> dict[str, Any]:
    """Derive pace-alarm baseline metadata from sealed RunObject parameters and live/initial learners.

    Written into ``production_manifest.json`` by ``write_production_manifest`` so
    ``FleetHealthWatcher`` never guesses the baseline from its first sample.
    """
    if isinstance(incarnations, dict):
        n_inc = len([k for k, v in incarnations.items() if int(v or 0) > 0])
    elif isinstance(incarnations, str):
        # Range specs like "1..200" describe allowed incarnation bounds, not a participant map.
        s_inc = incarnations.strip()
        if ".." in s_inc or not s_inc:
            n_inc = 0
        else:
            n_inc = len([p for p in s_inc.split(",") if p.strip()])
    else:
        n_inc = 0
    ro = run_object if isinstance(run_object, dict) else {}
    n_sealed = 0
    cap_lim = ro.get("capability_limits")
    if isinstance(cap_lim, dict):
        subjects = cap_lim.get("subjects")
        if isinstance(subjects, list):
            n_sealed = len(subjects)
    baseline_learners = max(1, n_inc if n_inc > 0 else (n_sealed if n_sealed > 0 else 1))
    is_open = bool(ro.get("open_admission") or ro.get("learner_tier"))
    if min_fleet_learners is not None and int(min_fleet_learners) > 0:
        min_learners = int(min_fleet_learners)
    else:
        min_learners = 1 if is_open else baseline_learners
    tok_s = float(measured_tok_s) if (measured_tok_s is not None and float(measured_tok_s) > 0) else 0.0
    per_learner = tok_s / float(baseline_learners) if tok_s > 0 else 0.0
    return {
        "baseline_learners": baseline_learners,
        "min_fleet_learners": min_learners,
        "per_learner_tok_s": round(per_learner, 3) if per_learner > 0 else None,
        "planned_tok_per_hour_min": round(per_learner * float(min_learners) * 3600.0, 1) if per_learner > 0 else None,
        "planned_tok_per_hour_target": round(tok_s * 3600.0, 1) if tok_s > 0 else None,
    }


def write_production_manifest(
    *,
    work_dir: Path,
    out_path: Path | None = None,
    shape: str,
    incarnations: str,
    dataset: str,
    key_backup_dir: str,
    nas_dir: str | None = None,
    action: str = "start",
    rehearsal_mode: bool = False,
    trunk_homes_host: str = EXPECTED_TRUNK_HOMES_HOST,
    microbatch_rows: int = EXPECTED_MICROBATCH_ROWS,
    accum_rows: int = EXPECTED_ACCUM_ROWS,
    journal_verify: str | None = None,
    use_blob_cache: int = EXPECTED_USE_BLOB_CACHE,
    remote_host: str | None = None,
    lr_schedule_json: str | None = None,
    acceptance_evidence_json: str | None = None,
    verified_evidence: dict[str, Any] | None = None,
    measured_tok_s: float | None = None,
    extra_pids: dict[str, int] | None = None,
    corpus: str | None = None,
    canon_manifest: str | None = None,
    canon_mix: str | None = None,
    canon_root: str | None = None,
    val_dir: str | None = None,
    cidx_cache_dir: str | None = None,
    repo_root: Path = REPO_ROOT,
) -> dict[str, Any]:
    """Write ``production_manifest.json`` recording every PID, port, path, digest, and git commit."""
    work = Path(work_dir).resolve()
    target = Path(out_path).resolve() if out_path is not None else (work / "production_manifest.json")

    pids: dict[str, Any] = {
        "etcd_and_control": _read_pid_file(work / "s14_pids_spark0.txt"),
        "nas_exporter": _read_pid_file(work / "s14_pids_nas.txt"),
        "canon_origin": _read_pid_file(work / "s14_pids_canon_origin.txt"),
        "canon_replica": _read_pid_file(work / "s14_pids_canon_replica.txt"),
        "relay_0": _read_pid_file(work / "s14_pids_relay_0.txt"),
        "relay_1": _read_pid_file(work / "s14_pids_relay_1.txt"),
        "relay_2": _read_pid_file(work / "s14_pids_relay_2.txt"),
        "trunk_homes": _read_pid_file(work / "s14_pids_homes.txt"),
        "spark_0_learner": _read_pid_file(work / "s14_pids_s0_learner.txt"),
        "spark_1_learner": _read_pid_file(work / "s14_pids_spark1.txt"),
    }
    for k, v in (extra_pids or {}).items():
        pids[str(k)] = int(v)

    ports: dict[str, Any] = {}
    if (work / "etcd_info.json").is_file():
        ei = json.loads((work / "etcd_info.json").read_text(encoding="utf-8"))
        ports["etcd_endpoints"] = ei.get("endpoints", [])
    if (work / "cluster_info.json").is_file():
        ci = json.loads((work / "cluster_info.json").read_text(encoding="utf-8"))
        ports["relays"] = ci.get("relays", [])
    if (work / "trunk_home_config.json").is_file():
        tc = json.loads((work / "trunk_home_config.json").read_text(encoding="utf-8"))
        ports["trunk_home_status_ports"] = [
            {"home_index": h.get("home_index"), "status_port": h.get("status_port"), "dial": h.get("dial")}
            for h in (tc.get("homes") or [])
        ]
    p_ports: dict[str, int] = {}
    if (work / "participants").is_dir():
        for child in sorted((work / "participants").iterdir()):
            sp = child / "status.port"
            if sp.is_file():
                txt = sp.read_text(encoding="utf-8", errors="replace").strip()
                if txt.isdigit():
                    p_ports[child.name] = int(txt)
    ports["participant_status_ports"] = p_ports

    binding: dict[str, Any] = {}
    lr_schedule: dict[str, Any] | None = None
    lr_digest: str | None = None
    ro_jv: str | None = None
    ro_path = work / "run" / "run-object.cbor"
    if ro_path.is_file():
        try:
            from mesh.control import production_policy as _PP

            ro = _PP.verify_and_enforce_run_object_file(
                ro_path, where="production_launch:write_manifest", as_system_exit=False
            )
            binding = S.binding_of(ro)
            ro_jv = journal_verify_from_run_object(ro)
            lr_schedule = NLS.optional(ro)
            if lr_schedule is not None:
                lr_digest = NLS.schedule_digest(lr_schedule)
        except Exception:
            pass
    manifest_jv = (
        resolve_journal_verify(journal_verify)
        if journal_verify is not None and str(journal_verify).strip()
        else (ro_jv or EXPECTED_JOURNAL_VERIFY)
    )
    if not binding and (work / "prep_info.json").is_file():
        pi = json.loads((work / "prep_info.json").read_text(encoding="utf-8"))
        binding = pi.get("binding", {})
        lr_schedule = lr_schedule or pi.get("native_lr_schedule")
        if lr_schedule is not None and lr_digest is None:
            lr_digest = NLS.schedule_digest(lr_schedule)

    th_host = str(trunk_homes_host or EXPECTED_TRUNK_HOMES_HOST).strip()
    is_remote_homes = (
        th_host == "spark-1"
        and bool(remote_host)
        and str(remote_host) not in ("none", "local")
        and not rehearsal_mode
    )
    th_state_dir = f"{remote_host}:{work}/trunk_home_state" if is_remote_homes else str(work / "trunk_home_state")
    kb_resolved = Path(key_backup_dir).resolve()
    lr_backup_path = str(kb_resolved / "lr_schedule.json") if (kb_resolved / "lr_schedule.json").is_file() else (
        str(kb_resolved / "lr_schedule.json") if lr_schedule_json else None
    )

    ev_binding: dict[str, Any] | None = None
    bound_tok_s: float | None = float(measured_tok_s) if measured_tok_s is not None else None
    # R4: Evidence verification runs strictly in preflight BEFORE any process is started.
    # Post-step manifest writing NEVER re-verifies acceptance evidence or git lineage;
    # it records the preflight-verified binding (or best-effort metadata snapshot) so a
    # moved evidence file or branch switch during first-step wait cannot tear down stepping learners.
    prev_pm_verified: dict[str, Any] | None = None
    if str(action) == "restart" and target.is_file():
        try:
            _prev_loaded = json.loads(target.read_text(encoding="utf-8"))
            if isinstance(_prev_loaded, dict):
                verify_production_manifest_signature(_prev_loaded, work)
                prev_pm_verified = _prev_loaded
        except Exception:
            prev_pm_verified = None

    if isinstance(verified_evidence, dict):
        ev_binding = dict(verified_evidence)
        if bound_tok_s is None and ev_binding.get("fleet_median_tok_s") is not None:
            try:
                bound_tok_s = float(ev_binding["fleet_median_tok_s"])
            except (TypeError, ValueError):
                pass
    elif acceptance_evidence_json:
        ev_binding = _snapshot_evidence_metadata(Path(acceptance_evidence_json))
        if bound_tok_s is None and ev_binding.get("fleet_median_tok_s") is not None:
            try:
                bound_tok_s = float(ev_binding["fleet_median_tok_s"])
            except (TypeError, ValueError):
                pass
    elif prev_pm_verified is not None:
        if isinstance(prev_pm_verified.get("acceptance_evidence"), dict):
            ev_binding = prev_pm_verified["acceptance_evidence"]
        if bound_tok_s is None and prev_pm_verified.get("measured_tok_s") is not None:
            try:
                bound_tok_s = float(prev_pm_verified["measured_tok_s"])
            except (TypeError, ValueError):
                pass

    corpus_block: dict[str, Any] = {
        "mode": str(corpus or ("canon" if (canon_manifest or canon_root) else "looped")).strip().lower(),
        "manifest_digest": None,
        "manifest_content_digest": None,
        "mix_digest": None,
        "mix_content_digest": None,
        "manifest_merkle_root": None,
        "stage": None,
        "stage_tokens": None,
        "total_tokens": None,
        "budget_source": None,
        "manifest_path": str(Path(canon_manifest).resolve()) if canon_manifest else None,
        "mix_path": str(Path(canon_mix).resolve()) if canon_mix else None,
        "canon_root": str(Path(canon_root).resolve()) if canon_root else None,
        "val_dir": str(Path(val_dir).resolve()) if val_dir else None,
        "cidx_cache_dir": str(Path(cidx_cache_dir).resolve()) if cidx_cache_dir else None,
    }
    _cm_candidate: Path | None = None
    if canon_manifest and Path(canon_manifest).is_file():
        _cm_candidate = Path(canon_manifest)
    elif (work / "run" / "canon-manifest.cbor").is_file():
        _cm_candidate = work / "run" / "canon-manifest.cbor"
    elif (work / "canon_stage" / "canon-manifest.json").is_file():
        _cm_candidate = work / "canon_stage" / "canon-manifest.json"
    if _cm_candidate is not None:
        # When the run was built from --mix-weights-json (without a pre-sealed --canon-manifest),
        # _cm_candidate is the run's own newly-sealed bound manifest and canon_mix is the JSON mix file.
        _is_json_mix = False
        if canon_mix and Path(canon_mix).is_file():
            try:
                _raw_m = Path(canon_mix).read_bytes()
                json.loads(_raw_m.decode("utf-8"))
                _is_json_mix = True
            except (UnicodeDecodeError, json.JSONDecodeError):
                _is_json_mix = False
        if _is_json_mix and (canon_manifest is None or str(action) == "restart"):
            _cs = load_canon_corpus_spec(_cm_candidate, None)
            _mix_info = normalize_mix_weights_json(Path(canon_mix))
            # Verify the bound manifest matches the JSON mix weights exactly
            _man_obj = _load_manifest_dict(_cm_candidate)
            verify_manifest_matches_mix_weights(_man_obj, _mix_info["weights_int"])
            if str(action) == "restart" and prev_pm_verified is not None:
                _prev_c = prev_pm_verified.get("corpus")
                _prev_mf = (
                    str(_prev_c.get("mix_file_sha256") or "").strip().lower()
                    if isinstance(_prev_c, dict)
                    else ""
                )
                if _prev_mf and _prev_mf != _mix_info["sha256"].lower():
                    raise PreflightRefusal(
                        f"REFUSED_CANON_MIX_MISMATCH: --mix-weights-json content digest "
                        f"{_mix_info['sha256']} != signed production_manifest.json mix_file_sha256 {_prev_mf}"
                    )
            _cs["mix_source"] = "mix_weights_json"
            _cs["mix_path"] = _mix_info["path"]
            _cs["mix_file_sha256"] = _mix_info["sha256"]
        else:
            _cs = load_canon_corpus_spec(_cm_candidate, Path(canon_mix) if canon_mix else None)
            if canon_mix is None and str(action) == "restart" and prev_pm_verified is not None:
                _prev_c = prev_pm_verified.get("corpus")
                if (
                    isinstance(_prev_c, dict)
                    and _prev_c.get("mix_file_sha256")
                    and str(_prev_c.get("mix_content_digest") or "") == str(_cs.get("mix_content_digest") or "")
                ):
                    _cs["mix_file_sha256"] = _prev_c["mix_file_sha256"]
                    if _prev_c.get("mix_source"):
                        _cs["mix_source"] = _prev_c["mix_source"]
                    if _prev_c.get("mix_path") and not corpus_block.get("mix_path"):
                        corpus_block["mix_path"] = _prev_c["mix_path"]
        corpus_block.update({
            "mode": "canon",
            "manifest_digest": _cs["manifest_digest"],
            "manifest_content_digest": _cs["manifest_content_digest"],
            "manifest_file_sha256": _cs["manifest_file_sha256"],
            "manifest_merkle_root": _cs["manifest_merkle_root"],
            "mix_digest": _cs["mix_digest"],
            "mix_content_digest": _cs["mix_content_digest"],
            "mix_file_sha256": _cs["mix_file_sha256"],
            "mix_source": _cs["mix_source"],
            "domain_shares": _cs.get("domain_shares"),
            "stage": _cs["stage"],
            "stage_tokens": _cs["stage_tokens"],
            "total_tokens": _cs["total_tokens"],
            "budget_source": _cs["budget_source"],
        })
    elif corpus_block["mode"] == "canon":
        raise PreflightRefusal(
            "REFUSED_CANON_MANIFEST_MISSING: cannot sign canon production_manifest.json without a valid canon manifest"
        )

    now_dt = datetime.now(timezone.utc)
    now_utc = now_dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    now_ts = now_dt.timestamp()
    first_start_path = work / "run" / "first_start.json"
    first_started_utc: str | None = None
    if first_start_path.is_file():
        try:
            _fs_doc = json.loads(first_start_path.read_text(encoding="utf-8"))
            if isinstance(_fs_doc, dict) and _fs_doc.get("first_started_utc"):
                first_started_utc = str(_fs_doc["first_started_utc"]).strip()
        except Exception:
            first_started_utc = None
    if not first_started_utc and prev_pm_verified is not None:
        _prev_fs = prev_pm_verified.get("first_started_utc") or prev_pm_verified.get("created_utc")
        if _prev_fs:
            first_started_utc = str(_prev_fs).strip()
    if not first_started_utc:
        _bs_path = work / "run" / "bootstrap-source.cbor"
        if str(action) == "restart" and _bs_path.is_file():
            try:
                _bs_env = envelope.open_envelope(_bs_path.read_bytes())
                _bs_body = cbor.decode(_bs_env["body"]) if isinstance(_bs_env.get("body"), (bytes, bytearray)) else _bs_env.get("body")
                if isinstance(_bs_body, dict) and int(_bs_body.get("time_unix_ms", 0) or 0) > 0:
                    first_started_utc = datetime.fromtimestamp(
                        float(_bs_body["time_unix_ms"]) / 1000.0, tz=timezone.utc
                    ).strftime("%Y-%m-%dT%H:%M:%SZ")
            except Exception:
                pass
    if not first_started_utc:
        first_started_utc = now_utc
    if not first_start_path.exists():
        try:
            first_start_path.parent.mkdir(parents=True, exist_ok=True)
            _fs_dt = datetime.strptime(first_started_utc, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
            _fs_payload = {
                "schema": "fine3-run-first-start-v1",
                "first_started_utc": first_started_utc,
                "first_started_ts": _fs_dt.timestamp(),
                "run_id": binding.get("run_id") if isinstance(binding, dict) else None,
            }
            fd = os.open(str(first_start_path), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
            try:
                os.write(fd, (json.dumps(_fs_payload, indent=2, sort_keys=True) + "\n").encode("utf-8"))
                os.fsync(fd)
            finally:
                os.close(fd)
        except FileExistsError:
            pass
        except OSError:
            pass

    _ro_for_pace: dict[str, Any] | None = None
    _ro_p = work / "run" / "run-object.cbor"
    if _ro_p.is_file():
        try:
            from mesh.control import production_policy as _PP

            _ro_for_pace = _PP.verify_and_enforce_run_object_file(
                _ro_p, where="production_launch:pace_baseline", as_system_exit=False
            )
        except Exception:
            _ro_for_pace = None
    _pace_meta = derive_pace_baseline_meta(
        incarnations=incarnations,
        measured_tok_s=bound_tok_s,
        run_object=_ro_for_pace,
    )

    manifest = {
        "schema": "fine3-production-manifest-v3",
        "action": str(action),
        "rehearsal_mode": bool(rehearsal_mode),
        "created_utc": now_utc,
        "first_started_utc": first_started_utc,
        "git": _git_info(repo_root),
        "shape": shape,
        "incarnations": incarnations,
        "journal_verify": manifest_jv,
        "corpus": corpus_block,
        "topology": {
            "trunk_homes_host": th_host,
            "microbatch_rows": int(microbatch_rows),
            "accum_rows": int(accum_rows),
            "use_blob_cache": int(use_blob_cache),
            "remote_host": remote_host,
            "reclaim_enabled": True,
        },
        "binding": binding,
        "measured_tok_s": bound_tok_s,
        "baseline_learners": _pace_meta["baseline_learners"],
        "min_fleet_learners": _pace_meta["min_fleet_learners"],
        "per_learner_tok_s": _pace_meta["per_learner_tok_s"],
        "planned_tok_per_hour_min": _pace_meta["planned_tok_per_hour_min"],
        "planned_tok_per_hour_target": _pace_meta["planned_tok_per_hour_target"],
        "acceptance_evidence": ev_binding,
        "lr_schedule": lr_schedule,
        "lr_schedule_digest": lr_digest,
        "paths": {
            "repo_root": str(repo_root.resolve()),
            "work_dir": str(work),
            "keys_dir": str(work / "keys"),
            "key_backup_dir": str(kb_resolved),
            "checkpoints_dir": str(work / "participants"),
            "trunk_home_state_host": th_host,
            "trunk_home_state_dir": th_state_dir,
            "lr_schedule_json": str(Path(lr_schedule_json).resolve()) if lr_schedule_json else None,
            "lr_schedule_backup": lr_backup_path,
            "acceptance_evidence_json": str(Path(acceptance_evidence_json).resolve()) if acceptance_evidence_json else (ev_binding.get("path") if isinstance(ev_binding, dict) else None),
            "nas_dir": str(Path(nas_dir).resolve()) if nas_dir else None,
            "dataset": str(dataset),
        },
        "ports": ports,
        "pids": pids,
    }
    msig = _sign_production_manifest(manifest, work)
    if msig is None:
        raise PreflightRefusal(
            f"REFUSED_MANIFEST_SIGNATURE: cannot sign production_manifest.json without 32-byte {work / 'keys' / 'operator.seed'}"
        )
    manifest["manifest_signature"] = msig
    tmp = target.parent / f".{target.name}.{os.getpid()}.tmp"
    with open(tmp, "wb") as fh:
        fh.write(json.dumps(manifest, indent=2, sort_keys=True).encode("utf-8"))
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, target)
    print(f"PRODUCTION_MANIFEST_WRITTEN path={target} commit={manifest['git']['commit'][:12]}", flush=True)
    return manifest


def _pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def authorize_blackout_resume(
    *,
    work_dir: Path,
    root_seed_path: Path | None = None,
    etcd_endpoints: str | None = None,
    ttl_s: int = 300,
    refresh_peers: bool = True,
) -> dict[str, Any]:
    """Operator command: issue a root-signed single-use post-blackout re-entry authorization."""
    from mesh.control import blackout_resume as br
    from mesh.control.client import EtcdControlStore
    from mesh.wire.status import DynError

    work = Path(work_dir).resolve()
    run_dir = work / "run"
    if not run_dir.is_dir():
        raise PreflightRefusal(f"REFUSED_BLACKOUT_RESUME: missing run dir {run_dir}")

    # M2: Refuse if any tracked local relay/NAS-exporter PID is alive OR any relay port is listening.
    relay_pid_files = [
        work / "s14_pids_relay_0.txt",
        work / "s14_pids_relay_1.txt",
        work / "s14_pids_relay_2.txt",
        work / "s14_pids_nas.txt",
    ]
    pids_dir = work / "pids"
    if pids_dir.is_dir():
        relay_pid_files.extend(sorted(pids_dir.glob("relay-*.pid")))
    for pf in relay_pid_files:
        if not pf.is_file():
            continue
        for tok in pf.read_text(encoding="utf-8", errors="replace").split():
            if tok.isdigit() and int(tok) > 1 and _pid_alive(int(tok)):
                raise PreflightRefusal(
                    f"REFUSED_BLACKOUT_RESUME: relay process still alive ({pf.name} pid={tok}); stop all relays first"
                )
    pm_path = work / "production_manifest.json"
    if pm_path.is_file():
        try:
            mpids = (json.loads(pm_path.read_text(encoding="utf-8")).get("pids") or {})
            for rkey in ("relay_0", "relay_1", "relay_2", "nas_exporter"):
                vals = mpids.get(rkey)
                if isinstance(vals, int):
                    vals = [vals]
                for pid in (vals or []):
                    if isinstance(pid, int) and pid > 1 and _pid_alive(pid):
                        raise PreflightRefusal(
                            f"REFUSED_BLACKOUT_RESUME: relay process still alive (manifest {rkey} pid={pid}); stop all relays first"
                        )
        except (OSError, json.JSONDecodeError):
            pass
    ci_path = work / "cluster_info.json"
    if ci_path.is_file():
        import socket
        try:
            ci = json.loads(ci_path.read_text(encoding="utf-8"))
            relay_ports: set[int] = set()
            for pkey in ("backbone_ports", "discovery_ports"):
                for port in (ci.get(pkey) or []):
                    if isinstance(port, int) and 1 <= port <= 65535:
                        relay_ports.add(port)
            for ritem in (ci.get("relays") or []):
                if isinstance(ritem, dict) and isinstance(ritem.get("port"), int):
                    relay_ports.add(int(ritem["port"]))
            for port in sorted(relay_ports):
                with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
                    sock.settimeout(0.25)
                    if sock.connect_ex(("127.0.0.1", port)) == 0:
                        raise PreflightRefusal(
                            f"REFUSED_BLACKOUT_RESUME: relay port 127.0.0.1:{port} is still listening; stop all relays first"
                        )
        except PreflightRefusal:
            raise
        except (OSError, json.JSONDecodeError):
            pass

    seed_path = Path(root_seed_path).resolve() if root_seed_path else (work / "keys" / "root.seed")
    if not seed_path.is_file():
        raise PreflightRefusal(f"REFUSED_BLACKOUT_RESUME: missing root.seed at {seed_path}")
    root_seed = seed_path.read_bytes()

    endpoints_list: list[str] = []
    if etcd_endpoints:
        endpoints_list = [e.strip() for e in etcd_endpoints.split(",") if e.strip()]
    else:
        for fname in ("etcd_info.json", "cluster_info.json"):
            fp = work / fname
            if fp.is_file():
                data = json.loads(fp.read_text(encoding="utf-8"))
                eps = data.get("endpoints") or data.get("etcd_endpoints") or []
                if eps:
                    endpoints_list = [str(e) for e in eps]
                    break
    if not endpoints_list:
        raise PreflightRefusal("REFUSED_BLACKOUT_RESUME: no etcd endpoints found; pass --etcd-endpoints")

    # A run with the run's CA (every production run) takes mutual TLS at its control store: this command's own
    # client needs the CA and the control client certificate of the work tree, as the launch tool's roles do.
    # Without them it ended with StoreUnavailable ... CERTIFICATE_VERIFY_FAILED on the first production run.
    from ops.launch.fine3.launch_common import _propagate_etcd_tls_env_from_work

    _propagate_etcd_tls_env_from_work(work)
    store = EtcdControlStore(endpoints_list)
    try:
        return br.authorize_blackout_reentry(
            store,
            run_dir=run_dir,
            root_seed=root_seed,
            ttl_ms=int(ttl_s) * 1000,
            volumes_dir=(work / "volumes") if refresh_peers else None,
        )
    except DynError as exc:
        raise PreflightRefusal(f"REFUSED_BLACKOUT_RESUME: {exc.status.name}: {exc}") from exc
    finally:
        store.close()


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Fine-3 production launch preflight, key backup, and manifest")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_wlr = sub.add_parser("write-lr-schedule")
    p_wlr.add_argument("--measured-tok-s", type=float, default=None)
    p_wlr.add_argument("--acceptance-evidence-json", default=None)
    p_wlr.add_argument("--shape", default=None)
    p_wlr.add_argument("--microbatch-rows", type=int, default=None)
    p_wlr.add_argument("--accum-rows", type=int, default=None)
    p_wlr.add_argument("--out", required=True)
    p_wlr.add_argument("--run-days", type=float, default=PRODUCTION_DEFAULT_RUN_DAYS)
    p_wlr.add_argument("--warmup-hours", type=float, default=NLS.FINE3_DEFAULT_WARMUP_HOURS)
    p_wlr.add_argument("--lr-peak", type=float, default=NLS.FINE3_PEAK_LR)
    p_wlr.add_argument("--min-ratio", type=float, default=NLS.FINE3_DEFAULT_MIN_RATIO)
    p_wlr.add_argument("--s3b-step-factor", type=float, default=NLS.FINE3_S3B_STEP_FACTOR)
    p_wlr.add_argument("--canon-manifest", default=None)
    p_wlr.add_argument("--canon-mix", "--mix-weights-json", dest="canon_mix", default=None)
    p_wlr.add_argument("--canon-root", default=None)
    p_wlr.add_argument("--val-dir", default=None)
    p_wlr.add_argument("--cidx-cache-dir", default=None)

    p_pre = sub.add_parser("preflight")
    p_pre.add_argument("--mode", choices=("start", "restart"), default="start")
    p_pre.add_argument("--shape", required=True)
    p_pre.add_argument("--incarnations", required=True)
    p_pre.add_argument("--work-dir", required=True)
    p_pre.add_argument("--keys-dir", default=None)
    p_pre.add_argument("--checkpoints-dir", default=None)
    p_pre.add_argument("--key-backup-dir", required=True)
    p_pre.add_argument("--nas-dir", default=None)
    p_pre.add_argument("--nas-mount-point", default=None)
    p_pre.add_argument("--lr-schedule-json", default=None)
    p_pre.add_argument("--expected-lr-digest", default=None)
    p_pre.add_argument("--measured-tok-s", type=float, default=None)
    p_pre.add_argument("--acceptance-evidence-json", default=None)
    p_pre.add_argument("--confirm-schedule-digest", default=None)
    p_pre.add_argument("--trunk-homes-host", default=EXPECTED_TRUNK_HOMES_HOST)
    p_pre.add_argument("--microbatch-rows", type=int, default=EXPECTED_MICROBATCH_ROWS)
    p_pre.add_argument("--accum-rows", type=int, default=None)
    p_pre.add_argument("--journal-verify", default=None)
    p_pre.add_argument("--allow-unverified-trunk-installs", action="store_true")
    p_pre.add_argument("--use-blob-cache", type=int, default=EXPECTED_USE_BLOB_CACHE)
    p_pre.add_argument("--check-extra-arg", action="append", default=[])
    p_pre.add_argument("--min-work-free-gib", type=float, default=100.0)
    p_pre.add_argument("--min-nas-free-gib", type=float, default=100.0)
    p_pre.add_argument("--min-ram-avail-gib", type=float, default=16.0)
    p_pre.add_argument("--remote-host", default=None)
    p_pre.add_argument("--rehearsal-allow-shape", default=None)
    p_pre.add_argument("--rehearsal-allow-incarnations", default=None)
    p_pre.add_argument("--rehearsal-allow-tmp-path", action="store_true")
    p_pre.add_argument("--rehearsal-allow-same-device-backup", action="store_true")
    p_pre.add_argument("--rehearsal-skip-linux-host-checks", action="store_true")
    p_pre.add_argument("--adopt-acceptance-run", action="store_true")
    p_pre.add_argument("--corpus", choices=VALID_CORPUS_MODES, default=None)
    p_pre.add_argument("--canon-manifest", default=None)
    p_pre.add_argument("--canon-mix", "--mix-weights-json", dest="canon_mix", default=None)
    p_pre.add_argument("--canon-root", default=None)
    p_pre.add_argument("--val-dir", default=None)
    p_pre.add_argument("--cidx-cache-dir", default=None)
    p_pre.add_argument("--file-roots-from", default=None)
    p_pre.add_argument("--allow-looped-slice-rehearsal", action="store_true")
    p_pre.add_argument("--allow-default-planner-mix", action="store_true")
    p_pre.add_argument("--handshake-out", default=None, help="Write verified preflight handshake receipt JSON to PATH")

    p_vhs = sub.add_parser("verify-handshake", help="Verify wrapper preflight handshake before driver starts (X3)")
    p_vhs.add_argument("--handshake-file", required=True)
    p_vhs.add_argument("--token", required=True)
    p_vhs.add_argument("--work-dir", required=True)
    p_vhs.add_argument("--action", choices=("start", "restart"), required=True)
    p_vhs.add_argument("--shape", required=True)
    p_vhs.add_argument("--expected-lr-digest", default=None)
    p_vhs.add_argument("--expected-accum-rows", type=int, default=None)
    p_vhs.add_argument("--expected-journal-verify", default=None)
    p_vhs.add_argument("--max-age-s", type=float, default=600.0)

    p_bk = sub.add_parser("backup-keys")
    p_bk.add_argument("--work-dir", required=True)
    p_bk.add_argument("--key-backup-dir", required=True)
    p_bk.add_argument("--lr-schedule-json", default=None)
    p_bk.add_argument("--nas-mount-point", default=None)
    p_bk.add_argument("--rehearsal-allow-same-device-backup", action="store_true")
    p_bk.add_argument("--rehearsal-allow-tmp-path", action="store_true")

    p_vk = sub.add_parser("verify-keys")
    p_vk.add_argument("--work-dir", required=True)
    p_vk.add_argument("--key-backup-dir", required=True)
    p_vk.add_argument("--lr-schedule-json", default=None)
    p_vk.add_argument("--nas-mount-point", default=None)
    p_vk.add_argument("--rehearsal-allow-same-device-backup", action="store_true")
    p_vk.add_argument("--rehearsal-allow-tmp-path", action="store_true")

    p_vro = sub.add_parser("verify-run-object")
    p_vro.add_argument("--work-dir", required=True)
    p_vro.add_argument("--expected-lr-digest", default=None)
    p_vro.add_argument("--expected-accum-rows", type=int, default=None)
    p_vro.add_argument("--expected-journal-verify", default=None)
    p_vro.add_argument("--rehearsal-allow-shape", default=None)
    p_vro.add_argument("--adopt-acceptance-run", action="store_true")

    p_man = sub.add_parser("write-manifest")
    p_man.add_argument("--work-dir", required=True)
    p_man.add_argument("--out", default=None)
    p_man.add_argument("--shape", required=True)
    p_man.add_argument("--incarnations", required=True)
    p_man.add_argument("--dataset", required=True)
    p_man.add_argument("--key-backup-dir", required=True)
    p_man.add_argument("--nas-dir", default=None)
    p_man.add_argument("--action", default="start")
    p_man.add_argument("--rehearsal-mode", action="store_true")
    p_man.add_argument("--trunk-homes-host", default=EXPECTED_TRUNK_HOMES_HOST)
    p_man.add_argument("--microbatch-rows", type=int, default=EXPECTED_MICROBATCH_ROWS)
    p_man.add_argument("--accum-rows", type=int, default=EXPECTED_ACCUM_ROWS)
    p_man.add_argument("--journal-verify", default=None)
    p_man.add_argument("--use-blob-cache", type=int, default=EXPECTED_USE_BLOB_CACHE)
    p_man.add_argument("--remote-host", default=None)
    p_man.add_argument("--lr-schedule-json", default=None)
    p_man.add_argument("--acceptance-evidence-json", default=None)
    p_man.add_argument("--verified-evidence-json", default=None, help="JSON object carrying preflight-verified acceptance_evidence binding (R4)")
    p_man.add_argument("--measured-tok-s", type=float, default=None)
    p_man.add_argument("--corpus", choices=VALID_CORPUS_MODES, default=None)
    p_man.add_argument("--canon-manifest", default=None)
    p_man.add_argument("--canon-mix", "--mix-weights-json", dest="canon_mix", default=None)
    p_man.add_argument("--canon-root", default=None)
    p_man.add_argument("--val-dir", default=None)
    p_man.add_argument("--cidx-cache-dir", default=None)
    p_man.add_argument("--extra-pid", action="append", default=[], help="name=pid")

    p_br = sub.add_parser(
        "authorize-blackout-resume",
        help="Root-signed, single-use, fail-closed post-blackout (> T_stale) head re-entry",
    )
    p_br.add_argument("--work-dir", required=True)
    p_br.add_argument("--root-pub", default=None,
                      help="Operator-provisioned path to root.pub strictly outside the work tree (the pin the "
                           "production preflight asks for; the same as MESH_ROOT_PUBKEY_PATH)")
    p_br.add_argument("--root-seed", default=None, help="Path to 32-byte root.seed (default: <work-dir>/keys/root.seed)")
    p_br.add_argument("--etcd-endpoints", default=None, help="Comma-separated etcd client endpoints (default: from work-dir)")
    p_br.add_argument("--ttl-s", type=int, default=300, help="Authorization TTL in seconds (1..600, default 300)")
    p_br.add_argument("--skip-peer-refresh", action="store_true", help="Do not refresh expired relay peer-record.cbor files")

    p_ns = sub.add_parser("namespace-nas-path", help="Return run-ID-namespaced NAS directory (idempotent)")
    p_ns.add_argument("--base-dir", required=True)
    p_ns.add_argument("--run-id", default=None)
    p_ns.add_argument("--work-dir", default=None)
    return parser


def _enforce_production_launch_cli_policy(args: argparse.Namespace) -> None:
    """Enforce POLICY_TABLE pl_flag.* PROOF-ONLY / FORBIDDEN flags against the verified RunObject or prep_info."""
    from mesh.control import production_policy as _PP

    wdir_raw = getattr(args, "work_dir", None)
    ro: dict[str, Any] | None = None
    is_prod: bool | None = None
    if wdir_raw and str(args.cmd) != "verify-handshake":
        wdir = Path(str(wdir_raw)).resolve()
        ro_p = wdir / "run" / "run-object.cbor"
        if ro_p.is_file():
            try:
                ro = _PP.verify_and_enforce_run_object_file(
                    ro_p,
                    where=f"production_launch:{args.cmd}",
                    as_system_exit=False,
                )
            except _PP.ProductionPolicyError as exc:
                raise PreflightRefusal(str(exc)) from exc
        elif (wdir / "prep_info.json").is_file():
            try:
                pi = json.loads((wdir / "prep_info.json").read_text(encoding="utf-8"))
                if isinstance(pi, dict) and pi.get("production") is True:
                    is_prod = True
            except Exception:
                pass
    eff_prod: bool | None = (
        True if (ro is not None and ro.get("production_launch") is True)
        else (False if ro is not None else is_prod)
    )
    try:
        _PP.enforce_command_flags(
            str(args.cmd),
            args,
            ro,
            prefix="pl_flag",
            production=eff_prod,
            as_system_exit=False,
        )
    except _PP.ProductionPolicyError as exc:
        raise PreflightRefusal(str(exc)) from exc


def main(argv: list[str] | None = None) -> int:
    parser = _build_arg_parser()
    args = parser.parse_args(argv)
    if getattr(args, "root_pub", None):
        # the pin by a flag: read by the preflight exactly as the variable the command already honours
        os.environ["MESH_ROOT_PUBKEY_PATH"] = str(Path(str(args.root_pub)).resolve())
    try:
        _enforce_production_launch_cli_policy(args)
        if args.cmd == "write-lr-schedule":
            res = write_lr_schedule_file(
                out_path=Path(args.out),
                measured_tok_s=args.measured_tok_s,
                run_days=args.run_days,
                warmup_hours=args.warmup_hours,
                peak_lr=args.lr_peak,
                min_ratio=args.min_ratio,
                s3b_step_factor=args.s3b_step_factor,
                acceptance_evidence_json=Path(args.acceptance_evidence_json) if args.acceptance_evidence_json else None,
                shape=args.shape,
                microbatch_rows=args.microbatch_rows,
                accum_rows=args.accum_rows,
                canon_manifest=Path(args.canon_manifest) if args.canon_manifest else None,
                canon_mix=Path(args.canon_mix) if args.canon_mix else None,
                canon_root=Path(args.canon_root) if args.canon_root else None,
                val_dir=Path(args.val_dir) if args.val_dir else None,
                cidx_cache_dir=Path(args.cidx_cache_dir) if args.cidx_cache_dir else None,
            )
            print(f"PRODUCTION_LR_SCHEDULE_SUMMARY {json.dumps(res['summary'], sort_keys=True)}", flush=True)
            print(
                f"PRODUCTION_LR_SCHEDULE_WRITTEN path={res['path']} digest={res['schedule_digest']}",
                flush=True,
            )
            return 0
        if args.cmd == "preflight":
            res = run_preflight(
                mode=args.mode,
                shape=args.shape,
                incarnations=args.incarnations,
                work_dir=Path(args.work_dir),
                keys_dir=Path(args.keys_dir) if args.keys_dir else None,
                checkpoints_dir=Path(args.checkpoints_dir) if args.checkpoints_dir else None,
                key_backup_dir=Path(args.key_backup_dir),
                nas_dir=Path(args.nas_dir) if args.nas_dir else None,
                nas_mount_point=Path(args.nas_mount_point) if args.nas_mount_point else None,
                lr_schedule_json=Path(args.lr_schedule_json) if args.lr_schedule_json else None,
                expected_lr_digest=args.expected_lr_digest,
                measured_tok_s=args.measured_tok_s,
                acceptance_evidence_json=Path(args.acceptance_evidence_json) if args.acceptance_evidence_json else None,
                confirm_schedule_digest=args.confirm_schedule_digest,
                trunk_homes_host=args.trunk_homes_host,
                microbatch_rows=int(args.microbatch_rows),
                accum_rows=(int(args.accum_rows) if args.accum_rows is not None else None),
                journal_verify=args.journal_verify,
                allow_unverified_trunk_installs=bool(args.allow_unverified_trunk_installs),
                use_blob_cache=int(args.use_blob_cache),
                extra_args=list(args.check_extra_arg or []),
                min_work_free_gib=args.min_work_free_gib,
                min_nas_free_gib=args.min_nas_free_gib,
                min_ram_avail_gib=args.min_ram_avail_gib,
                remote_host=args.remote_host,
                rehearsal_allow_shape=args.rehearsal_allow_shape,
                rehearsal_allow_incarnations=args.rehearsal_allow_incarnations,
                rehearsal_allow_tmp_path=bool(args.rehearsal_allow_tmp_path),
                rehearsal_allow_same_device_backup=bool(args.rehearsal_allow_same_device_backup),
                rehearsal_skip_linux_host_checks=bool(args.rehearsal_skip_linux_host_checks),
                adopt_acceptance_run=bool(args.adopt_acceptance_run),
                corpus=args.corpus,
                canon_manifest=Path(args.canon_manifest) if args.canon_manifest else None,
                canon_mix=Path(args.canon_mix) if args.canon_mix else None,
                canon_root=Path(args.canon_root) if args.canon_root else None,
                val_dir=Path(args.val_dir) if args.val_dir else None,
                cidx_cache_dir=Path(args.cidx_cache_dir) if args.cidx_cache_dir else None,
                file_roots_from=Path(args.file_roots_from) if args.file_roots_from else None,
                allow_looped_slice_rehearsal=bool(args.allow_looped_slice_rehearsal),
                allow_default_planner_mix=bool(args.allow_default_planner_mix),
            )
            if args.handshake_out:
                hs = write_preflight_handshake(
                    out_path=Path(args.handshake_out),
                    preflight_result=res,
                    work_dir=Path(args.work_dir),
                )
                res["handshake_file"] = str(Path(args.handshake_out).resolve())
                res["handshake_token"] = hs["token"]
            print(f"PRODUCTION_PREFLIGHT_OK {json.dumps(res, sort_keys=True)}", flush=True)
            return 0
        if args.cmd == "verify-handshake":
            res = verify_preflight_handshake(
                handshake_file=Path(args.handshake_file),
                token=args.token,
                work_dir=Path(args.work_dir),
                action=args.action,
                shape=args.shape,
                expected_lr_digest=args.expected_lr_digest or None,
                expected_accum_rows=int(args.expected_accum_rows) if args.expected_accum_rows is not None else None,
                expected_journal_verify=args.expected_journal_verify or None,
                max_age_s=float(args.max_age_s),
            )
            print(f"PRODUCTION_HANDSHAKE_OK {json.dumps(res, sort_keys=True)}", flush=True)
            return 0
        if args.cmd == "backup-keys":
            work = Path(args.work_dir).resolve()
            res = sync_and_verify_key_backup(
                keys_dir=work / "keys",
                backup_dir=Path(args.key_backup_dir),
                run_dir=(work / "run") if (work / "run").is_dir() else None,
                work_dir=work,
                lr_schedule_json=Path(args.lr_schedule_json) if args.lr_schedule_json else None,
                mount_point=Path(args.nas_mount_point) if args.nas_mount_point else None,
                allow_same_device=bool(args.rehearsal_allow_same_device_backup),
                allow_tmp_path=bool(args.rehearsal_allow_tmp_path),
            )
            print(f"PRODUCTION_KEY_BACKUP_OK {json.dumps(res, sort_keys=True)}", flush=True)
            return 0
        if args.cmd == "verify-keys":
            work = Path(args.work_dir).resolve()
            res = verify_key_backup(
                keys_dir=work / "keys",
                backup_dir=Path(args.key_backup_dir),
                run_dir=(work / "run") if (work / "run").is_dir() else None,
                work_dir=work,
                lr_schedule_json=Path(args.lr_schedule_json) if args.lr_schedule_json else None,
                mount_point=Path(args.nas_mount_point) if args.nas_mount_point else None,
                allow_same_device=bool(args.rehearsal_allow_same_device_backup),
                allow_tmp_path=bool(args.rehearsal_allow_tmp_path),
            )
            print(f"PRODUCTION_KEY_VERIFY_OK {json.dumps(res, sort_keys=True)}", flush=True)
            return 0
        if args.cmd == "verify-run-object":
            res = verify_signed_run_object(
                Path(args.work_dir),
                expected_lr_schedule_digest=args.expected_lr_digest or None,
                expected_accum_rows=int(args.expected_accum_rows) if args.expected_accum_rows is not None else None,
                expected_journal_verify=args.expected_journal_verify or None,
                allow_shape=args.rehearsal_allow_shape,
                adopt_acceptance_run=bool(args.adopt_acceptance_run),
            )
            print(f"PRODUCTION_RUN_OBJECT_OK {json.dumps(res, sort_keys=True)}", flush=True)
            return 0
        if args.cmd == "write-manifest":
            extra: dict[str, int] = {}
            for item in args.extra_pid:
                k, v = item.split("=", 1)
                extra[k.strip()] = int(v.strip())
            parsed_verified_ev: dict[str, Any] | None = None
            if args.verified_evidence_json:
                try:
                    raw_vev = json.loads(args.verified_evidence_json)
                    if isinstance(raw_vev, dict):
                        parsed_verified_ev = raw_vev
                except json.JSONDecodeError:
                    parsed_verified_ev = None
            try:
                write_production_manifest(
                    work_dir=Path(args.work_dir),
                    out_path=Path(args.out) if args.out else None,
                    shape=args.shape,
                    incarnations=args.incarnations,
                    dataset=args.dataset,
                    key_backup_dir=args.key_backup_dir,
                    nas_dir=args.nas_dir,
                    action=args.action,
                    rehearsal_mode=bool(args.rehearsal_mode),
                    trunk_homes_host=args.trunk_homes_host,
                    microbatch_rows=int(args.microbatch_rows),
                    accum_rows=(int(args.accum_rows) if args.accum_rows is not None else None),
                    journal_verify=args.journal_verify,
                    use_blob_cache=int(args.use_blob_cache),
                    remote_host=args.remote_host,
                    lr_schedule_json=args.lr_schedule_json,
                    acceptance_evidence_json=args.acceptance_evidence_json,
                    verified_evidence=parsed_verified_ev,
                    measured_tok_s=args.measured_tok_s,
                    extra_pids=extra,
                    corpus=args.corpus,
                    canon_manifest=args.canon_manifest,
                    canon_mix=args.canon_mix,
                    canon_root=args.canon_root,
                    val_dir=args.val_dir,
                    cidx_cache_dir=args.cidx_cache_dir,
                )
            except OSError as exc:
                print(f"ALERT_PRODUCTION_MANIFEST_IO_ERROR: {exc}", file=sys.stderr, flush=True)
                return 3
            return 0
        if args.cmd == "authorize-blackout-resume":
            res = authorize_blackout_resume(
                work_dir=Path(args.work_dir),
                root_seed_path=Path(args.root_seed) if args.root_seed else None,
                etcd_endpoints=args.etcd_endpoints,
                ttl_s=int(args.ttl_s),
                refresh_peers=not bool(args.skip_peer_refresh),
            )
            print(f"BLACKOUT_REENTRY_AUTHORIZED {json.dumps(res, sort_keys=True)}", flush=True)
            return 0
        if args.cmd == "namespace-nas-path":
            rid = args.run_id
            if not rid and args.work_dir:
                ident = _resolve_run_identity(Path(args.work_dir), None)
                rid = ident.get("run_id")
            if not rid:
                raise PreflightRefusal("REFUSED_INVALID_RUN_ID: could not determine run_id")
            print(str(namespace_nas_path(Path(args.base_dir), rid)), flush=True)
            return 0
    except PreflightRefusal as exc:
        print(f"REFUSED_PRODUCTION_PREFLIGHT: {exc}", file=sys.stderr, flush=True)
        return 2
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
