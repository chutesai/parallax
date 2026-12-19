"""Closed RunObject policy binding for sealed canon corpus and validation digests.

Constant-size binding for a multi-trillion-token corpus: binds the corpus by
revision id, signed manifest CID/digest, and Merkle root (never by a flat list
of tiles), plus pinned block server / replica URLs, optional TLS cert digest,
validation artifact digests, and eval gate cadence.
"""
from __future__ import annotations

from mesh.control import schema as S
from mesh.wire import cbor
from mesh.wire.status import DynError, DynStatus as D

VAL_DIGEST_ENTRY = S.Schema(
    "canon-val-digest",
    (
        S.F("v", S.UINT),
        S.F("name", S.TSTR, max_len=128),
        S.F("sha256", S.DIGEST),
        S.F("sidecar_sha256", S.DIGEST),
        S.F("bytes", S.UINT),
        S.F("seq_len", S.UINT),
        S.F("n_windows", S.UINT),
    ),
    validator=lambda r: _check_val_entry(r),
)


def _check_val_entry(r: dict) -> None:
    if not r["name"]:
        raise DynError(D.RECORD_REJECTED, "canon val digest name must be non-empty")
    if r["seq_len"] <= 0 or r["n_windows"] <= 0:
        raise DynError(D.RECORD_REJECTED, "canon val digest geometry must be positive")
    expected_bytes = r["n_windows"] * (r["seq_len"] + 1) * 4
    if r["bytes"] != expected_bytes:
        raise DynError(D.RECORD_REJECTED, "canon val digest bytes disagree with geometry")


def _check_val_row(row: object) -> None:
    if not isinstance(row, dict) or "v" in row:
        raise DynError(D.RECORD_REJECTED, "canon val_digests row must be an unversioned map")
    VAL_DIGEST_ENTRY.validate(dict(v=1, **row))


def _check_url(url: object) -> None:
    if not isinstance(url, str) or not (url.startswith("https://") or url.startswith("http://")):
        raise DynError(D.RECORD_REJECTED, "canon block_server_urls entries must be http(s) URLs")
    if len(url) > 256:
        raise DynError(D.RECORD_REJECTED, "canon block_server_urls entry exceeds 256 bytes")


CANON_CORPUS_POLICY = S.Schema(
    "canon-corpus-policy",
    (
        S.F("v", S.UINT),
        S.F("manifest_revision", S.UINT, required=False),
        S.F("manifest_cid", S.CID),
        S.F("manifest_digest", S.DIGEST),
        S.F("manifest_merkle_root", S.DIGEST),
        S.F("tokenizer_sha256", S.DIGEST),
        S.F("stage", S.TSTR, max_len=32),
        S.F("stage_tokens", S.UINT),
        S.F(
            "block_server_urls",
            S.ARRAY,
            elem=S.F("url", S.TSTR, max_len=256, check=_check_url),
            max_len=16,
            required=False,
        ),
        S.F("server_tls_sha256", S.DIGEST, required=False),
        S.F("blocks_per_grant", S.UINT, required=False),
        S.F("eval_every_steps", S.UINT, required=False),
        S.F("eval_windows_per_node", S.UINT, required=False),
        S.F("corrupt_quarantine_threshold", S.UINT, required=False),
        S.F("grant_shards", S.UINT, required=False),
        S.F("grant_runtime", S.MAP, required=False),
        S.F("mix_weights_cid", S.CID, required=False),
        S.F("mix_weights_sha256", S.DIGEST, required=False),
        S.F(
            "val_digests",
            S.ARRAY,
            elem=S.F("val_digest", S.MAP, check=_check_val_row),
            iarray=("name",),
            max_len=32,
        ),
    ),
    validator=lambda r: _check_policy(r),
)


_GRANT_RUNTIME_BOOL_KEYS = frozenset((
    "group_commit",
    "issue_batch",
    "forward_cache",
    "auth_cache",
    "batch_retire",
))
_GRANT_RUNTIME_INT_BOUNDS: dict[str, tuple[int, int]] = {
    "collect_ms": (1, 100),
    "max_issue_batch": (1, 32),
    "max_complete_batch": (1, 32),
    "issue_backlog_cap": (1, 512),
    "complete_backlog_cap": (1, 512),
    "max_per_identity_issues": (1, 16),
    "max_per_identity_completes": (1, 32),
    "max_issues_per_identity_window": (0, 1000),
    "max_age_ms": (10_000, 86_400_000),
    "max_two_tier_issue_batch": (1, 32),
    "issue_batch_collect_ms": (1, 100),
    "issue_flood_window_ms": (100, 600_000),
    "reclaim_max_per_tick": (1, 256),
    "reclaim_budget_ms": (10, 10_000),
}
_GRANT_RUNTIME_ALLOWED = _GRANT_RUNTIME_BOOL_KEYS | frozenset(_GRANT_RUNTIME_INT_BOUNDS)


def _validate_grant_runtime(raw: dict) -> dict:
    if not isinstance(raw, dict):
        raise DynError(D.RECORD_REJECTED, "canon_corpus.grant_runtime must be a map")
    out: dict = {}
    for k, v in raw.items():
        if k not in _GRANT_RUNTIME_ALLOWED:
            raise DynError(D.RECORD_REJECTED, f"canon_corpus.grant_runtime: unknown key {k!r}")
        if k in _GRANT_RUNTIME_BOOL_KEYS:
            if type(v) is not bool:
                raise DynError(D.RECORD_REJECTED, f"canon_corpus.grant_runtime.{k} must be bool")
            out[k] = v
        else:
            lo, hi = _GRANT_RUNTIME_INT_BOUNDS[k]
            if type(v) is not int or not (lo <= v <= hi):
                raise DynError(D.RECORD_REJECTED, f"canon_corpus.grant_runtime.{k} must be in [{lo}, {hi}]")
            out[k] = v
    return out


def _check_policy(r: dict) -> None:
    if not r["stage"]:
        raise DynError(D.RECORD_REJECTED, "canon_corpus.stage must be non-empty")
    if r["stage_tokens"] <= 0:
        raise DynError(D.RECORD_REJECTED, "canon_corpus.stage_tokens must be positive")
    if not r["val_digests"]:
        raise DynError(D.RECORD_REJECTED, "canon_corpus.val_digests must bind at least one validation set")
    if "block_server_urls" in r and not r["block_server_urls"]:
        raise DynError(D.RECORD_REJECTED, "canon_corpus.block_server_urls must be non-empty when present")
    if "blocks_per_grant" in r and not (1 <= r["blocks_per_grant"] <= 32):
        raise DynError(D.RECORD_REJECTED, "canon_corpus.blocks_per_grant must be in [1, 32]")
    if "corrupt_quarantine_threshold" in r and not (1 <= r["corrupt_quarantine_threshold"] <= 16):
        raise DynError(D.RECORD_REJECTED, "canon_corpus.corrupt_quarantine_threshold must be in [1, 16]")
    if "grant_shards" in r and not (1 <= r["grant_shards"] <= 16):
        raise DynError(D.RECORD_REJECTED, "canon_corpus.grant_shards must be in [1, 16]")
    if "grant_runtime" in r:
        _validate_grant_runtime(r["grant_runtime"])
    if ("mix_weights_cid" in r) != ("mix_weights_sha256" in r):
        raise DynError(D.RECORD_REJECTED, "canon_corpus.mix_weights_cid and mix_weights_sha256 must be paired")


def build_policy(
    *,
    manifest_cid: bytes,
    manifest_digest: bytes,
    manifest_merkle_root: bytes,
    tokenizer_sha256: bytes,
    stage: str,
    stage_tokens: int,
    val_digests: list[dict],
    manifest_revision: int = 0,
    block_server_urls: list[str] | None = None,
    server_tls_sha256: bytes | None = None,
    blocks_per_grant: int | None = None,
    eval_every_steps: int | None = None,
    eval_windows_per_node: int | None = None,
    corrupt_quarantine_threshold: int | None = None,
    grant_shards: int | None = None,
    grant_runtime: dict | None = None,
    mix_weights_cid: bytes | None = None,
    mix_weights_sha256: bytes | None = None,
) -> dict:
    """Construct and strictly validate a RunObject ``canon_corpus`` policy map."""
    rows = cbor.sorted_iarray(
        [
            {
                "name": str(row["name"]),
                "sha256": bytes(row["sha256"]),
                "sidecar_sha256": bytes(row["sidecar_sha256"]),
                "bytes": int(row["bytes"]),
                "seq_len": int(row["seq_len"]),
                "n_windows": int(row["n_windows"]),
            }
            for row in val_digests
        ],
        ("name",),
    )
    policy: dict = {
        "v": 1,
        "manifest_revision": int(manifest_revision),
        "manifest_cid": bytes(manifest_cid),
        "manifest_digest": bytes(manifest_digest),
        "manifest_merkle_root": bytes(manifest_merkle_root),
        "tokenizer_sha256": bytes(tokenizer_sha256),
        "stage": str(stage),
        "stage_tokens": int(stage_tokens),
        "val_digests": rows,
    }
    if block_server_urls is not None:
        policy["block_server_urls"] = [str(u).rstrip("/") for u in block_server_urls]
    if server_tls_sha256 is not None:
        policy["server_tls_sha256"] = bytes(server_tls_sha256)
    if blocks_per_grant is not None:
        policy["blocks_per_grant"] = int(blocks_per_grant)
    if eval_every_steps is not None:
        policy["eval_every_steps"] = int(eval_every_steps)
    if eval_windows_per_node is not None:
        policy["eval_windows_per_node"] = int(eval_windows_per_node)
    if corrupt_quarantine_threshold is not None:
        policy["corrupt_quarantine_threshold"] = int(corrupt_quarantine_threshold)
    if grant_shards is not None:
        gs = int(grant_shards)
        if not (1 <= gs <= 16):
            raise DynError(D.RECORD_REJECTED, "canon_corpus.grant_shards must be in [1, 16]")
        if gs > 1:
            policy["grant_shards"] = gs
    if grant_runtime is not None:
        policy["grant_runtime"] = _validate_grant_runtime(dict(grant_runtime))
    if mix_weights_cid is not None:
        policy["mix_weights_cid"] = bytes(mix_weights_cid)
    if mix_weights_sha256 is not None:
        policy["mix_weights_sha256"] = bytes(mix_weights_sha256)
    return CANON_CORPUS_POLICY.validate(policy)


def validate(record: dict) -> dict:
    if "canon_corpus" not in record:
        raise DynError(D.MISSING_FIELD, "canon_corpus required")
    return CANON_CORPUS_POLICY.validate(record["canon_corpus"])


def optional(record: dict) -> dict | None:
    if "canon_corpus" not in record:
        return None
    return CANON_CORPUS_POLICY.validate(record["canon_corpus"])


def grant_shard_count(run_object: dict | None) -> int:
    """Return sealed grant shard count (default 1, identical to 589306942)."""
    if not isinstance(run_object, dict):
        return 1
    pol = run_object.get("canon_corpus")
    if not isinstance(pol, dict):
        return 1
    raw = pol.get("grant_shards")
    if raw is None:
        return 1
    n = int(raw)
    if not (1 <= n <= 16):
        raise DynError(D.RECORD_REJECTED, "canon_corpus.grant_shards must be in [1, 16]")
    return n


def grant_runtime_config(run_object: dict | None) -> dict:
    """Resolve effective grant runtime parameters exclusively from the sealed RunObject.

    Never reads environment variables. On legacy sealed runs (neither ``open_admission``
    nor ``learner_tier``), all dynamic optimizations default OFF (identical to 589306942).
    """
    is_dyn = bool(
        isinstance(run_object, dict)
        and (run_object.get("open_admission") or run_object.get("learner_tier"))
    )
    cfg: dict = {
        "group_commit": is_dyn,
        "issue_batch": is_dyn,
        "forward_cache": is_dyn,
        "auth_cache": is_dyn,
        "collect_ms": 8,
        "max_issue_batch": 8,
        "max_complete_batch": 4,
        "issue_backlog_cap": 32,
        "complete_backlog_cap": 48,
        "max_per_identity_issues": 2,
        "max_per_identity_completes": 4,
        "max_issues_per_identity_window": 40,
        "max_age_ms": None,
        # Formerly an environment switch and constants in the code; sealed with these defaults.
        "batch_retire": True,
        "max_two_tier_issue_batch": 6,
        "issue_batch_collect_ms": 2,
        "issue_flood_window_ms": 10_000,
        "reclaim_max_per_tick": 4,
        "reclaim_budget_ms": 250,
    }
    if isinstance(run_object, dict):
        pol = run_object.get("canon_corpus")
        if isinstance(pol, dict) and isinstance(pol.get("grant_runtime"), dict):
            validated = _validate_grant_runtime(pol["grant_runtime"])
            cfg.update(validated)
    return cfg


def shard_for_participant(participant_id: str, shard_count: int) -> int:
    """Deterministic consistent-hash shard assignment for a participant_id."""
    k = int(shard_count)
    if k <= 1:
        return 0
    import hashlib
    h = hashlib.sha256(str(participant_id).encode("utf-8")).digest()
    return int.from_bytes(h[:8], "big") % k
