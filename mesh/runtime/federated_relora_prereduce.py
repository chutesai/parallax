"""Intra-node pre-reduce of delta evidence rows (D1b, /8 evidence uplink).

Eight composers on one box each ship structurally identical evidence for the
same key over the same NIC. On the delta wire their contributions CAN be
merged before the WAN: the node leader collects the members' delta rows from
a /dev/shm spool, forms each member's matrix-space delta

    dM_i = M(reference_i + dequant(delta_i)) - M(reference_i)

(the exact quantity the owner's anchor subtraction would recover), averages
them, and re-factors the mean back to rank r with a QR + small-core SVD.
One row per node crosses the WAN instead of eight. Factor rows are bilinear
in their halves, so the mean CANNOT be taken in row space -- only in matrix
space -- which is why members also spool their reference rows (intra-node
bytes are free).

Truncation is the one lossy step: the mean of n rank<=2r deltas has rank up
to 2nr and only its top r survives. The discarded tail is the DISAGREEMENT
between local composers, it is measured (`truncation_rel_err`) and reported,
and it is bounded relative to the delta -- never the absolute head.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass
from pathlib import Path

import torch

from mesh.runtime.async_expert_state import ExpertStateKey
from mesh.runtime.federated_relora_evidence import (
    EncodedFederatedHeadEvidence,
    FederatedHeadEvidence,
    FederatedHeadEvidenceError,
    encode_federated_head_evidence,
)

_SPOOL_SUFFIX = ".fhe"


@dataclass(frozen=True)
class SpooledEvidence:
    artifact: FederatedHeadEvidence
    reference_row: torch.Tensor  # bf16, [factor_width]
    path: Path
    spooled_at: float


def spool_write(
    directory: Path | str,
    artifact: FederatedHeadEvidence,
    reference_row: torch.Tensor,
) -> Path:
    """Atomically spool one member delta artifact plus its reference row."""
    if artifact.manifest.semantics != "delta":
        raise FederatedHeadEvidenceError(
            "only delta evidence rows can be pre-reduced"
        )
    reference = reference_row.detach().reshape(-1).to("cpu", torch.bfloat16)
    if reference.numel() != artifact.manifest.factor_width:
        raise FederatedHeadEvidenceError(
            "spooled reference row width does not match the artifact"
        )
    return spool_write_staged(
        directory,
        artifact,
        reference.contiguous().view(torch.uint8).numpy().tobytes(),
    )


def spool_write_staged(
    directory: Path | str,
    artifact: FederatedHeadEvidence,
    reference_bytes: bytes,
) -> Path:
    """Spool a delta artifact whose reference row is ALREADY serialized.

    WS-B F3b: the evidence-prepare worker stages the reference row bytes on
    its own CUDA stream at encode time, so the publish worker commits plain
    CPU bytes here instead of paying a default-stream D2H per artifact. The
    file format is byte-identical to ``spool_write``.
    """
    manifest = artifact.manifest
    if manifest.semantics != "delta":
        raise FederatedHeadEvidenceError(
            "only delta evidence rows can be pre-reduced"
        )
    reference_bytes = bytes(reference_bytes)
    if len(reference_bytes) != manifest.factor_width * 2:
        raise FederatedHeadEvidenceError(
            "spooled reference row width does not match the artifact"
        )
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    name = (
        f"l{manifest.key.layer_index}_e{manifest.key.expert_id}"
        f"_v{manifest.base_version}_c{manifest.composer_id}"
        f"_s{manifest.snapshot_sequence}{_SPOOL_SUFFIX}"
    )
    frame = artifact.to_bytes() + reference_bytes
    target = directory / name
    temporary = directory / f".{name}.tmp{os.getpid()}"
    temporary.write_bytes(frame)
    os.replace(temporary, target)
    return target


def spool_scan(
    directory: Path | str,
) -> dict[tuple[ExpertStateKey, int], list[SpooledEvidence]]:
    """Group spooled member rows by (key, base_version)."""
    directory = Path(directory)
    if not directory.is_dir():
        return {}
    groups: dict[tuple[ExpertStateKey, int], list[SpooledEvidence]] = {}
    for path in sorted(directory.glob(f"*{_SPOOL_SUFFIX}")):
        try:
            raw = path.read_bytes()
            artifact_frame_end = _frame_length(raw)
            artifact = FederatedHeadEvidence.from_bytes(
                raw[:artifact_frame_end]
            )
            width = artifact.manifest.factor_width
            reference_raw = raw[artifact_frame_end:]
            if len(reference_raw) != width * 2:
                raise FederatedHeadEvidenceError(
                    "spooled reference row is truncated"
                )
            reference = (
                torch.frombuffer(bytearray(reference_raw), dtype=torch.uint16)
                .clone()
                .view(torch.bfloat16)
            )
        except (OSError, FederatedHeadEvidenceError):
            # Torn or foreign file: leave it; cleanup prunes by age.
            continue
        entry = SpooledEvidence(
            artifact=artifact,
            reference_row=reference,
            path=path,
            spooled_at=path.stat().st_mtime,
        )
        groups.setdefault(
            (artifact.manifest.key, artifact.manifest.base_version), []
        ).append(entry)
    return groups


def spool_cleanup_siblings(
    current: Path | str, *, max_age_s: float = 900.0
) -> int:
    """Prune OTHER generations' epoch-scoped spool dirs beside `current`.

    The spool lives in /dev/shm, which outlives trainers; each fleet
    generation spools under its own epoch subdirectory, so dead generations
    leave dirs behind. Ages out their files and removes emptied dirs.
    """
    current = Path(current)
    parent = current.parent
    if not parent.is_dir():
        return 0
    removed = 0
    # Sibling epochs of this run, then (start023 row 99) other runs' spool
    # trees under the shared root: dead generations were never pruned.
    candidates = [e for e in parent.iterdir() if e.is_dir() and e != current]
    root = parent.parent
    if root.name == "mesh_evidence_prereduce":
        for other_run in root.iterdir():
            if other_run != parent and other_run.is_dir():
                candidates.extend(e for e in other_run.iterdir() if e.is_dir())
                candidates.append(other_run)
    for entry in candidates:
        if not entry.is_dir() or entry == current:
            continue
        removed += spool_cleanup(entry, max_age_s=max_age_s)
        try:
            entry.rmdir()  # only succeeds once empty
        except OSError:
            pass
    return removed


def spool_scan_cached(
    directory: Path | str,
    cache: dict[str, tuple[tuple[int, int], SpooledEvidence]],
) -> dict[tuple[ExpertStateKey, int], list[SpooledEvidence]]:
    """`spool_scan`, but unchanged files are not re-read or re-decoded.

    WS-B F1: the on-thread scan re-read AND re-decoded every spool file on
    every poll, O(backlog) even when no group was ready. Spool files are
    immutable once `os.replace` lands them, so (name, size, mtime_ns)
    identifies content exactly; the cache is owned by the single prereduce
    worker thread and never shared.
    """
    directory = Path(directory)
    if not directory.is_dir():
        cache.clear()
        return {}
    groups: dict[tuple[ExpertStateKey, int], list[SpooledEvidence]] = {}
    seen: set[str] = set()
    for path in sorted(directory.glob(f"*{_SPOOL_SUFFIX}")):
        name = path.name
        try:
            stat = path.stat()
        except OSError:
            continue
        seen.add(name)
        signature = (int(stat.st_size), int(stat.st_mtime_ns))
        held = cache.get(name)
        if held is not None and held[0] == signature:
            entry = held[1]
        else:
            try:
                raw = path.read_bytes()
                artifact_frame_end = _frame_length(raw)
                artifact = FederatedHeadEvidence.from_bytes(
                    raw[:artifact_frame_end]
                )
                width = artifact.manifest.factor_width
                reference_raw = raw[artifact_frame_end:]
                if len(reference_raw) != width * 2:
                    raise FederatedHeadEvidenceError(
                        "spooled reference row is truncated"
                    )
                reference = (
                    torch.frombuffer(
                        bytearray(reference_raw), dtype=torch.uint16
                    )
                    .clone()
                    .view(torch.bfloat16)
                )
            except (OSError, FederatedHeadEvidenceError):
                # Torn or foreign file: leave it; cleanup prunes by age.
                # Never cached -- a later completed write changes the
                # signature anyway, but a decode failure must retry.
                seen.discard(name)
                continue
            entry = SpooledEvidence(
                artifact=artifact,
                reference_row=reference,
                path=path,
                spooled_at=stat.st_mtime,
            )
            cache[name] = (signature, entry)
        groups.setdefault(
            (entry.artifact.manifest.key, entry.artifact.manifest.base_version),
            [],
        ).append(entry)
    for name in tuple(cache):
        if name not in seen:
            del cache[name]
    return groups


def claim_cohort(
    directory: Path | str,
    key: ExpertStateKey,
    base_version: int,
    *,
    ttl_s: float = 300.0,
) -> tuple[Path, str] | None:
    """Take the exclusive in-flight claim for one cohort build (WS-B F1).

    Returns (claim_path, token) or None. The claim file is created
    atomically (O_CREAT|O_EXCL, the exclusive analogue of the spool's
    atomic-rename publish); a second builder -- e.g. a rerun scan job after
    a worker crash mid-build -- gets None and skips the cohort instead of
    double-building it. A crash leaves the claim behind, so claims expire
    after ``ttl_s`` and `spool_cleanup` also prunes them by age.

    The TOKEN makes the pathname lock ownership-safe (Review WS-B review):
    a holder whose claim expired and was retaken must observe the loss via
    `claim_is_held` instead of shipping a row the new holder also built,
    and `release_claim` refuses to unlink a claim it no longer owns.
    """
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    claim = directory / (
        f".claim_l{key.layer_index}_e{key.expert_id}_v{int(base_version)}"
    )
    token = f"{os.getpid()}:{time.time_ns()}:{os.urandom(4).hex()}"
    for _attempt in range(2):
        try:
            handle = os.open(claim, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            try:
                age = time.time() - claim.stat().st_mtime
            except OSError:
                continue  # released between open and stat: retry once
            if age <= ttl_s:
                return None
            claim.unlink(missing_ok=True)
            continue
        try:
            os.write(handle, token.encode("ascii"))
        finally:
            os.close(handle)
        return claim, token
    return None


def claim_is_held(claim: Path | None, token: str) -> bool:
    if claim is None:
        return False
    try:
        return Path(claim).read_text() == token
    except OSError:
        return False


def refresh_claim(claim: Path | None, token: str) -> bool:
    """Keep a live claim from TTL-expiring while its row awaits shipping."""
    if not claim_is_held(claim, token):
        return False
    try:
        os.utime(claim)
    except OSError:
        return False
    return True


def release_claim(claim: Path | None, token: str | None = None) -> None:
    if claim is None:
        return
    if token is not None and not claim_is_held(claim, token):
        # Expired and retaken: the new holder owns the pathname now.
        return
    try:
        Path(claim).unlink(missing_ok=True)
    except OSError:
        pass


def spool_cleanup(directory: Path | str, *, max_age_s: float = 900.0) -> int:
    directory = Path(directory)
    if not directory.is_dir():
        return 0
    horizon = time.time() - max_age_s
    removed = 0
    for path in directory.iterdir():
        try:
            if path.stat().st_mtime < horizon:
                path.unlink(missing_ok=True)
                removed += 1
        except OSError:
            continue
    return removed


def _frame_length(raw: bytes) -> int:
    from mesh.runtime.federated_relora_evidence import _FRAME_HEADER

    if len(raw) < _FRAME_HEADER.size:
        raise FederatedHeadEvidenceError("truncated spool frame")
    _magic, header_bytes = _FRAME_HEADER.unpack_from(raw)
    import json as _json

    header_end = _FRAME_HEADER.size + int(header_bytes)
    manifest = _json.loads(raw[_FRAME_HEADER.size : header_end])
    return header_end + int(manifest["payload_bytes"])


@torch.no_grad()
def _truncate_stacked(
    b_stack: torch.Tensor,  # [out, k]
    a_stack: torch.Tensor,  # [k, in]
    rank: int,
) -> tuple[torch.Tensor, torch.Tensor, float, float]:
    """Best rank-`rank` factorization of b_stack @ a_stack, without densifying.

    Returns (B' [out, rank], A' [rank, in], kept_energy, total_energy) where
    energy is the squared Frobenius mass of the singular spectrum.
    """
    q_b, r_b = torch.linalg.qr(b_stack, mode="reduced")
    q_a, r_a = torch.linalg.qr(a_stack.transpose(0, 1), mode="reduced")
    core = r_b @ r_a.transpose(0, 1)
    u, s, vh = torch.linalg.svd(core, full_matrices=False)
    keep = min(rank, s.numel())
    total_energy = float(s.square().sum())
    kept_energy = float(s[:keep].square().sum())
    root = s[:keep].clamp_min(0.0).sqrt()
    b_out = q_b @ (u[:, :keep] * root[None, :])
    a_out = (root[:, None] * vh[:keep]) @ q_a.transpose(0, 1)
    if keep < rank:
        b_out = torch.nn.functional.pad(b_out, (0, rank - keep))
        a_out = torch.nn.functional.pad(a_out, (0, 0, 0, rank - keep))
    return b_out, a_out, kept_energy, total_energy


@torch.no_grad()
def build_node_evidence(
    entries: list[SpooledEvidence],
    runtime,
    *,
    run_id: str,
    membership_epoch: int,
    source_step: int,
    codec: str,
    block_size: int,
    rotation_seed: int,
    weighting: str = "uniform",
    node_error_feedback: "torch.Tensor | None" = None,
    matrix_residual: "list[tuple[torch.Tensor, torch.Tensor]] | None" = None,
    residual_rank: int = 0,
    preserve_initial_tail: bool | None = None,
    adapter_scaling: str = "classic",
) -> "tuple[EncodedFederatedHeadEvidence, dict[str, float], list | None]":
    """Reduce one node's member delta rows into a single rank-r delta row.

    Matrix-domain error feedback (2026-08-23, jury-agreed design, verified by
    simulation). The owner applies the node row as the bilinear product
    `b @ a` (`federated_relora.py:~6501`), so a residual carried in FACTOR
    coordinates does not telescope the MATRIX the model receives -- each
    window's factors are a fresh SVD basis, and a carried factor residual
    lands in an unrelated basis and becomes noise (measured: worse than no
    EF, 20/20 seeds). `node_error_feedback` is therefore IGNORED for the
    node row and kept only for signature compatibility.

    The correct residual is in the matrix domain and never densified:
        G      = b a + B_e A_e            (this window's mean + carried residual)
        ship   = Quant(SVD_r(G))          (hq4 on the re-truncated factors)
        E_next = G - b_q a_q              (stored factored at rank k)
    `matrix_residual` is (B_e, A_e) from this node's PREVIOUS shipped row for
    the same key; the function returns the new (B_e, A_e) as the third
    element. The quantisation error of a rank-r product has rank <= 2r
    exactly (verified numerically), so `residual_rank = 2r` captures the
    quantiser losslessly before factor casting when G itself has rank r.
    With a larger-rank G, truncating E to 2r is an approximation: discarded
    energy is reported, and bf16 casting adds further rounding. Legacy mode
    drops the initial member-mean SVD tail. preserve_initial_tail instead
    includes that tail and the previous residual before the first SVD.

    Simulated (ReLoRA-shaped deltas, production dims, 4-bit): bf16 0.2675,
    hq4 no-EF 0.2773, hq4 + this residual 0.2693 relative matrix error.

    LIMITATION (Review review 2, P1 #7): the owner applies a fold-dependent
    weight to the node row (participant_count / total, which changes on
    straggler folds even under uniform member weighting). The residual is
    carried in the UNWEIGHTED domain, so the correction is
    w_{t+1}*E_t against a debt of w_t*E_t -- exact only when the fold
    participation is constant. Measured under 4/3/2-node straggler folds it
    still recovers ~64% of the quantisation gap (hq4 no-EF +0.0116 rel err,
    I1 +0.0042) and is never worse than no EF, so it stays default ON; a
    weight-aware residual would need the NEXT fold's weight, unknown at ship.

    The CALLER owns the residual's lifetime: commit on owner consume (not
    WAN ACK), drop on base-version bump / re-anchor, persist across resume.
    """
    if not entries:
        raise FederatedHeadEvidenceError("cannot pre-reduce an empty cohort")
    manifests = [entry.artifact.manifest for entry in entries]
    if len({m.fold_policy_version for m in manifests}) != 1:
        raise FederatedHeadEvidenceError("cannot pre-reduce captures from different fold policies")
    if len({(m.fold_window_index, m.fold_window_tokens, m.fold_window_origin) for m in manifests}) != 1:
        raise FederatedHeadEvidenceError("cannot pre-reduce captures from different fleet windows")
    # Identity backstop BEFORE any aggregation: the node row is re-encoded
    # with the caller's (run_id, membership_epoch), so a stale-generation
    # member row folded here would emerge stamped with the CURRENT identity
    # -- laundered past the epoch fence. The spool is epoch-scoped so this
    # should never fire; if it does, the whole cohort is suspect.
    if any(
        m.run_id != run_id or m.membership_epoch != membership_epoch
        for m in manifests
    ):
        raise FederatedHeadEvidenceError(
            "pre-reduce cohort crosses fleet identity (run or epoch)"
        )
    foreign = sorted({m.adapter_scaling for m in manifests if m.adapter_scaling != adapter_scaling})
    if foreign:
        # rsLoRA (2026-09-21): a node row is stamped with the caller's scaling, so a member trained
        # under the other one would be laundered past the owner's inbox fence. Refuse the cohort.
        raise FederatedHeadEvidenceError(
            f"cannot pre-reduce captures trained under adapter scaling {foreign} into a "
            f"{adapter_scaling!r} node row"
        )
    key = manifests[0].key
    base_version = manifests[0].base_version
    width = manifests[0].factor_width
    if any(
        m.key != key
        or m.base_version != base_version
        or m.factor_width != width
        or m.semantics != "delta"
        for m in manifests
    ):
        raise FederatedHeadEvidenceError(
            "pre-reduce cohort must share key, version, width, and semantics"
        )
    if len({m.composer_id for m in manifests}) != len(manifests):
        # A member re-capturing the same base version before the leader ships
        # is routine (fold retries, late acks). Raising here discarded the
        # ENTIRE cohort -- all members' evidence for the window (2026-08-07
        # audit). Keep each composer's newest snapshot instead.
        newest: dict[int, SpooledEvidence] = {}
        for entry in entries:
            entry_manifest = entry.artifact.manifest
            held = newest.get(int(entry_manifest.composer_id))
            if (
                held is None
                or int(held.artifact.manifest.snapshot_sequence)
                < int(entry_manifest.snapshot_sequence)
            ):
                newest[int(entry_manifest.composer_id)] = entry
        entries = list(newest.values())
    entries = sorted(entries, key=lambda e: e.artifact.manifest.composer_id)
    # Base-identity gate (round-3 #3): a member whose bank CONTENT diverged
    # from the cohort at the same version is wrong-base evidence; folding it
    # through the node mean would launder it past the owner's checksum
    # admission (the node row carries ONE checksum). Keep the largest
    # checksum-agreeing group deterministically (ties break to the smallest
    # checksum); dropped members re-capture after repair. Members without a
    # checksum ("" -- pre-field senders) form their own group so a mixed
    # fleet still reduces.
    checksum_groups: dict[str, list[SpooledEvidence]] = {}
    for entry in entries:
        checksum_groups.setdefault(
            entry.artifact.manifest.base_checksum, []
        ).append(entry)
    if len(checksum_groups) > 1:
        majority_checksum = min(
            checksum_groups,
            key=lambda value: (-len(checksum_groups[value]), value),
        )
        dropped = [
            int(entry.artifact.manifest.composer_id)
            for value, group in checksum_groups.items()
            if value != majority_checksum
            for entry in group
        ]
        print(
            "[prereduce-wrong-base] dropped member(s) "
            f"{sorted(dropped)} for {entries[0].artifact.manifest.key.wire_key}"
            f" at v{entries[0].artifact.manifest.base_version}: base "
            "checksum disagrees with the node majority",
            flush=True,
        )
        entries = sorted(
            checksum_groups[majority_checksum],
            key=lambda e: e.artifact.manifest.composer_id,
        )
    manifests = [entry.artifact.manifest for entry in entries]

    if preserve_initial_tail is None:
        preserve_initial_tail = os.environ.get('MESH_PREREDUCE_INITIAL_TAIL_EF', '0') == '1'
    if preserve_initial_tail and residual_rank <= 0:
        raise FederatedHeadEvidenceError('initial-tail EF requires a positive residual rank')
    counts = torch.tensor(
        [float(m.assignment_count) for m in manifests], dtype=torch.float64
    )
    if weighting == "uniform":
        weights = torch.ones(len(entries), dtype=torch.float64)
    elif weighting in {"assignment", "sqrt_assignment"}:
        weights = counts.sqrt() if weighting == "sqrt_assignment" else counts
        if float(weights.sum()) <= 0.0:
            weights = torch.ones(len(entries), dtype=torch.float64)
    else:
        raise FederatedHeadEvidenceError(
            f"unsupported pre-reduce weighting {weighting!r}"
        )
    weights = (weights / weights.sum()).float()

    # Reconstruct each member's absolute and reference rows, then factor the
    # weighted mean of their bilinear deltas per projection.
    absolute_rows = torch.stack(
        [
            entry.reference_row.float()
            + entry.artifact.decode_factor_row().float()
            for entry in entries
        ]
    )
    reference_rows = torch.stack(
        [entry.reference_row.float() for entry in entries]
    )
    new_parts = runtime.unpack_factor_rows(absolute_rows)
    ref_parts = runtime.unpack_factor_rows(reference_rows)
    rank = int(runtime.rank)
    node_row_parts: list[torch.Tensor] = []
    kept_energy = 0.0
    total_energy = 0.0
    original_stacks = []
    for a_new, b_new, a_ref, b_ref in zip(
        new_parts[::2],
        new_parts[1::2],
        ref_parts[::2],
        ref_parts[1::2],
        strict=True,
    ):
        # dM = sum_i w_i (B_new,i A_new,i - B_ref,i A_ref,i), expressed as a
        # stacked factorization so the dense matrix is never materialized.
        n = a_new.shape[0]
        b_blocks = []
        a_blocks = []
        for i in range(n):
            w = float(weights[i])
            b_blocks.append(b_new[i].float() * w)
            a_blocks.append(a_new[i].float())
            b_blocks.append(b_ref[i].float() * (-w))
            a_blocks.append(a_ref[i].float())
        b_stack = torch.cat(b_blocks, dim=1)
        a_stack = torch.cat(a_blocks, dim=0)
        if preserve_initial_tail and matrix_residual is not None:
            if len(matrix_residual) != len(new_parts) // 2:
                raise FederatedHeadEvidenceError('matrix residual projection count mismatch')
            rb, ra = matrix_residual[len(original_stacks)]
            if rb.numel() and ra.numel():
                b_stack = torch.cat([b_stack, rb.float()], dim=1)
                a_stack = torch.cat([a_stack, ra.float()], dim=0)
        original_stacks.append((b_stack, a_stack))
        b_out, a_out, kept, total = _truncate_stacked(b_stack, a_stack, rank)
        node_row_parts.append(a_out.reshape(-1))
        node_row_parts.append(b_out.reshape(-1))
        kept_energy += kept
        total_energy += total
    node_row = torch.cat(node_row_parts)
    if node_row.numel() != width:
        raise FederatedHeadEvidenceError(
            "pre-reduced node row width mismatch"
        )
    truncation_rel_err = (
        float(max(0.0, 1.0 - kept_energy / total_energy)) ** 0.5
        if total_energy > 0.0
        else 0.0
    )

    # Codec: honor the caller's wire format WITH node-level error feedback.
    # Without EF, a second quantisation on the already-truncated row is the
    # 2026-08-07 regression, so: no residual supplied => stay lossless bf16.
    # With a residual (or an explicit zero residual from a caller that owns
    # the store) => the block-quantised codec with compensation.
    # `block_size=1` is what the bf16 path used; hq4/i8 require the runtime's
    # real power-of-two block size (the encoder raises otherwise).
    if codec in {"hq4", "i8"} and matrix_residual is not None:
        node_codec = codec
        node_block_size = int(block_size)
    else:
        node_codec = "bf16"
        node_block_size = 1

    # Matrix-domain residual fold-in: G = b a + B_e A_e, re-truncated to r.
    # Done per projection on the stacked factors (never densified).
    # Stacked, UN-truncated G = b a + B_e A_e per projection, kept so E_next
    # is formed against G itself (Review review 2 blocker 2: forming it from
    # the re-truncated factors LOSES the re-truncation tail instead of
    # delaying it -- rank(G) <= 3r, so the tail has rank <= 2r and fits
    # residual_rank=2r only if G is what we subtract from).
    g_stacks: list[tuple[torch.Tensor, torch.Tensor]] | None = original_stacks if preserve_initial_tail else None
    if matrix_residual is not None and node_codec != "bf16" and not preserve_initial_tail:
        # matrix_residual: list of (B_e [out,k], A_e [k,in]) per projection.
        # Projections differ in shape (up: d_in->inter, down: inter->d_in),
        # so the residual is kept per projection, never concatenated.
        n_proj = len(node_row_parts) // 2
        if len(matrix_residual) == n_proj:
            merged_parts: list[torch.Tensor] = []
            g_stacks = []
            for pi in range(n_proj):
                a_cur = node_row_parts[2 * pi].reshape(rank, -1)
                b_cur = node_row_parts[2 * pi + 1].reshape(-1, rank)
                rb, ra = matrix_residual[pi]
                if rb.numel() and ra.numel():
                    g_b = torch.cat([b_cur, rb.float()], dim=1)
                    g_a = torch.cat([a_cur, ra.float()], dim=0)
                    b_re, a_re, _k, _t = _truncate_stacked(g_b, g_a, rank)
                else:
                    g_b, g_a = b_cur, a_cur
                    b_re, a_re = b_cur, a_cur
                g_stacks.append((g_b, g_a))
                merged_parts.append(a_re.reshape(-1))
                merged_parts.append(b_re.reshape(-1))
            node_row_parts = merged_parts
            node_row = torch.cat(node_row_parts)
    encoded = encode_federated_head_evidence(
        node_row,
        run_id=run_id,
        adapter_scaling=adapter_scaling,
        membership_epoch=membership_epoch,
        key=key,
        composer_id=manifests[0].composer_id,
        base_version=base_version,
        snapshot_sequence=max(m.snapshot_sequence for m in manifests),
        source_step=source_step,
        assignment_count=sum(m.assignment_count for m in manifests),
        total_assignment_count=sum(
            m.total_assignment_count for m in manifests
        ),
        codec=node_codec,
        block_size=node_block_size,
        rotation_seed=rotation_seed,
        error_feedback=None,  # factor-space EF is WRONG here; see docstring
        semantics="delta_prereduced",
        # The cohort is checksum-uniform after the majority gate above, so
        # the node row carries the members' shared base identity.
        base_checksum=manifests[0].base_checksum,
        fold_policy_version=manifests[0].fold_policy_version,
        fold_window_index=manifests[0].fold_window_index,
        fleet_capture_tokens=max(m.fleet_capture_tokens for m in manifests),
        fold_window_tokens=manifests[0].fold_window_tokens,
        fold_window_origin=manifests[0].fold_window_origin,
        participants=tuple(m.composer_id for m in manifests),
        participant_sequences=tuple(m.snapshot_sequence for m in manifests),
        participant_counts=tuple(m.assignment_count for m in manifests),
        participant_anchor_sequences=tuple(
            m.anchor_sequence for m in manifests
        ),
    )
    # E_next = G - b_q a_q, per projection, stacked as [G_b | -b_q] / [G_a ; a_q]
    # and truncated to residual_rank WITHOUT densifying.
    next_residual = None
    _ef_l2 = 0.0
    unrepresented_energy = 0.0
    if node_codec == "bf16" and residual_rank > 0 and not preserve_initial_tail:
        # A lossless bf16 row leaves NO quantisation residual. Stage an
        # explicit EMPTY residual so that, once the owner consumes this row,
        # the store holds a committed (empty) entry and the NEXT row engages
        # hq4 with E = 0. Without this the fail-safe could never start.
        n_proj = len(node_row_parts) // 2
        z = torch.zeros(0)
        next_residual = [(z, z) for _ in range(n_proj)]
    elif residual_rank > 0:
        recon = encoded.reconstructed.float().reshape(-1)
        q_parts = runtime.unpack_factor_rows(recon.reshape(1, -1))
        n_proj = len(node_row_parts) // 2
        pairs = []
        e_energy = 0.0
        for pi in range(n_proj):
            if g_stacks is not None:
                b_g, a_g = g_stacks[pi]          # the FULL stacked G (<= 3r)
            else:
                a_g = node_row_parts[2 * pi].reshape(rank, -1)
                b_g = node_row_parts[2 * pi + 1].reshape(-1, rank)
            a_q = q_parts[2 * pi].reshape(rank, -1).float()
            b_q = q_parts[2 * pi + 1].reshape(-1, rank).float()
            # E = G - b_q a_q  ==  [G_b | -b_q] @ [G_a ; a_q], truncated to k.
            # Includes BOTH the quantiser error (rank <= 2r, exact at k=2r)
            # and the re-truncation tail of G (delayed, not dropped).
            e_b = torch.cat([b_g.float(), -b_q], dim=1)
            e_a = torch.cat([a_g.float(), a_q], dim=0)
            eb, ea, kept, _tot = _truncate_stacked(e_b, e_a, int(residual_rank))
            e_energy += kept
            unrepresented_energy += max(0., _tot - kept)
            pairs.append((eb.to(torch.bfloat16), ea.to(torch.bfloat16)))
        next_residual = pairs
        _ef_l2 = float(e_energy) ** 0.5
    telemetry = {
        "prereduce_members": float(len(entries)),
        "prereduce_node_codec_hq4": 1.0 if node_codec == "hq4" else 0.0,
        "prereduce_node_codec_i8": 1.0 if node_codec == "i8" else 0.0,
        "prereduce_node_ef_l2": _ef_l2,
        "prereduce_node_ef_unrepresented_l2": unrepresented_energy ** .5,
        "prereduce_initial_tail_ef": float(preserve_initial_tail),
        "prereduce_node_row_l2": float(node_row.float().norm()),
        "prereduce_truncation_rel_err": truncation_rel_err,
        "prereduce_row_bytes": float(encoded.artifact.wire_bytes),
        "prereduce_input_bytes": float(
            sum(entry.artifact.wire_bytes for entry in entries)
        ),
    }
    return encoded, telemetry, next_residual
