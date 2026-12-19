"""Incremental Level-2 state roots for the master tracker (STATELESS_FLEET.md §5).

Level 1 fences INPUT continuity (chains over committed bytes). Level 2 fences
the POST-APPLY state: per-fragment blake2b leaves over the settled reference
slice plus the fp32 outer momentum, per-expert leaves over the existing
`federated_expert_state_checksum`, and an aggregate root over all leaves.

Root identity is part of every leaf: (generation, lane, fragment, cursor) plus
a semantic/apply-ABI fingerprint, so a root can never silently compare across
generations, lanes, or cursor positions (the b017 partition lesson applied to
fencing).

The INCREMENTAL contract: recomputing a leaf costs a hash over that leaf's own
state only (the expensive step, done per settled apply for the dirty fragment);
the aggregate combines fixed-size digests and is always cheap.
"""

from __future__ import annotations

import hashlib
import json
import platform
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import torch

DIGEST_BYTES = 32

_CSRDA_LEAF_DOMAIN = b"mesh-tracker-csrda-leaf-v1"
_EXPERT_LEAF_DOMAIN = b"mesh-tracker-expert-leaf-v1"
_TREE_LEAF_DOMAIN = b"mesh-tracker-tree-leaf-v1"
_NODE_DOMAIN = b"mesh-tracker-merkle-node-v1"
_EMPTY_DOMAIN = b"mesh-tracker-merkle-empty-v1"
_ABI_DOMAIN = b"mesh-tracker-numeric-abi-v1"
_ROSTER_DOMAIN = b"mesh-tracker-expected-roster-v1"
_ROOT_HEADER_DOMAIN = b"mesh-tracker-aggregate-root-v1"


class RootError(ValueError):
    """Raised when leaf inputs violate the fencing contract."""


# ---------------------------------------------------------------------------
# Numeric ABI pinning (Review A0 #11)
# ---------------------------------------------------------------------------
#
# The imported apply algebra uses parallel fp32 reductions
# (mesh/runtime/coupled_sparse_rda.py:888/902) whose results are
# thread-count-dependent: Review reproduced different sums for identical
# tensors under 1/2/4/8 Torch threads. Same-process bitwise agreement
# therefore proves nothing about a separate tracker process unless every
# applier pins the same numeric environment and fingerprints it into its
# roots and checkpoints.


def pin_numeric_abi() -> dict:
    """Pin the numeric environment; return its ABI fingerprint.

    Called EXPLICITLY by the tracker process main and by test harnesses
    -- NEVER from library __init__ (Review A0 review #9: mutating the
    process-global thread pools from a constructor leaks the pin into
    host processes and silently forks the numeric ABI of whatever else
    runs there). Appliers use require_pinned_abi() instead: they VERIFY
    the pin and refuse construction when the process is unpinned. Sets
    intra-op AND inter-op Torch thread pools to 1 (the only thread
    configuration whose fp32 reduction order is defined), then records
    what actually holds -- if the interop pool already started at
    another width the fingerprint records the truth and cross-checks
    refuse loudly instead of comparing forged roots.
    """
    torch.set_num_threads(1)
    try:
        if torch.get_num_interop_threads() != 1:
            torch.set_num_interop_threads(1)
    except RuntimeError:
        # The interop pool already ran parallel work at its current width;
        # it cannot be re-pinned. The fingerprint below records the actual
        # value, so a mismatched process refuses at load/compare time.
        pass
    return {
        "torch": str(torch.__version__),
        "num_threads": int(torch.get_num_threads()),
        "interop_threads": int(torch.get_num_interop_threads()),
        "platform": f"{sys.platform}-{platform.machine()}",
    }


def capture_numeric_abi() -> dict:
    """Record the AMBIENT numeric ABI without mutating anything."""
    return {
        "torch": str(torch.__version__),
        "num_threads": int(torch.get_num_threads()),
        "interop_threads": int(torch.get_num_interop_threads()),
        "platform": f"{sys.platform}-{platform.machine()}",
    }


class UnpinnedAbiError(RuntimeError):
    pass


def require_pinned_abi() -> dict:
    """Check-don't-set: appliers call this at __init__.

    Refuses construction when the process's thread pools are not pinned
    to 1/1 -- the caller (tracker main / test harness) must invoke
    pin_numeric_abi() first. This keeps the applier's bitwise contract
    without library-side global mutation (Review A0 review #9).
    """
    abi = capture_numeric_abi()
    if abi["num_threads"] != 1 or abi["interop_threads"] != 1:
        raise UnpinnedAbiError(
            "numeric ABI is not pinned (threads="
            f"{abi['num_threads']}/interop={abi['interop_threads']}); "
            "call mesh.tracker.roots.pin_numeric_abi() in the process "
            "main before constructing appliers"
        )
    return abi


def roster_digest(keys) -> bytes:
    """blake2b over the SORTED expected fragment/plane/expert key set (B6).

    Supplied at applier construction and bound into the aggregate root
    HEADER (`MerkleRootBook(header=...)`): two trackers constructed over
    different roster subsets can never produce comparable roots, even when
    their per-leaf digests happen to coincide. Review A0 final review B6 --
    "constructor-supplied subsets are not bound to an independent
    expected-roster digest".
    """
    digest = hashlib.blake2b(digest_size=DIGEST_BYTES)
    digest.update(_ROSTER_DOMAIN)
    entries = sorted(str(key) for key in keys)
    digest.update(len(entries).to_bytes(8, "little"))
    for entry in entries:
        raw = entry.encode("utf-8")
        digest.update(len(raw).to_bytes(4, "little"))
        digest.update(raw)
    return digest.digest()


def abi_digest(fingerprint: Mapping) -> int:
    """64-bit digest of an ABI fingerprint, embedded in RootIdentity."""
    digest = hashlib.blake2b(digest_size=8)
    digest.update(_ABI_DOMAIN)
    digest.update(
        json.dumps(dict(fingerprint), sort_keys=True).encode("utf-8")
    )
    return int.from_bytes(digest.digest(), "little")


@dataclass(frozen=True)
class RootIdentity:
    """What a Level-2 leaf is a root OF. Hashed into the leaf itself."""

    generation: str
    lane: str
    fragment: str
    cursor: int
    # Semantic/apply-ABI fingerprint: the csrda semantic hash for the csrda
    # lane, a codec identity for the expert lane. Two appliers running
    # different apply algebra over identical bytes must never produce
    # comparable roots.
    semantic: int = 0
    # Authority fencing (Review A0 #7): the active assignment revision the
    # leaf's state was written under (async_expert_state.py:74-81 B5
    # fencing). Stale-owner and current-owner state must never share a
    # Level-2 root.
    assignment_revision: int = 0
    # Numeric ABI fingerprint digest (Review A0 #11, `abi_digest`): roots
    # produced under different torch/thread/platform ABIs never compare
    # equal silently.
    abi: int = 0

    def leaf_id(self) -> str:
        return f"{self.generation}|{self.lane}|{self.fragment}"

    def header_bytes(self) -> bytes:
        out = bytearray()
        for part in (self.generation, self.lane, str(self.fragment)):
            raw = part.encode("utf-8")
            out += len(raw).to_bytes(4, "little")
            out += raw
        out += int(self.cursor).to_bytes(8, "little", signed=True)
        out += (int(self.semantic) & ((1 << 64) - 1)).to_bytes(8, "little")
        out += int(self.assignment_revision).to_bytes(8, "little", signed=True)
        out += (int(self.abi) & ((1 << 64) - 1)).to_bytes(8, "little")
        return bytes(out)


def tensor_state_bytes(tensor: torch.Tensor) -> bytes:
    """Deterministic byte serialization of a CPU state tensor AT ITS dtype.

    bf16 references hash their bf16 bytes (the live apply ABI stores refs at
    the live param dtype -- an fp32 reinterpretation here would be the B1 bug:
    hashes agreeing while the physics forked, or vice versa).
    """
    t = tensor.detach().contiguous()
    if t.device.type != "cpu":
        raise RootError("state roots hash CPU-resident state only")
    if t.dtype == torch.bfloat16:
        return t.view(torch.uint16).numpy().tobytes()
    if t.dtype == torch.float16:
        return t.view(torch.int16).numpy().tobytes()
    return t.numpy().tobytes()


def csrda_fragment_leaf(
    identity: RootIdentity,
    *,
    key_order: Sequence[str],
    references: Mapping[str, torch.Tensor],
    momentum: Mapping[str, torch.Tensor],
) -> bytes:
    """Leaf over one settled csrda fragment: ref slices + fp32 momentum.

    ``references``/``momentum`` are keyed by the fragment's canonical view
    keys and hold the SLICED views (exactly the state
    `_apply_merged_fragment` mutates). References hash at their live dtype;
    momentum must be fp32 -- that is the replicated-state ABI.
    """
    digest = hashlib.blake2b(digest_size=DIGEST_BYTES)
    digest.update(_CSRDA_LEAF_DOMAIN)
    digest.update(identity.header_bytes())
    for key in key_order:
        ref = references[key]
        mom = momentum[key]
        if mom.dtype != torch.float32:
            raise RootError(
                f"csrda momentum for {key!r} must be fp32, got {mom.dtype}"
            )
        if ref.shape != mom.shape:
            raise RootError(f"ref/momentum shape mismatch for {key!r}")
        raw_key = str(key).encode("utf-8")
        digest.update(len(raw_key).to_bytes(4, "little"))
        digest.update(raw_key)
        dtype_tag = str(ref.dtype).encode("utf-8")
        digest.update(len(dtype_tag).to_bytes(4, "little"))
        digest.update(dtype_tag)
        ref_bytes = tensor_state_bytes(ref)
        digest.update(len(ref_bytes).to_bytes(8, "little"))
        digest.update(ref_bytes)
        mom_bytes = tensor_state_bytes(mom)
        digest.update(len(mom_bytes).to_bytes(8, "little"))
        digest.update(mom_bytes)
    return digest.digest()


def expert_leaf(
    identity: RootIdentity,
    *,
    state_checksum: str,
    version: int,
    scale_version: int,
    last_restart_version: int = 0,
    writer_term: int = 0,
) -> bytes:
    """Leaf over one expert's installed state, via the EXISTING checksum.

    `state_checksum` is `federated_expert_state_checksum` of the installed
    (codes, alphas, carry, scale_version) -- the one implementation of the
    expert content hash (P7). The leaf binds it to the version tuple the
    receiver sequencing runs on, plus the B5 authority pair (Review A0 #7):
    ``writer_term`` here and ``assignment_revision`` in the identity header
    (async_expert_state.py:74-81), so stale-owner and current-owner state
    can never share a root.
    """
    if not state_checksum:
        raise RootError("expert leaf requires a non-empty state checksum")
    digest = hashlib.blake2b(digest_size=DIGEST_BYTES)
    digest.update(_EXPERT_LEAF_DOMAIN)
    digest.update(identity.header_bytes())
    raw = state_checksum.encode("utf-8")
    digest.update(len(raw).to_bytes(4, "little"))
    digest.update(raw)
    digest.update(int(version).to_bytes(8, "little", signed=True))
    digest.update(int(scale_version).to_bytes(8, "little", signed=True))
    digest.update(int(last_restart_version).to_bytes(8, "little", signed=True))
    digest.update(int(writer_term).to_bytes(8, "little", signed=True))
    return digest.digest()


def tree_leaf(
    identity: RootIdentity,
    *,
    reference: torch.Tensor,
) -> bytes:
    """Leaf over one settled tree (plane, fragment) reference tensor.

    The tree lane's post-apply state is the reference trajectory alone
    (refs += decoded committed mean, the excluded path); the leaf hashes it
    at its stored dtype exactly like csrda references.
    """
    digest = hashlib.blake2b(digest_size=DIGEST_BYTES)
    digest.update(_TREE_LEAF_DOMAIN)
    digest.update(identity.header_bytes())
    dtype_tag = str(reference.dtype).encode("utf-8")
    digest.update(len(dtype_tag).to_bytes(4, "little"))
    digest.update(dtype_tag)
    ref_bytes = tensor_state_bytes(reference)
    digest.update(len(ref_bytes).to_bytes(8, "little"))
    digest.update(ref_bytes)
    return digest.digest()


class MerkleRootBook:
    """Aggregate root over named leaves: binary Merkle over sorted leaf ids.

    Exhaustive and never sampled (§5): every registered leaf participates in
    every root. The per-leaf digest is what gets recomputed incrementally;
    combining digests here is O(leaves) over 32-byte strings.

    ``header`` (B6) is bound into every root: appliers pass their
    expected-roster digest (`roster_digest`) so an aggregate over a
    different constructor subset is a DIFFERENT root by construction,
    never a coincidentally-comparable one.
    """

    def __init__(self, *, header: bytes = b"") -> None:
        self._leaves: dict[str, bytes] = {}
        self._header = bytes(header)

    def update_leaf(self, leaf_id: str, digest: bytes) -> None:
        if not leaf_id:
            raise RootError("leaf id must be non-empty")
        if not isinstance(digest, (bytes, bytearray)) or len(digest) != DIGEST_BYTES:
            raise RootError(f"leaf digest must be {DIGEST_BYTES} bytes")
        self._leaves[str(leaf_id)] = bytes(digest)

    def leaf(self, leaf_id: str) -> bytes:
        return self._leaves[str(leaf_id)]

    def leaf_ids(self) -> tuple[str, ...]:
        return tuple(sorted(self._leaves))

    def header(self) -> bytes:
        return self._header

    def root(self) -> str:
        if not self._leaves:
            inner = hashlib.blake2b(
                _EMPTY_DOMAIN, digest_size=DIGEST_BYTES
            ).digest()
        else:
            level: list[bytes] = []
            for leaf_id in sorted(self._leaves):
                node = hashlib.blake2b(digest_size=DIGEST_BYTES)
                raw = leaf_id.encode("utf-8")
                node.update(len(raw).to_bytes(4, "little"))
                node.update(raw)
                node.update(self._leaves[leaf_id])
                level.append(node.digest())
            while len(level) > 1:
                next_level: list[bytes] = []
                for index in range(0, len(level) - 1, 2):
                    node = hashlib.blake2b(digest_size=DIGEST_BYTES)
                    node.update(_NODE_DOMAIN)
                    node.update(level[index])
                    node.update(level[index + 1])
                    next_level.append(node.digest())
                if len(level) % 2:
                    next_level.append(level[-1])
                level = next_level
            inner = level[0]
        # B6: bind the aggregate root HEADER (expected-roster digest) so
        # roots over different constructor subsets never compare equal.
        out = hashlib.blake2b(digest_size=DIGEST_BYTES)
        out.update(_ROOT_HEADER_DOMAIN)
        out.update(len(self._header).to_bytes(4, "little"))
        out.update(self._header)
        out.update(inner)
        return out.hexdigest()
