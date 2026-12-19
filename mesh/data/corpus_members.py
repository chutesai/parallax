"""Corpus members: ONE phase served from SEVERAL token files (2026-09-16).

The consolidated next-run corpus (~1.2T tokens, no P1/P2 seam) cannot be
materialised as one u32 file — no host has 4-5 TB free — but its pieces
already exist as separate llama3 u32 token files on different hosts (P1 on
relay_a, fresh P2 on relay_a-1, new FineWeb-Edu / UltraFineWeb / books slices).
This module declares those files as an ordered list of MEMBERS and presents
their union as ONE virtual corpus of samples, so the grant authority, the
seeded shard permutation, ``phase_covers``, the served-token clock and the
phase-table sealing arithmetic all run over the union exactly as they run
over a single file today.

Sample law (docs/ops/CORPUS_MEMBERS.md):

* member ``m`` with ``n_tokens_m`` tokens holds
  ``n_m = (n_tokens_m - 1) // seq_len`` samples — the single-file loader's
  own count (``TokenDataset.n_sequences``) — and therefore
  ``shards_m = n_m // shard_samples`` whole shards (``shard_samples`` is the
  authority's shard size: ranks x calls_per_window x batch);
* sample ``j`` of member ``m`` is that member's tokens
  ``[j * seq_len, j * seq_len + seq_len + 1)`` (``seq_len`` inputs plus the
  shifted target's last token). Samples NEVER straddle members: the last
  sample of a member takes its target token from the member's own tail,
  never from the next member's first token;
* ``use_fraction`` (0 < f <= 1, default 1) samples a member DOWN without
  ever repeating a document: the member contributes exactly
  ``used_m = floor(f * shards_m)`` of its shards — the first ``used_m`` of a
  seeded per-member permutation of ``range(shards_m)`` (seed = the manifest
  ``seed`` and the member name, so which shards are dropped is fixed by the
  manifest), laid out in the union in ascending shard order (``f = 1`` is
  the member's natural order). The member's remaining
  ``n_m - used_m * shard_samples`` samples (its shard tail, plus the dropped
  shards when ``f < 1``) and its ``n_tokens_m - (n_m * seq_len + 1)`` tail
  tokens are never served;
* the union sample index is the concatenation of the members' USED sample
  ranges in manifest order: ``i -> (m, j)`` by prefix sums, then through the
  member's used-shard table. ``n_samples = sum(used_m) * shard_samples``,
  so every union shard is exactly one member shard (``n_shards =
  sum(used_m)``, no union tail). Every box computes the same map from the
  same manifest (INV-2 below);
* a VIRTUAL token address space of ``n_samples * seq_len + 1`` tokens keeps
  the sampler's arithmetic (``n_samples = (n_tokens - 1) // seq_len``,
  ``start = i * seq_len``, reads of ``seq_len + 1``) unchanged. A read must
  lie inside one used shard's block and may run ONE token past it (that
  shard's last sample's tail target token, contiguous in the member file);
  anything else straddles shards / members and is refused — the sampler
  only ever reads whole samples.

Invariants:

* INV-1 no box ever holds the corpus: members are range-read like today
  (``RemoteTokenFile`` per member, bounded block caches);
* INV-2 every box computes the same sample -> member map from the manifest:
  the geometry SIGNATURE (seq_len, shard_samples, seed, member names, order,
  per-member used sample counts, use_fraction, declared file digests) is
  sent on every ``/grant`` and the authority refuses a mismatch like any
  other geometry mismatch;
* INV-3 a joiner verifies the manifest: the phase table carries the manifest
  inline (``PhaseSpec.corpus_members``, covered by the table digest) and an
  optional ``MESH_CORPUS_MEMBERS_SHA256`` pins the manifest digest a box
  loads from a path.

Env: ``MESH_CORPUS_MEMBERS`` = path to the manifest JSON or the inline JSON
(a phase env key; ``phase_env`` renders it inline). When set, the trainer
builds ``mesh.data.remote_corpus.MultiFileStreamingTokenDataset`` from it and
``MESH_CORPUS_STREAM_URLS`` may be empty (it still names the val mirrors when
the manifest declares no val file). Unset = the single-file path, unchanged.
"""

from __future__ import annotations

import bisect
import hashlib
import json
import math
import os
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np
import torch

__all__ = [
    "CORPUS_MEMBERS_SCHEMA",
    "CorpusGeometry",
    "CorpusMember",
    "CorpusMembers",
    "CorpusMembersError",
    "CorpusStreamConfig",
    "MemberTokenSpan",
    "MultiFileBatchMixin",
    "MultiFileTokenDataset",
    "load_corpus_members",
    "member_shard_permutation",
    "members_enabled",
    "resolve_corpus_stream_env",
]

CORPUS_MEMBERS_SCHEMA = "corpus_members:1"
GEOMETRY_SCHEMA = "corpus_members_geometry:2"
DEFAULT_TRAIN_FILE = "train.u32.bin"
DEFAULT_VAL_FILE = "val.u32.bin"


class CorpusMembersError(ValueError):
    pass


def _canonical(doc: Any) -> bytes:
    return json.dumps(doc, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def _dtype_for(file_name: str, explicit: str = "") -> np.dtype:
    if explicit:
        return np.dtype(explicit)
    return np.dtype(np.uint32 if ".u32." in file_name else np.uint16)


def member_shard_permutation(seed: int, name: str, n_shards: int) -> np.ndarray:
    """The seeded per-member shard permutation ``use_fraction`` truncates.
    Keyed by the manifest seed AND the member name (two members never share
    a permutation); numpy PCG64 = stable across platforms and versions."""
    key = hashlib.sha256(f"{int(seed)}:{name}".encode()).digest()[:8]
    rng = np.random.Generator(np.random.PCG64(int.from_bytes(key, "little")))
    return rng.permutation(int(n_shards)).astype(np.int64)


# --------------------------------------------------------------------------- manifest


@dataclass(frozen=True)
class CorpusMember:
    """One token file. ``n_tokens`` is the file's exact token count (HEAD
    content-length / itemsize; the served size must equal it). ``n_samples``
    optionally caps / fixes the member's sample count independently of
    seq_len (with ``n_tokens`` it must be <= the derived count; alone, the
    served file must hold at least ``n_samples * seq_len + 1`` tokens).
    ``use_fraction`` samples the member down (module docstring). ``sha256``
    is the file's digest (or the digest of its build manifest):
    informational for the loader, part of the geometry signature."""

    name: str
    stream_urls: tuple[str, ...]
    n_tokens: int | None = None
    n_samples: int | None = None
    train_file: str = DEFAULT_TRAIN_FILE
    sha256: str = ""
    dtype: str = ""
    use_fraction: float = 1.0

    def __post_init__(self) -> None:
        name = str(self.name).strip()
        if not name or any(c in name for c in ":/,"):
            raise CorpusMembersError(f"member name {self.name!r} must be non-empty without ':' '/' ','")
        object.__setattr__(self, "name", name)
        urls = tuple(str(u).strip().rstrip("/") for u in self.stream_urls if str(u).strip())
        if not urls:
            raise CorpusMembersError(f"member {name}: stream_urls must name at least one mirror base URL")
        object.__setattr__(self, "stream_urls", urls)
        if self.n_tokens is None and self.n_samples is None:
            raise CorpusMembersError(f"member {name}: n_tokens or n_samples is required")
        for field_name in ("n_tokens", "n_samples"):
            value = getattr(self, field_name)
            if value is not None and (isinstance(value, bool) or type(value) is not int or value <= 0):
                raise CorpusMembersError(f"member {name}: {field_name} must be a positive int (got {value!r})")
        if not str(self.train_file).strip() or "/" in str(self.train_file):
            raise CorpusMembersError(f"member {name}: train_file must be a bare file name")
        object.__setattr__(self, "sha256", str(self.sha256 or "").strip().lower())
        if self.dtype:
            try:
                np.dtype(self.dtype)
            except TypeError as exc:
                raise CorpusMembersError(f"member {name}: dtype {self.dtype!r}: {exc}") from None
        f = self.use_fraction
        if isinstance(f, bool) or not isinstance(f, (int, float)) or not math.isfinite(float(f)) \
                or not 0.0 < float(f) <= 1.0:
            raise CorpusMembersError(f"member {name}: use_fraction must be in (0, 1] (got {f!r})")
        object.__setattr__(self, "use_fraction", float(f))

    @property
    def np_dtype(self) -> np.dtype:
        return _dtype_for(self.train_file, self.dtype)

    def train_urls(self) -> list[str]:
        return [f"{u}/{self.train_file}" for u in self.stream_urls]

    def n_samples_at(self, seq_len: int) -> int:
        """The member's TOTAL sample count at ``seq_len`` (the single-file law)."""
        seq_len = int(seq_len)
        if seq_len <= 0:
            raise CorpusMembersError("seq_len must be positive")
        derived = (int(self.n_tokens) - 1) // seq_len if self.n_tokens is not None else None
        if self.n_samples is not None:
            if derived is not None and int(self.n_samples) > derived:
                raise CorpusMembersError(
                    f"member {self.name}: n_samples {self.n_samples} exceeds the {derived} samples of "
                    f"{self.n_tokens} tokens at seq_len {seq_len}")
            return int(self.n_samples)
        assert derived is not None
        if derived < 1:
            raise CorpusMembersError(f"member {self.name}: {self.n_tokens} tokens hold no sample of {seq_len}")
        return derived

    def shards_at(self, seq_len: int, shard_samples: int) -> int:
        """Whole shards the member holds (before ``use_fraction``)."""
        if int(shard_samples) <= 0:
            raise CorpusMembersError("shard_samples must be positive")
        return self.n_samples_at(seq_len) // int(shard_samples)

    def used_shards_at(self, seq_len: int, shard_samples: int) -> int:
        """Shards the member contributes: ``floor(use_fraction * shards)``."""
        return int(math.floor(self.use_fraction * self.shards_at(seq_len, shard_samples) + 1e-9))

    def tail_tokens_at(self, seq_len: int) -> int | None:
        """Tokens of the file no sample reads (None when n_tokens is unknown)."""
        if self.n_tokens is None:
            return None
        return int(self.n_tokens) - (self.n_samples_at(seq_len) * int(seq_len) + 1)

    def to_payload(self) -> dict[str, Any]:
        out: dict[str, Any] = {"name": self.name, "stream_urls": list(self.stream_urls), "train_file": self.train_file}
        if self.n_tokens is not None:
            out["n_tokens"] = int(self.n_tokens)
        if self.n_samples is not None:
            out["n_samples"] = int(self.n_samples)
        if self.sha256:
            out["sha256"] = self.sha256
        if self.dtype:
            out["dtype"] = self.dtype
        if self.use_fraction != 1.0:
            out["use_fraction"] = float(self.use_fraction)
        return out

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> "CorpusMember":
        if not isinstance(payload, Mapping):
            raise CorpusMembersError(f"member payload must be a mapping, got {type(payload).__name__}")
        known = {"name", "stream_urls", "train_file", "n_tokens", "n_samples", "sha256", "dtype", "use_fraction"}
        unknown = sorted(set(payload) - known)
        if unknown:
            raise CorpusMembersError(f"member {payload.get('name')!r} carries unknown fields: {unknown}")
        urls = payload.get("stream_urls")
        if isinstance(urls, str):
            urls = [u for u in urls.split(",") if u.strip()]
        try:
            return cls(
                name=str(payload["name"]),
                stream_urls=tuple(urls or ()),
                n_tokens=int(payload["n_tokens"]) if payload.get("n_tokens") is not None else None,
                n_samples=int(payload["n_samples"]) if payload.get("n_samples") is not None else None,
                train_file=str(payload.get("train_file") or DEFAULT_TRAIN_FILE),
                sha256=str(payload.get("sha256") or ""),
                dtype=str(payload.get("dtype") or ""),
                use_fraction=payload.get("use_fraction", 1.0) if payload.get("use_fraction") is not None else 1.0,
            )
        except (KeyError, TypeError, ValueError) as exc:
            if isinstance(exc, CorpusMembersError):
                raise
            raise CorpusMembersError(f"member payload malformed: {exc!r}") from exc


@dataclass(frozen=True)
class CorpusMembers:
    """The sealed member list (manifest order = union order), the seed of the
    per-member shard permutations (``use_fraction``) and the optional val
    file every box evaluates on."""

    members: tuple[CorpusMember, ...]
    val_stream_urls: tuple[str, ...] = ()
    val_file: str = DEFAULT_VAL_FILE
    seed: int = 0

    def __post_init__(self) -> None:
        if not self.members:
            raise CorpusMembersError("a corpus needs at least one member")
        names = [m.name for m in self.members]
        if len(set(names)) != len(names):
            raise CorpusMembersError(f"duplicate member names: {names}")
        object.__setattr__(self, "val_stream_urls",
                           tuple(str(u).strip().rstrip("/") for u in self.val_stream_urls if str(u).strip()))
        if not str(self.val_file).strip() or "/" in str(self.val_file):
            raise CorpusMembersError("val_file must be a bare file name")
        if isinstance(self.seed, bool) or type(self.seed) is not int or self.seed < 0:
            raise CorpusMembersError(f"seed must be a non-negative int (got {self.seed!r})")

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(m.name for m in self.members)

    def member(self, name: str) -> CorpusMember:
        for m in self.members:
            if m.name == name:
                return m
        raise CorpusMembersError(f"unknown member {name!r} (members: {self.names})")

    def val_urls(self) -> list[str]:
        """Full val URLs when the manifest declares val mirrors, else []."""
        return [f"{u}/{self.val_file}" for u in self.val_stream_urls]

    def geometry(self, seq_len: int, shard_samples: int) -> "CorpusGeometry":
        return CorpusGeometry.of(self, seq_len, shard_samples)

    def with_use_fractions(self, fractions: Mapping[str, float]) -> "CorpusMembers":
        """A copy with the given members' ``use_fraction`` replaced."""
        unknown = sorted(set(fractions) - set(self.names))
        if unknown:
            raise CorpusMembersError(f"use fractions name unknown members: {unknown}")
        members = tuple(
            CorpusMember(**{**{k: getattr(m, k) for k in ("name", "stream_urls", "n_tokens", "n_samples", "train_file",
                                                          "sha256", "dtype")},
                            "use_fraction": float(fractions.get(m.name, m.use_fraction))})
            for m in self.members)
        return CorpusMembers(members=members, val_stream_urls=self.val_stream_urls, val_file=self.val_file, seed=self.seed)

    def to_payload(self) -> dict[str, Any]:
        out: dict[str, Any] = {"schema": CORPUS_MEMBERS_SCHEMA, "members": [m.to_payload() for m in self.members]}
        if self.val_stream_urls:
            out["val"] = {"stream_urls": list(self.val_stream_urls), "file": self.val_file}
        if self.seed:
            out["seed"] = int(self.seed)
        return out

    def to_json(self) -> str:
        return json.dumps(self.to_payload(), sort_keys=True, separators=(",", ":"))

    def digest(self) -> str:
        """The manifest digest (INV-3): canonical JSON of the payload."""
        return hashlib.sha256(_canonical(self.to_payload())).hexdigest()

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> "CorpusMembers":
        if not isinstance(payload, Mapping):
            raise CorpusMembersError(f"members manifest must be a mapping, got {type(payload).__name__}")
        schema = str(payload.get("schema", CORPUS_MEMBERS_SCHEMA))
        if schema != CORPUS_MEMBERS_SCHEMA:
            raise CorpusMembersError(f"members manifest schema {schema!r} != {CORPUS_MEMBERS_SCHEMA!r}")
        unknown = sorted(set(payload) - {"schema", "members", "val", "seed"})
        if unknown:
            raise CorpusMembersError(f"members manifest carries unknown fields: {unknown}")
        raw_members = payload.get("members")
        if not isinstance(raw_members, Sequence) or isinstance(raw_members, (str, bytes)):
            raise CorpusMembersError("members manifest needs a 'members' list")
        val = payload.get("val") or {}
        if not isinstance(val, Mapping):
            raise CorpusMembersError("members manifest 'val' must be a mapping")
        val_urls = val.get("stream_urls") or ()
        if isinstance(val_urls, str):
            val_urls = [u for u in val_urls.split(",") if u.strip()]
        seed = payload.get("seed", 0)
        if seed is None:
            seed = 0
        if isinstance(seed, bool) or type(seed) is not int:
            raise CorpusMembersError(f"members manifest seed must be an int (got {seed!r})")
        return cls(
            members=tuple(CorpusMember.from_payload(m) for m in raw_members),
            val_stream_urls=tuple(val_urls),
            val_file=str(val.get("file") or DEFAULT_VAL_FILE),
            seed=int(seed),
        )

    @classmethod
    def from_json(cls, text: str) -> "CorpusMembers":
        try:
            payload = json.loads(text)
        except ValueError as exc:
            raise CorpusMembersError(f"members manifest is not JSON: {exc}") from None
        return cls.from_payload(payload)


# --------------------------------------------------------------------------- geometry


@dataclass(frozen=True)
class CorpusGeometry:
    """The union at one (seq_len, shard_samples): per-member total / used
    shard counts, the used-shard tables, prefix sums, the sample ->
    (member, local sample) map and the signature the authority verifies on
    every grant."""

    seq_len: int
    shard_samples: int
    seed: int
    names: tuple[str, ...]
    member_total_samples: tuple[int, ...]     # the single-file law per member
    member_use_fraction: tuple[float, ...]
    member_sha256: tuple[str, ...]

    @classmethod
    def of(cls, members: CorpusMembers, seq_len: int, shard_samples: int) -> "CorpusGeometry":
        return cls(
            seq_len=int(seq_len), shard_samples=int(shard_samples), seed=int(members.seed),
            names=members.names,
            member_total_samples=tuple(m.n_samples_at(int(seq_len)) for m in members.members),
            member_use_fraction=tuple(m.use_fraction for m in members.members),
            member_sha256=tuple(m.sha256 for m in members.members),
        )

    def __post_init__(self) -> None:
        if int(self.seq_len) <= 0 or int(self.shard_samples) <= 0:
            raise CorpusMembersError("seq_len and shard_samples must be positive")
        n = len(self.names)
        if not n or not (len(self.member_total_samples) == len(self.member_use_fraction) == len(self.member_sha256) == n):
            raise CorpusMembersError("geometry needs one sample count, use fraction and digest per member")
        object.__setattr__(self, "member_use_fraction", tuple(float(f) for f in self.member_use_fraction))
        shards_total = []
        shards_used = []
        used_tables = []
        for name, total, frac in zip(self.names, self.member_total_samples, self.member_use_fraction):
            if not 0.0 < frac <= 1.0:
                raise CorpusMembersError(f"member {name}: use_fraction {frac} outside (0, 1]")
            shards = int(total) // int(self.shard_samples)
            used = int(math.floor(frac * shards + 1e-9))
            if used < 1:
                raise CorpusMembersError(
                    f"member {name}: {total} samples x use_fraction {frac} hold no whole shard of "
                    f"{self.shard_samples} samples")
            shards_total.append(shards)
            shards_used.append(used)
            if used == shards:
                table = np.arange(shards, dtype=np.int64)          # f = 1: the natural order, no permutation needed
            else:
                table = np.sort(member_shard_permutation(self.seed, name, shards)[:used])
            used_tables.append(table)
        prefix = [0]
        for used in shards_used:
            prefix.append(prefix[-1] + used * int(self.shard_samples))
        object.__setattr__(self, "_shards_total", tuple(shards_total))
        object.__setattr__(self, "_shards_used", tuple(shards_used))
        object.__setattr__(self, "_used_tables", tuple(used_tables))
        object.__setattr__(self, "_prefix", tuple(prefix))
        object.__setattr__(self, "_block_starts", tuple(p * int(self.seq_len) for p in prefix))

    # -- counts ---------------------------------------------------------------
    @property
    def n_members(self) -> int:
        return len(self.names)

    @property
    def member_shards(self) -> tuple[int, ...]:
        """Whole shards each member holds (before use_fraction)."""
        return self._shards_total  # type: ignore[attr-defined]

    @property
    def member_used_shards(self) -> tuple[int, ...]:
        """Shards each member contributes to the union."""
        return self._shards_used  # type: ignore[attr-defined]

    @property
    def member_samples(self) -> tuple[int, ...]:
        """Samples each member contributes (= used shards x shard_samples)."""
        return tuple(u * int(self.shard_samples) for u in self.member_used_shards)

    @property
    def prefix(self) -> tuple[int, ...]:
        """``prefix[m]`` = first union sample of member m; ``prefix[-1]`` = n_samples."""
        return self._prefix  # type: ignore[attr-defined]

    @property
    def n_samples(self) -> int:
        return int(self.prefix[-1])

    @property
    def n_shards(self) -> int:
        return sum(self.member_used_shards)

    @property
    def virtual_n_tokens(self) -> int:
        """The virtual token count the sampler derives ``n_samples`` from."""
        return self.n_samples * int(self.seq_len) + 1

    def used_shards(self, member: int) -> np.ndarray:
        """The member's contributed shard ids, ascending (a prefix of its
        seeded permutation when use_fraction < 1)."""
        return self._used_tables[member]  # type: ignore[attr-defined]

    def block_start(self, member: int) -> int:
        return int(self._block_starts[member])  # type: ignore[attr-defined]

    # -- maps ----------------------------------------------------------------
    def locate(self, sample: int) -> tuple[int, int]:
        """Union sample index -> (member, member-local sample index)."""
        sample = int(sample)
        if sample < 0 or sample >= self.n_samples:
            raise IndexError(f"sample {sample} outside the union [0, {self.n_samples})")
        m = bisect.bisect_right(self.prefix, sample) - 1
        u = sample - self.prefix[m]
        q, r = divmod(u, int(self.shard_samples))
        return m, int(self.used_shards(m)[q]) * int(self.shard_samples) + r

    def locate_many(self, samples) -> tuple[np.ndarray, np.ndarray]:
        idx = np.asarray(samples, dtype=np.int64)
        if idx.size and (idx.min() < 0 or idx.max() >= self.n_samples):
            raise IndexError(f"sample indices outside the union [0, {self.n_samples})")
        prefix = np.asarray(self.prefix, dtype=np.int64)
        m = np.searchsorted(prefix, idx, side="right") - 1
        u = idx - prefix[m]
        q, r = np.divmod(u, int(self.shard_samples))
        local = np.empty_like(idx)
        for k in range(self.n_members):
            sel = m == k
            if sel.any():
                local[sel] = self.used_shards(k)[q[sel]] * int(self.shard_samples) + r[sel]
        return m, local

    def member_of_token(self, token: int) -> int:
        """Member owning virtual token address ``token`` (the final +1 token
        belongs to the last member)."""
        token = int(token)
        if token < 0 or token >= self.virtual_n_tokens:
            raise IndexError(f"virtual token {token} outside [0, {self.virtual_n_tokens})")
        starts = self._block_starts  # type: ignore[attr-defined]
        return min(self.n_members - 1, bisect.bisect_right(starts, token) - 1)

    def member_of_shard(self, shard: int) -> int:
        """The member a union shard belongs to (every union shard is one
        member shard)."""
        return self.locate(int(shard) * int(self.shard_samples))[0]

    def token_share(self) -> tuple[float, ...]:
        total = float(self.n_samples)
        return tuple(int(n) / total for n in self.member_samples)

    # -- identity --------------------------------------------------------------
    def signature(self) -> dict[str, Any]:
        return {
            "schema": GEOMETRY_SCHEMA, "seq_len": int(self.seq_len), "shard_samples": int(self.shard_samples),
            "seed": int(self.seed),
            "members": [{"name": n, "n_samples": int(s), "use_fraction": float(f), "sha256": d}
                        for n, s, f, d in zip(self.names, self.member_samples, self.member_use_fraction,
                                              self.member_sha256)],
        }

    def signature_sha256(self) -> str:
        return hashlib.sha256(_canonical(self.signature())).hexdigest()

    def describe(self) -> dict[str, Any]:
        return {
            "seq_len": int(self.seq_len), "shard_samples": int(self.shard_samples), "seed": int(self.seed),
            "n_samples": self.n_samples, "n_shards": self.n_shards, "virtual_n_tokens": self.virtual_n_tokens,
            "served_tokens_per_cover": self.n_samples * int(self.seq_len),
            "signature_sha256": self.signature_sha256(),
            "members": [
                {"name": n, "samples_total": int(t), "shards_total": int(st), "use_fraction": float(f),
                 "shards_used": int(su), "n_samples": int(s), "first_sample": int(p),
                 "served_tokens": int(s) * int(self.seq_len), "share": round(sh, 6),
                 "dropped_samples": int(t) - int(s)}
                for n, t, st, f, su, s, p, sh in zip(
                    self.names, self.member_total_samples, self.member_shards, self.member_use_fraction,
                    self.member_used_shards, self.member_samples, self.prefix, self.token_share())
            ],
        }


# --------------------------------------------------------------------------- the virtual token space


class MemberTokenSpan:
    """The union's virtual token address space over per-member backends.

    ``files[m]`` is any object with ``__len__`` and contiguous slice
    ``__getitem__`` returning ``np.ndarray`` (``np.memmap`` locally,
    ``RemoteTokenFile`` streamed) holding at least
    ``total_samples_m * seq_len + 1`` tokens. A read ``[s, e)`` must start
    inside one used shard's block and may end at most ONE token past that
    block (that shard's last sample's tail target token — contiguous in the
    member file); anything else straddles shards / members and is refused —
    the sampler only ever reads ``seq_len + 1``-token samples at
    ``i * seq_len``. ``prefetch_tokens`` splits arbitrary spans per shard
    block and member (best effort).
    """

    def __init__(self, files: Sequence[Any], geometry: CorpusGeometry) -> None:
        if len(files) != geometry.n_members:
            raise CorpusMembersError(f"{len(files)} files for {geometry.n_members} members")
        self.geometry = geometry
        self.files = list(files)
        self.seq_len = int(geometry.seq_len)
        self._n = geometry.virtual_n_tokens
        self._shard_tokens = int(geometry.shard_samples) * self.seq_len
        for m, (f, total) in enumerate(zip(self.files, geometry.member_total_samples)):
            need = int(total) * self.seq_len + 1
            if len(f) < need:
                raise CorpusMembersError(
                    f"member {geometry.names[m]!r} serves {len(f)} tokens but its {total} samples of "
                    f"{self.seq_len} need {need}")
        dtypes = {np.dtype(getattr(f, "dtype", np.uint32)) for f in self.files}
        self.dtype = np.dtype(np.uint32) if len(dtypes) != 1 else dtypes.pop()

    def __len__(self) -> int:
        return self._n

    # RemoteTokenFile-shaped hints the sampler's prefetch clamp reads (the
    # most conservative member: every member keeps its own block cache).
    @property
    def _block_tokens(self):
        values = [getattr(f, "_block_tokens", None) for f in self.files]
        return min(v for v in values if v) if any(values) else None

    @property
    def _cache_cap(self):
        values = [getattr(f, "_cache_cap", None) for f in self.files]
        return min(v for v in values if v) if any(values) else None

    def _pieces(self, start: int, count: int, *, allow_split: bool):
        """Split virtual ``[start, start + count)`` into
        ``(member, member_local_start, count)`` pieces, one per used-shard
        block touched (each contiguous in its member file)."""
        start, count = int(start), int(count)
        if count <= 0:
            return []
        end = start + count
        if start < 0 or end > self._n:
            raise ValueError(f"span [{start}, {end}) outside the union [0, {self._n})")
        geo = self.geometry
        pieces = []
        t = start
        while True:
            m = geo.member_of_token(t)
            block_lo = geo.block_start(m)
            used = geo.used_shards(m)
            q = (t - block_lo) // self._shard_tokens
            if q >= len(used):
                # the virtual tail token (the last member's last sample's target)
                q = len(used) - 1
            shard_lo = block_lo + q * self._shard_tokens
            shard_hi = shard_lo + self._shard_tokens
            reach = min(end, shard_hi + 1)      # one token past the block: the shard's own tail target
            if not allow_split and reach < end:
                raise ValueError(
                    f"read [{start}, {end}) straddles shard blocks / corpus members "
                    f"(member {geo.names[m]!r} shard block {q}); reads must be whole samples")
            local = int(used[q]) * self._shard_tokens + (t - shard_lo)
            pieces.append((m, local, reach - t))
            if reach >= end:
                return pieces
            t = shard_hi                        # reach == shard_hi + 1 < end: continue at the next block

    def __getitem__(self, key) -> np.ndarray:
        if not isinstance(key, slice):
            raise TypeError("MemberTokenSpan supports slice access only")
        start, stop, step = key.indices(self._n)
        if step != 1:
            raise ValueError("MemberTokenSpan slices must be contiguous")
        if stop <= start:
            return np.empty(0, dtype=self.dtype)
        (m, lo, count), = self._pieces(start, stop - start, allow_split=False)
        return np.asarray(self.files[m][lo:lo + count])

    def prefetch_tokens(self, spans) -> bool:
        """Warm every member touched; report any rejected admission for retry."""
        by_member: dict[int, list[tuple[int, int]]] = {}
        for start, count in spans:
            for m, lo, n in self._pieces(start, count, allow_split=True):
                by_member.setdefault(m, []).append((lo, n))
        admitted = True
        for m, local in by_member.items():
            warm = getattr(self.files[m], "prefetch_tokens", None)
            if warm is not None:
                if warm(local) is False:
                    admitted = False
        return admitted

    def stats(self) -> dict:
        total: dict[str, int] = {}
        per_member = {}
        for name, f in zip(self.geometry.names, self.files):
            fn = getattr(f, "stats", None)
            if fn is None:
                continue
            s = dict(fn())
            per_member[name] = s
            for k, v in s.items():
                if isinstance(v, (int, float)):
                    total[k] = total.get(k, 0) + v
        total["members"] = per_member  # type: ignore[assignment]
        return total


class MultiFileBatchMixin:
    """Sample-aligned batch builders over a ``MemberTokenSpan`` ``data``.

    The single-file loader draws random TOKEN offsets; over members a random
    offset could straddle a boundary, so these draw random SAMPLE indices
    (seeded, uniform over the union = on-mixture). The sharded training
    stream never uses them (``DynamicShardSampler`` reads samples through
    ``data`` directly); they serve the non-sharded fallback and evals.
    """

    data: MemberTokenSpan
    seq_len: int
    geometry: CorpusGeometry

    @property
    def n_tokens(self) -> int:
        return len(self.data)

    @property
    def n_samples(self) -> int:
        return self.geometry.n_samples

    @property
    def shard_samples(self) -> int:
        return int(self.geometry.shard_samples)

    @property
    def members_sha256(self) -> str:
        return self.geometry.signature_sha256()

    def _sample_starts_for_seed(self, batch_size: int, seed: int) -> np.ndarray:
        rng = np.random.Generator(np.random.PCG64(int(seed)))
        return rng.integers(0, self.geometry.n_samples, size=int(batch_size)).astype(np.int64) * int(self.seq_len)

    def _warm(self, starts) -> None:
        warm = getattr(self.data, "prefetch_tokens", None)
        if warm is not None:
            warm([(int(s), int(self.seq_len) + 1) for s in starts])

    def _chunks(self, starts) -> np.ndarray:
        out = np.empty((len(starts), int(self.seq_len) + 1), dtype=np.int64)
        for i, s in enumerate(starts):
            out[i] = np.asarray(self.data[int(s): int(s) + int(self.seq_len) + 1]).astype(np.int64)
        return out

    def get_batch(self, batch_size: int, seed: int):
        starts = self._sample_starts_for_seed(batch_size, seed)
        self._warm(starts)
        chunks = self._chunks(starts)
        return torch.from_numpy(chunks[:, :-1].copy()), torch.from_numpy(chunks[:, 1:].copy())

    def get_batch_into(self, batch_size: int, seed: int, input_ids_out, targets_out) -> None:
        starts = self._sample_starts_for_seed(batch_size, seed)
        self._warm(starts)
        chunks = self._chunks(starts)
        input_ids_out.copy_(torch.from_numpy(chunks[:, :-1]))
        targets_out.copy_(torch.from_numpy(chunks[:, 1:]))

    def get_contiguous_batch(self, batch_size: int, offset: int = 0):
        """``batch_size`` consecutive union samples from TOKEN offset
        ``offset`` (a multiple of seq_len: the single-file call shape)."""
        if int(offset) % int(self.seq_len):
            raise ValueError(f"offset {offset} is not a multiple of seq_len {self.seq_len} (whole samples only)")
        first = int(offset) // int(self.seq_len)
        if first + int(batch_size) > self.geometry.n_samples:
            raise ValueError(
                f"Not enough samples from offset {offset}: need {batch_size}, "
                f"have {self.geometry.n_samples - first}")
        starts = [(first + k) * int(self.seq_len) for k in range(int(batch_size))]
        self._warm(starts)
        chunks = self._chunks(starts)
        return torch.from_numpy(chunks[:, :-1].copy()), torch.from_numpy(chunks[:, 1:].copy())


class MultiFileTokenDataset(MultiFileBatchMixin):
    """The union over LOCAL copies of the members (memmaps): the reference
    the streamed dataset is pinned to, and the owner-side loader when a box
    holds every member locally. ``paths`` are the members' local train
    files in manifest order; sizes are verified against the manifest."""

    def __init__(self, members: CorpusMembers, paths: Sequence[str], *, seq_len: int, shard_samples: int,
                 dtype: str | None = None) -> None:
        if len(paths) != len(members.members):
            raise CorpusMembersError(f"{len(paths)} paths for {len(members.members)} members")
        self.path = None
        self.seq_len = int(seq_len)
        self._fixed_sample_len = None
        self._fixed_n_blocks = None
        self.members = members
        self.geometry = members.geometry(self.seq_len, int(shard_samples))
        files = []
        for member, p in zip(members.members, paths):
            np_dtype = np.dtype(dtype) if dtype else member.np_dtype
            mm = np.memmap(str(p), dtype=np_dtype, mode="r")
            if member.n_tokens is not None and len(mm) != int(member.n_tokens):
                raise CorpusMembersError(f"{p}: {len(mm)} tokens, the manifest declares {member.n_tokens} for {member.name}")
            files.append(mm)
        self._dtype = files[0].dtype
        self.data = MemberTokenSpan(files, self.geometry)
        self.n_sequences = self.geometry.n_samples


# --------------------------------------------------------------------------- env


def members_enabled(environ: Mapping[str, str] | None = None) -> bool:
    env = os.environ if environ is None else environ
    return bool(str(env.get("MESH_CORPUS_MEMBERS", "") or "").strip())


def load_corpus_members(raw: str, *, expected_sha256: str = "") -> CorpusMembers:
    """``raw`` = inline JSON (starts with '{') or a path to the manifest.
    ``expected_sha256`` (MESH_CORPUS_MEMBERS_SHA256) pins the manifest digest."""
    text = str(raw or "").strip()
    if not text:
        raise CorpusMembersError("MESH_CORPUS_MEMBERS is empty")
    if text.startswith("{"):
        members = CorpusMembers.from_json(text)
        source = "inline"
    else:
        try:
            with open(text, "r", encoding="utf-8") as fh:
                members = CorpusMembers.from_json(fh.read())
        except OSError as exc:
            raise CorpusMembersError(f"MESH_CORPUS_MEMBERS manifest {text!r} unreadable: {exc}") from None
        source = text
    want = str(expected_sha256 or "").strip().lower()
    if want and members.digest() != want:
        raise CorpusMembersError(
            f"corpus members manifest ({source}) digest {members.digest()} != expected {want} "
            "(MESH_CORPUS_MEMBERS_SHA256); refusing to train on an unverified member list")
    return members


@dataclass(frozen=True)
class CorpusStreamConfig:
    """What the trainer's corpus-streaming region derives from the env:
    ``members`` (None = the single-file path), the single-file mirror bases
    (``MESH_CORPUS_STREAM_URLS``) and the full val URLs to stream from."""

    members: CorpusMembers | None
    stream_urls: tuple[str, ...]
    val_urls: tuple[str, ...]

    @property
    def enabled(self) -> bool:
        return self.members is not None or bool(self.stream_urls)

    @property
    def mode(self) -> str:
        return "members" if self.members is not None else ("single" if self.stream_urls else "local")


def resolve_corpus_stream_env(environ: Mapping[str, str] | None = None) -> CorpusStreamConfig:
    env = os.environ if environ is None else environ
    stream_urls = tuple(u.strip() for u in str(env.get("MESH_CORPUS_STREAM_URLS", "") or "").split(",") if u.strip())
    members = None
    if members_enabled(env):
        members = load_corpus_members(str(env.get("MESH_CORPUS_MEMBERS", "")),
                                      expected_sha256=str(env.get("MESH_CORPUS_MEMBERS_SHA256", "") or ""))
    # val: the manifest's val file when declared, else the single-file mirrors' val.u32.bin (unchanged)
    val_urls: tuple[str, ...] = ()
    if members is not None and members.val_stream_urls:
        val_urls = tuple(members.val_urls())
    elif stream_urls:
        val_urls = tuple(f"{u}/val.u32.bin" for u in stream_urls)
    return CorpusStreamConfig(members=members, stream_urls=stream_urls, val_urls=val_urls)
