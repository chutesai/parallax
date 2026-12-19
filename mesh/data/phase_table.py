"""The sealed multi-phase schedule (PHASE_TRANSITION.md 2.2, 2.3; WP F).

One release seals ONE phase table: an ordered chain of phases, each with its
own corpus, sequence length, phase budget, accumulation pin, tokens per step,
authority endpoint(s) and kernel-cache tag, under ONE LR threshold list. The
data authority of phase N answers its exhaustion with an ``advance`` outcome
that carries phase N+1's record (``next_phase_document``), and the phase N+1
authority is launched from the same table (``authority_env``), so the token
clock, the LR latch history and the phase chain are one sealed fact rather
than N hand-edited env files.

Sealing derives every phase's ``served_tokens_base`` from its predecessor's
FINAL served tokens: a phase closes on grant count (``phase_covers`` x
``n_shards`` visits allocated, start_cursor included), so the final token
count of phase N is known at seal time:

    final_N = base_N + (phase_covers_N * n_shards_N - start_cursor_N)
              * shard_samples_N * seq_len_N
    base_{N+1} = final_N

The token clock is therefore continuous across a sequence-length change
(base + samples x seq_len, never samples re-interpreted under the new
geometry). Only the LAST phase may declare ``on_exhaustion: finish``; every
earlier one advances. A phase's ``lr_thresholds`` must equal the table's (the
LR latch history is imported across the handoff under the SAME list; a
different list is exactly the re-mint hazard of PHASE_TRANSITION.md 3.1).

Env keys (``PHASE_ENV_KEYS``) are the per-box settings a joiner rendered for
the CURRENT phase differs from the launch wrapper on; the sealed-equality
rules exempt them when the plan carries a phase table and the row names its
phase (ops/fleet/join_node.py, ops/fleet/launch_preflight.py).

Corpus members (2026-09-16, docs/ops/CORPUS_MEMBERS.md): a phase may declare
``corpus_members`` — the manifest of several token files whose union is its
corpus (mesh/data/corpus_members.py). ``n_samples`` is then DERIVED from the
members at the phase's ``seq_len`` (a given value must agree), the shard
geometry / covers / token-clock arithmetic run over the union unchanged, the
per-box env carries the manifest inline (``MESH_CORPUS_MEMBERS``; the table
digest covers it, INV-3) and the authority env carries the union's geometry
signature (``MESH_SHARD_CORPUS_MEMBERS_SHA256``, verified on every grant,
INV-2). ``corpus_stream_urls`` may then be empty (it still names the val
mirrors when the manifest declares no val file).
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field, fields
from typing import Any, Mapping, Sequence

from mesh.data.corpus_members import CorpusMembers, CorpusMembersError

__all__ = [
    "PHASE_ENV_KEYS",
    "PHASE_SWITCH_IN_PROCESS",
    "PHASE_SWITCH_MODES",
    "PHASE_TABLE_SCHEMA",
    "PhaseSpec",
    "PhaseTable",
    "PhaseTableError",
    "phase_env",
    "apply_phase_env",
    "render_corpus_members_env",
]

PHASE_TABLE_SCHEMA = "phase_table:1"
ON_EXHAUSTION = ("advance", "finish")
CLOSE_POLICIES = ("finish", "drop")
# How phase N+1's authority comes to exist (docs/ops/PHASE_SEAM_FIX.md, the start025
# seam of 2026-09-17): "" = one authority PROCESS per phase on DISTINCT endpoints,
# handed off by the explicit / pulled handoff (PHASE_TRANSITION.md 2.3);
# "in_process" = ONE supervised authority endpoint serves the whole chain and
# switches phases itself at the phase end (mesh/data/shard_authority.PhaseChainAuthority).
# A table whose consecutive phases share an endpoint is refused unless it declares
# in_process (start025 sealed P2's assign_urls == P1's with nothing to switch them).
PHASE_SWITCH_IN_PROCESS = "in_process"
PHASE_SWITCH_MODES = ("", PHASE_SWITCH_IN_PROCESS)

# Box env keys that differ per phase (the joiner / adopter renders them from
# the phase record the coordinator delivers, never from the launch wrapper).
PHASE_ENV_KEYS: tuple[str, ...] = (
    "MESH_PHASE_ID",
    "MESH_DATA_ASSIGN_URLS",
    "MESH_CORPUS_STREAM_URLS",
    "MESH_SHARD_SEQ_LEN",
    "MESH_SHARD_PHASE_COVERS",
    "MESH_SHARD_SERVED_TOKENS_BASE",
    "MESH_SHARD_START_CURSOR",
    "MESH_ACCUM_PIN",
    "MESH_TOKENS_PER_STEP",
    "MESH_JIT_CACHE_TAG",
    "MESH_PHASE_RECIPE_JSON",
    "MESH_CORPUS_MEMBERS",
)


class PhaseTableError(ValueError):
    pass


def _canonical(doc: Mapping[str, Any]) -> bytes:
    return json.dumps(doc, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


@dataclass(frozen=True)
class PhaseSpec:
    """One phase of the sealed schedule (2.2). ``recipe`` is the trainer's
    opaque per-phase configuration (recompute mode, graph policy, packing /
    masking geometry, positional policy); the authority never reads it."""

    phase_id: str
    corpus: str                      # corpus tag (the last path element of the stream URLs)
    corpus_stream_urls: tuple[str, ...]
    n_samples: int
    shard_samples: int
    seq_len: int
    phase_covers: int
    assign_urls: tuple[str, ...]     # authority routes (primary + transparent mirrors)
    accum_pin: int
    tokens_per_step: int
    start_cursor: int = 0
    predecessor: str = ""
    on_exhaustion: str = "advance"
    close_policy: str = "finish"     # slow boxes finish their outstanding phase-N grants (default) or drop them
    jit_cache_tag: str = ""
    corpus_manifest_sha256: str = ""
    served_tokens_base: int = 0      # derived at seal time (predecessor's final tokens); sealed afterwards
    relay_timing: Mapping[str, float] = field(default_factory=dict)   # optional per-phase relay seconds overrides
    recipe: Mapping[str, Any] = field(default_factory=dict)
    # Launch-facing fields (NEXT_STAGES_PROGRAM.md WP C; optional, backward compatible): the long-context
    # recipe the phase trains with (mesh.model.longctx preset name, "" = the 4k baseline), the eval window
    # (0 = seq_len), the LR ladder's multiplier in force at served_tokens_base (derived by seal() from
    # PhaseTable.lr_stepdowns; an explicit value must agree), the re-warm steps at the phase start (None =
    # the launch template's) and the sealed val layout ("" = unsealed).
    longctx_preset: str = ""
    eval_seq_len: int = 0
    lr_multiplier_at_start: float | None = None
    warmup: int | None = None
    eval_val_layout: str = ""
    # Corpus members (2026-09-16; optional, additive): the member manifest payload
    # (mesh/data/corpus_members.CorpusMembers.to_payload) of a phase whose corpus is the union of several
    # token files. None = a single streamed file (corpus_stream_urls). With members, n_samples is derived at
    # (seq_len, shard_samples) -- whole member shards, use_fraction applied -- (0 = derive; a given value must
    # agree) and corpus_stream_urls may be empty.
    corpus_members: Mapping[str, Any] | None = None

    def __post_init__(self) -> None:
        if not str(self.phase_id).strip():
            raise PhaseTableError("phase_id is required")
        if ":" in self.phase_id or "/" in self.phase_id:
            raise PhaseTableError(f"phase_id {self.phase_id!r} must not contain ':' or '/'")
        if not str(self.corpus).strip():
            raise PhaseTableError(f"{self.phase_id}: corpus is required")
        if self.corpus_members is not None:
            for name in ("seq_len", "shard_samples"):
                if type(getattr(self, name)) is not int or getattr(self, name) <= 0:
                    raise PhaseTableError(f"{self.phase_id}: {name} must be a positive int (got {getattr(self, name)!r})")
            try:
                members = CorpusMembers.from_payload(self.corpus_members)
                derived = members.geometry(self.seq_len, self.shard_samples).n_samples
            except CorpusMembersError as exc:
                raise PhaseTableError(f"{self.phase_id}: corpus_members: {exc}") from None
            # canonical payload (what the digest, the env and the authority document carry)
            object.__setattr__(self, "corpus_members", json.loads(members.to_json()))
            if self.n_samples in (0, None):
                object.__setattr__(self, "n_samples", int(derived))
            elif type(self.n_samples) is not int or self.n_samples != derived:
                raise PhaseTableError(f"{self.phase_id}: n_samples {self.n_samples!r} != the {derived} samples of the "
                                      f"corpus members at seq_len {self.seq_len} / shard_samples {self.shard_samples}")
        for name in ("n_samples", "shard_samples", "seq_len", "phase_covers", "accum_pin", "tokens_per_step"):
            value = getattr(self, name)
            if type(value) is not int or value <= 0:
                raise PhaseTableError(f"{self.phase_id}: {name} must be a positive int (got {value!r})")
        if type(self.start_cursor) is not int or self.start_cursor < 0:
            raise PhaseTableError(f"{self.phase_id}: start_cursor must be a non-negative int")
        if type(self.served_tokens_base) is not int or self.served_tokens_base < 0:
            raise PhaseTableError(f"{self.phase_id}: served_tokens_base must be a non-negative int")
        if self.n_samples < self.shard_samples:
            raise PhaseTableError(f"{self.phase_id}: corpus smaller than one shard")
        if self.start_cursor >= self.phase_covers * self.n_shards:
            raise PhaseTableError(f"{self.phase_id}: start_cursor {self.start_cursor} is outside the phase "
                                  f"({self.phase_covers} x {self.n_shards} visits)")
        if self.on_exhaustion not in ON_EXHAUSTION:
            raise PhaseTableError(f"{self.phase_id}: on_exhaustion must be one of {ON_EXHAUSTION}")
        if self.close_policy not in CLOSE_POLICIES:
            raise PhaseTableError(f"{self.phase_id}: close_policy must be one of {CLOSE_POLICIES}")
        if not self.assign_urls or len(set(self.assign_urls)) != len(self.assign_urls):
            raise PhaseTableError(f"{self.phase_id}: assign_urls must be a non-empty list without duplicates")
        if not self.corpus_stream_urls and self.corpus_members is None:
            raise PhaseTableError(f"{self.phase_id}: corpus_stream_urls is required")
        for url in self.corpus_stream_urls:
            if url.rstrip("/").rsplit("/", 1)[-1] != self.corpus:
                raise PhaseTableError(f"{self.phase_id}: stream url {url!r} does not end in the corpus tag {self.corpus!r}")
        if not isinstance(self.longctx_preset, str):
            raise PhaseTableError(f"{self.phase_id}: longctx_preset must be a string ('' = none)")
        if type(self.eval_seq_len) is not int or self.eval_seq_len < 0:
            raise PhaseTableError(f"{self.phase_id}: eval_seq_len must be a non-negative int (0 = seq_len)")
        if self.lr_multiplier_at_start is not None:
            if isinstance(self.lr_multiplier_at_start, bool) or not isinstance(self.lr_multiplier_at_start, (int, float)) \
                    or not 0.0 < float(self.lr_multiplier_at_start) <= 1.0:
                raise PhaseTableError(f"{self.phase_id}: lr_multiplier_at_start must be in (0, 1]")
            object.__setattr__(self, "lr_multiplier_at_start", float(self.lr_multiplier_at_start))
        if self.warmup is not None and (type(self.warmup) is not int or self.warmup < 0):
            raise PhaseTableError(f"{self.phase_id}: warmup must be a non-negative int or None")
        if self.eval_val_layout not in ("", "fixed", "random"):
            raise PhaseTableError(f"{self.phase_id}: eval_val_layout must be '', 'fixed' or 'random'")

    @property
    def n_shards(self) -> int:
        return self.n_samples // self.shard_samples

    @property
    def members(self) -> CorpusMembers | None:
        """The member manifest (None for a single-file phase)."""
        return CorpusMembers.from_payload(self.corpus_members) if self.corpus_members is not None else None

    @property
    def corpus_members_sha256(self) -> str:
        """The union's geometry signature at this phase's (seq_len, shard_samples) ("" = single file): what
        the authority verifies on every grant (MESH_SHARD_CORPUS_MEMBERS_SHA256)."""
        members = self.members
        return members.geometry(self.seq_len, self.shard_samples).signature_sha256() if members is not None else ""

    @property
    def corpus_members_manifest_sha256(self) -> str:
        """The manifest digest ("" = single file): what a joiner's MESH_CORPUS_MEMBERS renders to."""
        members = self.members
        return members.digest() if members is not None else ""

    @property
    def effective_eval_seq_len(self) -> int:
        return int(self.eval_seq_len or self.seq_len)

    @property
    def phase_end_cursor(self) -> int:
        return self.phase_covers * self.n_shards

    @property
    def final_served_samples(self) -> int:
        """Samples this phase serves when it closes (grant-count based)."""
        return (self.phase_end_cursor - self.start_cursor) * self.shard_samples

    @property
    def final_served_tokens(self) -> int:
        """The token clock at this phase's close = the next phase's base."""
        return self.served_tokens_base + self.final_served_samples * self.seq_len

    def to_payload(self) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for f in fields(self):
            value = getattr(self, f.name)
            if isinstance(value, tuple):
                value = list(value)
            elif isinstance(value, Mapping):
                value = dict(value)
            if f.name == "corpus_members" and value is None:
                continue        # additive: a single-file table's payload (and digest) is unchanged
            out[f.name] = value
        return out

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> "PhaseSpec":
        known = {f.name for f in fields(cls)}
        unknown = sorted(set(payload) - known)
        if unknown:
            raise PhaseTableError(f"phase payload carries unknown fields: {unknown}")
        values = dict(payload)
        if values.get("corpus_members") is not None:
            values.setdefault("n_samples", 0)
            values.setdefault("corpus_stream_urls", ())
        for name in ("corpus_stream_urls", "assign_urls"):
            if name in values:
                values[name] = tuple(str(v) for v in values[name])
        return cls(**values)


def lr_multiplier_at(stepdowns: Sequence[tuple[int, float]], tokens: int) -> float:
    """The step-down product in force at ``tokens`` (the trainer applies a multiplier at tokens >= threshold)."""
    mult = 1.0
    for threshold, factor in stepdowns:
        if int(tokens) >= int(threshold):
            mult *= float(factor)
    return mult


@dataclass(frozen=True)
class PhaseTable:
    generation: str
    run_id: str
    lr_thresholds: tuple[int, ...]
    lr_epoch_horizon_steps: int
    phases: tuple[PhaseSpec, ...]
    schema: str = PHASE_TABLE_SCHEMA
    # The LR ladder's multipliers (WP C; optional): (threshold tokens, multiplier) pairs, every threshold one
    # of lr_thresholds (the anneal start is a threshold without a multiplier). With a ladder every phase's
    # lr_multiplier_at_start is the product at its served_tokens_base (seal() derives it, __post_init__ checks).
    lr_stepdowns: tuple[tuple[int, float], ...] = ()
    # PHASE_SWITCH_MODES: "" (one authority process per phase, distinct endpoints, explicit handoff) or
    # "in_process" (one supervised endpoint serves the chain and switches at the phase end). Sealed identity
    # (part of the digest when set); a legacy table's payload / digest is unchanged.
    phase_switch: str = ""

    def __post_init__(self) -> None:
        if self.schema != PHASE_TABLE_SCHEMA:
            raise PhaseTableError(f"phase table schema {self.schema!r} != {PHASE_TABLE_SCHEMA!r}")
        if not self.phases:
            raise PhaseTableError("a phase table needs at least one phase")
        if not isinstance(self.phase_switch, str) or self.phase_switch not in PHASE_SWITCH_MODES:
            raise PhaseTableError(f"phase_switch must be one of {PHASE_SWITCH_MODES}, got {self.phase_switch!r}")
        thresholds = tuple(sorted({int(v) for v in self.lr_thresholds}))
        if any(v <= 0 for v in thresholds):
            raise PhaseTableError("lr_thresholds must be positive token counts")
        object.__setattr__(self, "lr_thresholds", thresholds)
        if int(self.lr_epoch_horizon_steps) < 1:
            raise PhaseTableError("lr_epoch_horizon_steps must be >= 1")
        stepdowns = []
        for entry in self.lr_stepdowns:
            try:
                threshold, mult = int(entry[0]), float(entry[1])
            except (TypeError, ValueError, IndexError):
                raise PhaseTableError(f"lr_stepdowns entry {entry!r} must be (tokens, multiplier)") from None
            if threshold not in thresholds:
                raise PhaseTableError(f"lr_stepdowns threshold {threshold} is not one of lr_thresholds {thresholds}")
            if not 0.0 < mult <= 1.0:
                raise PhaseTableError(f"lr_stepdowns multiplier must be in (0, 1], got {mult}")
            stepdowns.append((threshold, mult))
        stepdowns.sort()
        if len({t for t, _ in stepdowns}) != len(stepdowns):
            raise PhaseTableError("lr_stepdowns thresholds must be unique")
        object.__setattr__(self, "lr_stepdowns", tuple(stepdowns))
        ids = [p.phase_id for p in self.phases]
        if len(set(ids)) != len(ids):
            raise PhaseTableError(f"duplicate phase ids: {ids}")
        for index, phase in enumerate(self.phases):
            expected_pred = self.phases[index - 1].phase_id if index else ""
            if phase.predecessor != expected_pred:
                raise PhaseTableError(f"{phase.phase_id}: predecessor {phase.predecessor!r} != {expected_pred!r} (chain order)")
            last = index == len(self.phases) - 1
            if last and phase.on_exhaustion != "finish":
                raise PhaseTableError(f"{phase.phase_id}: the last phase must finish, not {phase.on_exhaustion!r}")
            if not last and phase.on_exhaustion != "advance":
                raise PhaseTableError(f"{phase.phase_id}: only the last phase may finish")
            if index:
                prev = self.phases[index - 1]
                if phase.served_tokens_base != prev.final_served_tokens:
                    raise PhaseTableError(
                        f"{phase.phase_id}: served_tokens_base {phase.served_tokens_base} != predecessor "
                        f"{prev.phase_id}'s final served tokens {prev.final_served_tokens} (seal() derives it)")
                # The seam rule (docs/ops/PHASE_SEAM_FIX.md): a successor served from its predecessor's
                # endpoint(s) exists only if the authority switches phases IN PROCESS; a separate-process
                # successor needs its own endpoint(s). start025 (2026-09-17) sealed P2's assign_urls == P1's
                # under the separate-process contract, so at the seam the P1 process kept answering and
                # every box died on a geometry refusal.
                shared = set(prev.assign_urls) & set(phase.assign_urls)
                if self.phase_switch == PHASE_SWITCH_IN_PROCESS:
                    if set(prev.assign_urls) != set(phase.assign_urls):
                        raise PhaseTableError(
                            f"{phase.phase_id}: phase_switch=in_process needs the SAME assign_urls on every phase "
                            f"(one supervised endpoint serves the chain), but {prev.phase_id} seals "
                            f"{sorted(prev.assign_urls)} and {phase.phase_id} seals {sorted(phase.assign_urls)}")
                elif shared:
                    raise PhaseTableError(
                        f"{phase.phase_id}: assign_urls {sorted(shared)} are also {prev.phase_id}'s. A separate authority "
                        "process per phase needs its own endpoint(s), and nothing would switch a shared endpoint to the "
                        f"next phase (the start025 seam, 2026-09-17). Seal phase_switch='{PHASE_SWITCH_IN_PROCESS}' (the "
                        "authority switches phases in process on one supervised endpoint) or give the phase distinct "
                        "endpoints.")
            elif phase.served_tokens_base < 0:
                raise PhaseTableError("first phase base must be >= 0")
            if self.lr_stepdowns and phase.lr_multiplier_at_start is not None:
                expected = lr_multiplier_at(self.lr_stepdowns, phase.served_tokens_base)
                if abs(float(phase.lr_multiplier_at_start) - expected) > 1e-9:
                    raise PhaseTableError(f"{phase.phase_id}: lr_multiplier_at_start {phase.lr_multiplier_at_start} != the ladder's "
                                          f"product {expected:.6g} at served_tokens_base {phase.served_tokens_base}")

    # -- construction -----------------------------------------------------------
    @classmethod
    def seal(cls, *, generation: str, run_id: str, lr_thresholds: Sequence[int], lr_epoch_horizon_steps: int,
             phases: Sequence[PhaseSpec], first_base: int = 0,
             lr_stepdowns: Sequence[tuple[int, float]] = (), phase_switch: str = "") -> "PhaseTable":
        """Derive the base chain and the predecessor links; validate the rest.
        ``first_base``: tokens served before the first phase of this table (a
        P2 table starts at P1's total). ``lr_stepdowns``: the ladder's
        multipliers; with one, every phase's ``lr_multiplier_at_start`` is
        derived (an explicit value that disagrees refuses). ``phase_switch``:
        PHASE_SWITCH_MODES (in_process = one endpoint serves the chain)."""
        chain: list[PhaseSpec] = []
        base = int(first_base)
        ladder = tuple((int(t), float(m)) for t, m in lr_stepdowns)
        for index, phase in enumerate(phases):
            values = phase.to_payload()
            values["served_tokens_base"] = base
            values["predecessor"] = chain[-1].phase_id if chain else ""
            values["on_exhaustion"] = "finish" if index == len(phases) - 1 else "advance"
            if ladder:
                mult = lr_multiplier_at(ladder, base)
                if phase.lr_multiplier_at_start is not None and abs(float(phase.lr_multiplier_at_start) - mult) > 1e-9:
                    raise PhaseTableError(f"{phase.phase_id}: lr_multiplier_at_start {phase.lr_multiplier_at_start} != the ladder's "
                                          f"product {mult:.6g} at served_tokens_base {base}")
                values["lr_multiplier_at_start"] = round(mult, 12)
            sealed = PhaseSpec.from_payload(values)
            chain.append(sealed)
            base = sealed.final_served_tokens
        return cls(generation=str(generation), run_id=str(run_id), lr_thresholds=tuple(int(v) for v in lr_thresholds),
                   lr_epoch_horizon_steps=int(lr_epoch_horizon_steps), phases=tuple(chain), lr_stepdowns=ladder,
                   phase_switch=str(phase_switch or ""))

    def to_payload(self) -> dict[str, Any]:
        out = {
            "schema": self.schema, "generation": self.generation, "run_id": self.run_id,
            "lr_thresholds": list(self.lr_thresholds), "lr_epoch_horizon_steps": int(self.lr_epoch_horizon_steps),
            "phases": [p.to_payload() for p in self.phases],
        }
        if self.lr_stepdowns:
            out["lr_stepdowns"] = [[int(t), float(m)] for t, m in self.lr_stepdowns]
        if self.phase_switch:
            out["phase_switch"] = self.phase_switch      # additive: a legacy table's payload / digest is unchanged
        return out

    @property
    def in_process_switch(self) -> bool:
        return self.phase_switch == PHASE_SWITCH_IN_PROCESS

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> "PhaseTable":
        if not isinstance(payload, Mapping):
            raise PhaseTableError("phase table payload must be a mapping")
        try:
            phases = tuple(PhaseSpec.from_payload(p) for p in payload["phases"])
            return cls(generation=str(payload["generation"]), run_id=str(payload["run_id"]),
                       lr_thresholds=tuple(int(v) for v in payload["lr_thresholds"]),
                       lr_epoch_horizon_steps=int(payload["lr_epoch_horizon_steps"]), phases=phases,
                       schema=str(payload.get("schema", PHASE_TABLE_SCHEMA)),
                       lr_stepdowns=tuple((int(t), float(m)) for t, m in payload.get("lr_stepdowns", []) or []),
                       phase_switch=str(payload.get("phase_switch", "") or ""))
        except (KeyError, TypeError) as exc:
            raise PhaseTableError(f"phase table payload malformed: {exc!r}") from exc

    def digest(self) -> str:
        return hashlib.sha256(_canonical(self.to_payload())).hexdigest()

    # -- lookup -------------------------------------------------------------------
    @property
    def ids(self) -> tuple[str, ...]:
        return tuple(p.phase_id for p in self.phases)

    def index_of(self, phase_id: str) -> int:
        try:
            return self.ids.index(str(phase_id))
        except ValueError:
            raise PhaseTableError(f"unknown phase {phase_id!r} (table: {self.ids})") from None

    def phase(self, phase_id: str) -> PhaseSpec:
        return self.phases[self.index_of(phase_id)]

    def successor(self, phase_id: str) -> PhaseSpec | None:
        index = self.index_of(phase_id)
        return self.phases[index + 1] if index + 1 < len(self.phases) else None

    def first(self) -> PhaseSpec:
        return self.phases[0]

    # -- documents ------------------------------------------------------------------
    def next_phase_document(self, phase_id: str) -> dict[str, Any] | None:
        """What the phase-N authority's ``advance`` outcome carries: the
        successor's endpoint + geometry + budget + batch settings. None for
        the last phase (FINISH)."""
        nxt = self.successor(phase_id)
        if nxt is None:
            return None
        doc = {
            "phase_id": nxt.phase_id, "predecessor": nxt.predecessor,
            "assign_urls": list(nxt.assign_urls), "corpus": nxt.corpus,
            "corpus_stream_urls": list(nxt.corpus_stream_urls),
            "corpus_manifest_sha256": nxt.corpus_manifest_sha256,
            "n_samples": int(nxt.n_samples), "shard_samples": int(nxt.shard_samples),
            "seq_len": int(nxt.seq_len), "phase_covers": int(nxt.phase_covers),
            "start_cursor": int(nxt.start_cursor), "served_tokens_base": int(nxt.served_tokens_base),
            "accum_pin": int(nxt.accum_pin), "tokens_per_step": int(nxt.tokens_per_step),
            "on_exhaustion": nxt.on_exhaustion, "close_policy": nxt.close_policy,
            "jit_cache_tag": nxt.jit_cache_tag, "lr_thresholds": list(self.lr_thresholds),
            "lr_epoch_horizon_steps": int(self.lr_epoch_horizon_steps),
            "relay_timing": dict(nxt.relay_timing), "recipe": dict(nxt.recipe),
            # launch-facing fields (WP C): the successor's context recipe, eval window, re-warm, val layout and
            # the ladder in force at its start (the trainer's transition routine, WP D, switches on these)
            "longctx_preset": nxt.longctx_preset, "eval_seq_len": nxt.effective_eval_seq_len,
            "lr_multiplier_at_start": nxt.lr_multiplier_at_start, "warmup": nxt.warmup,
            "eval_val_layout": nxt.eval_val_layout,
            "lr_stepdowns": [[int(t), float(m)] for t, m in self.lr_stepdowns],
            "phase_table_sha256": self.digest(),
        }
        if nxt.corpus_members is not None:
            # corpus members (2026-09-16): the successor's manifest rides the advance document so the box
            # builds its member union from the same sealed list a joiner would be rendered
            doc["corpus_members"] = dict(nxt.corpus_members)
        return doc

    def authority_env(self, phase_id: str, *, state_path: str, port: int) -> dict[str, str]:
        """The MESH_SHARD_* environment of the phase's authority process
        (mesh/data/shard_authority.py __main__)."""
        phase = self.phase(phase_id)
        nxt = self.next_phase_document(phase_id)
        pred = self.phases[self.index_of(phase_id) - 1] if phase.predecessor else None
        env = {
            "MESH_FLEET_GENERATION": self.generation, "MESH_FLEET_LAUNCH_ID": self.generation,
            "C24_RUN_ID": self.run_id, "MESH_SHARD_CORPUS": phase.corpus,
            "MESH_SHARD_STATE": str(state_path), "MESH_SHARD_PORT": str(int(port)),
            "MESH_SHARD_ADOPT_LINEAGE": "0",
            "MESH_SHARD_SAMPLES_TOTAL": str(phase.n_samples), "MESH_SHARD_SAMPLES": str(phase.shard_samples),
            "MESH_SHARD_SEQ_LEN": str(phase.seq_len),
            "MESH_LR_EPOCH_THRESHOLDS": ",".join(str(v) for v in self.lr_thresholds),
            "MESH_LR_EPOCH_HORIZON_STEPS": str(self.lr_epoch_horizon_steps),
            "MESH_SHARD_PHASE_COVERS": str(phase.phase_covers),
            "MESH_SHARD_SERVED_TOKENS_BASE": str(phase.served_tokens_base),
            "MESH_SHARD_START_CURSOR": str(phase.start_cursor),
            "MESH_SHARD_PHASE_ID": phase.phase_id,
            "MESH_SHARD_PREDECESSOR": phase.predecessor,
            "MESH_SHARD_PREDECESSOR_URLS": ",".join(pred.assign_urls) if pred is not None else "",
            "MESH_SHARD_ON_EXHAUSTION": phase.on_exhaustion,
            "MESH_SHARD_CLOSE_POLICY": phase.close_policy,
            "MESH_SHARD_NEXT_PHASE_JSON": json.dumps(nxt, sort_keys=True) if nxt is not None else "",
        }
        if phase.corpus_members is not None:
            # corpus members (2026-09-16): the union's geometry signature, verified on every grant
            env["MESH_SHARD_CORPUS_MEMBERS_SHA256"] = phase.corpus_members_sha256
        if self.in_process_switch:
            # One supervised endpoint serves the whole chain (docs/ops/PHASE_SEAM_FIX.md): the process
            # needs the sealed table to build every successor itself; the predecessor puller is not used.
            env["MESH_SHARD_PHASE_SWITCH"] = PHASE_SWITCH_IN_PROCESS
            env["MESH_SHARD_PHASE_TABLE_JSON"] = json.dumps(self.to_payload(), sort_keys=True)
            env["MESH_SHARD_PREDECESSOR_URLS"] = ""
        return env


def render_corpus_members_env(doc: Mapping[str, Any] | None) -> str:
    """MESH_CORPUS_MEMBERS for a phase: the canonical inline manifest JSON ("" = single file). One renderer
    for the phase table and the advance record so a box switched by the authority carries exactly the
    env a joiner of the new phase is rendered."""
    if not doc:
        return ""
    try:
        return CorpusMembers.from_payload(doc).to_json()
    except CorpusMembersError as exc:
        raise PhaseTableError(f"corpus_members: {exc}") from None


def phase_env(phase: PhaseSpec) -> dict[str, str]:
    """The per-box env of one phase (the keys in PHASE_ENV_KEYS)."""
    return {
        "MESH_PHASE_ID": phase.phase_id,
        "MESH_DATA_ASSIGN_URLS": ",".join(phase.assign_urls),
        "MESH_CORPUS_STREAM_URLS": ",".join(phase.corpus_stream_urls),
        "MESH_SHARD_SEQ_LEN": str(phase.seq_len),
        "MESH_SHARD_PHASE_COVERS": str(phase.phase_covers),
        "MESH_SHARD_SERVED_TOKENS_BASE": str(phase.served_tokens_base),
        "MESH_SHARD_START_CURSOR": str(phase.start_cursor),
        "MESH_ACCUM_PIN": str(phase.accum_pin),
        "MESH_TOKENS_PER_STEP": str(phase.tokens_per_step),
        "MESH_JIT_CACHE_TAG": phase.jit_cache_tag,
        "MESH_PHASE_RECIPE_JSON": json.dumps(dict(phase.recipe), sort_keys=True),
        "MESH_CORPUS_MEMBERS": render_corpus_members_env(phase.corpus_members),
    }


def apply_phase_env(env: Mapping[str, str], phase: PhaseSpec) -> dict[str, str]:
    """A copy of ``env`` with the phase keys rendered for ``phase``."""
    out = dict(env)
    out.update(phase_env(phase))
    return out
