"""Offline, idempotent GDN2 ownership migration of COPIED trunk checkpoints.

Context (docs/ops/START012_GDN2_MIGRATION_CHECKLIST_20260907.md, sections C,
D, E): production start012 had the GDN2 fast-path projection matrices
(``layers.*._fast_impl.{q,k,v,f.0,f.1,b,w,g.0,g.1,o}_proj.weight``; the set
M) both trunk-synced and canonical-held-out, so every trunk install into them
was reverted in the same step. Those weights became node-private and every
trunk-side accumulator over M (learner EF ``e``, home velocity ``u['rda']``,
home publication residual, debts, window bases, canonical accumulators /
codec EF / replay queues) is phantom work. This module implements the STATE
transformation for a checkpoint-based restart into a new generation; the
trainer-side ownership fix is a separate change.

Vocabulary
  M      the affected coordinates: every trunk-layout key whose parameter is a
         ``_fast_impl`` matrix of the ``recurrent_gate_fn`` / ``recurrent_obs``
         families (``mesh.runtime.state_registry`` predicates) -- built from
         the ACTUAL model parameter names and fragment layouts, never from a
         hardcoded list; rejected on duplicates, unknown keys, shape mismatch,
         sliced (partial) coverage or a non-``rda`` class.
  K      the complement inside every fragment; retained BITWISE.
  anchor the common M target installed everywhere: the committed publication
         (the home checkpoint's Pub at its version) or a named donor's trained
         matrices, cast once to bf16 (the Pub domain) and then to every alias'
         dtype exactly as an ordinary install does.

What the migration does (section D)
  * model weights / learner Pub / every alias / window bases: M := anchor.
  * learner ``e``, home ``u['rda']``, home publication residual: M := 0, K kept
    bit for bit (verified by digest); ``u['avg']`` must already be zero on M.
  * pending offers: settled EXACTLY ONCE through the real learner code
    (``restore`` -> ``_apply_record`` / ``swap_installs`` with the committed
    records the operator supplies; unencoded windows banked through
    ``_drop_unsent``). An encoded / dispatched offer with no committed record
    naming its round is a BLOCKER (unknown commit outcome), never a NOOP.
  * canonical accumulators (``parallax_sync_state.canonical_replay``,
    ``pre_step_lowrank_gradient_ef``), legacy coupled-lane debts / momentum:
    the M entries are removed (never re-credited); the migration stamp lets
    the trainer's loader refuse a resurrected M entry (``refuse_retired_lane_state``).
  * RDA class metadata (learner debt ages / leak streaks, home controller r0
    stages / EMAs / switch cap) reset by a NAMED field list; the controller's
    ``mode`` / ``config_epoch`` / ``versions`` identities are preserved so a
    loader never invents an arm switch. ``ramp_base_version`` and
    ``rms_window`` are FRAGMENT-WIDE (they also drive the ``avg`` class):
    they are preserved unless the explicit opt-ins ``reset_ramp_base`` /
    ``reset_rms_window`` are given, and the manifest prints the avg-class
    consequence when they are.
  * the new generation starts at version 0 (the relay registers genesis heads
    at version 0 and commits only ``head + 1``): learner slots and the home
    state are re-based to version 0 under the target run id / run epoch; the
    coupled ramp position is preserved by default by re-basing
    ``ramp_base_version`` (``version - ramp_base_version`` is invariant);
    density-policy ``effective_version`` is re-based to 0 (same epoch / rda /
    avg -- the release state itself is untouched); a STAGED density release
    pending at the freeze is a blocker.
  * old-generation fencing: the lane epoch is the existing
    ``fragment_generation``; every slot is bumped to ``migration_epoch`` (old
    maximum + 1) and the stamp is persisted (learner checkpoint key
    ``migration_epoch``; home meta ``migration_epoch``). The learner's
    disposition paths settle a pre-migration pending WITHOUT re-credit or
    un-debit, and the home refuses pre-migration envelopes -- see
    ``mesh/runtime/trunk_syncer/learner.py`` and ``syncer.py``.
  * local Muon state follows the WEIGHT treatment per coordinate: K (weights
    unchanged) preserved bit for bit; M replaced by the publication -> the
    replaced coordinates' momentum is RESET by default (``m_momentum``:
    ``reset`` | ``preserve`` | ``damp:<lambda>`` | ``donor``); M copied from a
    donor -> ``donor`` carries the donor's corresponding state and a
    comparison artifact (norms / cosines of recipient, donor and reset) is
    always emitted so the choice is measured. The canonical replay path
    (``apply_anchor_replay_muon`` -> ``BatchedMuon.replay_window`` ->
    ``_apply_chunk``) updates the SAME ``muon.states[name]`` buffer as the
    ordinary step, so there is exactly one Muon buffer per M matrix; an M
    name that ALSO carries Adam-convention canonical moments
    (``canonical_replay.moments``) is an ambiguous convention and is refused.
    Buffers found, their dtype and the step-count lag against
    ``completed_step`` are recorded per matrix (staleness of held-out units).
  * token-budget clocks, the LR schedule and the density release state are
    not touched; ordinary installs never gain a reset (nothing here runs in
    the trainer's step path).

Idempotency: the identity of a run is a digest over the source files and the
options. Outputs are written first (each file atomically), the MANIFEST next
and a DONE marker last; a re-run over a finished output verifies identity and
returns 0 without a second refund/reset cycle, a re-run over a crashed output
rebuilds it from the (immutable) source, and a run whose SOURCE already carries
the migration stamp is a verify-only pass over the invariants.

No production process, host or checkpoint is touched by this module: it reads
and writes local copies only.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import os
import re
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

import torch

from mesh.runtime.canonical_root import canonical_json, tensor_digest
from mesh.runtime.state_registry import _is_recurrent_gate_fn, _is_recurrent_obs
from mesh.runtime.trunk_client import decode_state_blob, encode_state_blob, fragment_digest_of, tensor_bytes

MIGRATION_SCHEMA = "gdn2-ownership-migration-v1"
MIGRATION_VERSION = 1
STAMP_KEY = "gdn2_migration"            # parallax_sync_state[STAMP_KEY] (boxes) / FragmentSyncState.meta[STAMP_KEY] (home)
MIGRATION_EPOCH_KEY = "migration_epoch"  # learner checkpoint payload key / home meta key
RETIRED_LANE = "canonical_gdn2"
CLS_RDA = "rda"
CLS_AVG = "avg"
MANIFEST_NAME = "MANIFEST.json"
DONE_NAME = "DONE"
COMPARISON_NAME = "momentum_comparison.json"
HOME_PAYLOAD_NAMES = ("pub", "u", "controller", "meta")
MOMENTUM_POLICIES = ("reset", "preserve", "damp", "donor")
DAMP_CAVEAT = (
    "Muon orthogonalizes the momentum-derived direction (mesh/optim/muon.py _apply_chunk: "
    "newton_schulz_orthogonalize(momentum-blend)), so damping the momentum buffer by lambda changes the "
    "balance between history and the incoming gradient inside that direction, NOT the step size "
    "(0.2*sqrt(max(rows, cols))*lr); a gentler transplant also needs an explicit LR treatment "
    "(m_lr_warmup_steps is recorded for the trainer to honor, never invented here)."
)
# Learner-side per-slot fields the migration resets on the rda class (per-class scope).
LEARNER_RDA_CLASS_RESET_FIELDS = ("debt_age_by_class", "leak_streak_by_class")
# Home-side ClassController fields reset for the rda class (phantom-derived r0 stages / EMAs / switch cap);
# mode / config_epoch / versions / switches are identities and are preserved.
CONTROLLER_RDA_RESET_FIELDS = ("stages", "r0", "r0_frozen", "r0_density", "m_norm_last", "rho_ema", "xs_ema",
                               "f_norm_ema", "m_norm_ema", "mu_eff_ema")
CONTROLLER_PRESERVED_FIELDS = ("mode", "config_epoch", "versions", "switches")
# parallax_sync_state lanes this migration understands; any OTHER lane holding M-keyed state is refused.
COVERED_LANES = frozenset({"trunk_syncer", "coupled_sparse_rda", "canonical_replay", "pre_step_lowrank_gradient_ef",
                           STAMP_KEY})
CANONICAL_REPLAY_M_MAPS = ("moments", "replay_steps", "gradient_ef", "gradient_accum", "gradient_accum_counts",
                           "outer_momentum", "outer_momentum_steps")
_VIEW_KEY_RE = re.compile(r"^(?P<name>.+?)::(?:last\[(?P<a>\d+):(?P<b>\d+)\]|rows(?P<ra>\d+):(?P<rb>\d+))$")


class MigrationError(RuntimeError):
    """Integrity violation: the migration fails closed."""


class MigrationBlocker(MigrationError):
    """Unknown commit outcome or unsettleable pending work (checklist C)."""


class AmbiguousOptimizerConvention(MigrationError):
    """An M matrix carries state under both the Muon and the Adam convention."""


# ---------------------------------------------------------------------------
# small helpers
# ---------------------------------------------------------------------------

def fingerprint(t: torch.Tensor) -> str:
    """Content digest of a tensor at its dtype/shape (canonical_root.tensor_digest)."""
    t = t.detach()
    return tensor_digest(tensor_bytes(t), dtype=str(t.dtype), shape=tuple(int(s) for s in t.shape))


def file_digest(path: str | os.PathLike, chunk: int = 1 << 24) -> str:
    h = hashlib.blake2b(digest_size=20)
    with open(path, "rb") as fh:
        while True:
            block = fh.read(chunk)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def _norm(t: torch.Tensor) -> float:
    return float(torch.linalg.vector_norm(t.detach().float()))


def write_atomic(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    with open(tmp, "wb") as fh:
        fh.write(data)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def blob_filename(cid: str) -> str:
    return str(cid).replace(":", "_")


def parse_view_key(key: str) -> tuple[str, str | None, tuple[int, int] | None]:
    """``name`` | ``name::last[a:b]`` (trunk slice of the last dim) |
    ``name::rows a:b`` (canonical row range) -> (name, kind, (a, b))."""
    m = _VIEW_KEY_RE.match(str(key))
    if m is None:
        if "::" in str(key):
            raise MigrationError(f"unparsable view key {key!r}")
        return str(key), None, None
    if m.group("a") is not None:
        return m.group("name"), "last", (int(m.group("a")), int(m.group("b")))
    return m.group("name"), "rows", (int(m.group("ra")), int(m.group("rb")))


def is_m_family(name: str) -> bool:
    """The affected family: ``_fast_impl`` matrices of the recurrent_gate_fn /
    recurrent_obs canonical selector families (state_registry predicates)."""
    name = str(name)
    return "._fast_impl." in name and (_is_recurrent_gate_fn(name) or _is_recurrent_obs(name))


# ---------------------------------------------------------------------------
# layouts
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class TrunkLayout:
    """The genesis-manifest layout of one fragment (duck-types the syncer's
    ``ManifestLayout`` and S2's ``FragmentLayout``: fragment_id, key_order,
    offsets, numels, shapes, numel, class_of, sensitive_keys)."""

    fragment_id: int
    key_order: tuple[str, ...]
    offsets: tuple[int, ...]
    numels: tuple[int, ...]
    shapes: tuple[tuple[int, ...], ...]
    classes: tuple[str, ...]
    numel: int

    @classmethod
    def from_rows(cls, fragment_id: int, rows: Sequence[Mapping[str, Any]], numel: int | None = None) -> "TrunkLayout":
        rows = sorted(rows, key=lambda r: int(r["offset"]))
        keys = tuple(str(r["key"]) for r in rows)
        if len(set(keys)) != len(keys):
            raise MigrationError(f"fragment {fragment_id}: duplicate layout keys")
        if keys != tuple(sorted(keys)):
            raise MigrationError(f"fragment {fragment_id}: layout keys are not in canonical (sorted) order")
        offsets, numels, shapes, classes = [], [], [], []
        off = 0
        for r in rows:
            n = int(r["numel"])
            shape = tuple(int(s) for s in r.get("shape", (n,)))
            if int(r["offset"]) != off or n < 1 or math.prod(shape) != n:
                raise MigrationError(f"fragment {fragment_id}: key {r['key']!r} is not contiguous / shape mismatch")
            c = str(r.get("cls", CLS_RDA))
            if c not in (CLS_RDA, CLS_AVG):
                raise MigrationError(f"fragment {fragment_id}: key {r['key']!r} has unknown class {c!r}")
            offsets.append(off)
            numels.append(n)
            shapes.append(shape)
            classes.append(c)
            off += n
        if numel is not None and int(numel) != off:
            raise MigrationError(f"fragment {fragment_id}: keys cover {off} of {numel} elements")
        return cls(int(fragment_id), keys, tuple(offsets), tuple(numels), tuple(shapes), tuple(classes), off)

    @property
    def sensitive_keys(self) -> frozenset:
        return frozenset(k for k, c in zip(self.key_order, self.classes) if c == CLS_AVG)

    def class_of(self, key: str) -> str:
        return self.classes[self.key_order.index(str(key))]

    def keys_of_class(self, cls_name: str) -> tuple[str, ...]:
        return tuple(k for k, c in zip(self.key_order, self.classes) if c == cls_name)

    def span(self, key: str) -> tuple[int, int]:
        i = self.key_order.index(str(key))
        return int(self.offsets[i]), int(self.numels[i])

    def named(self, flat: torch.Tensor) -> dict[str, torch.Tensor]:
        if int(flat.numel()) != self.numel:
            raise MigrationError(f"fragment {self.fragment_id}: flat vector has {flat.numel()} elements, layout needs {self.numel}")
        return {k: flat[o:o + n].view(s) for k, o, n, s in zip(self.key_order, self.offsets, self.numels, self.shapes)}

    def digest(self, flat: torch.Tensor) -> str:
        return fragment_digest_of(self.named(flat.reshape(-1)))

    def rows(self) -> list[dict]:
        return [{"key": k, "offset": int(o), "numel": int(n), "shape": [int(s) for s in sh], "cls": c}
                for k, o, n, sh, c in zip(self.key_order, self.offsets, self.numels, self.shapes, self.classes)]

    def to_manifest_dict(self) -> dict:
        return {"fragment_id": int(self.fragment_id), "numel": int(self.numel), "keys": self.rows()}


def load_layouts(path: str | os.PathLike) -> tuple[dict[int, TrunkLayout], dict]:
    """(layouts, manifest-doc-or-{}) from a genesis ``manifest.json``
    (``trunk-genesis-v1``) or a plain ``{fragment_id: [rows]}`` json."""
    with open(path, "r", encoding="utf-8") as fh:
        doc = json.load(fh)
    if isinstance(doc, Mapping) and doc.get("schema") == "trunk-genesis-v1":
        layouts = {int(p): TrunkLayout.from_rows(int(p), d["keys"], d.get("numel")) for p, d in doc["layouts"].items()}
        return layouts, dict(doc)
    if isinstance(doc, Mapping):
        return {int(p): TrunkLayout.from_rows(int(p), rows) for p, rows in doc.items()}, {}
    raise MigrationError(f"{path}: unsupported layouts document")


def learner_layout_hash(layouts: Mapping[int, TrunkLayout]) -> str:
    """The learner checkpoint's ``layout_hash`` (checkpoint._layout) recomputed
    from the manifest layouts."""
    doc = [{"id": int(p), "keys": list(layouts[p].key_order), "shapes": [list(s) for s in layouts[p].shapes],
            "sensitive": sorted(layouts[p].sensitive_keys)} for p in sorted(layouts)]
    return hashlib.sha256(json.dumps(doc, sort_keys=True).encode()).hexdigest()


def fragment_views(layouts: Mapping[int, TrunkLayout]):
    """``fragments`` for TrunkLearner: one TensorFragmentView per layout key."""
    from mesh.runtime.coupled_sparse_rda import TensorFragmentView

    out = []
    for p in range(len(layouts)):
        if p not in layouts:
            raise MigrationError(f"layouts are not dense 0..{len(layouts) - 1}: missing {p}")
        views = []
        for key in layouts[p].key_order:
            name, kind, rng = parse_view_key(key)
            if kind == "rows":
                raise MigrationError(f"fragment {p}: trunk layouts never carry row views ({key!r})")
            views.append(TensorFragmentView(name=name) if rng is None else TensorFragmentView(name=name, start=rng[0], end=rng[1]))
        out.append(views)
    return out


# ---------------------------------------------------------------------------
# masks
# ---------------------------------------------------------------------------

@dataclass
class FragmentMask:
    fragment_id: int
    layout: TrunkLayout
    m_keys: tuple[str, ...]
    k_keys: tuple[str, ...]
    flat_mask: torch.Tensor           # bool over the fragment vector, True on M

    @property
    def m_numel(self) -> int:
        return int(self.flat_mask.sum())


@dataclass
class Masks:
    fragments: dict[int, FragmentMask]
    m_names: tuple[str, ...]           # parameter names (whole tensors) of M
    m_shapes: dict[str, tuple[int, ...]]
    family_outside_trunk: tuple[str, ...]   # M-family parameters that are NOT in any trunk layout (not touched)

    @property
    def m_views(self) -> int:
        return sum(len(f.m_keys) for f in self.fragments.values())

    @property
    def m_numel(self) -> int:
        return sum(f.m_numel for f in self.fragments.values())

    def fragment_of(self, name: str) -> int:
        for p, f in self.fragments.items():
            if name in f.m_keys:
                return p
        raise KeyError(name)

    def summary(self) -> dict:
        return {"m_views": self.m_views, "m_numel": self.m_numel, "m_names": list(self.m_names),
                "family_outside_trunk": list(self.family_outside_trunk),
                "per_fragment": {str(p): {"m_keys": list(f.m_keys), "k_keys": list(f.k_keys), "m_numel": f.m_numel}
                                 for p, f in sorted(self.fragments.items())}}


def build_masks(param_shapes: Mapping[str, Sequence[int]], layouts: Mapping[int, TrunkLayout], *,
                family: Callable[[str], bool] = is_m_family, expect_views: int | None = None,
                expect_numel: int | None = None) -> Masks:
    """M / K per fragment from the ACTUAL parameter names + layouts. Rejects
    duplicate keys across fragments, unknown parameters, shape mismatches,
    sliced (partial) coverage of an M parameter, an M key outside the rda
    class, and an M parameter that is not a 2-D matrix."""
    shapes = {str(k): tuple(int(s) for s in v) for k, v in param_shapes.items()}
    seen: dict[str, int] = {}
    fragments: dict[int, FragmentMask] = {}
    m_names: list[str] = []
    m_shapes: dict[str, tuple[int, ...]] = {}
    covered_names: set[str] = set()
    for p in sorted(layouts):
        lay = layouts[p]
        m_keys, k_keys = [], []
        flat = torch.zeros(lay.numel, dtype=torch.bool)
        for key, off, n, shape, cls_name in zip(lay.key_order, lay.offsets, lay.numels, lay.shapes, lay.classes):
            if key in seen:
                raise MigrationError(f"layout key {key!r} appears in fragments {seen[key]} and {p}")
            seen[key] = p
            name, kind, rng = parse_view_key(key)
            if name not in shapes:
                raise MigrationError(f"fragment {p}: layout key {key!r} names an unknown parameter")
            full = shapes[name]
            expected = full if rng is None else full[:-1] + (rng[1] - rng[0],)
            if rng is not None and (rng[0] < 0 or rng[1] > full[-1] or rng[0] >= rng[1]):
                raise MigrationError(f"fragment {p}: slice {key!r} is outside the parameter's last dim {full[-1]}")
            if tuple(shape) != tuple(expected) or math.prod(expected) != n:
                raise MigrationError(f"fragment {p}: key {key!r} layout shape {shape} != parameter view shape {expected}")
            covered_names.add(name)
            if family(name):
                if rng is not None:
                    raise MigrationError(f"fragment {p}: M parameter {name!r} is sliced ({key!r}); partial coverage would bypass the mask")
                if cls_name != CLS_RDA:
                    raise MigrationError(f"fragment {p}: M key {key!r} is class {cls_name!r}, expected {CLS_RDA!r}")
                if len(full) != 2:
                    raise MigrationError(f"fragment {p}: M parameter {name!r} is not a matrix (shape {full})")
                if name in m_shapes:
                    raise MigrationError(f"M parameter {name!r} is covered twice")
                m_keys.append(key)
                m_names.append(name)
                m_shapes[name] = full
                flat[off:off + n] = True
            else:
                k_keys.append(key)
        fragments[p] = FragmentMask(fragment_id=p, layout=lay, m_keys=tuple(m_keys), k_keys=tuple(k_keys), flat_mask=flat)
    outside = tuple(sorted(n for n in shapes if family(n) and n not in covered_names))
    masks = Masks(fragments=fragments, m_names=tuple(sorted(m_names)), m_shapes=m_shapes, family_outside_trunk=outside)
    if expect_views is not None and masks.m_views != int(expect_views):
        raise MigrationError(f"expected {expect_views} M views, found {masks.m_views}")
    if expect_numel is not None and masks.m_numel != int(expect_numel):
        raise MigrationError(f"expected {expect_numel} M parameters, found {masks.m_numel}")
    if not masks.m_names:
        raise MigrationError("no M parameter found in the trunk layouts")
    return masks


# ---------------------------------------------------------------------------
# manifest
# ---------------------------------------------------------------------------

class Manifest:
    """Every touched field: path, scope (per-key | per-class | fragment-wide |
    per-node), action, reason, old / new digest or value, migration version."""

    def __init__(self, *, identity: str, options: Mapping[str, Any]) -> None:
        self.identity = str(identity)
        self.options = dict(options)
        self.entries: list[dict] = []
        self.notes: list[str] = []
        self.blockers: list[str] = []
        self.sections: dict[str, Any] = {}

    def add(self, path: str, *, scope: str, action: str, reason: str, old: Any = None, new: Any = None,
            **extra: Any) -> None:
        if scope not in ("per-key", "per-class", "fragment-wide", "per-node"):
            raise ValueError(f"bad manifest scope {scope!r}")
        self.entries.append({"path": str(path), "scope": scope, "action": action, "reason": reason,
                             "old": old, "new": new, "migration_version": MIGRATION_VERSION, **extra})

    def note(self, text: str) -> None:
        self.notes.append(str(text))

    def to_dict(self) -> dict:
        return {"schema": MIGRATION_SCHEMA, "migration_version": MIGRATION_VERSION, "identity": self.identity,
                "options": self.options, "notes": list(self.notes), "blockers": list(self.blockers),
                "sections": self.sections, "entries": list(self.entries)}

    def to_bytes(self) -> bytes:
        return json.dumps(self.to_dict(), indent=1, sort_keys=True, default=_json_default).encode("utf-8")


def _json_default(o):
    if isinstance(o, (set, frozenset, tuple)):
        return sorted(o) if isinstance(o, (set, frozenset)) else list(o)
    if isinstance(o, torch.Tensor):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    return str(o)


# ---------------------------------------------------------------------------
# anchors
# ---------------------------------------------------------------------------

def anchor_from_publication(pubs: Mapping[int, torch.Tensor], masks: Masks) -> dict[str, torch.Tensor]:
    """{M name: bf16 matrix} sliced out of the committed publications (flat bf16 per fragment)."""
    out: dict[str, torch.Tensor] = {}
    for p, fm in masks.fragments.items():
        flat = pubs[p].detach().reshape(-1)
        if flat.dtype != torch.bfloat16:
            raise MigrationError(f"fragment {p}: publication is {flat.dtype}, expected bf16")
        named = fm.layout.named(flat)
        for key in fm.m_keys:
            out[key] = named[key].clone()
    return out


def anchor_from_donor(model_state: Mapping[str, torch.Tensor], masks: Masks) -> dict[str, torch.Tensor]:
    """{M name: bf16 matrix} from a donor box's trained matrices (its model
    state), rounded ONCE to bf16 (the Pub domain every install passes through)."""
    out: dict[str, torch.Tensor] = {}
    for name in masks.m_names:
        t = model_state.get(name)
        if not torch.is_tensor(t):
            raise MigrationError(f"donor model lacks M parameter {name!r}")
        if tuple(t.shape) != masks.m_shapes[name]:
            raise MigrationError(f"donor M parameter {name!r} shape {tuple(t.shape)} != {masks.m_shapes[name]}")
        out[name] = t.detach().to("cpu").to(torch.bfloat16).clone()
    return out


def check_anchor(anchor: Mapping[str, torch.Tensor], masks: Masks) -> None:
    for name in masks.m_names:
        t = anchor.get(name)
        if not torch.is_tensor(t) or t.dtype != torch.bfloat16 or tuple(t.shape) != masks.m_shapes[name]:
            raise MigrationError(f"anchor for {name!r} missing or not a bf16 matrix of shape {masks.m_shapes[name]}")
        if not bool(torch.isfinite(t.float()).all()):
            raise MigrationError(f"anchor for {name!r} is not finite")


# ---------------------------------------------------------------------------
# headless learner (the real code path for settlement)
# ---------------------------------------------------------------------------

class _OfflineTransport:
    """The learner's transport surface for an OFFLINE settlement: records
    come from the operator's copy; nothing is sent, nothing is fetched."""

    def __init__(self, run_id: str) -> None:
        self.run_id = str(run_id)

    def send(self, env, packets):
        raise MigrationError("offline migration never sends an offer")

    def poll_records(self, fragment_id, since):
        return []

    def fetch_absolute(self, fragment_id, version):
        raise MigrationError("offline migration never hydrates")

    def head(self, fragment_id):
        return 0, ""


def learner_config_from_saved(config: Mapping[str, Any]):
    from mesh.runtime.coupled_sparse_rda import CoupledSparseRDAConfig
    from mesh.runtime.trunk_syncer.learner import LearnerConfig

    cfg = dict(config)
    if isinstance(cfg.get("csrda"), Mapping):
        cfg["csrda"] = CoupledSparseRDAConfig(**dict(cfg["csrda"]))
    sched = cfg.get("density_schedule")
    if isinstance(sched, list):
        cfg["density_schedule"] = tuple(tuple(x) for x in sched)
    if isinstance(cfg.get("sensitive_names"), list):
        cfg["sensitive_names"] = tuple(cfg["sensitive_names"])
    return LearnerConfig(**cfg)


def build_headless_learner(learner_payload: Mapping[str, Any], params: Mapping[str, torch.Tensor],
                           aliases: Sequence[Mapping[str, torch.Tensor]], layouts: Mapping[int, TrunkLayout],
                           install_fn: Callable | None = None):
    """A TrunkLearner over the shard's trunk tensors (CPU), restored from the
    saved snapshot through the real ``checkpoint.restore`` (all its identity
    and integrity checks apply: run id / epoch / layout hash / config / digests).
    ``install_fn`` defaults to the production blob installer (S1b)."""
    from mesh.runtime.trunk_syncer.checkpoint import restore
    from mesh.runtime.trunk_syncer.learner import TrunkLearner

    if install_fn is None:
        from mesh.runtime.trunk_syncer.install import install as install_fn
    cfg = learner_config_from_saved(learner_payload["config"])
    sensitive = sorted({parse_view_key(k)[0] for lay in layouts.values() for k in lay.sensitive_keys})
    learner = TrunkLearner(
        fragments=fragment_views(layouts), params=params, node_id=int(learner_payload["node_id"]),
        incarnation=int(learner_payload["incarnation"]), is_owner=False, cfg=cfg,
        transport=_OfflineTransport(str(learner_payload.get("run_id", ""))), device="cpu",
        sensitive_names=sensitive, aliases=tuple(aliases), run_epoch=int(learner_payload["run_epoch"]),
        install_fn=install_fn, on_reset=lambda *_a, **_k: None,
    )
    if learner_layout_hash(layouts) != str(learner_payload["layout_hash"]):
        raise MigrationError("the supplied layouts do not hash to the checkpoint's layout_hash")
    restore(learner, learner_payload)
    return learner


def load_records_dir(path: str | os.PathLike, fragment_ids: Iterable[int]):
    """``records_XXX.json`` (list of VersionRecord dicts) + ``blobs/<cid>``."""
    from mesh.runtime.trunk_syncer.wire import VersionRecord, cid_of

    root = Path(path)
    records: dict[int, list] = {}
    for p in fragment_ids:
        f = root / f"records_{int(p):03d}.json"
        if not f.exists():
            records[int(p)] = []
            continue
        with open(f, "r", encoding="utf-8") as fh:
            rows = json.load(fh)
        recs = [VersionRecord.from_dict(r) for r in rows]
        records[int(p)] = sorted(recs, key=lambda r: int(r.version))

    def blob(cid: str) -> bytes:
        from mesh.runtime.canonical_root import blake

        bp = root / "blobs" / blob_filename(cid)
        if not bp.exists():
            raise MigrationBlocker(f"blob {cid} for a committed UPDATE record is missing from {root}")
        data = bp.read_bytes()
        # relay convention "b2:<blake2b>" (wire.cid_of) or the bare canonical blake
        if cid_of(data) != cid and blake(data) != cid:
            raise MigrationError(f"blob file {bp} does not hash to {cid}")
        return data

    return records, blob


def settle_learner(learner, records: Mapping[int, Sequence], blob_of: Callable[[str], bytes] | None, *,
                   home_versions: Mapping[int, int], home_digests: Mapping[int, str], manifest: Manifest,
                   node: str) -> dict:
    """Section C on one box, through the real learner code:
      1. every committed record after the slot's version is applied in order
         (``_apply_record`` stages it, ``swap_installs`` folds post-capture
         progress once and installs; its dispositions settle the pending
         exactly as the live learner would);
      2. a staged install left in the checkpoint is swapped (committed work);
      3. a pending that never left the box (refused, unencoded) is banked
         through ``_drop_unsent`` (nothing was debited);
      4. an encoded / dispatched pending with no record naming its round is a
         BLOCKER (unknown commit outcome), as is a slot that cannot reach the
         home version or whose digest disagrees with the home's."""
    from mesh.runtime.trunk_syncer.learner import KIND_UPDATE

    report: dict[str, Any] = {}
    for slot in learner._slots:
        p = slot.fragment_id
        before = {"version": int(slot.version), "pending": None if slot.pending is None else _pending_state(slot.pending),
                  "ready": None if slot.ready is None else {"version": int(slot.ready.version), "kind": slot.ready.kind},
                  "e_norm": _norm(slot.e)}
        applied: list[dict] = []
        if slot.ready is not None:
            learner.swap_installs(learner.poll_installs())
            applied.append({"staged_install": before["ready"]})
        recs = list(records.get(p, ()))
        while True:
            nxt = next((r for r in recs if int(r.version) == int(slot.version) + 1), None)
            if nxt is None:
                break
            blob = None
            if str(nxt.kind) == KIND_UPDATE and nxt.blob_cid:
                if blob_of is None:
                    raise MigrationBlocker(f"{node} fragment {p}: UPDATE record v{nxt.version} needs its blob (no records dir)")
                blob = blob_of(str(nxt.blob_cid))
            with slot.lock:
                version, pub, digest = slot.version, slot.pub, slot.digest
            ok = learner._apply_record(slot, nxt, blob, expect_version=version, expect_pub=pub, expect_digest=digest)
            if not ok:
                raise MigrationError(f"{node} fragment {p}: record v{nxt.version} was not applied (stale / digest mismatch / "
                                     "wrong run epoch); the records copy and the checkpoint are not the same lineage")
            learner.swap_installs(learner.poll_installs())
            applied.append({"record": int(nxt.version), "kind": str(nxt.kind), "reason": str(nxt.reason)})
        if int(slot.version) != int(home_versions[p]):
            raise MigrationBlocker(f"{node} fragment {p}: box at v{slot.version}, home at v{home_versions[p]}; "
                                   "supply the committed records (--records-dir) up to the home's checkpoint version")
        if str(slot.digest) != str(home_digests[p]):
            raise MigrationError(f"{node} fragment {p}: box publication digest {slot.digest} != home {home_digests[p]} at v{slot.version}")
        pend = slot.pending
        if pend is not None:
            with slot.lock:
                if pend.encoded or pend.inflight or pend.debit is not None:
                    raise MigrationBlocker(
                        f"{node} fragment {p}: offer {pend.offer_id} was dispatched/debited (encoded={pend.encoded} "
                        f"inflight={pend.inflight}) and no committed record settles it: unknown commit outcome is a blocker; "
                        "freeze the home (finalize) and supply its records")
                learner._drop_unsent(slot, pend, pub=None, counter="migration_unsent_banked")
            applied.append({"banked_unsent_offer": pend.offer_id})
        if slot.pending is not None or slot.job is not None or slot.ready is not None or slot.hydrating or slot.needs_hydrate:
            raise MigrationError(f"{node} fragment {p}: slot not quiescent after settlement")
        report[str(p)] = {"before": before, "applied": applied, "after": {"version": int(slot.version), "e_norm": _norm(slot.e)}}
        manifest.add(f"boxes/{node}/learner/slot{p}/pending", scope="fragment-wide", action="settle",
                     reason="old work settled exactly once through the learner's own dispositions (records) or banked (unsent)",
                     old=before["pending"], new=None, applied=applied)
    return report


def _pending_state(pend) -> dict:
    return {"offer_id": pend.offer_id, "version": int(pend.version), "encoded": bool(pend.encoded),
            "inflight": bool(pend.inflight), "refused": bool(pend.refused), "reason": pend.refused_reason,
            "uncertain": bool(pend.uncertain), "fragment_generation": int(pend.fragment_generation)}


# ---------------------------------------------------------------------------
# learner transform (section D, box side)
# ---------------------------------------------------------------------------

@dataclass
class TargetIdentity:
    run_id: str
    run_epoch: int
    term: int | None = None          # None = keep the source term


def transform_learner(learner, masks: Masks, anchor: Mapping[str, torch.Tensor], *, migration_epoch: Mapping[int, int],
                      target: TargetIdentity, manifest: Manifest, node: str) -> dict:
    """M := anchor in Pub / every alias / window bases; ``e`` M := 0 (K kept
    bitwise, verified); version 0 under the target identity; rda-class
    metadata reset; lane epoch bumped; sealed / hydrate flags cleared."""
    from mesh.runtime.trunk_syncer.learner import CLASS_RDA

    summary: dict[str, Any] = {}
    with torch.no_grad():
        for slot in learner._slots:
            p = slot.fragment_id
            fm = masks.fragments[p]
            if slot.pending is not None or slot.ready is not None or slot.job is not None:
                raise MigrationError(f"{node} fragment {p}: transform requires a settled slot")
            e_named = slot.layout.named(slot.e)
            pub_named = slot.layout.named(slot.pub)
            k_e_before = {k: fingerprint(e_named[k]) for k in fm.k_keys}
            k_pub_before = {k: fingerprint(pub_named[k]) for k in fm.k_keys}
            old_digest = str(slot.digest)
            norms_before = {"e_M": _masked_norm(slot.e, fm.flat_mask), "e_K": _masked_norm(slot.e, ~fm.flat_mask)}
            for key in fm.m_keys:
                a = anchor[key]
                manifest.add(f"boxes/{node}/learner/slot{p}/pub/{key}", scope="per-key", action="install_anchor",
                             reason="common M anchor installed into the learner Pub", old=fingerprint(pub_named[key]),
                             new=fingerprint(a))
                pub_named[key].copy_(a)
                manifest.add(f"boxes/{node}/learner/slot{p}/e/{key}", scope="per-key", action="zero",
                             reason="phantom EF over M discarded (migration exception to EF conservation)",
                             old=fingerprint(e_named[key]), new=None, old_norm=_norm(e_named[key]))
                e_named[key].zero_()
                for i, alias in enumerate(learner._aliases):
                    if key not in alias:
                        continue
                    t = alias[key]
                    manifest.add(f"boxes/{node}/alias{i}/{key}", scope="per-key", action="install_anchor",
                                 reason="common M anchor installed into the live parameter / alias buffer",
                                 old=fingerprint(t), new=fingerprint(a.to(t.dtype)))
                    t.copy_(a.to(dtype=t.dtype))
                if slot.window_base is not None and key in slot.window_base:
                    wb = slot.window_base[key]
                    manifest.add(f"boxes/{node}/learner/slot{p}/window_base/{key}", scope="per-key", action="install_anchor",
                                 reason="new M windows measure progress against the installed anchor, never a private GDN2 reference",
                                 old=fingerprint(wb), new=fingerprint(a.to(wb.dtype)))
                    wb.copy_(a.to(dtype=wb.dtype))
            for k in fm.k_keys:
                if fingerprint(e_named[k]) != k_e_before[k] or fingerprint(pub_named[k]) != k_pub_before[k]:
                    raise MigrationError(f"{node} fragment {p}: K key {k!r} changed during the M transform")
            slot.digest = learner._digest_fn(slot.pub, slot.layout)
            manifest.add(f"boxes/{node}/learner/slot{p}/digest", scope="fragment-wide", action="recompute",
                         reason="publication digest of the migrated Pub", old=old_digest, new=slot.digest)
            manifest.add(f"boxes/{node}/learner/slot{p}/version", scope="fragment-wide", action="rebase",
                         reason="new generation starts at version 0 (relay genesis heads are version 0)",
                         old=int(slot.version), new=0)
            slot.version = 0
            manifest.add(f"boxes/{node}/learner/slot{p}/fragment_generation", scope="fragment-wide", action="bump",
                         reason="lane epoch: pre-migration offers/records are fenced by migration_epoch",
                         old=int(slot.fragment_generation), new=int(migration_epoch[p]))
            slot.fragment_generation = int(migration_epoch[p])
            if target.term is not None:
                manifest.add(f"boxes/{node}/learner/slot{p}/term", scope="fragment-wide", action="rebase",
                             reason="target home term", old=int(slot.term), new=int(target.term))
                slot.term = int(target.term)
            for fname in LEARNER_RDA_CLASS_RESET_FIELDS:
                d = getattr(slot, fname)
                if CLASS_RDA in d:
                    manifest.add(f"boxes/{node}/learner/slot{p}/{fname}/{CLASS_RDA}", scope="per-class", action="reset",
                                 reason="rda-class debt age / leak streak were driven by phantom M residual norms; "
                                        "reset delays a forced full-density debt offer by at most debt_max_age versions "
                                        "and restarts the leak streak; avg class untouched; K residual values preserved",
                                 old=int(d[CLASS_RDA]), new=0)
                    d[CLASS_RDA] = 0
            if slot.density_policy is not None and int(slot.density_policy.effective_version) != 0:
                manifest.add(f"boxes/{node}/learner/slot{p}/density_policy/effective_version", scope="fragment-wide",
                             action="rebase", reason="version numbering restarts at 0; epoch/rda/avg of the release state unchanged",
                             old=int(slot.density_policy.effective_version), new=0)
                slot.density_policy = dataclasses.replace(slot.density_policy, effective_version=0)
            if slot.sealed or slot.final_installed or slot.final_version is not None:
                manifest.add(f"boxes/{node}/learner/slot{p}/sealed", scope="fragment-wide", action="clear",
                             reason="the old generation's FINAL seal does not apply to the new generation",
                             old={"sealed": slot.sealed, "final_version": slot.final_version}, new=False)
            slot.sealed = False
            slot.final_installed = False
            slot.final_version = None
            slot.needs_hydrate = False
            slot.hydrate_reason = ""
            slot.hydrating = False
            slot.hydrate_started_at = None
            slot.hydrate_needed_since = None
            slot.hydrate_retry_at = 0.0
            slot.polls_since_head = 0
            slot.last_poll_at = None
            slot.anchored = True
            slot.order_queued = False
            slot.last_e_norm = _norm(slot.e)
            summary[str(p)] = {"norms_before": norms_before,
                               "norms_after": {"e_M": _masked_norm(slot.e, fm.flat_mask), "e_K": _masked_norm(slot.e, ~fm.flat_mask)},
                               "digest": slot.digest}
    learner._job_order.clear()
    learner._migration_epoch = {int(p): int(v) for p, v in migration_epoch.items()}
    manifest.add(f"boxes/{node}/learner/run_epoch", scope="per-node", action="rebase", reason="new generation identity",
                 old=int(learner.run_epoch), new=int(target.run_epoch))
    learner.run_epoch = int(target.run_epoch)
    manifest.add(f"boxes/{node}/learner/run_id", scope="per-node", action="rebase", reason="new generation identity",
                 old=str(learner.transport.run_id), new=str(target.run_id))
    learner.transport.run_id = str(target.run_id)
    if target.term is not None:
        learner.term = int(target.term)
    return summary


def _masked_norm(flat: torch.Tensor, mask: torch.Tensor) -> float:
    return float(torch.linalg.vector_norm(flat.detach().float()[mask]))


# ---------------------------------------------------------------------------
# Muon state (per rank shard)
# ---------------------------------------------------------------------------

def muon_inventory(optimizer_sd: Mapping[str, Any] | None, canonical_replay: Mapping[str, Any] | None,
                   m_names: Sequence[str], completed_step: int) -> dict[str, dict]:
    """Which optimizer buffers exist for every M matrix and under which
    convention. Refuses the ambiguous case (Muon buffer AND Adam-convention
    canonical moments for one name) and an M matrix without any Muon state."""
    if not isinstance(optimizer_sd, Mapping) or optimizer_sd.get("mesh_optimizer_format") != "hybrid_muon_adamw_v1":
        raise AmbiguousOptimizerConvention("optimizer state is not hybrid_muon_adamw_v1; M must be Muon-managed")
    muon = optimizer_sd.get("muon") or {}
    states = muon.get("states") or {}
    moments = (canonical_replay or {}).get("moments") or {}
    out: dict[str, dict] = {}
    for name in m_names:
        st = states.get(name)
        adam_record = name in moments
        found = []
        if isinstance(st, Mapping):
            if torch.is_tensor(st.get("muon_momentum")):
                found.append("muon_momentum")
            if torch.is_tensor(st.get("muon_momentum_q")) and torch.is_tensor(st.get("muon_momentum_scales")):
                found.append("muon_momentum_q+muon_momentum_scales")
            if torch.is_tensor(st.get("normuon_second_moment")):
                found.append("normuon_second_moment")
            if "exp_avg" in st or "exp_avg_sq" in st:
                raise AmbiguousOptimizerConvention(f"{name}: Muon state carries Adam moments (exp_avg); convention ambiguous")
        if adam_record and st:
            raise AmbiguousOptimizerConvention(
                f"{name}: canonical_replay.moments records Adam-convention moments while muon.states holds a Muon buffer; "
                "the buffer the old canonical replay path used cannot be identified -- refuse")
        if not st or not any(f.startswith("muon_momentum") for f in found):
            raise AmbiguousOptimizerConvention(f"{name}: no Muon momentum buffer found (M must be Muon-managed)")
        step = st.get("step")
        step_count = int(step.item()) if torch.is_tensor(step) else (int(step) if step is not None else None)
        out[name] = {"buffers": found, "momentum_dtype": str(muon.get("momentum_dtype")),
                     "state_block_size": int(muon.get("state_block_size", 0)), "variant": str(muon.get("variant")),
                     "step_count": step_count, "completed_step": int(completed_step),
                     "step_lag": None if step_count is None else int(completed_step) - step_count,
                     "convention": "muon (shared by the ordinary step and BatchedMuon.replay_window)",
                     "adam_convention_record": bool(adam_record)}
    return out


def _momentum_dense(st: Mapping[str, Any], block_size: int, shape: Sequence[int]) -> torch.Tensor | None:
    """The dequantized momentum of one parameter (full matrix, fp32), or None
    when the int8 unit layout cannot be reconstructed offline."""
    from mesh.optim.muon import _dequantize_blockwise_int8

    if torch.is_tensor(st.get("muon_momentum")):
        return st["muon_momentum"].detach().float().reshape(shape).clone()   # a copy: the policy mutates the buffer in place
    q = st["muon_momentum_q"]
    scales = st["muon_momentum_scales"]
    units = int(scales.shape[0])
    rows = int(shape[0])
    if units < 1 or rows % units:
        return None
    unit_rows = rows // units
    q2 = q.detach().reshape(units, unit_rows * int(shape[1]))
    blocks = (q2.shape[1] + block_size - 1) // block_size
    if blocks > int(scales.shape[1]):
        return None
    dense = _dequantize_blockwise_int8(q2, scales[:, :blocks].detach().float(), block_size=int(block_size), dtype=torch.float32)
    return dense.reshape(shape)


def apply_momentum_policy(optimizer_sd: Mapping[str, Any], m_names: Sequence[str], m_shapes: Mapping[str, Sequence[int]],
                          policy: str, *, damp: float | None = None, donor_sd: Mapping[str, Any] | None = None,
                          manifest: Manifest, node: str, rank: int) -> dict:
    """Per-coordinate policy on the M matrices' Muon buffers (K untouched):
    reset (zero momentum; ``step`` and the NorMuon second moment untouched),
    preserve (bit-for-bit), damp (momentum x lambda: exact on int8 through the
    per-block scales), donor (the donor's momentum / second moment / step for
    the same matrix, same rank). Returns the comparison rows (norms/cosines)."""
    muon = optimizer_sd["muon"]
    states = muon["states"]
    block = int(muon.get("state_block_size", 0))
    rows_out: dict[str, dict] = {}
    donor_states = None
    if policy == "donor":
        if not isinstance(donor_sd, Mapping):
            raise MigrationError("m_momentum=donor needs the donor's optimizer state")
        dm = donor_sd["muon"]
        for key in ("momentum_dtype", "state_block_size", "variant"):
            if dm.get(key) != muon.get(key):
                raise MigrationError(f"donor Muon {key} {dm.get(key)!r} != recipient {muon.get(key)!r}")
        donor_states = dm["states"]
    for name in m_names:
        st = states[name]
        shape = tuple(int(s) for s in m_shapes[name])
        before = _momentum_dense(st, block, shape)
        old = {k: fingerprint(v) for k, v in st.items() if torch.is_tensor(v)}
        donor_dense = None
        if donor_states is not None:
            dst = donor_states.get(name)
            if not isinstance(dst, Mapping):
                raise MigrationError(f"donor has no Muon state for {name!r}")
            donor_dense = _momentum_dense(dst, block, shape)
        if policy == "preserve":
            action, reason = "preserve", "weights on this coordinate set follow the recipient; momentum kept bit for bit"
        elif policy == "reset":
            action, reason = "reset", ("M weights were replaced by the anchor: the replaced coordinates' momentum is reset "
                                       "(conservative default); step counter and NorMuon second moment untouched")
            with torch.no_grad():
                if torch.is_tensor(st.get("muon_momentum")):
                    st["muon_momentum"].zero_()
                if torch.is_tensor(st.get("muon_momentum_q")):
                    st["muon_momentum_q"].zero_()
                    st["muon_momentum_scales"].zero_()
        elif policy == "damp":
            lam = float(damp)
            action, reason = "damp", f"momentum scaled by lambda={lam}; {DAMP_CAVEAT}"
            with torch.no_grad():
                if torch.is_tensor(st.get("muon_momentum")):
                    st["muon_momentum"].mul_(lam)
                if torch.is_tensor(st.get("muon_momentum_q")):
                    st["muon_momentum_scales"].mul_(lam)   # exact: q * (scale * lambda)
        elif policy == "donor":
            action, reason = "donor", "M weights were copied from the donor: its momentum / second moment / step ride along"
            dst = donor_states[name]
            for k in list(st):
                if torch.is_tensor(st[k]):
                    if k not in dst or tuple(dst[k].shape) != tuple(st[k].shape) or dst[k].dtype != st[k].dtype:
                        raise MigrationError(f"donor Muon state for {name!r} lacks a compatible {k!r}")
                    st[k] = dst[k].detach().clone()
        else:
            raise MigrationError(f"unknown momentum policy {policy!r}")
        after = _momentum_dense(st, block, shape)
        row = {"recipient_norm": None if before is None else _norm(before),
               "after_norm": None if after is None else _norm(after),
               "reset_norm": 0.0,
               "donor_norm": None if donor_dense is None else _norm(donor_dense),
               "cos_recipient_donor": None if (before is None or donor_dense is None) else _cos(before, donor_dense),
               "cos_recipient_after": None if (before is None or after is None) else _cos(before, after)}
        rows_out[name] = row
        manifest.add(f"boxes/{node}/rank{rank}/optimizer/muon/{name}", scope="per-key", action=action, reason=reason,
                     old=old, new={k: fingerprint(v) for k, v in st.items() if torch.is_tensor(v)}, comparison=row)
    return rows_out


def _cos(a: torch.Tensor, b: torch.Tensor) -> float:
    na, nb = _norm(a), _norm(b)
    if na == 0.0 or nb == 0.0:
        return 0.0
    return float(torch.dot(a.reshape(-1).double(), b.reshape(-1).double()) / (na * nb))


# ---------------------------------------------------------------------------
# lanes (per rank shard)
# ---------------------------------------------------------------------------

def _base_name(key: Any) -> str | None:
    if not isinstance(key, str):
        return None
    try:
        return parse_view_key(key)[0]
    except MigrationError:
        return None


def scan_lanes_for_m_state(sync_state: Mapping[str, Any], m_names: Sequence[str]) -> list[str]:
    """Paths inside lanes this migration does NOT cover that key state by an M
    parameter name (a lane the tool would silently leave phantom-laden)."""
    names = set(m_names)
    hits: list[str] = []

    def walk(obj, path):
        if isinstance(obj, Mapping):
            for k, v in obj.items():
                base = _base_name(k)
                if base in names:
                    hits.append(f"{path}/{k}")
                    continue
                walk(v, f"{path}/{k}")
        elif isinstance(obj, (list, tuple)):
            for i, v in enumerate(obj):
                walk(v, f"{path}[{i}]")

    for lane, value in sync_state.items():
        if lane in COVERED_LANES:
            continue
        walk(value, str(lane))
    return hits


def strip_canonical_lane(sync_state: dict, m_names: Sequence[str], *, manifest: Manifest, node: str, rank: int) -> dict:
    """Remove every M entry from canonical_replay / pre_step_lowrank_gradient_ef
    (never re-credited) and the legacy coupled lane's M debts / momentum."""
    names = set(m_names)
    removed: dict[str, list[str]] = {}
    cr = sync_state.get("canonical_replay")
    if isinstance(cr, Mapping):
        cr = dict(cr)
        for mkey in CANONICAL_REPLAY_M_MAPS:
            m = cr.get(mkey)
            if not isinstance(m, Mapping):
                continue
            keep = {}
            for k, v in m.items():
                if _base_name(k) in names:
                    removed.setdefault(f"canonical_replay/{mkey}", []).append(str(k))
                    manifest.add(f"boxes/{node}/rank{rank}/canonical_replay/{mkey}/{k}", scope="per-key", action="remove",
                                 reason=f"retired lane {RETIRED_LANE}: canonical accumulator / codec EF / replay queue over M discarded",
                                 old=fingerprint(v) if torch.is_tensor(v) else v, new=None)
                else:
                    keep[k] = v
            cr[mkey] = keep
        sync_state["canonical_replay"] = cr
    ef = sync_state.get("pre_step_lowrank_gradient_ef")
    if isinstance(ef, Mapping):
        keep = {}
        for k, v in ef.items():
            if _base_name(k) in names:
                removed.setdefault("pre_step_lowrank_gradient_ef", []).append(str(k))
                manifest.add(f"boxes/{node}/rank{rank}/pre_step_lowrank_gradient_ef/{k}", scope="per-key", action="remove",
                             reason=f"retired lane {RETIRED_LANE}: pre-step low-rank gradient EF over M discarded",
                             old=fingerprint(v) if torch.is_tensor(v) else v, new=None)
            else:
                keep[k] = v
        sync_state["pre_step_lowrank_gradient_ef"] = keep
    csr = sync_state.get("coupled_sparse_rda")
    if isinstance(csr, Mapping):
        csr = dict(csr)
        for lane in ("debts", "momentum"):
            m = csr.get(lane)
            if not isinstance(m, Mapping):
                continue
            m = dict(m)
            for k in list(m):
                if _base_name(k) in names and torch.is_tensor(m[k]):
                    manifest.add(f"boxes/{node}/rank{rank}/coupled_sparse_rda/{lane}/{k}", scope="per-key", action="zero",
                                 reason="legacy coupled-lane debt / momentum over M invalidated without re-credit",
                                 old=fingerprint(m[k]), new=None)
                    m[k] = torch.zeros_like(m[k])
                    removed.setdefault(f"coupled_sparse_rda/{lane}", []).append(str(k))
            csr[lane] = m
        ages = csr.get("debt_pressure_ages")
        if isinstance(ages, Mapping):
            ages = dict(ages)
            for k in list(ages):
                if _base_name(k) in names:
                    manifest.add(f"boxes/{node}/rank{rank}/coupled_sparse_rda/debt_pressure_ages/{k}", scope="per-key",
                                 action="reset", reason="legacy per-slice debt age over M", old=ages[k], new=0)
                    ages[k] = 0
            csr["debt_pressure_ages"] = ages
        sync_state["coupled_sparse_rda"] = csr
    return removed


def refuse_retired_lane_state(sync_state: Mapping[str, Any] | None) -> dict:
    """Loader guard (trainer restore): a checkpoint carrying the migration
    stamp must not carry canonical-lane state for any retired (M) parameter;
    an entry that reappears cannot reactivate the retired lane. Returns the
    stamp (or {} when the checkpoint was never migrated: no behavior change)."""
    if not isinstance(sync_state, Mapping):
        return {}
    stamp = sync_state.get(STAMP_KEY)
    if not isinstance(stamp, Mapping):
        return {}
    retired = set(stamp.get("retired_names", ()))
    offenders: list[str] = []
    cr = sync_state.get("canonical_replay")
    if isinstance(cr, Mapping):
        for mkey in CANONICAL_REPLAY_M_MAPS:
            m = cr.get(mkey)
            if isinstance(m, Mapping):
                offenders.extend(f"canonical_replay/{mkey}/{k}" for k in m if _base_name(k) in retired)
    ef = sync_state.get("pre_step_lowrank_gradient_ef")
    if isinstance(ef, Mapping):
        offenders.extend(f"pre_step_lowrank_gradient_ef/{k}" for k in ef if _base_name(k) in retired)
    if offenders:
        raise MigrationError(f"retired lane {stamp.get('retired_lane', RETIRED_LANE)} state reappeared for migrated GDN2 "
                             f"parameters ({len(offenders)} entries, e.g. {offenders[:3]}); refusing to reactivate it")
    return dict(stamp)


def retired_parameter_names(sync_state: Mapping[str, Any] | None) -> frozenset:
    if not isinstance(sync_state, Mapping) or not isinstance(sync_state.get(STAMP_KEY), Mapping):
        return frozenset()
    return frozenset(str(n) for n in sync_state[STAMP_KEY].get("retired_names", ()))


# ---------------------------------------------------------------------------
# box shard transform (every rank)
# ---------------------------------------------------------------------------

def transform_box_shard(payload: dict, masks: Masks, anchor: Mapping[str, torch.Tensor], *, node: str, rank: int,
                        momentum_policy: str, damp: float | None, donor_optimizer: Mapping[str, Any] | None,
                        manifest: Manifest, stamp: Mapping[str, Any], learner_payload: Mapping[str, Any] | None) -> dict:
    """One rank shard: model M := anchor; references M := anchor; legacy debts /
    momentum M := 0; canonical lane M entries removed; Muon policy on M; the
    leader rank's learner snapshot replaced; the migration stamp written."""
    model = payload["model"]
    sync = payload.get("parallax_sync_state")
    if not isinstance(sync, dict):
        raise MigrationError(f"{node} rank {rank}: shard has no parallax_sync_state")
    hits = scan_lanes_for_m_state(sync, masks.m_names)
    if hits:
        raise MigrationError(f"{node} rank {rank}: M-keyed state in lanes this migration does not cover: {hits[:5]}")
    with torch.no_grad():
        for name in masks.m_names:
            t = model.get(name)
            if not torch.is_tensor(t):
                raise MigrationError(f"{node} rank {rank}: model lacks M parameter {name!r}")
            if tuple(t.shape) != masks.m_shapes[name]:
                raise MigrationError(f"{node} rank {rank}: {name!r} shape {tuple(t.shape)} != {masks.m_shapes[name]}")
            new = anchor[name].to(dtype=t.dtype)
            manifest.add(f"boxes/{node}/rank{rank}/model/{name}", scope="per-key", action="install_anchor",
                         reason="common M anchor installed into the model weights", old=fingerprint(t), new=fingerprint(new),
                         old_norm=_norm(t), new_norm=_norm(new))
            model[name] = new.clone()
        csr = sync.get("coupled_sparse_rda")
        if isinstance(csr, Mapping) and isinstance(csr.get("references"), Mapping):
            refs = dict(csr["references"])
            for name in masks.m_names:
                r = refs.get(name)
                if torch.is_tensor(r):
                    new = anchor[name].to(dtype=r.dtype)
                    manifest.add(f"boxes/{node}/rank{rank}/coupled_sparse_rda/references/{name}", scope="per-key",
                                 action="install_anchor", reason="alias (csrda reference) follows the install",
                                 old=fingerprint(r), new=fingerprint(new))
                    refs[name] = new.clone()
            csr = dict(csr)
            csr["references"] = refs
            sync["coupled_sparse_rda"] = csr
    inventory = muon_inventory(payload.get("optimizer"), sync.get("canonical_replay"), masks.m_names,
                               int(payload.get("completed_step", 0)))
    removed = strip_canonical_lane(sync, masks.m_names, manifest=manifest, node=node, rank=rank)
    comparison = apply_momentum_policy(payload["optimizer"], masks.m_names, masks.m_shapes, momentum_policy, damp=damp,
                                       donor_sd=donor_optimizer, manifest=manifest, node=node, rank=rank)
    ts = sync.get("trunk_syncer")
    if isinstance(ts, Mapping):
        ts = dict(ts)
        if ts.get("learner") is not None:
            if learner_payload is None:
                raise MigrationError(f"{node} rank {rank}: shard holds a learner snapshot but no migrated snapshot was supplied")
            ts["learner"] = learner_payload
        sync["trunk_syncer"] = ts
    sync[STAMP_KEY] = dict(stamp, rank=int(rank), muon_inventory=inventory)
    return {"muon_inventory": inventory, "removed": removed, "momentum_comparison": comparison}


def verify_box_shard(payload: Mapping[str, Any], masks: Masks, anchor: Mapping[str, torch.Tensor], *, node: str,
                     rank: int, identity: str) -> list[str]:
    """Invariants of an already-migrated shard (verify-only / idempotent re-run)."""
    problems: list[str] = []
    sync = payload.get("parallax_sync_state") or {}
    stamp = sync.get(STAMP_KEY)
    if not isinstance(stamp, Mapping):
        return [f"{node} rank {rank}: no migration stamp"]
    if str(stamp.get("identity")) != str(identity):
        problems.append(f"{node} rank {rank}: stamp identity {stamp.get('identity')} != {identity}")
    model = payload["model"]
    for name in masks.m_names:
        if not torch.equal(model[name].to(torch.bfloat16), anchor[name]):
            problems.append(f"{node} rank {rank}: model {name} != anchor")
    try:
        refuse_retired_lane_state(sync)
    except MigrationError as exc:
        problems.append(str(exc))
    ts = sync.get("trunk_syncer") or {}
    lp = ts.get("learner") if isinstance(ts, Mapping) else None
    if lp is not None:
        if not lp.get(MIGRATION_EPOCH_KEY):
            problems.append(f"{node} rank {rank}: learner snapshot carries no migration_epoch")
        for p, slot in enumerate(lp.get("slots", [])):
            fm = masks.fragments[p]
            e = slot["e"].reshape(-1)
            if float(torch.linalg.vector_norm(e[fm.flat_mask].float())) != 0.0:
                problems.append(f"{node} rank {rank}: learner e over M of fragment {p} is nonzero")
            if int(slot["version"]) != 0 or slot.get("pending") is not None:
                problems.append(f"{node} rank {rank}: learner slot {p} is not at version 0 / settled")
    return problems


# ---------------------------------------------------------------------------
# home (syncer) state
# ---------------------------------------------------------------------------

def load_home_fragment(fragment_dir: str | os.PathLike):
    """``checkpoint.json`` (Checkpoint.to_dict) + payloads by NAME
    (``pub.bin`` ...) or by cid; returns (Checkpoint, payloads by name)."""
    from mesh.runtime.trunk_syncer.wire import Checkpoint

    d = Path(fragment_dir)
    with open(d / "checkpoint.json", "r", encoding="utf-8") as fh:
        ckpt = Checkpoint.from_dict(json.load(fh))
    payloads: dict[str, bytes] = {}
    for name in HOME_PAYLOAD_NAMES:
        cid = getattr(ckpt, f"{name}_cid")
        if not cid:
            continue
        for candidate in (d / f"{name}.bin", d / blob_filename(cid), d / cid):
            if candidate.exists():
                payloads[name] = candidate.read_bytes()
                break
        else:
            raise MigrationError(f"{d}: payload {name!r} ({cid}) missing")
    return ckpt, payloads


def write_home_fragment(fragment_dir: Path, ckpt, payloads: Mapping[str, bytes]) -> None:
    for name, data in payloads.items():
        write_atomic(fragment_dir / f"{name}.bin", bytes(data))
    write_atomic(fragment_dir / "checkpoint.json", canonical_json(ckpt.to_dict()))


def restore_home_state(ckpt, payloads: Mapping[str, bytes], layout: TrunkLayout, *, block_size: int, value_bits: int):
    from mesh.runtime.trunk_syncer.merge import class_views
    from mesh.runtime.trunk_syncer.syncer import restore_state

    views = class_views(layout, block_size=block_size, value_bits=value_bits)
    return restore_state(ckpt, payloads, views=views)


@dataclass
class HomeOptions:
    reset_ramp_base: bool = False
    reset_rms_window: bool = False


def transform_home_state(st, fm: FragmentMask, anchor: Mapping[str, torch.Tensor], *, migration_epoch: int,
                         target: TargetIdentity, options: HomeOptions, manifest: Manifest, stamp: Mapping[str, Any]) -> dict:
    """Section D on one home fragment (in place on a restored FragmentSyncState)."""
    from mesh.runtime.trunk_syncer.outer import ClassController, ControllerState
    from mesh.runtime.trunk_syncer.publish import publication_digest

    p = int(st.fragment_id)
    lay = fm.layout
    path = f"home/fragment{p}"
    if int(st.pub.numel()) != lay.numel:
        raise MigrationError(f"home fragment {p}: Pub has {st.pub.numel()} elements, layout needs {lay.numel}")
    for cls_name, vec in st.u.items():
        if int(vec.numel()) != lay.numel:
            raise MigrationError(f"home fragment {p}: u[{cls_name}] has {vec.numel()} elements, layout needs {lay.numel}")
    if st.publication_residual is not None and int(st.publication_residual.numel()) != lay.numel:
        raise MigrationError(f"home fragment {p}: publication residual length != layout")
    old_digest = str(st.digest)
    mask = fm.flat_mask
    with torch.no_grad():
        pub = st.pub.detach().clone().reshape(-1)
        named = lay.named(pub)
        k_before = {k: fingerprint(named[k]) for k in fm.k_keys}
        for key in fm.m_keys:
            manifest.add(f"{path}/pub/{key}", scope="per-key", action="install_anchor",
                         reason="common M anchor installed into the home master Pub", old=fingerprint(named[key]),
                         new=fingerprint(anchor[key]))
            named[key].copy_(anchor[key])
        if any(fingerprint(named[k]) != k_before[k] for k in fm.k_keys):
            raise MigrationError(f"home fragment {p}: K changed while installing the anchor")
        st.pub = pub
        u_rda = st.u.get(CLS_RDA)
        if u_rda is None:
            raise MigrationError(f"home fragment {p}: no rda velocity")
        k_u = fingerprint(u_rda[~mask])
        manifest.add(f"{path}/u/rda[M]", scope="per-class", action="zero",
                     reason="phantom rda velocity over M discarded; K velocity (attention / latent) kept bit for bit",
                     old=fingerprint(u_rda[mask]), new=None, old_norm=_masked_norm(u_rda, mask), k_norm=_masked_norm(u_rda, ~mask))
        u_rda[mask] = 0.0
        if fingerprint(u_rda[~mask]) != k_u:
            raise MigrationError(f"home fragment {p}: K velocity changed")
        u_avg = st.u.get(CLS_AVG)
        if u_avg is not None and float(torch.linalg.vector_norm(u_avg[mask].float())) != 0.0:
            raise MigrationError(f"home fragment {p}: u['avg'] is nonzero on rda (M) coordinates; the state is not the frozen layout")
        if st.publication_residual is not None:
            r = st.publication_residual
            k_r = fingerprint(r[~mask])
            manifest.add(f"{path}/publication_residual[M]", scope="per-class", action="zero",
                         reason="numerical carry over M belongs to the retired reference", old=fingerprint(r[mask]), new=None,
                         old_norm=_masked_norm(r, mask))
            r[mask] = 0.0
            if fingerprint(r[~mask]) != k_r:
                raise MigrationError(f"home fragment {p}: K residual changed")
    st.digest = publication_digest(st.pub, st.views) if st.views else lay.digest(st.pub)
    if st.digest != lay.digest(st.pub):
        raise MigrationError(f"home fragment {p}: digest convention mismatch between class views and layout")
    manifest.add(f"{path}/digest", scope="fragment-wide", action="recompute", reason="digest of the migrated Pub",
                 old=old_digest, new=st.digest)
    old_version = int(st.version)
    manifest.add(f"{path}/version", scope="fragment-wide", action="rebase",
                 reason="new generation starts at version 0 (relay genesis heads are version 0)", old=old_version, new=0)
    st.version = 0
    # controller ---------------------------------------------------------
    ctl = st.ctl
    if isinstance(ctl, ControllerState):
        cs = ctl.classes.get(CLS_RDA)
        if isinstance(cs, ClassController):
            fresh = ClassController()
            for fname in CONTROLLER_RDA_RESET_FIELDS:
                old = getattr(cs, fname)
                new = getattr(fresh, fname)
                manifest.add(f"{path}/controller/classes/rda/{fname}", scope="per-class", action="reset",
                             reason="phantom-derived rda controller memory (r0 stages / EMAs / switch cap); mode, config_epoch, "
                                    "versions, switches preserved so no arm switch is invented",
                             old=old if not isinstance(old, dict) else {k: dataclasses.asdict(v) for k, v in old.items()},
                             new=new if not isinstance(new, dict) else {})
                setattr(cs, fname, new if not isinstance(new, dict) else {})
            for fname in CONTROLLER_PRESERVED_FIELDS:
                manifest.add(f"{path}/controller/classes/rda/{fname}", scope="per-class", action="preserve",
                             reason="controller identity", old=getattr(cs, fname), new=getattr(cs, fname))
        old_base = int(ctl.ramp_base_version)
        if options.reset_ramp_base:
            new_base = 0
            reason = ("EXPLICIT OPT-IN: ramp_base_version is FRAGMENT-WIDE; resetting it restarts the coupled ramp "
                      "(momentum / debt / stale caps keyed by version - ramp_base_version) for the avg class as well as rda")
            manifest.note(f"fragment {p}: ramp_base_version reset -> the avg class's coupled ramp restarts at boundary 1 "
                          f"(was boundary {max(1, old_version - old_base)})")
        else:
            new_base = old_base - old_version   # version_new - base_new == version_old - base_old
            reason = ("fragment-wide ramp position preserved under the version re-base for BOTH classes "
                      "(boundary index = version - ramp_base_version is invariant)")
        manifest.add(f"{path}/controller/ramp_base_version", scope="fragment-wide", action="reset" if options.reset_ramp_base else "rebase",
                     reason=reason, old=old_base, new=new_base, boundary_before=max(1, old_version - old_base),
                     boundary_after=max(1, 0 - new_base))
        ctl.ramp_base_version = int(new_base)
        ctl.is_candidate = False
    elif ctl is not None:
        manifest.add(f"{path}/controller", scope="fragment-wide", action="preserve",
                     reason="opaque controller object (not ControllerState): left untouched", old=type(ctl).__name__, new=type(ctl).__name__)
    # rms window (fragment-wide) ------------------------------------------
    old_window = [float(x) for x in st.rms_window]
    if options.reset_rms_window:
        manifest.add(f"{path}/rms_window", scope="fragment-wide", action="reset",
                     reason="EXPLICIT OPT-IN: rms_window is FRAGMENT-WIDE (one cumulative-RMS guard per fragment); resetting "
                            "phantom-influenced history also empties the guard window for the fragment's K and avg coordinates",
                     old=old_window, new=[])
        manifest.note(f"fragment {p}: rms_window reset -> the cumulative-RMS guard restarts with an empty window for every class")
        st.rms_window = deque(maxlen=st.rms_window.maxlen)
    else:
        manifest.add(f"{path}/rms_window", scope="fragment-wide", action="preserve",
                     reason="fragment-wide guard history kept (phantom influence accepted; opt in with reset_rms_window)",
                     old=old_window, new=old_window)
    # flags / meta -----------------------------------------------------
    if st.sealed or st.stopped:
        manifest.add(f"{path}/sealed_stopped", scope="fragment-wide", action="clear",
                     reason="old generation seal / circuit breaker do not carry into the new generation",
                     old={"sealed": st.sealed, "stopped": st.stopped}, new={"sealed": False, "stopped": False})
    st.sealed = False
    st.stopped = False
    manifest.add(f"{path}/halts", scope="fragment-wide", action="preserve", reason="consecutive-halt counter kept",
                 old=int(st.halts), new=int(st.halts))
    meta = dict(st.meta or {})
    dc = meta.get("density_control")
    if isinstance(dc, Mapping):
        dc = dict(dc)
        if dc.get("pending"):
            raise MigrationBlocker(f"home fragment {p}: a STAGED density release is pending at the freeze; commit or cancel it first")
        active = dict(dc.get("active") or {})
        if active and int(active.get("effective_version", 0)) != 0:
            manifest.add(f"{path}/meta/density_control/active/effective_version", scope="fragment-wide", action="rebase",
                         reason="version numbering restarts at 0; epoch / rda / avg of the release state unchanged",
                         old=int(active["effective_version"]), new=0)
            active["effective_version"] = 0
            dc["active"] = active
        meta["density_control"] = dc
    part = meta.get("deadline_participation")
    if isinstance(part, Mapping):
        part = {k: dict(v) for k, v in part.items()}
        for nodekey, row in part.items():
            if int(row.get("last_version", -1)) != -1:
                manifest.add(f"{path}/meta/deadline_participation/{nodekey}/last_version", scope="fragment-wide", action="rebase",
                             reason="version-keyed watermark re-based; eligibility / successes / misses kept",
                             old=int(row["last_version"]), new=-1)
                row["last_version"] = -1
        meta["deadline_participation"] = part
    gens = {k: int(v) for k, v in dict(meta.get("fragment_generations") or {}).items()}
    old_gens = dict(gens)
    for k in list(gens):
        gens[k] = max(gens[k], int(migration_epoch))
    meta["fragment_generations"] = gens
    manifest.add(f"{path}/meta/fragment_generations", scope="fragment-wide", action="floor",
                 reason="every known node:incarnation floored to the migration epoch (pre-migration envelopes are stale_generation)",
                 old=old_gens, new=gens)
    manifest.add(f"{path}/meta/{MIGRATION_EPOCH_KEY}", scope="fragment-wide", action="set",
                 reason="home-side fence: envelopes below this generation are refused",
                 old=meta.get(MIGRATION_EPOCH_KEY), new=int(migration_epoch))
    meta[MIGRATION_EPOCH_KEY] = int(migration_epoch)
    meta[STAMP_KEY] = dict(stamp)
    st.meta = meta
    return {"digest": st.digest, "u_rda_K_norm": _masked_norm(st.u[CLS_RDA], ~mask)}


def checkpoint_home_state(st, *, source_ckpt, target: TargetIdentity, roster_epoch: int | None = None):
    """(Checkpoint, payloads) of a migrated FragmentSyncState in the syncer's
    own checkpoint format (TrunkSyncer._checkpoint), at version 0 under the
    target identity."""
    from mesh.runtime.trunk_syncer.syncer import DefaultControllerCodec
    from mesh.runtime.trunk_syncer.wire import Checkpoint, cid_of

    p = int(st.fragment_id)
    pub_b = tensor_bytes(st.pub.detach().reshape(-1))
    tensors = dict(st.u)
    if st.publication_residual is not None:
        tensors["__publication_residual"] = st.publication_residual
    u_b = encode_state_blob(p, tensors)
    ctl_b = DefaultControllerCodec().encode(st.ctl)
    meta = dict(st.meta or {})
    meta.update({"fragment_id": p, "version": 0, "rms_window": [float(x) for x in st.rms_window],
                 "rms_window_len": int(st.rms_window.maxlen or 0), "halts": int(st.halts), "stopped": False, "sealed": False})
    meta_b = canonical_json(meta)
    ckpt = Checkpoint(
        fragment_id=p, version=0, term=int(target.term if target.term is not None else source_ckpt.term),
        run_epoch=int(target.run_epoch), roster_epoch=int(source_ckpt.roster_epoch if roster_epoch is None else roster_epoch),
        ingest_seq=0, pub_cid=cid_of(pub_b), u_cid=cid_of(u_b), controller_cid=cid_of(ctl_b), digest=str(st.digest),
        env_digest=str(source_ckpt.env_digest), meta_cid=cid_of(meta_b),
    )
    return ckpt, {"pub": pub_b, "u": u_b, "controller": ctl_b, "meta": meta_b}


def write_genesis_manifest(out_dir: Path, *, run_id: str, run_epoch: int, layouts: Mapping[int, TrunkLayout],
                           pubs: Mapping[int, torch.Tensor], digests: Mapping[int, str], H: int, block_size: int,
                           value_bits: int, extra: Mapping[str, Any] | None = None) -> Path:
    """``trunk-genesis-v1`` directory (ops/a1/genesis_manifest.py schema) for
    the new generation: the migrated Pubs ARE the version-0 bytes."""
    import datetime as _dt

    ids = sorted(int(p) for p in layouts)
    if ids != list(range(len(ids))) or sorted(int(p) for p in pubs) != ids:
        raise MigrationError("genesis export needs every fragment 0..P-1")
    man_layouts, man_digests, pub_files = {}, {}, {}
    for p in ids:
        pub = pubs[p].detach().reshape(-1).to("cpu")
        if pub.dtype != torch.bfloat16 or int(pub.numel()) != layouts[p].numel:
            raise MigrationError(f"fragment {p}: genesis Pub must be bf16 of the layout length")
        digest = layouts[p].digest(pub)
        if digest != str(digests[p]):
            raise MigrationError(f"fragment {p}: genesis digest mismatch")
        name = f"pub_{p:03d}.bf16"
        write_atomic(out_dir / name, tensor_bytes(pub))
        man_layouts[str(p)] = layouts[p].to_manifest_dict()
        man_digests[str(p)] = digest
        pub_files[str(p)] = name
    doc = {"schema": "trunk-genesis-v1", "run_id": str(run_id), "run_epoch": int(run_epoch), "fragments": len(ids),
           "H": int(H), "block_size": int(block_size), "value_bits": int(value_bits), "digests": man_digests,
           "layouts": man_layouts, "pub_files": pub_files,
           "exported_at": _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}
    for k, v in dict(extra or {}).items():
        doc.setdefault(str(k), v)
    write_atomic(out_dir / "manifest.json", json.dumps(doc, indent=1, sort_keys=True).encode("utf-8"))
    return out_dir / "manifest.json"


def load_migrated_home_states(state_dir: str | os.PathLike, fragments: Iterable[int], *, manifest_digests: Mapping[int, str],
                              run_epoch: int, views: Mapping[int, Any] | None = None,
                              layouts: Mapping[int, TrunkLayout] | None = None, block_size: int = 4096,
                              value_bits: int = 4) -> dict:
    """The home launcher's boot input (MESH_TRUNK_MIGRATED_STATE_DIR): every
    home fragment's migrated checkpoint restored and cross-checked against the
    genesis manifest digest, version 0, the run epoch and the migration stamp.
    The digest is the per-key publication digest: pass the syncer's class
    ``views`` (the launcher's) or the ``layouts`` to build them from."""
    from mesh.runtime.trunk_syncer.merge import class_views
    from mesh.runtime.trunk_syncer.syncer import restore_state

    states = {}
    for p in fragments:
        d = Path(state_dir) / f"fragment_{int(p):03d}"
        ckpt, payloads = load_home_fragment(d)
        if int(ckpt.version) != 0:
            raise MigrationError(f"migrated fragment {p}: checkpoint version {ckpt.version} != 0")
        if int(ckpt.run_epoch) != int(run_epoch):
            raise MigrationError(f"migrated fragment {p}: run_epoch {ckpt.run_epoch} != {run_epoch}")
        view = (views or {}).get(int(p))
        if view is None and layouts is not None:
            view = class_views(layouts[int(p)], block_size=block_size, value_bits=value_bits)
        if view is None:
            raise MigrationError(f"migrated fragment {p}: class views or layouts are required for the digest check")
        st = restore_state(ckpt, payloads, views=view)
        if str(st.digest) != str(manifest_digests[int(p)]):
            raise MigrationError(f"migrated fragment {p}: digest {st.digest} != genesis manifest {manifest_digests[int(p)]}")
        if not isinstance((st.meta or {}).get(STAMP_KEY), Mapping) or MIGRATION_EPOCH_KEY not in (st.meta or {}):
            raise MigrationError(f"migrated fragment {p}: checkpoint carries no migration stamp")
        states[int(p)] = st
    return states


# ---------------------------------------------------------------------------
# identity
# ---------------------------------------------------------------------------

def compute_identity(source_digests: Mapping[str, str], options: Mapping[str, Any]) -> str:
    doc = {"schema": MIGRATION_SCHEMA, "version": MIGRATION_VERSION, "source": dict(sorted(source_digests.items())),
           "options": json.loads(json.dumps(options, sort_keys=True, default=_json_default))}
    return hashlib.sha256(canonical_json(doc)).hexdigest()
