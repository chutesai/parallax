"""Recoverable, epoch-scoped ReLoRA retirement records (NEXT section 5).

The owner journals each drain in the expert-state manifest lineage on the
relays BEFORE exposing it locally; every phase change is a new durable
revision. The record carries identities only: the retiring epoch, the
baseline publication (version, checksum) and its consumption ledger, the
eligible contributor set, cutoff/deadline, capture identities with their
assignment mass and norms, terminal dispositions, and a bounded transition
history. It never carries masters, anchors or evidence bytes: the owner's
baseline masters are its live fp32 masters (no fold touches the key while it
drains), and a replacement owner rebuilds the baseline from the resident
published codes at the recorded checksum (the promotion hydration path).
No filesystem or transport is hidden behind this state machine.
"""
from __future__ import annotations

import base64
import copy
import json
from collections import OrderedDict

SCHEMA = 2
HISTORY_LIMIT = 4          # last transitions kept on the record
FINAL_ROW_CAP = 1024       # per-process cache of identified final captures
TERMINAL_ACK_CAP = 4096    # per-process cache of acked late deliveries
TERMINAL_EPOCHS = 4        # closed epochs remembered per key for late deliveries


def identity(epoch, composer, sequence, capture=None):
    """Journal identity of one contributor's capture.

    (epoch, composer, sequence) alone is not unique: ``sequence`` is the
    sender's per-key snapshot counter, and one snapshot can reach the owner
    in more than one DISTINCT row -- a node leader regrouping a partial
    cohort around the same member snapshot, a checkpoint-restored sender
    re-minting counters it had already used. r27/r28 (2026-09-20): every
    owner logged 100-500 ``restart_drain_capture_conflict`` lines that were
    distinct captures keyed alike, and the drain then rejected the later
    ones as duplicates. ``capture`` is the row's own stamp (capture_stamp):
    the same on every re-delivery of one row (EVL replay, anchored
    re-delivery to a resumed writer), different for any other row.
    """
    base = f"{int(epoch)}:{int(composer)}:{int(sequence)}"
    return base if capture is None else f"{base}:{capture}"


def capture_stamp(manifest):
    """What tells two rows of one (composer, sequence) apart: the sender's
    step at encode and the row's content digest. A manifest carrying neither
    (legacy / synthetic) identifies by (composer, sequence) alone."""
    step = getattr(manifest, "source_step", None)
    step = -1 if step is None else int(step)
    digest = str(getattr(manifest, "payload_sha256", "") or "")[:12]
    if step < 0 and not digest:
        return None
    return f"{max(step, 0)}.{digest}"


def row_captures(epoch, manifest):
    """Every capture one evidence row carries, as (identity, composer,
    sequence, assignments, stamp): a plain row is its composer's own
    snapshot; a box/node row fans out to its participants, each keyed by its
    own sequence (or the leader's when the row carries none) and all sharing
    the row's stamp."""
    parts = manifest.participants or (manifest.composer_id,)
    seqs = manifest.participant_sequences or (manifest.snapshot_sequence,) * len(parts)
    counts = manifest.participant_counts or (manifest.assignment_count,) * len(parts)
    stamp = capture_stamp(manifest)
    return [(identity(epoch, c, s, stamp), int(c), int(s), int(n), stamp)
            for c, s, n in zip(parts, seqs, counts, strict=True)]


def summarize(record):
    """Loss accounting for one drain record (NEXT section 5 telemetry: the
    unconsumed work abandoned at restart, as assignment mass and norms)."""
    consumed = [d for d in record["dispositions"].values() if d["status"] == "CONSUMED"]
    abandoned = [d for d in record["dispositions"].values() if d["status"] == "ABANDONED"]
    reasons = {}
    for d in abandoned:
        reasons[d["reason"]] = reasons.get(d["reason"], 0) + 1
    return dict(key=record["key"], epoch=record["epoch"], phase=record["phase"], revision=record["revision"],
        writer_term=record["writer_term"], owner_composer=record.get("owner_composer"), resume=record.get("resume", 0),
        eligible=len(record["eligible"]), captures=len(record["captures"]),
        final_captures=sum(1 for c in record["captures"].values() if c["final"]),
        cutoff=record["cutoff"], deadline=record["deadline"], commit_version=record.get("commit_version"),
        baseline_version=record["baseline"]["version"],
        consumed_rows=len(consumed), consumed_assignments=sum(d["assignments"] for d in consumed),
        abandoned_rows=len(abandoned), abandoned_assignments=sum(d["assignments"] for d in abandoned),
        abandoned_norm=sum(d["norm"] for d in abandoned), abandoned_reasons=reasons)


def new_drain(*, key, epoch, writer_term, live, pending, cutoff, window, policy, ledger, baseline, history=()):
    if window <= 0 or cutoff < 0:
        raise ValueError("drain needs a positive window and non-negative cutoff")
    baseline = dict(baseline)
    for field in ("version", "checksum"):
        if field not in baseline:
            raise ValueError(f"baseline identity needs {field}")
    baseline.setdefault("ledger", [])
    return dict(schema=SCHEMA, key=str(key), epoch=int(epoch), writer_term=int(writer_term),
        eligible=sorted(set(map(int, live)) | set(map(int, pending))), cutoff=int(cutoff),
        deadline=int(cutoff + window), window=int(window), phase="COLLECT", revision=1, resume=0,
        policy=copy.deepcopy(policy), baseline=baseline, captures={}, dispositions={},
        ledger={str(k): int(v) for k, v in ledger.items()}, commit_version=None,
        history=[dict(h) for h in list(history)[-HISTORY_LIMIT:]])


class WriteDeferred(RuntimeError):
    """A journal write cannot be minted or published this poll.

    Either a fold publication is still in flight above the resident base
    (a keyframe minted now would carry the pre-fold codes and supersede
    the fold on every consumer), or the relay publish failed and the
    identical frame stays in ``pending_writes`` for the next poll. Retry
    next poll; never fatal on the training thread.
    """


class RestartDrain:
    """Copy-on-write journal. A failed durable write exposes no new phase."""
    def __init__(self, record, persist):
        self.record = copy.deepcopy(record)
        self.persist = persist

    def write(self, candidate):
        candidate = copy.deepcopy(candidate)
        candidate["revision"] = self.record["revision"] + 1
        if candidate["phase"] != self.record["phase"]:
            transition = dict(epoch=self.record["epoch"], phase=candidate["phase"],
                              revision=candidate["revision"], commit_version=candidate.get("commit_version"))
            candidate["history"] = [*candidate.get("history", ()), transition][-HISTORY_LIMIT:]
        self.persist(candidate)
        self.record = candidate

    def offer(self, *, epoch, composer, sequence, assignments, norm, final, tokens, capture_tokens=None,
              capture=None):
        """``capture``: the row's stamp (capture_stamp); part of the identity,
        so two distinct rows of one (composer, sequence) are two captures and
        only a re-delivery of the same row dedupes (kept-first)."""
        r = copy.deepcopy(self.record)
        ident = identity(epoch, composer, sequence, capture)
        previous = r["dispositions"].get(ident)
        if previous is not None:
            return previous["status"]
        if assignments < 0 or norm < 0:
            raise ValueError("negative retiring work")
        capture = dict(epoch=int(epoch), composer=int(composer), sequence=int(sequence),
                       assignments=int(assignments), norm=float(norm), final=bool(final),
                       capture_tokens=None if capture_tokens is None else int(capture_tokens),
                       **({} if capture is None else dict(capture=str(capture))))
        reason = None
        if epoch != r["epoch"]:
            reason = "wrong_retiring_epoch"
        elif r["phase"] != "COLLECT":
            reason = "arrived_after_commit"
        elif tokens > r["deadline"]:
            reason = "drain_deadline"
        elif final and capture_tokens is not None and capture_tokens > r["deadline"]:
            # A final is taken at the cutoff crossing; the bounded grace (one
            # window) tolerates slow boxes, the deadline does not.
            reason = "capture_after_cutoff"
        elif sequence <= r["ledger"].get(str(composer), -1):
            r["dispositions"][ident] = dict(capture, status="CONSUMED", reason="epoch_ledger")
            self.write(r)
            return "CONSUMED"
        if reason:
            r["dispositions"][ident] = dict(capture, status="ABANDONED", reason=reason)
            self.write(r)
            return "ABANDONED"
        old = r["captures"].get(ident)
        if old is not None:
            if old != capture:
                # r25 2026-09-20: a re-delivered row (lazy anchor re-delivery /
                # EVL replay) that disagrees in norm/assignments with the first
                # offer: the drain keeps the FIRST capture and reports the
                # disagreement instead of killing the owner (fail-stop here
                # took 16 boxes down at step ~75). Since the stamp joined the
                # identity this is only ever the SAME row re-accounted, never
                # a distinct capture.
                r.setdefault("capture_conflicts", {})
                if ident not in r["capture_conflicts"]:
                    r["capture_conflicts"][ident] = dict(kept=old, rejected=capture)
                    self.write(r)
                    print(f"restart_drain_capture_conflict={{'ident': {ident!r}, 'kept': {old!r}, 'rejected': {capture!r}}}", flush=True)
            return "PENDING"
        r["captures"][ident] = capture
        self.write(r)
        return "PENDING"

    def ready(self, tokens):
        r = self.record
        finals = {c["composer"] for c in r["captures"].values() if c["final"]}
        return r["phase"] == "COLLECT" and (
            tokens >= r["deadline"] or (tokens >= r["cutoff"] and set(r["eligible"]) <= finals))

    def committed(self, *, version, consumed, reason=None, restart=True, abandoned=None, retiring_end=None):
        """One write binds the publication version, the epoch ledger and the
        commit marker; the publication itself is the artifact this record
        decorates. ``restart``: the publication advertises the reseed (False
        when a promotion keyframe already reseeded the head mid-drain: the
        commit is then an ordinary fold onto the new head's lineage)."""
        r = copy.deepcopy(self.record)
        if r["phase"] != "COLLECT":
            if r["commit_version"] != version:
                raise ValueError("retiring epoch already committed at a different version")
            return
        r["commit_restart"] = bool(restart)
        # The retiring generation ends where the new head begins: a promotion
        # keyframe mid-drain, else this commit. Rows at/after it are new-head
        # work and never retiring, whatever their version.
        r["retiring_end"] = int(version if retiring_end is None else retiring_end)
        abandoned = dict(abandoned or {})
        finals = set()
        for c in r["captures"].values():
            ident = identity(c["epoch"], c["composer"], c["sequence"], c.get("capture"))
            used = consumed.get(c["composer"], -1) >= c["sequence"]
            if c["final"]:
                finals.add(c["composer"])
            if ident in abandoned:
                r["dispositions"][ident] = dict(c, status="ABANDONED", reason=abandoned[ident])
                continue
            r["dispositions"][ident] = dict(c, status="CONSUMED" if used else "ABANDONED",
                                            reason="fold" if used else "not_admitted_before_deadline")
        for composer in r["eligible"]:
            if composer not in finals:
                # An ordinary row may have folded; the identified final never
                # arrived, so the head's last work on that box is lost.
                ident = identity(r["epoch"], composer, -1)
                r["dispositions"].setdefault(ident, dict(epoch=r["epoch"], composer=composer, sequence=-1,
                    assignments=0, norm=0.0, final=True, capture_tokens=None,
                    status="ABANDONED", reason="missing_final_capture"))
        r["ledger"].update({str(k): int(v) for k, v in consumed.items()})
        r.update(phase="COMMITTED", commit_version=int(version))
        if reason:
            r["commit_reason"] = str(reason)
        self.write(r)

    def finish(self, install_and_reseed):
        if self.record["phase"] == "RESEEDED":
            return
        if self.record["phase"] != "COMMITTED":
            raise RuntimeError("cannot reseed an unfinished collection")
        install_and_reseed(copy.deepcopy(self.record))
        r = copy.deepcopy(self.record)
        r["phase"] = "RESEEDED"
        r["captures"] = {}  # terminal identities/mass live in dispositions
        self.write(r)

    def resolve_before_promotion(self, *, resume_collection, install_and_reseed):
        if self.record["phase"] == "COLLECT":
            resume_collection(copy.deepcopy(self.record))
            return False
        if self.record["phase"] == "COMMITTED":
            self.finish(install_and_reseed)
        return True


class RestartDrainLane:
    """Training-boundary adapter for the manifest journal and existing fold path.

    Durable state writes precede every local phase exposure. The backbone
    send contract ACKs only after relay storage; its EVL retains the manifest
    through consolidation and promotion. Cached writes retry identical bytes.
    """
    def __init__(self, controller, *, max_publish_replays=8):
        self.controller = controller
        self.bridge = controller.bridge
        self.pending_writes = {}
        self._publish_replays = {}        # cache_key -> failed replay polls of that frame
        self._publish_failed_step = {}    # cache_key -> self.step of its last failed send (one send per poll)
        self._publish_backoff = {}        # (key, epoch) -> first step a new frame may be minted after a drop
        self._drop_logged = set()         # (key, epoch, counter): one log line per epoch per drop kind
        self.max_publish_replays = max(1, int(max_publish_replays))
        self.final_rows = OrderedDict()   # (key, epoch) -> identified final artifact
        self.final_snapshots = {}         # (key, epoch) -> its local snapshot (released with the row)
        self.final_anchors = {}           # (key, epoch) -> (row b64, sequence, epoch) captured with the final
        self.final_delivered = set()      # (key, epoch, owner_composer, resume)
        self.pending_commits = {}
        self.late_rows = {}
        self.terminal_acks = OrderedDict()
        self.resuming = set()             # (key, epoch) this process must resume from the record
        self.announced = set()            # (key, epoch) COLLECT records this process wrote
        self.terminals = {}               # key -> OrderedDict(epoch -> compact terminal summary)
        self.published = {}               # key -> last version of this key the relay ACKed through the lane
        self.keys_with_records = set(k for k in self.bridge._locations if self.record(k) is not None)
        self.step = 0
        # Cumulative loss accounting across every drain this process closed
        # (exported with the controller metrics as restart_drain_*).
        self.totals = dict(records=0, commits=0, consumed_rows=0, consumed_assignments=0,
                           abandoned_rows=0, abandoned_assignments=0, abandoned_norm=0.0,
                           late_rows_historical=0, cache_evictions=0, baseline_mismatch=0,
                           anchors_shipped=0, anchors_staged=0, anchor_unrecoverable=0, late_rows_after_terminal=0,
                           generation_clears=0, writes_deferred=0,
                           publish_refused=0, publish_dropped=0, publish_backoff_polls=0,
                           abandoned_publication_failed=0)
        self.unrecoverable = {}           # (key, epoch) -> {identity: reason} remembered across commit attempts

    # ------------------------------------------------------------------ state
    def record(self, key):
        from mesh.runtime.fold_cadence import fleet_clock
        return fleet_clock(self.bridge._runtime_for(key)[2]).restart_drains.get(key.expert_id)

    def blocked(self, key):
        r = self.record(key)
        return r is not None and r["phase"] != "RESEEDED"

    def metrics(self):
        out = {f"restart_drain_{name}": float(value) for name, value in self.totals.items()}
        out["restart_drain_final_rows_cached"] = float(len(self.final_rows))
        out["restart_drain_terminal_acks_cached"] = float(len(self.terminal_acks))
        return out

    def _account(self, key, previous, record):
        """Telemetry per durable write; totals move once per terminal event."""
        summary = summarize(record)
        self.totals["records"] += 1
        previous_dispositions = () if previous is None or previous["epoch"] != record["epoch"] else previous["dispositions"]
        if record["phase"] != "COLLECT" and (previous is None or previous["epoch"] != record["epoch"]
                                             or previous["phase"] == "COLLECT"):
            self.totals["commits"] += 1
        for ident, d in record["dispositions"].items():
            if ident in previous_dispositions:
                continue
            if d["status"] == "CONSUMED":
                self.totals["consumed_rows"] += 1
                self.totals["consumed_assignments"] += int(d["assignments"])
            else:
                self.totals["abandoned_rows"] += 1
                self.totals["abandoned_assignments"] += int(d["assignments"])
                self.totals["abandoned_norm"] += float(d["norm"])
        print("relora_restart_drain=" + json.dumps(summary, sort_keys=True), flush=True)

    def _cap(self, table, limit):
        while len(table) > limit:
            table.popitem(last=False)
            self.totals["cache_evictions"] += 1

    def _drop_epoch_caches(self, key, epoch):
        self.final_rows.pop((key, epoch), None)
        self.final_anchors.pop((key, epoch), None)
        self.unrecoverable.pop((key, epoch), None)
        snapshot = self.final_snapshots.pop((key, epoch), None)
        if snapshot is not None:
            self.bridge.discard_local_snapshot(snapshot)
        self.final_delivered = {d for d in self.final_delivered if d[:2] != (key, epoch)}
        self.resuming.discard((key, epoch))
        self.announced.discard((key, epoch))
        self._publish_backoff.pop((key, epoch), None)
        self._drop_logged = {d for d in self._drop_logged if d[:2] != (key, epoch)}

    def record_installed(self, key, record, *, reseeds=False):
        """Bridge install hook on every box: a terminal record thaws the head
        and releases the epoch's caches; a COLLECT record never freezes here.
        ``reseeds``: the carrying publication resets this head on install
        (promotion keyframe mid-drain), so the retiring final is captured
        now, before the reset, or it could never be captured at all."""
        from mesh.runtime.fold_cadence import fleet_clock
        rt = self.bridge._runtime_for(key)[2]
        self.keys_with_records.add(key)
        if record["phase"] == "COLLECT":
            if reseeds and (key, record["epoch"]) not in self.final_rows:
                self._capture_final(key, record, force=True)
            return
        getattr(rt, "drain_frozen", set()).discard(key.expert_id)
        self._drop_epoch_caches(key, record["epoch"])
        if record["phase"] == "RESEEDED":
            self._remember_terminal(key, record)
            # Consumers publish nothing: the terminal record leaves the clock
            # as soon as it is processed; the key's owner (whose own install
            # path runs this hook too, and who may be a promoted adopter that
            # never announced) keeps it for one publication.
            from mesh.runtime.active_assignment import physical_owner
            if physical_owner(key.expert_id, self.bridge.world_size, layer_index=key.layer_index) != self.bridge.composer_id:
                fleet_clock(rt).restart_drains.pop(key.expert_id, None)
                self.keys_with_records.discard(key)

    def _remember_terminal(self, key, record):
        table = self.terminals.setdefault(key, OrderedDict())
        table[record["epoch"]] = dict(epoch=record["epoch"], commit_version=record.get("commit_version"),
            retiring_end=record.get("retiring_end", record.get("commit_version")),
            identities=set(record["dispositions"]), late=[])
        while len(table) > TERMINAL_EPOCHS:
            table.popitem(last=False)

    # --------------------------------------------------------------- helpers
    def _pending(self, key):
        return self.controller.evidence_inbox.pending_for_key(key)

    def _publication_queued(self, key, base):
        """A state publication of ``key`` above ``base`` still waiting in the
        controller's publish queue (an in-flight fold). A version that was
        minted but never queued (a commit whose write died) is not in flight:
        the contiguity rule re-roots over it with a keyframe."""
        queued = getattr(self.controller, "_pending_state_publish", None) or {}
        return any(a.manifest.key == key and int(a.manifest.new_version) > int(base) for a in queued.values())

    def _next_head_version(self, key, r):
        applied = int(self.bridge._restart_applied_versions.get(key, 0))
        promoted = int((getattr(self.controller, "_promotion_restart_watermarks", None) or {}).get(key, 0))
        head = max(applied, promoted)
        return head if head > r["epoch"] else None

    def _retiring(self, key, r, manifest):
        """Only evidence captured against the retiring head generation is
        drain work: identified finals of this epoch, or ordinary rows whose
        base lies in [retiring epoch, next head)."""
        if manifest.retiring_epoch >= 0:
            return manifest.retiring_epoch == r["epoch"]
        if manifest.base_version < r["epoch"]:
            return False
        end = r.get("retiring_end")
        next_head = self._next_head_version(key, r) if end is None else int(end)
        return next_head is None or manifest.base_version < next_head

    def _finals_present(self, key, r):
        """A recorded final is only foldable when its row is in THIS owner's
        inbox: after a resume the rows left with the old process and every
        contributor re-delivers; until then (or the deadline) the drain waits."""
        present = set()
        for a in self._pending(key):
            m = a.manifest
            if m.retiring_epoch != r["epoch"]:
                continue
            present.update(ident for ident, *_ in row_captures(r["epoch"], m))
        # The latest final per composer must be present (an earlier one may have been superseded).
        latest = {}
        for ident, c in r["captures"].items():
            if c["final"] and c["sequence"] >= latest.get(c["composer"], (-1, None))[0]:
                latest[c["composer"]] = (c["sequence"], ident)
        return all(ident in present for _, ident in latest.values())

    def _reference_row(self, rt, eid):
        """The sender's factor-wire reference (its consumed anchor, genesis on
        a never-consumed head) with its identity: (packed bf16 row as base64,
        sequence, genesis epoch), or None when the reference is not valid."""
        import torch
        valid = getattr(rt, "factor_wire_reference_valid", None)
        if valid is None or not bool(valid[eid]):
            return None
        row = rt.factor_wire_reference[eid].detach().to(device="cpu", dtype=torch.bfloat16).contiguous()
        return (row.view(torch.int16).numpy().tobytes(), int(rt.factor_wire_reference_sequence[eid]))

    @staticmethod
    def _decode_anchor(text, width):
        import numpy as np
        import torch
        raw = base64.b64decode(text)
        row = torch.from_numpy(np.frombuffer(raw, dtype=np.int16).copy()).view(torch.bfloat16).reshape(-1)
        if row.numel() != width:
            raise ValueError("retiring anchor width mismatch")
        return row

    def _stage_anchor(self, key, composer, row):
        """Install ``row`` as the composer's subtraction anchor in the owner's
        durable anchor table (the promotion hydration leaves it empty). The
        aggregation subtracts M(anchor) from M(H) for every consumed composer
        from this table; the pending genesis map is cleared by admission and
        cannot carry a resumed drain's anchors."""
        import torch
        ri, eid, rt = self.bridge._runtime_for(key)
        coord = self.bridge.coordinator
        row = row.detach().reshape(-1)
        table = coord.owner_factor_anchors.get((ri, eid))
        if table is None:
            table = torch.zeros(self.bridge.world_size, row.numel(), dtype=torch.bfloat16)
            coord.owner_factor_anchors[(ri, eid)] = table
        if table.shape[1] != row.numel():
            raise ValueError("retiring anchor width mismatch")
        table[int(composer)] = row.to(device=table.device, dtype=table.dtype)
        self.totals["anchors_staged"] += 1

    def _anchors_resolvable(self, key, r):
        """Early-commit gate for a RESUMED record: every consumed composer whose
        final is here must have an anchor source, a stored non-zero row or a
        shipped row bound to the recorded ledger entry. The relay may re-serve
        the bare originals one poll before the anchored re-deliveries land;
        committing on the bare rows would refuse them as unrecoverable. Bounded
        by the deadline (the caller commits regardless once it passes)."""
        if (key, r["epoch"]) not in self.resuming:
            return True
        ri, eid, rt = self.bridge._runtime_for(key)
        stored = self.bridge.coordinator.owner_factor_anchors.get((ri, eid))
        recorded = r["baseline"]["ledger"]
        best = {}
        for a in self._pending(key):
            m = a.manifest
            if m.retiring_epoch != r["epoch"]:
                continue
            c = m.composer_id
            held = best.get(c)
            if held is None or held.snapshot_sequence < m.snapshot_sequence or (
                    held.snapshot_sequence == m.snapshot_sequence and m.retiring_anchor and not held.retiring_anchor):
                best[c] = m
        for c, m in best.items():
            expected = int(recorded[c]) if c < len(recorded) else -1
            if expected < 0:
                continue   # never consumed: no anchor needed
            if stored is not None and bool(stored[c].abs().sum() > 0):
                continue
            if m.retiring_anchor and int(m.retiring_anchor_sequence) == expected:
                continue
            return False
        return True

    def _row_norm(self, rt, artifact):
        factors = rt.unpack_factor_rows(artifact.decode_factor_row().float().reshape(1, -1))
        return sum(float((b @ a).square().sum()) for a, b in zip(factors[::2], factors[1::2])) ** .5 * rt.config.scale

    def _baseline_identity(self, key):
        ri, eid, rt = self.bridge._runtime_for(key)
        # Verification purpose (r37 integration review): this identity is compared
        # against the bank later, so it is hashed from the bank now.
        current = self.bridge.read_authoritative_state(runtime_index=ri, expert_id=eid, force_checksum=True)
        ledger = self.bridge._consumed_evidence_sequences.get(key)
        return dict(version=int(current.base_version), checksum=str(current.checksum),
                    ledger=[] if ledger is None else [int(v) for v in ledger.tolist()])

    def _baseline_matches(self, key, r):
        ri, eid, rt = self.bridge._runtime_for(key)
        current = self.bridge.read_authoritative_state(runtime_index=ri, expert_id=eid, force_checksum=True)
        return str(current.checksum) == str(r["baseline"]["checksum"])

    def _restore_ledger(self, key, r):
        import torch
        ledger = r["baseline"]["ledger"]
        if ledger:
            self.bridge._consumed_evidence_sequences[key] = torch.tensor(ledger, dtype=torch.int64)

    def _decorate(self, artifact, record):
        from dataclasses import replace
        clock = copy.deepcopy(artifact.manifest.fleet_fold_clock or {})
        clock["restart_drains"] = {artifact.manifest.key.expert_id: copy.deepcopy(record)}
        return replace(artifact, manifest=replace(artifact.manifest, fleet_fold_clock=clock))

    def _persist(self, key, record, artifact=None):
        import torch
        from mesh.runtime.fold_cadence import fleet_clock
        from mesh.runtime.async_expert_state import ExpertStateArtifact
        cache_key = (key, record["epoch"], record["revision"])
        replaying = cache_key in self.pending_writes
        frame = self.pending_writes.get(cache_key)
        if frame is None:
            # Review drainfix D2: after a dropped frame (NACK, or N failed
            # replay polls) the state machine would re-mint a NEW version
            # every poll (one 30 s send + one log line + mint_floor+1 per
            # poll, forever under a persistent NACK). Hold every new frame
            # of that (key, epoch) for max_publish_replays polls: no mint,
            # no send, no log. A cached frame is unaffected (nothing to
            # mint); the cache is empty after a drop by construction.
            until = self._publish_backoff.get((key, record["epoch"]))
            if until is not None and self.step < until:
                self.totals["publish_backoff_polls"] += 1
                raise WriteDeferred(key.wire_key)
            if artifact is None:
                ri, eid, rt = self.bridge._runtime_for(key)
                previous = self.bridge.read_authoritative_state(runtime_index=ri, expert_id=eid)
                if self.bridge._mint_floor(key) > int(previous.base_version) and self._publication_queued(key, previous.base_version):
                    # A fold publication above the resident base is still queued
                    # in the state lane: a keyframe minted now would carry the
                    # pre-fold codes and supersede it on every consumer.
                    self.totals["writes_deferred"] += 1
                    raise WriteDeferred(key.wire_key)
                version = self.bridge._mint_floor(key) + 1
                # A journal revision is a zero-flip PATCH over the resident base
                # (~412 B at the sealed shape). A keyframe only when the state
                # lane requires one: the resident base is not the last version
                # the relay holds for this key (a commit installed locally
                # whose write never landed, a restart after that), so a patch
                # over it would be unresolvable for every consumer.
                # The production fold path installs a base only after its
                # publication is ACKed, so the resident base is durable; the
                # one case a patch cannot resolve is a minted-but-unpublished
                # version in between (a commit installed locally whose write
                # never landed): the mint is then not contiguous.
                contiguous = int(version) == int(previous.base_version) + 1
                kind = "patch" if contiguous else "keyframe"
                artifact = self.bridge.create_artifact(previous, new_codes=previous.codes,
                    new_alphas=previous.alphas, new_carry=previous.carry,
                    new_version=version, new_scale_version=previous.scale_version,
                    contribution_sequences=torch.full((self.bridge.world_size,), -1, dtype=torch.int64),
                    source_step=self.step, activation_step=self.step,
                    update_id=f"drain-{record['epoch']}-{record['revision']}", kind=kind,
                    restart_watermark_exact=self.bridge._restart_applied_versions.get(key, 0))
                self.bridge._lineage_append(key, previous.base_version, previous.checksum)
            record["published_version"] = int(artifact.manifest.new_version)
            artifact = self._decorate(artifact, record)
            frame = artifact.to_bytes()
            self.pending_writes[cache_key] = frame
        artifact = ExpertStateArtifact.from_bytes(frame)
        records = artifact.manifest.fleet_fold_clock["restart_drains"]
        record = records.get(str(key.expert_id), records.get(key.expert_id))
        # No announcement/install or ledger clearing before this ACK.
        self._publish_journal(key, cache_key, artifact, replaying=replaying)
        rt = self.bridge._runtime_for(key)[2]
        self._account(key, fleet_clock(rt).restart_drains.get(key.expert_id), record)
        fleet_clock(rt).restart_drains[key.expert_id] = copy.deepcopy(record)
        self.keys_with_records.add(key)
        self.published[key] = int(artifact.manifest.new_version)
        # Same production install path as ordinary publications, after storage.
        if int(rt.base_versions[key.expert_id]) < artifact.manifest.new_version:
            self.bridge.apply_prepared(self.bridge.prepare_artifact(artifact))
        self.bridge.fold_finished(key)
        self.pending_writes.pop(cache_key, None)
        self._publish_replays.pop(cache_key, None)
        self._publish_failed_step.pop(cache_key, None)
        self._publish_backoff.pop((key, record["epoch"]), None)
        return artifact

    def _publish_journal(self, key, cache_key, artifact, *, replaying):
        """Send the cached journal frame. A NACK or N failed replay polls
        drop the frame; a transient failure keeps it for the next poll.
        Either way the training thread sees WriteDeferred, never BackboneError.

        The send uses attempts=1, timeout_s=30: poll() replay is the retry,
        so this must not stall 5 x 120s on the training thread.

        Review drainfix D1: one send per frame per poll. poll() replays the
        cached frame first, then _poll_key re-derives the same record
        (_begin / _collect / _commit) and hits the cache again; that second
        send used to count as another replay (N=8 was really 4 polls) and
        cost a second 30 s stall per key per poll. A frame that already
        failed at self.step is deferred without a send.
        """
        from mesh.runtime.backbone.client import BackboneError, BackboneRefused
        if replaying and self._publish_failed_step.get(cache_key) == self.step:
            raise WriteDeferred(key.wire_key)
        try:
            try:
                self.controller._send_state_raw(artifact, attempts=1, timeout_s=30)
            except TypeError as exc:
                # Legacy px/http send_state and test fakes take no kwargs;
                # a TypeError from INSIDE a kwargs-aware send is a real bug
                # (Review drainfix D3) and must not be re-sent with the
                # 5 x 120 s defaults.
                if "unexpected keyword argument" not in str(exc):
                    raise
                self.controller._send_state_raw(artifact)
        except BackboneRefused as exc:
            self._drop_journal_write(cache_key, "publish_refused", exc)
            raise WriteDeferred(key.wire_key) from exc
        except BackboneError as exc:
            self._publish_failed_step[cache_key] = self.step
            if replaying:
                self._publish_replays[cache_key] = self._publish_replays.get(cache_key, 0) + 1
            if self._publish_replays.get(cache_key, 0) >= self.max_publish_replays:
                self._drop_journal_write(cache_key, "publish_dropped", exc)
            raise WriteDeferred(key.wire_key) from exc

    def _drop_journal_write(self, cache_key, counter, exc):
        self.pending_writes.pop(cache_key, None)
        self._publish_replays.pop(cache_key, None)
        self._publish_failed_step.pop(cache_key, None)
        self.totals[counter] = self.totals.get(counter, 0) + 1
        key, epoch, revision = cache_key
        # D2: no new frame for this (key, epoch) for max_publish_replays
        # polls (cleared on the next successful write or the epoch's caches).
        self._publish_backoff[(key, epoch)] = self.step + self.max_publish_replays
        if (key, epoch, counter) in self._drop_logged:
            return
        self._drop_logged.add((key, epoch, counter))
        print(
            f"restart_drain_{counter}="
            + json.dumps(
                dict(
                    key=getattr(key, "wire_key", str(key)),
                    epoch=int(epoch),
                    revision=int(revision),
                    error=str(exc)[:200],
                    backoff_until_step=int(self.step + self.max_publish_replays),
                    total=int(self.totals[counter]),
                ),
                sort_keys=True,
            ),
            flush=True,
        )

    # ---------------------------------------------------------------- phases
    def _begin(self, key):
        from mesh.runtime.fold_cadence import fleet_clock, head_policy, next_head_policy
        from mesh.runtime.active_assignment import writer_term_for_expert
        ri, eid, rt = self.bridge._runtime_for(key)
        # Pin the next-head policy from the live controls before announcing.
        self.bridge.coordinator.snapshot_fold_economics()
        clock = fleet_clock(rt)
        _, boundary, window = clock.key_window(eid, rt.config, rt.cadence_accum_now, layer_ordinal=rt.layer_ordinal)
        span = max(1, int(rt.config.adapter_node_span))
        nodes = self.controller._live_evidence_nodes(self.step) | {self.bridge.composer_id // span}
        live = {c for n in nodes for c in range(n * span, min((n + 1) * span, self.bridge.world_size))}
        pending = {c for a in self._pending(key) for c in (a.manifest.participants or (a.manifest.composer_id,))}
        consumed = self.bridge._consumed_evidence_sequences.get(key)
        old = self.record(key)
        history = () if old is None else [*old.get("history", ()), dict(epoch=old["epoch"], phase=old["phase"],
                                          revision=old["revision"], commit_version=old.get("commit_version"))]
        record = new_drain(key=key.wire_key, epoch=self.bridge._restart_applied_versions.get(key, 0),
            writer_term=writer_term_for_expert(eid, self.bridge.world_size), live=live, pending=pending,
            # The cutoff is the NEXT boundary after the announce: the window
            # in which retirement is decided ends there, never in the past.
            cutoff=boundary + window, window=window, policy=head_policy(rt, eid),
            ledger={} if consumed is None else dict(enumerate(consumed.tolist())),
            baseline=self._baseline_identity(key), history=history)
        record["next_policy"] = next_head_policy(rt)
        record["owner_composer"] = self.bridge.composer_id
        # Set before persist: a deferred announce that later lands via
        # replay must not look like a record this process did not write
        # (that path _resume-s and forces every contributor to re-deliver).
        # Cleared by _drop_epoch_caches; re-running _begin is idempotent
        # via pending_writes.
        self.announced.add((key, record["epoch"]))
        self._persist(key, record)

    def _resume(self, key, r):
        """A COLLECT record this process did not write: a replacement owner
        (promotion) or the same composer after a coordinator restart. Refresh
        the writer and bump ``resume`` so every contributor re-delivers its
        identified final to this owner; cutoff, deadline and captures stand."""
        from mesh.runtime.active_assignment import writer_term_for_expert
        candidate = copy.deepcopy(r)
        candidate["owner_composer"] = self.bridge.composer_id
        candidate["writer_term"] = writer_term_for_expert(key.expert_id, self.bridge.world_size)
        candidate["resume"] = int(r.get("resume", 0)) + 1
        # Set before persist so a deferred resume write that later lands
        # via replay does not re-enter this method (which would bump
        # resume again). Ledger restore is idempotent from the COLLECT
        # record's baseline and must not wait for the ACK.
        self.resuming.add((key, r["epoch"]))
        self.announced.add((key, r["epoch"]))
        self._restore_ledger(key, r)
        RestartDrain(r, lambda record: self._persist(key, record)).write(candidate)

    def _capture_final(self, key, r, *, force=False):
        from dataclasses import replace
        from mesh.runtime.fold_cadence import fleet_clock
        from mesh.runtime.federated_relora_evidence import encode_federated_head_evidence
        ri, eid, rt = self.bridge._runtime_for(key)
        tokens = fleet_clock(rt).tokens
        if tokens < r["cutoff"] and not force:
            return  # the retiring head keeps training until the cutoff
        cache_key = (key, r["epoch"])
        artifact = self.final_rows.get(cache_key)
        frozen = getattr(rt, "drain_frozen", None)
        if frozen is None:
            frozen = rt.drain_frozen = set()
        if artifact is None:
            if tokens > r["deadline"]:
                frozen.add(eid)
                return  # the commit records the missing final
            skip = getattr(getattr(self.bridge.coordinator, "optimizer", None), "box_evidence_skip", None)
            if skip is not None and skip(rt, eid):
                frozen.add(eid)  # the box leader ships the agreeing row once (WP11 predicate)
                return
            snap = self.bridge.capture_local_head(runtime_index=ri, expert_id=eid)
            encoded = encode_federated_head_evidence(snap.factor_rows, run_id=self.bridge.run_id,
                membership_epoch=self.bridge.membership_epoch, key=key, composer_id=self.bridge.composer_id,
                base_version=snap.base_version, base_checksum=snap.base_checksum, snapshot_sequence=snap.sequence,
                source_step=self.step, assignment_count=(snap.box_assignment_count if snap.box_assignment_count >= 0 else int(snap.assignment_counts.item())),
                total_assignment_count=(snap.box_total_assignment_count if snap.box_total_assignment_count >= 0 else int(snap.total_assignment_counts.item())),
                codec="bf16", block_size=rt.config.factor_wire_block_size, adapter_scaling=rt.config.adapter_scaling,
                participants=snap.box_participants, participant_counts=snap.box_participant_counts,
                fold_policy_version=snap.fold_policy_version, fold_window_index=snap.fold_window_index,
                fleet_capture_tokens=snap.fleet_capture_tokens, fold_window_tokens=snap.fold_window_tokens,
                fold_window_origin=snap.fold_window_origin)
            # The reference is captured WITH the final (it is unchanged until
            # the terminal record, and a forced capture at a reseeding install
            # runs before the reset) but ships only to a RESUMED writer: the
            # common path carries no extra bytes.
            reference = self._reference_row(rt, eid)
            if reference is not None:
                self.final_anchors[cache_key] = reference
            artifact = replace(encoded.artifact, manifest=replace(encoded.artifact.manifest, retiring_epoch=r["epoch"]))
            self.final_rows[cache_key] = artifact
            self.final_snapshots[cache_key] = snap
            self._cap(self.final_rows, FINAL_ROW_CAP)
            for stale in [k for k in self.final_snapshots if k not in self.final_rows]:
                self.bridge.discard_local_snapshot(self.final_snapshots.pop(stale))
                self.final_anchors.pop(stale, None)
            # Frozen only between the final capture and the new head's arrival.
            frozen.add(eid)
        delivery = (key, r["epoch"], r.get("owner_composer"), r.get("resume", 0))
        if delivery not in self.final_delivered:
            anchor = self.final_anchors.get(cache_key)
            if int(r.get("resume", 0)) > 0 and anchor is not None:
                raw, sequence = anchor
                artifact = replace(artifact, manifest=replace(artifact.manifest,
                    retiring_anchor=base64.b64encode(raw).decode("ascii"), retiring_anchor_sequence=sequence))
                self.totals["anchors_shipped"] += 1
            self.controller._send_evidence_raw(artifact)
            self.final_delivered.add(delivery)

    def _collect(self, key, r):
        from mesh.runtime.fold_cadence import fleet_clock
        rt = self.bridge._runtime_for(key)[2]
        # Batch all newly arrived identities into one durable phase update.
        journal = RestartDrain(copy.deepcopy(r), lambda record: None)
        for a in self._pending(key):
            m = a.manifest
            if not self._retiring(key, r, m):
                continue  # new-head evidence stays ordinary intake
            norm = self._row_norm(rt, a)
            for _ident, c, seq, mass, stamp in row_captures(r["epoch"], m):
                journal.offer(epoch=r["epoch"], composer=c, sequence=seq, assignments=mass, norm=norm,
                    final=m.retiring_epoch == r["epoch"], tokens=fleet_clock(rt).tokens,
                    capture_tokens=m.fleet_capture_tokens, capture=stamp)
        if journal.record != r:
            self._persist(key, journal.record)
        return journal.record

    def _commit(self, key, r):
        from mesh.runtime.fold_cadence import fleet_clock
        cached = self.pending_commits.get(key)
        if cached is None:
            rt = self.bridge._runtime_for(key)[2]
            reason = None
            resumed = (key, r["epoch"]) in self.resuming
            if resumed:
                self._restore_ledger(key, r)
                if not self._baseline_matches(key, r):
                    # The resident publication is not the recorded baseline:
                    # folding the retiring cohort onto it would be a wrong-base
                    # fold. Explicit loss outcome instead.
                    self.totals["baseline_mismatch"] += 1
                    reason = "baseline_mismatch"
            rows = [None] * self.bridge.world_size
            abandoned = {}
            if reason is None:
                for a in self._pending(key):
                    m = a.manifest
                    if not self._retiring(key, r, m):
                        continue
                    if not all(ident in r["captures"] for ident, *_ in row_captures(r["epoch"], m)):
                        continue  # never fold an identity the record does not carry
                    c = m.composer_id
                    held = rows[c]
                    if held is None or held.manifest.snapshot_sequence < m.snapshot_sequence or (
                            held.manifest.snapshot_sequence == m.snapshot_sequence
                            and m.retiring_anchor and not held.manifest.retiring_anchor):
                        rows[c] = a   # same capture: the anchored re-delivery over the bare original
                if resumed:
                    rows = self._anchor_resumed_rows(key, r, rows, abandoned)
            rt.next_head_policy = copy.deepcopy(r["next_policy"])
            # A promotion keyframe mid-drain already reseeded the head: the
            # commit folds the retiring finals as an ordinary publication and
            # must not restart the fleet a second time.
            restart = self._next_head_version(key, r) is None
            result = None
            if reason is None and any(row is not None for row in rows):
                # The control-variate owner row: the announcing owner's final
                # when it is here; a replacement owner (its baseline masters
                # hold no local learning) contributes its own final instead.
                variate = int(r.get("owner_composer", self.bridge.composer_id))
                if rows[variate] is None and rows[self.bridge.composer_id] is not None:
                    variate = self.bridge.composer_id
                self.bridge._drain_committing_key = key
                self.bridge._drain_commit_restart = restart
                self.bridge.coordinator._retiring_owner_composer = variate
                try:
                    result = self.bridge.commit_evidence_cohort(key=key, evidence=tuple(rows),
                        source_step=self.step, activation_step=self.step,
                        update_id=f"drain-commit-{r['epoch']}", min_participants=1)
                finally:
                    self.bridge._drain_committing_key = None
                    self.bridge._drain_commit_restart = True
                    self.bridge.coordinator._retiring_owner_composer = None
            if result is None:
                if reason is None and fleet_clock(rt).tokens < r["deadline"]:
                    return  # retry admission within the pinned grace only
                result = self._abandoned_publication(key, r, restart=restart)
                if result is None:
                    return  # data-shape failure: leave the key for the next poll
                reason = reason or "inadmissible_cohort_at_deadline"
            journal = RestartDrain(r, lambda record: None)
            journal.committed(version=result.artifact.manifest.new_version,
                consumed={c: int(seq) for c, seq in enumerate(result.contribution_sequences.tolist()) if seq >= 0},
                reason=reason, restart=restart, abandoned=abandoned,
                retiring_end=self._next_head_version(key, r) or result.artifact.manifest.new_version)
            cached = (journal.record, result.artifact)
            self.pending_commits[key] = cached
        record, artifact = cached
        self._persist(key, record, artifact)
        self.pending_commits.pop(key, None)
        self._finish(key, record)

    def _anchor_resumed_rows(self, key, r, rows, abandoned):
        """A resumed drain folds on hydrated masters with NO per-composer
        factor anchors (promotion clears them; a learner never had them).
        Every row whose composer the retiring ledger already consumed is
        anchored by the reference row its sender shipped with the final; a
        row that shipped none (and has no checkpointed anchor) is consumed as
        a zero-contribution re-anchor and dispositioned ABANDONED
        anchor_unrecoverable: never folded twice."""
        ri, eid, rt = self.bridge._runtime_for(key)
        stored = self.bridge.coordinator.owner_factor_anchors.get((ri, eid))
        ledger = self.bridge._consumed_evidence_sequences.get(key)
        recorded = r["baseline"]["ledger"]
        # A retried attempt sees the previous attempt's self-staged rows as
        # "stored": the loss accounting must not drift into CONSUMED.
        remembered = self.unrecoverable.setdefault((key, r["epoch"]), {})
        abandoned.update(remembered)
        out = list(rows)
        for c, a in enumerate(rows):
            if a is None:
                continue
            m = a.manifest
            consumed_before = ledger is not None and int(ledger[c]) >= 0
            expected = int(recorded[c]) if c < len(recorded) else -1
            if stored is not None and bool(stored[c].abs().sum() > 0):
                continue  # this process's checkpointed anchor is authoritative (stored-first)
            shipped_matches = bool(m.retiring_anchor) and (
                int(m.retiring_anchor_sequence) == expected
                or (int(m.retiring_anchor_sequence) == -2 and expected < 0))
            if shipped_matches:
                self._stage_anchor(key, c, self._decode_anchor(m.retiring_anchor, m.factor_width))
            elif consumed_before:
                # No stored anchor and no shipped row bound to the recorded
                # ledger entry: consume as a zero-contribution re-anchor.
                self.totals["anchor_unrecoverable"] += 1
                self._stage_anchor(key, c, a.decode_factor_row().reshape(-1))   # M(H) - M(H) = 0
                for ident, *_ in row_captures(r["epoch"], m):
                    abandoned[ident] = "anchor_unrecoverable"
                    remembered[ident] = "anchor_unrecoverable"
        return out

    def _abandoned_publication(self, key, r, *, restart=True):
        """At the deadline an inadmissible cohort has an explicit loss outcome."""
        import torch
        from types import SimpleNamespace
        from mesh.model.federated_relora import _FoldItem
        from mesh.model.row_scales import flatten as _flatten_alphas
        ri, eid, rt = self.bridge._runtime_for(key)
        coord = self.bridge.coordinator
        previous = self.bridge.read_authoritative_state(runtime_index=ri, expert_id=eid)
        item = _FoldItem(ri, eid)
        codes, alpha_values, _ = coord._requantize_item(item, permit_scale_update=True, previous_codes=previous.codes)
        carry, _ = coord._canonical_carry_row(item, codes, alpha_values)
        packed_codes = alphas = None
        try:
            packed_codes = torch.cat(tuple(code.reshape(-1) for code in codes))
            # Same packing as the fold/publish path (`commit_evidence_cohort`,
            # `terminal_owner_master_artifact`): scalar factors stay float32;
            # per-row scales concatenate across factors then go fp16.
            alphas = _flatten_alphas(
                alpha_values, device=previous.alphas.device,
                row_scales=rt.scale_rows is not None)
            sequences = torch.full((self.bridge.world_size,), -1, dtype=torch.int64)
            version = self.bridge._mint_floor(key) + 1
            artifact = self.bridge.create_artifact(previous, new_codes=packed_codes, new_alphas=alphas,
                new_carry=carry, new_version=version,
                new_scale_version=previous.scale_version + int(
                    not torch.equal(alphas.detach().cpu().float(), previous.alphas.detach().cpu().float())),
                contribution_sequences=sequences, source_step=self.step, activation_step=self.step,
                update_id=f"drain-deadline-{r['epoch']}", kind="keyframe",
                restart_after_apply=restart,
                restart_watermark_exact=version if restart else self.bridge._restart_applied_versions.get(key, 0))
        except Exception as exc:
            self.totals["abandoned_publication_failed"] = (
                self.totals.get("abandoned_publication_failed", 0) + 1)
            print(
                "restart_drain_abandoned_publication_failed="
                + json.dumps(
                    dict(
                        key=getattr(key, "wire_key", str(key)),
                        error=str(exc)[:200],
                        alphas=list(alphas.shape) if alphas is not None else None,
                        previous_alphas=list(previous.alphas.shape),
                        alpha_values=[
                            list(a.shape) if hasattr(a, "shape") else type(a).__name__
                            for a in alpha_values
                        ],
                        codes=list(packed_codes.shape) if packed_codes is not None else None,
                        total=int(self.totals["abandoned_publication_failed"]),
                    ),
                    sort_keys=True,
                    default=str,
                ),
                flush=True,
            )
            return None
        return SimpleNamespace(artifact=artifact, contribution_sequences=sequences)

    def _finish(self, key, r):
        journal = RestartDrain(r, lambda candidate: self._persist(key, candidate))

        def install(record):
            # (4) reseed only after the COMMITTED record is durable. A
            # consumer that installed the committed publication already ran
            # the restart; the watermark makes the replay idempotent. A head
            # a promotion keyframe already reseeded is not reseeded again,
            # but the retiring cohort's settle must not outlive the retiring
            # generation: leave the key in the post-restart state.
            if record.get("commit_restart", True):
                if self.bridge._restart_applied_versions.get(key, 0) < record["commit_version"]:
                    self.bridge._execute_restart(key, record["commit_version"], record["commit_version"])
            else:
                self._clear_retiring_generation(key)
        journal.finish(install)
        from mesh.runtime.fold_cadence import fleet_clock
        rt = self.bridge._runtime_for(key)[2]
        clock = fleet_clock(rt)
        self._remember_terminal(key, journal.record)
        # The head restarted at this commit: the next lifetime counts from here
        # even when the deadline publication folded nothing.
        clock.restarted[key.expert_id] = max(clock.restarted.get(key.expert_id, 0), clock.tokens)
        getattr(rt, "drain_frozen", set()).discard(key.expert_id)
        self._drop_epoch_caches(key, r["epoch"])

    def _clear_retiring_generation(self, key):
        """The per-composer state _execute_restart clears, without a second
        reseed: the retiring ledger, the anchor table (the finals' rows),
        stale/reset slots and refusal state; box-covered steps are dropped
        too (a fresh generation). NOT touched: the base lineage ring and the
        lineage floor (the promotion keyframe already re-rooted the key and
        purged its inbox). The new head's first fold subtracts nothing old."""
        ri, eid, rt = self.bridge._runtime_for(key)
        bridge, coord = self.bridge, self.bridge.coordinator
        bridge._consumed_evidence_sequences.pop(key, None)
        coord.owner_factor_anchors.pop((ri, eid), None)
        bridge._stale_anchor_slots.pop(key, None)
        getattr(bridge, "_box_covered_steps", {}).pop(key, None)
        pending = getattr(bridge, "_pending_refusals", None)
        if pending:
            pending.pop(key, None)
        clear = getattr(bridge, "_clear_absolute_refusal_strikes", None)
        if clear is not None:
            clear(key)
        for name in ("_pending_genesis_anchor_rows", "_pending_anchor_reset_slots"):
            table = getattr(coord, name, None)
            if table:
                table.pop((ri, eid), None)
        self.totals["generation_clears"] = self.totals.get("generation_clears", 0) + 1

    # ------------------------------------------------------------------ poll
    def poll(self, step):
        from mesh.runtime.fold_cadence import token_restart_due, fleet_clock
        from mesh.runtime.active_assignment import physical_owner
        from mesh.runtime.async_expert_state import ExpertStateArtifact
        self.step = int(step)
        # Resolve a failed durability/install attempt using its original
        # bytes before taking another snapshot or admitting more evidence.
        for (key, epoch, revision), frame in tuple(self.pending_writes.items()):
            if getattr(self.controller, "_key_quarantined", lambda _key: False)(key):
                continue  # retain durable obligation; activation/reassignment resolves it
            getattr(self.controller, "_key_wait", lambda *_args: None)(key, "restart_durable_write")
            try:
                artifact = ExpertStateArtifact.from_bytes(frame)
                records = artifact.manifest.fleet_fold_clock["restart_drains"]
                self._persist(key, records.get(str(key.expert_id), records.get(key.expert_id)), artifact)
            except WriteDeferred:
                continue   # identical bytes stay in pending_writes; next poll retries
        try:
            self._account_late_rows()
        except WriteDeferred:
            pass  # late-row journal write deferred; poll must not kill the trainer
        keys = {k for k, _ in self.controller.evidence_inbox.available()}
        keys.update(self.keys_with_records)
        for key in sorted(keys):
            if getattr(self.controller, "_key_quarantined", lambda _key: False)(key):
                continue
            getattr(self.controller, "_key_wait", lambda *_args: None)(key, "restart_drain_commit")
            try:
                self._poll_key(key, token_restart_due, fleet_clock, physical_owner)
            except WriteDeferred:
                continue   # the in-flight fold publication lands first; the drain slips one poll

    def _poll_key(self, key, token_restart_due, fleet_clock, physical_owner):
        if True:
            ri, eid, rt = self.bridge._runtime_for(key)
            owner = physical_owner(eid, self.bridge.world_size, layer_index=key.layer_index) == self.bridge.composer_id
            r = self.record(key)
            if owner and key in self.pending_commits:
                self._commit(key, r)
                return
            if owner and r is not None and r["phase"] == "COLLECT" and (key, r["epoch"]) not in self.announced:
                self._resume(key, r)
                r = self.record(key)
            if owner and (r is None or r["phase"] == "RESEEDED") and token_restart_due(rt, eid) and self._pending(key):
                self._begin(key)
                r = self.record(key)
            if r is None or r["phase"] == "RESEEDED":
                if r is None:
                    self.keys_with_records.discard(key)
                return
            if r["phase"] == "COLLECT":
                self._capture_final(key, r)
                if owner:
                    r = self._collect(key, r)
                    tokens = fleet_clock(rt).tokens
                    if RestartDrain(r, None).ready(tokens) and (tokens >= r["deadline"] or (
                            self._finals_present(key, r) and self._anchors_resolvable(key, r))):
                        self._commit(key, r)
            elif owner:
                self._finish(key, r)

    def resolve_promotion(self, key):
        """Promotion resolves a recorded drain BEFORE the bridge clears the
        old epoch's ledgers. A COMMITTED record is already a durable commit
        (publication + ledger + marker): the promotion keyframe is the
        reseed every consumer installs, and the adopter writes the RESEEDED
        marker on its first poll after the cut (no publication may be minted
        between the staged targets and the cut-bound keyframe). A COLLECT
        record is resumed by the new owner from the record."""
        r = self.record(key)
        if r is None or r["phase"] == "RESEEDED":
            return True
        if r["phase"] == "COLLECT":
            self.resuming.add((key, r["epoch"]))
        return True

    def receive_retiring(self, artifact):
        """Classify a delivery against the key's terminal records: a late row
        for the current retiring epoch is held un-ACKed until its terminal
        disposition is durable; a row for an older, closed epoch is inert."""
        m = artifact.manifest
        current = self.record(m.key)
        if m.idempotency_key in self.terminal_acks:
            return "duplicate"
        if current is not None and current["phase"] == "COLLECT" and (
                m.retiring_epoch == current["epoch"] or m.retiring_epoch < 0):
            return "intake"   # the open collection: ordinary inbox intake, the poll admits it
        if current is not None and current["phase"] != "COLLECT":
            end = int(current.get("retiring_end") or current["commit_version"])
            if m.retiring_epoch == current["epoch"] or (m.retiring_epoch < 0 and current["epoch"] <= m.base_version < end):
                if all(ident in current["dispositions"] for ident, *_ in row_captures(current["epoch"], m)):
                    return "duplicate"
                self.late_rows[m.idempotency_key] = (artifact, current["epoch"])
                return "draining"
        for epoch, summary in reversed(list(self.terminals.get(m.key, {}).items())):
            if current is not None and epoch == current["epoch"] and current["phase"] != "RESEEDED":
                continue
            end = int(summary["retiring_end"] or summary["commit_version"] or 0)
            if m.retiring_epoch == epoch or (m.retiring_epoch < 0 and epoch <= m.base_version < end):
                if all(ident in summary["identities"] for ident, *_ in row_captures(epoch, m)):
                    return "duplicate"
                self.late_rows[m.idempotency_key] = (artifact, epoch)
                return "draining"
        return None

    def _account_late_rows(self):
        """Every late delivery gets a terminal disposition; one durable write
        per key per poll while its record is still non-terminal in the clock,
        otherwise into the owner's compact terminal summary (telemetry line +
        totals; the terminal record itself is bounded-retention, I3)."""
        by_key = {}
        for ident, (a, epoch) in self.late_rows.items():
            by_key.setdefault((a.manifest.key, epoch), []).append((ident, a))
        for (key, epoch), rows in by_key.items():
            rt = self.bridge._runtime_for(key)[2]
            current = self.record(key)
            durable = current is not None and current["epoch"] == epoch and current["phase"] == "COMMITTED"
            target = copy.deepcopy(current) if durable else None
            summary = self.terminals.get(key, {}).get(epoch)
            for ident, a in rows:
                m = a.manifest
                norm = self._row_norm(rt, a)
                for token, c, seq, mass, stamp in row_captures(epoch, m):
                    disposition = dict(epoch=epoch, composer=c, sequence=seq, assignments=mass, norm=norm,
                        final=m.retiring_epoch == epoch, capture_tokens=m.fleet_capture_tokens,
                        status="ABANDONED", reason="arrived_after_commit",
                        **({} if stamp is None else dict(capture=stamp)))
                    if target is not None:
                        target["dispositions"].setdefault(token, disposition)
                    elif summary is not None and token not in summary["identities"]:
                        summary["identities"].add(token)
                        summary["late"].append(disposition)
                        self.totals["abandoned_rows"] += 1
                        self.totals["abandoned_assignments"] += int(mass)
                        self.totals["abandoned_norm"] += float(norm)
                        self.totals["late_rows_after_terminal"] += 1
                        print("relora_restart_drain_late=" + json.dumps(dict(key=key.wire_key, **disposition),
                                                                        sort_keys=True), flush=True)
                self.terminal_acks[ident] = True
                self.late_rows.pop(ident, None)
            if target is not None:
                target["revision"] += 1
                self._persist(key, target)
            self._cap(self.terminal_acks, TERMINAL_ACK_CAP)
