"""Runtime-switchable wave-save cadence (``SaveSchedule``).

The trainer's save cadence used to be fixed for the life of a process by
``MESH_SAVE_EVERY``.  Raising it (1536 -> 3072 once a generation has
proven itself) meant a fleet-wide restart.  This module lets an operator
START a generation at one cadence and change it later by dropping a
file, without touching the running processes.

File contract
-------------
Path: ``MESH_SAVE_SCHEDULE_FILE`` if set, else
``<checkpoint dir>/save_schedule.json`` (the checkpoint dir is the
trainer's ``--output-dir`` -- where ``stepckpt_r*_*.pt`` waves land).
The path is resolved ONCE at construction.

::

    {
      "schema": 1,
      "entries": [
        {"effective_from_step": 4608, "save_every": 3072, "note": "why"}
      ]
    }

* ``effective_from_step`` (S): positive multiple of 512.
* ``save_every`` (N): 0 (saves OFF from S) or a positive multiple of 512.
* entries are sorted by S on read; duplicate S values are invalid.
* an INVALID file (bad JSON, bad schema, bad values) is IGNORED as a
  whole -- never partially applied, never a crash -- with one loud
  ``save_schedule_INVALID`` line per distinct file version.

Decision rule (a PURE function of ``(step, accepted entries, default)``)
-------------------------------------------------------------------------
``save_every_at(step)`` = N of the last entry with S <= step, else the
launch default (``MESH_SAVE_EVERY``).  ``is_save_step(step)`` =
``N > 0 and step % N == 0``.  ``next_save_step(step)`` walks the piecewise
cadence forward and returns the smallest save step strictly after
``step``.  Because every rank on every owner evaluates the same function
over the same accepted entries, all owners agree on every save boundary
once they have all read the file.

Learners / adoption contract
----------------------------
Owners with ``MESH_FLEET_CHECKPOINT=1`` remain capable when the automatic
cadence is zero. They can accept a later explicit request or cadence file.
Default-zero learners without that capability never read the file or save.
In-place promotion/demotion calls ``set_role``; role and cadence are separate.
Legacy callers without an explicit capability retain default-positive owner
and default-zero learner behavior. Under wall-clock checkpointing only the
root owner's schedule requests a wave; other owners capture at their current
safe completed steps after receiving that wave, independent of raw-step skew.

FLEET-INCOHERENCE HAZARD (read before dropping a file)
------------------------------------------------------
Every owner polls the file independently, once per step.  Owners are
skewed by up to the step-skew governor bound (~150 steps), and a file can
land on different boxes at different wall-clock times.  The decision rule
is pure in (step, entries), so the ONLY way owners disagree is when they
hold DIFFERENT accepted entry sets while evaluating the SAME step.  That
happens exactly when an entry is accepted "late": its S is <= the step at
which a box first reads it.  Box A (read at step S-10) and box B (read at
step S+40) then disagree on every boundary between S and B's read step --
A saves at a step where B does not, the fleet commit barrier waits on a
prepare that never comes, and the wave is skipped or times out.

Rule: always choose S comfortably ahead of the FASTEST owner's step
(``ops/20260827/set_save_cadence.sh`` uses max step + 1536, rounded up to
512, never below max step + 1024) and confirm every owner logged
``save_schedule_changed`` with the same entries BEFORE S.  A late accept
is logged as ``save_schedule_late_accept``; the canary should page on it.
The same hazard applies to a rewrite that DROPS or ALTERS an entry whose
S is already in the past (``save_schedule_retroactive_change``): the
file is the whole truth, so such an edit changes the current cadence
immediately on the box that reads it.  Removing the file does NOT revert
anything: accepted entries are sticky for the process lifetime
(``save_schedule_file_missing``), because a revert is itself a late
accept.  To go back to the launch cadence, write a NEW entry with a
future S and ``save_every`` equal to the launch default.

What the per-step ``save_every=<N>`` telemetry field is for: the canary
compares it across owners at the same step; a disagreement is the
incoherence above, caught before the next save boundary.

Poll cadence and the filesystem (``MESH_SAVE_SCHEDULE_POLL_EVERY``)
--------------------------------------------------------------------
The rank-0 ``stat`` is a SYNCHRONOUS filesystem call inside the step
loop; while it runs the other ranks sit in the header broadcast.  To
bound that exposure rank 0 stats the file only on its FIRST poll and then
when ``step % poll_every == 0`` (default 16); the header broadcast still
runs EVERY step so the collective sequence is identical on every rank
and the coherence law is untouched (a file landing between polls is
simply seen at the next boundary, at most ``poll_every`` steps later --
the helper's >= 1024-step lead dwarfs it, and ``plan_targets`` asserts
``S - max_step > poll_every``).  The file MUST live on LOCAL disk
(``<output-dir>/save_schedule.json``, the checkpoint directory): never
point ``MESH_SAVE_SCHEDULE_FILE`` at a network mount -- a hung NFS/FUSE
lookup would hold every rank of the box until the process-group timeout.

INTRA-BOX COHERENCE (structural, ``sync_across_ranks``)
--------------------------------------------------------
Within one box the ranks must never disagree: a file landing between two
ranks' polls of the same step would desynchronize the save collectives
(NCCL wedge).  So only RANK 0 reads the file; every step all ranks join
one small broadcast of ``[version, changed]`` from rank 0 (``version``
increments each time rank 0 accepts a change; 0 = default only).  When
``changed`` is set a second broadcast carries the accepted entries as a
fixed-size int64 tensor ``[n, S1, N1, S2, N2, ...]`` padded to
``MAX_ENTRIES`` and every other rank installs exactly those entries
(``install_entries``, no file parsing).  The second broadcast is entered
on the broadcast flag itself, so participation is uniform by
construction, never by timing.  World size 1 (or
``MESH_SAVE_SCHEDULE_BROADCAST=0``) falls back to every rank polling its
own file.
"""
from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable, Mapping, Sequence

SCHEMA_VERSION = 1
STEP_ALIGN = 512
MAX_ENTRIES = 32
# Values above this cannot ride the int64 broadcast (Review r1 #5: a
# parser-valid huge N raised on rank 0 AFTER the header broadcast while the
# other ranks waited in the payload broadcast). Absurd as steps anyway.
MAX_STEP_VALUE = 1 << 40
# File caps (Review r2 #3): a ~20 KB deeply nested document made json.loads
# raise RecursionError on rank 0 BEFORE the header broadcast. The file is
# refused above this size and above this nesting depth without parsing.
MAX_FILE_BYTES = 64 * 1024
MAX_JSON_DEPTH = 8
# Rank 0 keeps re-broadcasting the payload while any rank is behind
# (install failed), bounded; then it alarms and stops.
MAX_REBROADCAST_ATTEMPTS = 8
DEFAULT_FILENAME = "save_schedule.json"
ENV_SAVE_EVERY = "MESH_SAVE_EVERY"
ENV_SCHEDULE_FILE = "MESH_SAVE_SCHEDULE_FILE"
ENV_BROADCAST = "MESH_SAVE_SCHEDULE_BROADCAST"
ENV_POLL_EVERY = "MESH_SAVE_SCHEDULE_POLL_EVERY"
DEFAULT_POLL_EVERY = 16
DOC_HEX_LEN = 16  # sha256 of the file bytes, first 16 hex = 64 bits
# Wire shapes of the two broadcasts (int64 elements).
HEADER_LEN = 2  # [version, flag]
FLAG_NONE = 0  # no payload this step
FLAG_PAYLOAD = 1  # payload follows (accepted change or re-broadcast)
FLAG_ROLLBACK = 2  # payload follows and is a ROLLBACK to the pre-change set
# [n, doc_present, doc_hi32, doc_lo32, S1, N1, ..., padding]
PAYLOAD_LEN = 4 + 2 * MAX_ENTRIES


def document_digest(data: bytes) -> str:
    """The ``doc=`` identity of a schedule file: sha256 of its BYTES."""
    return hashlib.sha256(data).hexdigest()[:DOC_HEX_LEN]


class ScheduleError(ValueError):
    """The schedule file is malformed; the whole file is ignored."""


@dataclass(frozen=True, order=True)
class ScheduleEntry:
    effective_from_step: int
    save_every: int
    note: str = ""

    def pair(self) -> list[int]:
        return [int(self.effective_from_step), int(self.save_every)]


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def validate_save_every(value: object) -> int:
    """0 (off) or a positive multiple of ``STEP_ALIGN``; else ScheduleError."""
    if not _is_int(value):
        raise ScheduleError(f"save_every must be an integer, got {value!r}")
    n = int(value)
    if n < 0 or (n and n % STEP_ALIGN):
        raise ScheduleError(
            f"save_every must be 0 or a positive multiple of {STEP_ALIGN}, "
            f"got {n}"
        )
    if n > MAX_STEP_VALUE:
        raise ScheduleError(f"save_every {n} exceeds the cap {MAX_STEP_VALUE}")
    return n


def validate_effective_from_step(value: object) -> int:
    """A positive multiple of ``STEP_ALIGN``; else ScheduleError."""
    if not _is_int(value):
        raise ScheduleError(
            f"effective_from_step must be an integer, got {value!r}"
        )
    s = int(value)
    if s <= 0 or s % STEP_ALIGN:
        raise ScheduleError(
            f"effective_from_step must be a positive multiple of "
            f"{STEP_ALIGN}, got {s}"
        )
    if s > MAX_STEP_VALUE:
        raise ScheduleError(
            f"effective_from_step {s} exceeds the cap {MAX_STEP_VALUE}"
        )
    return s


def parse_schedule_document(document: object) -> tuple[ScheduleEntry, ...]:
    """Validate a decoded schedule document; return entries sorted by S."""
    if not isinstance(document, Mapping):
        raise ScheduleError("schedule document must be a JSON object")
    schema = document.get("schema")
    if not _is_int(schema) or int(schema) != SCHEMA_VERSION:
        raise ScheduleError(
            f"schema must be {SCHEMA_VERSION}, got {schema!r}"
        )
    raw_entries = document.get("entries")
    if not isinstance(raw_entries, list):
        raise ScheduleError("entries must be a JSON array")
    if len(raw_entries) > MAX_ENTRIES:
        raise ScheduleError(
            f"too many entries ({len(raw_entries)} > {MAX_ENTRIES})"
        )
    entries: list[ScheduleEntry] = []
    seen: set[int] = set()
    for index, raw in enumerate(raw_entries):
        if not isinstance(raw, Mapping):
            raise ScheduleError(f"entry {index} must be a JSON object")
        unknown = set(raw) - {"effective_from_step", "save_every", "note"}
        if unknown:
            raise ScheduleError(
                f"entry {index} has unknown keys {sorted(unknown)}"
            )
        s = validate_effective_from_step(raw.get("effective_from_step"))
        n = validate_save_every(raw.get("save_every"))
        note = raw.get("note", "")
        if not isinstance(note, str):
            raise ScheduleError(f"entry {index} note must be a string")
        if s in seen:
            raise ScheduleError(f"duplicate effective_from_step {s}")
        seen.add(s)
        entries.append(ScheduleEntry(s, n, note))
    entries.sort()
    return tuple(entries)


def check_json_depth(data: bytes | str, limit: int = MAX_JSON_DEPTH) -> None:
    """Refuse nesting deeper than ``limit`` WITHOUT parsing (linear scan,
    string-literal aware), so ``json.loads`` can never hit RecursionError."""
    if isinstance(data, str):
        data = data.encode("utf-8", "replace")
    depth = 0
    in_string = False
    escaped = False
    for byte in data:
        if in_string:
            if escaped:
                escaped = False
            elif byte == 0x5C:  # backslash
                escaped = True
            elif byte == 0x22:  # quote
                in_string = False
            continue
        if byte == 0x22:
            in_string = True
        elif byte in (0x5B, 0x7B):  # [ {
            depth += 1
            if depth > int(limit):
                raise ScheduleError(f"JSON nesting deeper than {int(limit)}")
        elif byte in (0x5D, 0x7D):  # ] }
            depth = max(0, depth - 1)


def parse_schedule_text(text: str | bytes) -> tuple[ScheduleEntry, ...]:
    if len(text) > MAX_FILE_BYTES:
        raise ScheduleError(
            f"file too large ({len(text)} bytes > {MAX_FILE_BYTES})"
        )
    check_json_depth(text)
    try:
        document = json.loads(text)
    except (TypeError, ValueError, RecursionError) as exc:
        raise ScheduleError(f"not valid JSON: {exc}") from exc
    return parse_schedule_document(document)


def render_schedule(entries: Iterable[ScheduleEntry | Mapping]) -> str:
    """Canonical file text for ``entries`` (what the ops helper writes)."""
    normalized = []
    for entry in entries:
        if isinstance(entry, ScheduleEntry):
            item = {
                "effective_from_step": int(entry.effective_from_step),
                "save_every": int(entry.save_every),
            }
            if entry.note:
                item["note"] = str(entry.note)
        else:
            item = {
                "effective_from_step": int(entry["effective_from_step"]),
                "save_every": int(entry["save_every"]),
            }
            if entry.get("note"):
                item["note"] = str(entry["note"])
        normalized.append(item)
    normalized.sort(key=lambda item: item["effective_from_step"])
    document = {"schema": SCHEMA_VERSION, "entries": normalized}
    # Re-validate what we are about to write: the helper must never emit
    # a file the trainer would reject.
    parse_schedule_document(document)
    return json.dumps(document, indent=2, sort_keys=True) + "\n"


# --------------------------------------------------------------------------
# Pure decision functions.  ``entries`` MUST be sorted by S (as produced by
# parse_schedule_document); ``default`` is the launch cadence.
# --------------------------------------------------------------------------


def save_every_at(
    step: int, entries: Sequence[ScheduleEntry], default: int, *, enabled: bool | None = None
) -> int:
    if enabled is False or (int(default) <= 0 and enabled is not True):
        return 0
    n = int(default)
    for entry in entries:
        if entry.effective_from_step <= int(step):
            n = int(entry.save_every)
        else:
            break
    return n


def is_save_step(
    step: int, entries: Sequence[ScheduleEntry], default: int, *, enabled: bool | None = None
) -> bool:
    n = save_every_at(step, entries, default, enabled=enabled)
    return n > 0 and int(step) % n == 0


def next_save_step(
    step: int, entries: Sequence[ScheduleEntry], default: int, *, enabled: bool | None = None
) -> int | None:
    """Smallest save step strictly greater than ``step`` (None if never)."""
    if enabled is False or (int(default) <= 0 and enabled is not True):
        return None
    s = int(step) + 1
    while True:
        n = save_every_at(s, entries, default, enabled=enabled)
        boundary = None
        for entry in entries:
            if entry.effective_from_step > s:
                boundary = int(entry.effective_from_step)
                break
        if n > 0:
            candidate = -(-s // n) * n
            if boundary is None or candidate < boundary:
                return candidate
        if boundary is None:
            return None
        s = boundary


def is_lead_step(
    step: int, lead: int, entries: Sequence[ScheduleEntry], default: int, *, enabled: bool | None = None
) -> bool:
    """True when ``step`` is exactly ``lead`` steps before the next save.

    Mirrors the historical ``step % N == max(1, N - lead)`` residue test:
    a lead of at least the period collapses to ``N - 1`` (one step after
    the previous save), a lead below 1 never fires.
    """
    if int(lead) < 1:
        return False
    target = next_save_step(step, entries, default, enabled=enabled)
    if target is None:
        return False
    period = save_every_at(target, entries, default, enabled=enabled)
    effective = max(1, min(int(lead), period - 1))
    return int(step) == target - effective


def _default_log(line: str) -> None:
    print(line, flush=True)


class SaveSchedule:
    """Per-process view of the save cadence with file polling.

    Construct once (``from_env``), call ``poll(step)`` at the SAME point of
    the step loop on every rank BEFORE any save decision for that step,
    then answer decisions through ``is_save_step`` / ``next_save_step`` /
    ``is_lead_step`` / ``save_every_at``.  ``poll`` never raises.
    """

    def __init__(
        self,
        default_save_every: int,
        schedule_file: str | os.PathLike | None,
        *,
        rank: int | None = None,
        log: Callable[[str], None] = _default_log,
        poll_every: int = DEFAULT_POLL_EVERY,
        enabled: bool | None = None,
    ) -> None:
        self._default = max(0, int(default_save_every))
        self._enabled = enabled
        self._file = Path(schedule_file) if schedule_file else None
        self._rank = rank
        self._log = log
        # Stat cadence: first poll always, then every ``poll_every`` steps
        # (module docstring, "Poll cadence"). 1 = every step (legacy).
        self._poll_every = max(1, int(poll_every))
        self._first_poll_done = False
        self._entries: tuple[ScheduleEntry, ...] = ()
        # Increments on every accepted change (rank 0's poll) or install
        # (broadcast receivers); 0 = launch default only.
        self._version = 0
        # sha256[:16] of the accepted file bytes ("" = default only): the
        # ops helper binds acknowledgements to exactly the document it wrote.
        self._doc = ""
        self._skew_logged_version: int | None = None
        self._signature: tuple[int, int, int] | None = None
        self._invalid_signature: tuple[int, int, int] | None = None
        self._last_poll_step: int | None = None
        self._seen_file = False
        self._missing_logged = False
        self._polls = 0
        self._log_failures = 0
        self._poll_failures_logged: set[str] = set()
        # Rank-0 re-broadcast state (Review r2 #1): while a payload's SUM
        # says fewer than world ranks installed, the payload is re-sent on
        # subsequent steps (bounded), then an alarm is raised and it stops.
        self._rebroadcast_pending = False
        self._rebroadcast_attempts = 0
        self._rebroadcast_exhausted = False
        # Coherent exhaustion (Review r3 #1): the accepted set BEFORE the
        # latest change, restored on every rank when a rank never installs.
        self._previous_state: tuple[tuple[ScheduleEntry, ...], int, str] = ((), 0, "")
        self._rollback_pending = False  # exhaustion seen; revert next step
        self._rollback_send = False  # this step's payload is the rollback
        self._rolled_back_from = 0
        # Persistent device buffers for the collectives (Review r3 #3).
        self._buffers: dict | None = None
        self._buffers_key: str | None = None
        if not self.enabled:
            # Adoption contract (module docstring): a default-0 process is
            # a learner for its whole life; the file is never read.
            self._safe_log(
                "save_schedule_ignored"
                + ("" if rank is None else f" rank={int(rank)}")
                + f" reason=default_save_every=0 file={self._file} "
                "(learner: schedule file is never read; owner cadence "
                "arrives only through a relaunch with MESH_SAVE_EVERY>0)"
            )

    @classmethod
    def from_env(
        cls,
        checkpoint_dir: str | os.PathLike,
        *,
        env: Mapping[str, str] | None = None,
        rank: int | None = None,
        log: Callable[[str], None] = _default_log,
    ) -> "SaveSchedule":
        env = os.environ if env is None else env
        try:
            default = int(str(env.get(ENV_SAVE_EVERY, "0")).strip() or 0)
        except ValueError:
            default = 0
        override = str(env.get(ENV_SCHEDULE_FILE, "") or "").strip()
        path = Path(override) if override else Path(checkpoint_dir) / DEFAULT_FILENAME
        try:
            poll_every = int(
                str(env.get(ENV_POLL_EVERY, DEFAULT_POLL_EVERY)).strip()
                or DEFAULT_POLL_EVERY
            )
        except ValueError:
            poll_every = DEFAULT_POLL_EVERY
        capability = True if str(env.get('MESH_FLEET_CHECKPOINT', '0')) == '1' else None
        return cls(default, path, rank=rank, log=log, poll_every=poll_every, enabled=capability)

    # -- static properties -------------------------------------------------

    @property
    def default_save_every(self) -> int:
        return self._default

    @property
    def enabled(self) -> bool:
        """Owner capability is independent of the automatic save cadence."""
        return self._default > 0 if self._enabled is None else bool(self._enabled)

    def set_role(self, *, is_owner: bool) -> None:
        """Promotion/demotion changes capability without inventing a cadence."""
        self._enabled = bool(is_owner)

    @property
    def schedule_file(self) -> Path | None:
        return self._file

    @property
    def poll_every(self) -> int:
        return self._poll_every

    @property
    def entries(self) -> tuple[ScheduleEntry, ...]:
        return self._entries

    @property
    def version(self) -> int:
        return self._version

    @property
    def doc(self) -> str:
        return self._doc

    def install_entries(
        self,
        entries: Iterable[ScheduleEntry],
        version: int,
        *,
        step: int | None = None,
        doc: str = "",
        rollback: bool = False,
    ) -> None:
        """Adopt ``entries`` verbatim at ``version`` (broadcast receivers).

        Bypasses the file entirely; the decision functions stay pure over
        whatever is installed.  Entries are re-validated structurally so a
        corrupt payload can never install an unaligned cadence.  ``doc`` is
        rank 0's document digest, echoed on the installed line;
        ``rollback`` marks a revert to the pre-change set.
        """
        accepted = parse_schedule_document(
            {
                "schema": SCHEMA_VERSION,
                "entries": [
                    {
                        "effective_from_step": int(e.effective_from_step),
                        "save_every": int(e.save_every),
                        "note": str(e.note or ""),
                    }
                    for e in entries
                ],
            }
        )
        self._entries = accepted
        self._version = int(version)
        self._doc = str(doc or "")
        tag = self._tag(step) if step is not None else (
            "" if self._rank is None else f"rank={int(self._rank)}"
        )
        # Logging can never fail the install (a BrokenPipeError from the
        # flushed log used to unwind the rank past the ack collective).
        self._safe_log(
            f"save_schedule_installed {tag} version={self._version} "
            f"doc={self._doc or '-'} entries={self.describe()} "
            f"default={self._default}"
            + (
                f" save_every_now={self.save_every_at(step)} "
                f"next_save={self.next_save_step(step)}"
                if step is not None
                else ""
            )
            + (" rollback=1" if rollback else "")
        )

    def adopt_version(self, version: int) -> None:
        """Take rank 0's version number for a payload whose entries/doc this
        rank already holds (a re-broadcast, or a rollback to the set it
        never left).  Pure attribute store: cannot raise."""
        self._version = int(version)

    def describe(self) -> str:
        """Compact ``[[S,N],...]`` rendering used in log lines."""
        return json.dumps(
            [entry.pair() for entry in self._entries], separators=(",", ":")
        )

    # -- pure decisions ----------------------------------------------------

    def save_every_at(self, step: int) -> int:
        return save_every_at(step, self._entries, self._default, enabled=self.enabled)

    def is_save_step(self, step: int) -> bool:
        return is_save_step(step, self._entries, self._default, enabled=self.enabled)

    def next_save_step(self, step: int) -> int | None:
        return next_save_step(step, self._entries, self._default, enabled=self.enabled)

    def is_lead_step(self, step: int, lead: int) -> bool:
        return is_lead_step(step, lead, self._entries, self._default, enabled=self.enabled)

    # -- polling -----------------------------------------------------------

    def _tag(self, step: int) -> str:
        rank = "" if self._rank is None else f" rank={int(self._rank)}"
        return f"step={int(step)}{rank}"

    def _safe_log(self, line: str) -> None:
        """Log without ever raising (stdout may be a broken pipe)."""
        try:
            self._log(line)
        except (KeyboardInterrupt, SystemExit):
            raise
        except BaseException:  # noqa: BLE001 - telemetry must never unwind a rank
            self._log_failures += 1

    def _read_bounded(self) -> bytes:
        """Read at most MAX_FILE_BYTES + 1 bytes (size-capped before parse)."""
        with open(self._file, "rb") as handle:
            return handle.read(MAX_FILE_BYTES + 1)

    def poll(self, step: int) -> bool:
        """Re-read the file if it changed; True when entries were replaced.

        Stats the file on the first call and then only when
        ``step % poll_every == 0`` (never twice for one step); the file is
        only read when its (mtime_ns, size, inode) signature differs from
        the last accepted or last rejected version, and only up to
        ``MAX_FILE_BYTES`` / ``MAX_JSON_DEPTH``.  Learners (default 0)
        never touch the file.  Prefer ``safe_poll`` on the training thread.
        """
        step = int(step)
        if not self.enabled or self._file is None:
            return False
        if self._last_poll_step == step:
            return False
        if self._first_poll_done and step % self._poll_every != 0:
            return False
        self._first_poll_done = True
        self._last_poll_step = step
        self._polls += 1
        try:
            stat = os.stat(self._file)
        except FileNotFoundError:
            if self._seen_file and not self._missing_logged:
                self._missing_logged = True
                self._safe_log(
                    f"save_schedule_file_missing {self._tag(step)} "
                    f"file={self._file} entries={self.describe()} "
                    "(accepted entries stay in force)"
                )
            return False
        except OSError as exc:
            self._safe_log(
                f"save_schedule_stat_FAILED {self._tag(step)} "
                f"file={self._file} error={type(exc).__name__}: {exc}"
            )
            return False
        signature = (int(stat.st_mtime_ns), int(stat.st_size), int(stat.st_ino))
        if signature == self._signature or signature == self._invalid_signature:
            return False
        try:
            if int(stat.st_size) > MAX_FILE_BYTES:
                raise ScheduleError(
                    f"file too large ({int(stat.st_size)} bytes > {MAX_FILE_BYTES})"
                )
            text = self._read_bounded()
            entries = parse_schedule_text(text)
        except ScheduleError as exc:
            self._invalid_signature = signature
            self._safe_log(
                f"save_schedule_INVALID {self._tag(step)} file={self._file} "
                f"reason={exc} (file ignored; entries={self.describe()})"
            )
            return False
        except OSError as exc:
            # Transient (e.g. replaced between stat and read): retry next poll.
            self._safe_log(
                f"save_schedule_read_FAILED {self._tag(step)} "
                f"file={self._file} error={type(exc).__name__}: {exc}"
            )
            return False
        self._seen_file = True
        self._missing_logged = False
        self._invalid_signature = None
        initial = self._signature is None
        previous = self._entries
        self._signature = signature
        if entries == previous:
            return False
        # Remembered for a coherent rollback if this change never installs
        # on some rank (Review r3 #1).
        self._previous_state = (previous, self._version, self._doc)
        self._entries = entries
        self._version += 1
        self._doc = document_digest(text)
        self._safe_log(
            f"save_schedule_changed {self._tag(step)} version={self._version} "
            f"doc={self._doc} entries={self.describe()} default={self._default} "
            f"save_every_now={self.save_every_at(step)} "
            f"next_save={self.next_save_step(step)} file={self._file}"
        )
        previous_by_step = {e.effective_from_step: e for e in previous}
        for entry in entries:
            old = previous_by_step.get(entry.effective_from_step)
            if old is not None and old.save_every == entry.save_every:
                continue
            if entry.effective_from_step <= step:
                self._safe_log(
                    f"save_schedule_late_accept {self._tag(step)} "
                    f"entry={json.dumps(entry.pair(), separators=(',', ':'))} "
                    f"initial={1 if initial else 0}"
                )
        current_by_step = {e.effective_from_step: e for e in entries}
        for old in previous:
            if old.effective_from_step <= step and (
                old.effective_from_step not in current_by_step
            ):
                self._safe_log(
                    f"save_schedule_retroactive_change {self._tag(step)} "
                    f"dropped={json.dumps(old.pair(), separators=(',', ':'))}"
                )
        return True

    def safe_poll(self, step: int) -> bool:
        """``poll`` that can NEVER unwind the caller (Review r2 #3).

        Rank 0 runs this BEFORE the header broadcast; an exception here
        would leave ranks 1..n waiting in that collective until the group
        timeout.  Any BaseException other than KeyboardInterrupt/SystemExit
        is treated as "unchanged": the pre-call state (entries, version,
        doc, signature) is restored and one loud line is logged per
        distinct error.
        """
        snapshot = (
            self._entries,
            self._version,
            self._doc,
            self._signature,
            self._invalid_signature,
        )
        try:
            return bool(self.poll(step))
        except (KeyboardInterrupt, SystemExit):
            raise
        except BaseException as exc:  # noqa: BLE001 - see docstring
            (
                self._entries,
                self._version,
                self._doc,
                self._signature,
                self._invalid_signature,
            ) = snapshot
            key = f"{type(exc).__name__}: {str(exc)[:120]}"
            if key not in self._poll_failures_logged:
                if len(self._poll_failures_logged) >= 64:
                    self._poll_failures_logged.clear()
                self._poll_failures_logged.add(key)
                self._safe_log(
                    f"save_schedule_poll_FAILED {self._tag(step)} "
                    f"file={self._file} err={key} (treated as unchanged)"
                )
            return False

    def note_version_skew(self, step: int, seen: int) -> None:
        """Rank 0 announced ``seen`` without a payload while this rank holds
        a different version.  Impossible by construction (every accept is
        followed by a same-step payload); logged once per version so a
        broken invariant is visible, never silent."""
        if self._skew_logged_version == int(seen):
            return
        self._skew_logged_version = int(seen)
        self._safe_log(
            f"save_schedule_version_SKEW {self._tag(step)} held={self._version} "
            f"seen={int(seen)} entries={self.describe()}"
        )

    # -- rank-0 re-broadcast / rollback bookkeeping -------------------------

    def rebroadcast_due(self) -> bool:
        return bool(self._rebroadcast_pending)

    def rollback_pending(self) -> bool:
        return bool(self._rollback_pending)

    def note_ack(self, step: int, acked: int, world_size: int) -> None:
        """Rank 0: record a payload's install count and log the proof line.

        ``acked == world`` clears any pending re-broadcast; fewer arms one
        (bounded by MAX_REBROADCAST_ATTEMPTS).  Exhaustion arms a COHERENT
        ROLLBACK (Review r3 #1): on the next step rank 0 reverts to the
        pre-change set and broadcasts it (FLAG_ROLLBACK) so every rank that
        installed the change reverts too; nothing is re-armed until the
        file changes again.  A rollback payload's own count only reports.
        """
        acked, world_size = int(acked), int(world_size)
        self._safe_log(
            f"save_schedule_broadcast_done step={int(step)} rank=0 "
            f"version={int(self._version)} doc={self._doc or '-'} "
            f"entries={self.describe()} acked={acked}/{world_size}"
            + (" rollback=1" if self._rollback_send else "")
        )
        if self._rollback_send:
            self._rollback_send = False
            self._rebroadcast_pending = False
            self._rebroadcast_attempts = 0
            if acked < world_size:
                self._safe_log(
                    f"save_schedule_rollback_INCOMPLETE step={int(step)} rank=0 "
                    f"version={int(self._version)} acked={acked}/{world_size} "
                    "(a rank could not even re-adopt the previous set; "
                    "relaunch this box)"
                )
            return
        if acked >= world_size:
            self._rebroadcast_pending = False
            self._rebroadcast_attempts = 0
            self._rebroadcast_exhausted = False
            return
        self._rebroadcast_attempts += 1
        if self._rebroadcast_attempts > MAX_REBROADCAST_ATTEMPTS:
            self._rebroadcast_pending = False
            self._rebroadcast_attempts = 0
            self._rebroadcast_exhausted = True
            self._rollback_pending = True
            self._rolled_back_from = int(self._version)
            self._safe_log(
                f"save_schedule_rebroadcast_EXHAUSTED step={int(step)} rank=0 "
                f"version={int(self._version)} doc={self._doc or '-'} "
                f"acked={acked}/{world_size} attempts={MAX_REBROADCAST_ATTEMPTS} "
                "(a rank never installed: rolling the whole box back to the "
                "previous set next step)"
            )
            return
        self._rebroadcast_pending = True
        self._safe_log(
            f"save_schedule_rebroadcast_PENDING step={int(step)} rank=0 "
            f"version={int(self._version)} acked={acked}/{world_size} "
            f"attempt={self._rebroadcast_attempts}/{MAX_REBROADCAST_ATTEMPTS}"
        )

    def _apply_rollback(self, step: int) -> None:
        """Rank 0: revert to the pre-change set (version stays MONOTONIC so a
        later document is always a strictly newer version) and log once."""
        entries, _old_version, doc = self._previous_state
        failed = int(self._rolled_back_from)
        self._entries = entries
        self._doc = doc
        self._version += 1
        self._rollback_pending = False
        self._rollback_send = True
        self._rebroadcast_exhausted = False
        self._safe_log(
            f"save_schedule_ROLLED_BACK step={int(step)} rank=0 "
            f"version={int(self._version)} doc={self._doc or '-'} "
            f"entries={self.describe()} reason=install_failures "
            f"rolled_back_from={failed} default={self._default} "
            f"save_every_now={self.save_every_at(step)} "
            f"next_save={self.next_save_step(step)}"
        )

    # -- device buffers + rank-0 staging (allocated once) --------------------

    def buffers(self, device=None) -> dict:
        """Persistent int64 tensors for the collectives (header, payload,
        ack), allocated ONCE per device (Review r3 #3): the per-step path only
        does copy_/fill_/tolist on them, never an allocation."""
        key = str(device)
        if self._buffers is None or self._buffers_key != key:
            import torch

            self._buffers = {
                "header": torch.zeros(HEADER_LEN, dtype=torch.int64, device=device),
                "payload": torch.zeros(PAYLOAD_LEN, dtype=torch.int64, device=device),
                "ack": torch.zeros(1, dtype=torch.int64, device=device),
                "stage": torch.zeros(PAYLOAD_LEN, dtype=torch.int64),
            }
            self._buffers_key = key
        return self._buffers

    def _snapshot(self) -> tuple:
        return (
            self._entries,
            self._version,
            self._doc,
            self._signature,
            self._invalid_signature,
            self._previous_state,
        )

    def _restore(self, snapshot: tuple) -> None:
        (
            self._entries,
            self._version,
            self._doc,
            self._signature,
            self._invalid_signature,
            self._previous_state,
        ) = snapshot

    def prepare_payload(self, step: int, payload) -> tuple[bool, int]:
        """Rank 0, BEFORE the header broadcast: apply a pending rollback,
        poll, and stage this step's payload INTO ``payload`` (a persistent
        buffer).  Returns ``(changed, flag)`` with ``flag`` one of
        FLAG_NONE / FLAG_PAYLOAD / FLAG_ROLLBACK.  Never raises (KI/SE
        aside): a staging failure after an accepted change restores the
        pre-poll state exactly so the next poll re-reads and retries
        (Review r3 #2) -- rank 0 is never left holding an un-broadcast set.
        """
        if self._rollback_pending:
            self._apply_rollback(step)
        snapshot = self._snapshot()
        changed = self.safe_poll(step)
        if changed:
            # A new document supersedes a rollback in flight.
            self._rollback_send = False
            flag = FLAG_PAYLOAD
        elif self._rollback_send:
            flag = FLAG_ROLLBACK
        elif self._rebroadcast_pending:
            flag = FLAG_PAYLOAD
        else:
            return False, FLAG_NONE
        try:
            import torch

            values = encode_entries(self._entries, self._doc)
            stage = self.buffers(payload.device)["stage"]
            stage.copy_(torch.tensor(values, dtype=torch.int64))
            payload.copy_(stage)
        except (KeyboardInterrupt, SystemExit):
            raise
        except BaseException as exc:  # noqa: BLE001 - header must still run
            if changed:
                self._restore(snapshot)
            self._safe_log(
                f"save_schedule_encode_FAILED step={int(step)} rank=0 "
                f"err={type(exc).__name__}: {str(exc)[:120]} "
                + ("(poll rolled back; retried at the next poll)" if changed else "(retried next step)")
            )
            return False, FLAG_NONE
        return changed, flag


# --------------------------------------------------------------------------
# Rank-0-reads, everyone-installs sync (the trainer's loop-top call).
# --------------------------------------------------------------------------


def broadcast_enabled(env: Mapping[str, str] | None = None) -> bool:
    env = os.environ if env is None else env
    return str(env.get(ENV_BROADCAST, "1")).strip() != "0"


def _doc_to_words(doc: str) -> tuple[int, int, int]:
    """16-hex digest -> ``(present, hi32, lo32)``; a separate presence flag
    so the all-zero digest round-trips (Review r2 #6)."""
    doc = (doc or "").strip().lower()
    if not doc:
        return 0, 0, 0
    if len(doc) != DOC_HEX_LEN:
        raise ScheduleError(f"doc digest must be {DOC_HEX_LEN} hex chars")
    value = int(doc, 16)
    return 1, (value >> 32) & 0xFFFFFFFF, value & 0xFFFFFFFF


def _words_to_doc(present: int, hi: int, lo: int) -> str:
    present, hi, lo = int(present), int(hi), int(lo)
    if present not in (0, 1):
        raise ScheduleError("doc presence flag out of range")
    if not (0 <= hi <= 0xFFFFFFFF and 0 <= lo <= 0xFFFFFFFF):
        raise ScheduleError("doc digest words out of range")
    if not present:
        return ""
    return f"{(hi << 32) | lo:0{DOC_HEX_LEN}x}"


def encode_entries(entries: Sequence[ScheduleEntry], doc: str = "") -> list[int]:
    """``[n, doc_present, doc_hi, doc_lo, S1, N1, ..., 0 padding]``."""
    if len(entries) > MAX_ENTRIES:
        raise ScheduleError(f"too many entries to encode ({len(entries)})")
    present, hi, lo = _doc_to_words(doc)
    values = [len(entries), present, hi, lo]
    for entry in entries:
        # Validators cap both at MAX_STEP_VALUE, so int64 always fits.
        values.append(validate_effective_from_step(entry.effective_from_step))
        values.append(validate_save_every(entry.save_every))
    values.extend([0] * (PAYLOAD_LEN - len(values)))
    return values


def decode_entries(
    values: Sequence[int],
) -> tuple[tuple[ScheduleEntry, ...], str]:
    """Inverse of ``encode_entries``: ``(entries, doc)``."""
    if len(values) != PAYLOAD_LEN:
        raise ScheduleError(
            f"payload length {len(values)} != {PAYLOAD_LEN}"
        )
    n = int(values[0])
    if not 0 <= n <= MAX_ENTRIES:
        raise ScheduleError(f"payload entry count {n} out of range")
    doc = _words_to_doc(values[1], values[2], values[3])
    entries = [
        ScheduleEntry(int(values[4 + 2 * i]), int(values[5 + 2 * i]))
        for i in range(n)
    ]
    # Same validation as a file (alignment, cap, duplicates, ordering).
    return (
        parse_schedule_document(
            {
                "schema": SCHEMA_VERSION,
                "entries": [
                    {
                        "effective_from_step": e.effective_from_step,
                        "save_every": e.save_every,
                    }
                    for e in entries
                ],
            }
        ),
        doc,
    )


def sync_across_ranks(
    schedule: SaveSchedule,
    step: int,
    *,
    rank: int,
    world_size: int,
    device=None,
    group=None,
    broadcast: bool = True,
) -> bool:
    """Loop-top schedule sync; returns True when THIS rank's entries changed.

    ``broadcast=False`` or ``world_size <= 1``: every rank polls its own
    file (the pre-broadcast behaviour).  Otherwise rank 0 polls and all
    ranks run ONE int64 broadcast ``[version, changed]``; iff ``changed``
    (a value every rank received, so the decision is uniform) a second
    broadcast carries the entries and non-zero ranks install them.
    Learners (default 0) still take part in the header broadcast so the
    collective count per step is identical on every rank of the box; the
    payload never arrives for them because rank 0 never accepts anything.

    After a payload lands, every rank joins one SUM all-reduce carrying a
    LOCAL STATUS (1 installed / 0 failed) and rank 0 logs
    ``save_schedule_broadcast_done ... acked=<n>/<world>``: the one line
    per box that proves every rank installed this exact document (a
    rank-0 ``changed`` line is printed BEFORE the broadcasts and proves
    nothing about ranks 1..n).  The ops helper requires it.

    COLLECTIVE INVARIANT (Review r2 #1): no rank can skip or double a
    collective on ANY rank-local error path.  Every rank-local operation
    between the collectives (decode, install, logging) is wrapped; a
    failure sets the rank's status to 0, keeps its previous schedule and
    logs ``save_schedule_install_FAILED``, and the rank STILL reaches the
    all-reduce.  Rank 0 stages the payload into a persistent buffer BEFORE
    the header broadcast (``prepare_payload``: a staging failure downgrades
    the header flag to "no payload" and rolls the poll back so it is
    retried) and, while ``acked < world``, re-sends the payload on the
    next steps (bounded by MAX_REBROADCAST_ATTEMPTS); ranks already
    holding the entries/doc adopt the version silently.

    COHERENT EXHAUSTION (Review r3 #1): if a rank never installs, the box
    must not be left half-switched (the installed ranks and the failed
    rank would disagree on ``next_save_step``/``is_lead_step`` and one of
    them would enter the assignment-snapshot broadcast alone at S-6).  On
    exhaustion rank 0 reverts itself to the pre-change set and broadcasts
    it as a FLAG_ROLLBACK payload; every rank that installed the change
    reverts, the failed rank re-adopts the version of the set it never
    left, ``save_schedule_ROLLED_BACK`` is logged once, and nothing is
    re-armed until the file changes again (a new document = a strictly
    newer version).  The box stays coherent on the old cadence and the
    helper reports NOT ACKNOWLEDGED.

    All collective tensors are persistent per-device buffers (Review r3 #3):
    the per-step path is copy_/fill_/tolist only.  What remains OUTSIDE
    the invariant is an ASYMMETRIC failure of a collective call itself (or
    of a buffer op on the same device), which is true of every trainer
    collective and is the process group's timeout to handle.
    """
    if not broadcast or int(world_size) <= 1:
        return schedule.safe_poll(step)
    import torch.distributed as dist

    from mesh.runtime.host_pre_collectives import cpu_controls_enabled, broadcast_fixed_packet
    merged_packet = cpu_controls_enabled(group)
    if merged_packet:
        device = "cpu"
    buffers = schedule.buffers(device)
    header, payload, ack = buffers["header"], buffers["payload"], buffers["ack"]
    previous = int(schedule.version)
    changed = False
    flag = FLAG_NONE
    if int(rank) == 0:
        changed, flag = schedule.prepare_payload(step, payload)
        header[0] = int(schedule.version)
        header[1] = int(flag)
    if merged_packet:
        broadcast_fixed_packet(buffers, group=group)
    else:
        dist.broadcast(header, src=0, group=group)
    version, flag = (int(v) for v in header.tolist())
    if flag == FLAG_NONE:
        if int(rank) != 0 and version != previous:
            schedule.note_version_skew(step, version)
        return changed
    if not merged_packet:
        dist.broadcast(payload, src=0, group=group)
    status = 1
    installed = False
    if int(rank) != 0:
        try:
            entries, doc = decode_entries(payload.tolist())
            if entries == schedule.entries and doc == schedule.doc:
                # Re-broadcast, or a rollback to the set this rank never
                # left: nothing to install, just take the version number.
                schedule.adopt_version(version)
            else:
                schedule.install_entries(
                    entries,
                    version,
                    step=step,
                    doc=doc,
                    rollback=(flag == FLAG_ROLLBACK),
                )
                installed = True
        except (KeyboardInterrupt, SystemExit):
            raise
        except BaseException as exc:  # noqa: BLE001 - reach the all-reduce
            status = 0
            schedule._safe_log(
                f"save_schedule_install_FAILED step={int(step)} rank={int(rank)} "
                f"version={version} held_version={int(schedule.version)} "
                f"err={type(exc).__name__}: {str(exc)[:160]} "
                "(previous schedule kept; rank 0 will re-broadcast)"
            )
    # Install proof: every rank reaches this all-reduce unconditionally;
    # the SUM of statuses is the number of ranks holding this document.
    ack.fill_(status)
    dist.all_reduce(ack, op=dist.ReduceOp.SUM, group=group)
    if int(rank) == 0:
        schedule.note_ack(step, int(ack.item()), int(world_size))
        return changed
    return installed
