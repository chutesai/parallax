"""The sealed trunk-outage policy of a run: ``legacy_trunk_home.outage``.

A run that does not seal the map behaves as the base commit does. A run that seals it selects, for
every learner alike, how a learner lives through an outage of its trunk homes (TRUNK_OUTAGE.md):

``replay_earlier_terms`` (bool)
    A learner that is behind across a home restart installs the committed records of the earlier
    lease term instead of dropping them.
``fetch_budget_pct`` (int, 100..10000) and ``fetch_cooldown_s`` (int, 10..3600)
    Bytes fetched for one fragment since its last install are capped at this percentage of the
    fragment's own size; after a breach the fragment fetches once per cool-down.
``stall_alarm_s`` (int, 30..86400)
    A fragment without a committed record (and without a change of its home's lease term) for this
    long is stalled; all fragments stalled is a trunk outage, an alarm line and a health state.
``unmerged_alarm_s`` (int, 60..86400)
    Records flow but none has accepted an offer of this learner for this long: alarm and health state.
``rebuild_stale_offers_s`` (int, 301..86400)
    Selects the rebuild: an offer still unanswered when its home has returned under a new lease term
    is withdrawn and built again against the current head with a fresh signature. The value was an
    age threshold at first; the returned home refuses every envelope of the older term whatever its
    age, so the value is no longer compared with anything and only its presence counts.
``max_local_steps`` (int, 1..100000)
    Steps a learner trains into a full outage before it pauses. Needs ``stall_alarm_s``.
``relay_loss_wait_s`` (int, 60..86400)
    A learner whose supervisor holds no usable head (every relay unreachable, or the relays back but
    still catching up) holds its training step and asks again for this long before it gives up;
    without it the rank ends after one read budget (RELAY_DEATH.md).
``relay_reuse_staged_exports`` (bool)
    A relay that is started again for the same run does not read its whole native export again when
    every blob of its last complete staging is present with its size (dyn_relay/stage_reuse.py).
``refused_completion_abandon_s`` (int, 0..86400)
    A completion the grant authority has refused with REFUSED_STATE for this long (its range is no
    longer outstanding for this learner: the relays took it back when the learner's session lapsed,
    or for its age) is given up together with its range, and the learner asks for a new grant.
    Without it the learner keeps the completion and every later grant request fails with
    ``original CPU completion remains unresolved`` for good (a hardware run, unpublished engineering notes).
``heads_leader_give_up_s`` (int, 5..3600)
    Relay side. The elected leader of ``services/heads`` whose publication has been refused without one
    success for this long releases its lease and does not campaign for it again for twice that time, so
    that another relay publishes (dyn_relay/runtime.py). Without it such a leader keeps renewing its
    lease and the head goes stale for good (unpublished engineering notes, question 2).
``heads_finish_publication_on_stop`` (bool)
    Relay side. A head publication is two control store commits (the snapshot import, then the head). A
    relay that is stopped cancels the store requests of its service loops; without this key that also
    cuts a publication between its two commits and leaves the row described under ``heads_orphan_import``.
    With it the elected leader's publication is not cancelled by the stop: one that has not imported yet
    still ends at the check before the import, one that has imported commits its head (the resign waits up
    to 5 s for it, as before).
``heads_orphan_import`` (bool)
    Relay side. ``snapshot/current`` can name vectors that only a previous heads leader ever held: it
    committed its import and never published the head that would have delivered them. With this key
    a leader that lacks those bytes, and can show that no head cites them, checks its own import
    against the vectors of the published head instead and commits (mesh/control/heads.py
    ``import_snapshot``). Without it the import is refused with ``previous vectors unavailable`` for
    as long as the bytes are missing, which is for good when that relay's disk does not return.
``heads_journal_resume`` (bool)
    Relay side. The heads leader journals the head it is about to commit (``head-pending.cbor``) and a
    relay that starts again resumes that head from the journal. Two things go wrong after a leader that
    was killed with a journal on its disk, and this key ends both (mesh/control/heads.py):
    (1) the journal does not hold the policy objects of the head's inputs; without the key the resumed
    head is committed and then cannot be signed and delivered (``REFUSED_DIGEST: committed join inputs``
    from the closure check, on every call), the journal is never resolved and that relay refuses every
    publication it leads, for good. With the key the restored inputs read their policy objects from the
    journal's own closure (``_sign_and_publish``).
    (2) a journaled head that was never committed is submitted again however old it is; after an outage
    of all relays longer than the staleness bound it is stale at birth, every acceptor refuses it
    (``HEAD_STALE``), and the blackout re-entry record that names the head before it can never be
    completed: every relay refuses with ``blackout-reentry does not match current durable head`` until
    another record is issued. With the key such a head is dropped (``HEAD_JOURNAL_STALE_DROPPED``) and a
    new head is built for the same sequence number (``publish``).
``no_progress_exit_s`` (int, 60..86400)
    A training process whose data stream has started and that has completed no training step for
    this long prints ``LEARNER_NO_PROGRESS_EXIT`` and exits non-zero, so that its supervisor ends and
    its keeper starts it again. It counts every cause alike (a hold for lost relays included: seal a
    value above ``relay_loss_wait_s``). Without it nothing ends a process that is alive and stalled
    before the supervisor's ``timing.T_rank``.
``generation_from_records`` (bool)
    A learner takes each fragment's offer generation from the homes' signed records: a record that
    names an offer of this learner's own identity and incarnation at a generation the process does not
    know (it was restored from a local checkpoint written before it moved to that generation), or that
    refuses its offer of the generation it holds as ``stale_generation``, moves the learner past that
    generation. A fragment whose last three offers the records refused is counted in the learner's
    health, which then says ``offers_refused`` instead of ``ok``. Without it a learner restored from a
    checkpoint older than a change of its homes' lease term has every offer refused for good while its
    health says ``ok`` (a hardware run, unpublished engineering notes section 1 point 3).
``start_relay_majority`` (bool)
    A learner's start survives a MINORITY of relays that do not answer. (1) The start clock of a learner
    whose outside time query gave no measurement: the relay reference is the median of the signed samples
    of min(5, relays) relays, each asked once with a short bound, and it is a reference when MORE THAN
    HALF of the sampled gave a valid signed sample (node_supervisor/self_check.py
    ``relay_majority_clock_status``, participant/boot.py). Without the key: all of min(3, relays). A
    healthy outside measurement is never overridden, with or without it. (2) The trunk client's protocol
    check at start passes when a strict majority of the trunk endpoints pass it and the others fail only
    by not answering; an endpoint that ANSWERS with another protocol still ends the start
    (backbone/trunk_transport.py ``verify_protocol``). Without the key every endpoint must answer.
    (3) The expert adapter of a learner makes its first registration with the first relay that
    answers a connection instead of relay 0 of the sealed list (runtime/legacy_expert_binding.py
    ``_start_endpoint_index``; both adapters); without the key a relay standing still at the head of
    the list holds the expert lane's start for the registration budget (600 s) before the next relay
    is tried, or for good where the adapter has no failover at start.
    (4) A supervisor whose sidecar has exited because its bootstrap candidate did not answer the first
    contact starts the sidecar again with the next candidate it was configured with
    (node_supervisor/supervisor.py ``_sidecar_first_contact_failed``). The run object is not
    authenticated at that point: the join bundle's copy lets the start go on and the authenticated
    run object must seal the key too. Without the key such a start ends at its boot deadline.
    (5) A supervisor whose sidecar has exited because the relay answered its first fetch with "not now"
    (RETRY_UNAVAILABLE: the relay had no fresh head and withheld it) starts the sidecar again after a
    short pause, with the next candidate when it has one, inside the same boot deadline
    (``_sidecar_first_fetch_unavailable``); the same two-sided sealing as (4). Without the key such a
    learner sits admitted with no rank until its boot deadline.

Integers only: the run object is canonical and carries no floats.
"""
from __future__ import annotations

from typing import Any, Mapping

_BOOLS = ("replay_earlier_terms", "relay_reuse_staged_exports", "heads_orphan_import", "heads_journal_resume",
          "heads_finish_publication_on_stop", "generation_from_records", "start_relay_majority")
_INTS = {
    "fetch_budget_pct": (100, 10000),
    "fetch_cooldown_s": (10, 3600),
    "stall_alarm_s": (30, 86400),
    "unmerged_alarm_s": (60, 86400),
    "rebuild_stale_offers_s": (301, 86400),
    "max_local_steps": (1, 100000),
    "relay_loss_wait_s": (60, 86400),
    "refused_completion_abandon_s": (0, 86400),
    "no_progress_exit_s": (60, 86400),
    "heads_leader_give_up_s": (5, 3600),
}
FIELDS = frozenset(_BOOLS) | frozenset(_INTS)


def validate(value: Any) -> dict:
    """The map as sealed, checked; ``ValueError`` names the first fault."""
    if type(value) is not dict:
        raise ValueError("outage must be a map")
    unknown = sorted(set(value) - FIELDS)
    if unknown:
        raise ValueError(f"unknown outage fields: {unknown}")
    for name in _BOOLS:
        if name in value and type(value[name]) is not bool:
            raise ValueError(f"outage.{name} must be a boolean")
    for name, (low, high) in _INTS.items():
        if name in value and (type(value[name]) is not int or not low <= value[name] <= high):
            raise ValueError(f"outage.{name} must be an integer in [{low}, {high}]")
    if "max_local_steps" in value and "stall_alarm_s" not in value:
        raise ValueError("outage.max_local_steps needs outage.stall_alarm_s (a pause follows a detected stall)")
    if "fetch_cooldown_s" in value and "fetch_budget_pct" not in value:
        raise ValueError("outage.fetch_cooldown_s needs outage.fetch_budget_pct")
    return dict(value)


def check_against_timing(outage: Any, timing: Any) -> None:
    """A sealed ``relay_loss_wait_s`` must end before the supervisor's own watchdog for a training process
    without progress (``timing.T_rank``, milliseconds): the supervisor ends such a process after that time
    whatever this field says, so a longer wait would be a promise the run cannot keep. ``ValueError`` names
    both values; a run that does not seal the field, or a timing map without ``T_rank``, is not looked at."""
    if not isinstance(outage, Mapping) or "relay_loss_wait_s" not in outage:
        return
    t_rank_ms = timing.get("T_rank") if isinstance(timing, Mapping) else None
    if type(t_rank_ms) is not int:
        return
    wait_s = int(outage["relay_loss_wait_s"])
    if wait_s * 1000 >= t_rank_ms:
        raise ValueError(
            f"outage.relay_loss_wait_s ({wait_s} s) must be below timing.T_rank ({t_rank_ms // 1000} s): the "
            "supervisor ends a training process without progress after T_rank")


def sealed_int(run_object: Any, name: str) -> int | None:
    """``legacy_trunk_home.outage.<name>`` of a run object as an integer; ``None`` when the run does not
    seal it (the caller then behaves as the base commit does)."""
    lth = run_object.get("legacy_trunk_home") if isinstance(run_object, Mapping) else None
    outage = lth.get("outage") if isinstance(lth, Mapping) else None
    value = outage.get(name) if isinstance(outage, Mapping) else None
    return int(value) if type(value) is int else None


def sealed_true(run_object: Any, name: str) -> bool:
    """``legacy_trunk_home.outage.<name>`` of a run object is sealed and is exactly ``True``."""
    lth = run_object.get("legacy_trunk_home") if isinstance(run_object, Mapping) else None
    outage = lth.get("outage") if isinstance(lth, Mapping) else None
    return isinstance(outage, Mapping) and outage.get(name) is True


def learner_fields(policy: Mapping[str, Any] | None) -> dict:
    """``LearnerConfig`` keyword arguments for the sealed policy; ``{}`` when the run seals no map
    (every field then keeps its default, which is the old behaviour)."""
    raw = (policy or {}).get("outage")
    if raw is None:
        return {}
    sealed = validate(raw)
    out: dict[str, Any] = {}
    if sealed.get("replay_earlier_terms"):
        out["replay_earlier_terms"] = True
    if sealed.get("generation_from_records"):
        out["generation_from_records"] = True
    if sealed.get("start_relay_majority"):
        out["start_relay_majority"] = True
    if "fetch_budget_pct" in sealed:
        out["fetch_budget_pct"] = int(sealed["fetch_budget_pct"])
        if "fetch_cooldown_s" in sealed:
            out["fetch_cooldown_s"] = float(sealed["fetch_cooldown_s"])
    for name, field in (("stall_alarm_s", "stall_alarm_s"), ("unmerged_alarm_s", "unmerged_alarm_s"),
                        ("rebuild_stale_offers_s", "rebuild_stale_offers_s")):
        if name in sealed:
            out[field] = float(sealed[name])
    if "max_local_steps" in sealed:
        out["outage_max_local_steps"] = int(sealed["max_local_steps"])
    return out


def parse_flag(text: str | None) -> dict | None:
    """The control-plane command's ``--trunk-outage`` value (``name=value,...``; ``on`` for a boolean)
    as the map to seal; ``None`` for an absent or empty flag."""
    if text is None or not str(text).strip():
        return None
    out: dict[str, Any] = {}
    for part in str(text).split(","):
        name, sep, value = part.strip().partition("=")
        if not sep or name not in FIELDS:
            raise ValueError(f"--trunk-outage: bad entry {part!r} (fields: {sorted(FIELDS)})")
        if name in _BOOLS:
            if value not in ("on", "off"):
                raise ValueError(f"--trunk-outage: {name} takes on or off")
            out[name] = value == "on"
        else:
            out[name] = int(value)
    return validate(out)
