"""What a COLLECTOR hands the independent checkers about grants (their arguments `grant_records` and
`grant_identities`), in one place, so that every collector hands the same thing.

The checkers judge an offer's grant scope, and whether the cause of a home's grant refusal is in what
they were given, only from the data authority's completed-grant records. A record without its
`schedule_pos` (the grant's position on the fleet clock) leaves the two refusals that are about a grant's
AGE (`guard_retry_grant_too_old`, `guard_retry_grant_age_unknown`) unverifiable: the checker then counts
them under its limit of refusals accepted unverified instead of checking them. Collectors that mapped the
records themselves left the position out (design ruling 5 of design ruling).

Nothing here is used by a checker: a checker takes plain maps. This module reads; it writes nothing.
"""
from __future__ import annotations

import hashlib
from typing import Any, Iterable, Mapping

# the fields of one record as the checkers read them (IndependentGrantBook, guard_refusal_cause)
CHECKER_GRANT_FIELDS = ("participant_id", "completed", "completed_tokens", "completion_order", "schedule_pos")


def checker_grant_records(completed_records: Iterable[Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
    """range id -> the record as the checkers read it, from the data authority's durable completed-grant
    records (`mesh.data.grants.read_completed_grant_records`). Every record keeps its `schedule_pos`."""
    out: dict[str, dict[str, Any]] = {}
    for rec in completed_records:
        tokens = int(rec["tokens"])
        out[str(rec["range_id"])] = {
            "participant_id": str(rec["participant_id"]),
            "completed": tokens > 0,
            "completed_tokens": tokens,
            "completion_order": int(rec.get("completed_unix_ms", 0) or 0),
            "schedule_pos": int(rec["schedule_pos"]),
        }
    return out


def read_checker_grant_records(store: Any, run_id: str, *, revision: int = 0) -> dict[str, dict[str, Any]]:
    """The same, read from the run's control store at one revision (a range read; nothing is written)."""
    from mesh.data import grants as _grants

    return checker_grant_records(_grants.read_completed_grant_records(store, str(run_id), revision=int(revision)))


def checker_grant_identities(pubkey_by_node: Mapping[int, bytes | str]) -> dict[int, str]:
    """node id -> participant id (hex SHA-256 of the node's public key), from the public keys the
    collector holds for the nodes whose offers it hands over (a retained offer's signed header)."""
    out: dict[int, str] = {}
    for node_id, pub in pubkey_by_node.items():
        raw = bytes.fromhex(pub) if isinstance(pub, str) else bytes(pub)
        if len(raw) == 32:
            out[int(node_id)] = hashlib.sha256(raw).hexdigest()
    return out


def grant_scope_is_sealed(update_guards: Any) -> bool:
    """Whether the run's sealed guards judge grant scope (then a check without grant records is not a check)."""
    return bool(isinstance(update_guards, Mapping) and update_guards.get("enabled") and update_guards.get("enforce_grant_scope"))


def grant_inputs_for_checkers(*, update_guards: Any, store: Any, run_id: str,
                              pubkey_by_node: Mapping[int, bytes | str] | None = None,
                              participant_by_node: Mapping[int, str] | None = None) -> dict[str, Any]:
    """The two checker arguments for a run, as keyword arguments: {} when the run does not seal grant
    scope (the checkers then take none, as before). `participant_by_node` is for a collector that already
    holds the admitted participant id of each node (the simulator's own learners)."""
    if not grant_scope_is_sealed(update_guards):
        return {}
    identities = checker_grant_identities(pubkey_by_node or {})
    for node_id, pid in (participant_by_node or {}).items():
        identities.setdefault(int(node_id), str(pid))
    return {"grant_records": read_checker_grant_records(store, run_id), "grant_identities": identities}
