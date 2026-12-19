"""Sealed ``relay_tier_policy.head_publication``: a head publication does not wait in line behind requests.

Without the key nothing here runs.

Measured at 1,024 learners (unpublished engineering notes section 3, an unpublished measurement): a head publication needs
0.5 to 0.8 s of processor time and took up to 50 s. The elected heads leader stages every document of a
head through the relay's blob store, whose index sits behind one first-come-first-served lock that every
request handler of the relay also takes; the publishing thread joined the back of that line for each of
its dozens of acquisitions, and the line grows with the learners the relay serves. A head is stamped when
its import is done, not when its publication ends, so a publication that waits for 50 s leaves a head
that has 15 s to live, and the blob sweep that followed it (12 s) left the next publication no time: the
head went stale, after which no relay may lead anything (the sealed staleness rule) until an operator's
signed re-entry.

* ``store_priority`` (true): for the length of a publication the publishing thread of the elected heads
  leader asks for the blob store's lock ahead of the line. The lock's own rule bounds it: at most four
  such turns in a row, then one turn for the line. Nothing about what the lock protects changes. Only the
  leader's publication: a first version also put every relay's staging of a head delivery ahead of the
  line, and the rungs with it had about twice the grant cycles over 60 s of the rungs without the key
  (unpublished engineering notes section 6); the delivery waits its turn again. The blob sweep at the end of the
  leader's publication keeps the publication's place: it holds the lock equally long wherever it stands
  in the line, and standing at the back cost the leader up to 11.7 s between two heads.
* ``fresh_first_s`` (5 to 3600): when the head just committed was stamped more than this long before its
  publication ended, the leader skips the blob sweep after it (the sweep only frees disk, and runs after
  a later head that was committed younger) and logs ``HEAD_PUBLISH_LATE``, so that the next head, which
  renews every relay's freshness, is prepared at once.
"""
from __future__ import annotations

from collections.abc import Mapping

from mesh.wire.status import DynError, DynStatus as D

KEY = "head_publication"
FRESH_FIRST_MIN_S, FRESH_FIRST_MAX_S = 5, 3600


def validate(value) -> dict:
    """The sealed block: ``{"v": 1, "store_priority": true, "fresh_first_s": 5..3600}``, nothing else."""
    if (not isinstance(value, Mapping) or set(value) != {"v", "store_priority", "fresh_first_s"}
            or type(value["v"]) is not int or value["v"] != 1
            or value["store_priority"] is not True
            or type(value["fresh_first_s"]) is not int
            or not FRESH_FIRST_MIN_S <= value["fresh_first_s"] <= FRESH_FIRST_MAX_S):
        raise DynError(D.RECORD_REJECTED,
                       f"relay_tier_policy.{KEY} must be {{v: 1, store_priority: true, "
                       f"fresh_first_s: {FRESH_FIRST_MIN_S}..{FRESH_FIRST_MAX_S}}}")
    return dict(value)


def settings(run_object) -> dict | None:
    """The validated sealed block of a run object, or None when it is not sealed."""
    pol = run_object.get("relay_tier_policy") if isinstance(run_object, Mapping) else None
    block = pol.get(KEY) if isinstance(pol, Mapping) else None
    return None if block is None else validate(block)
