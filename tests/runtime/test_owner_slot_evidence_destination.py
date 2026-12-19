"""Under trusted owner hosting the owner host map alone says where evidence may go (review F3.2).

The relay judged an evidence row's destination by the validator-signed owner host map only when the
destination was an owner slot AND ownership epochs were sealed:

  * a destination that is no owner slot (a learner's composer id) fell through to the ownership epoch
    record, and was accepted when that record named it an active block writer, although under owner
    hosting no learner writes an expert;
  * with ownership epochs not sealed, a row to an owner slot the map gives to nobody was accepted.

The rule is now one function the delivery handler asks first; the epoch record is consulted only when
owner hosting is not sealed for the run.

Not reproduced end to end: the wrong acceptance was read in the handler, which needs a relay process to
drive. On the commit before the fix these tests fail because the rule does not exist as a function; the
last test pins the handler's order of checks by its source.
"""
from __future__ import annotations

import inspect
from types import SimpleNamespace

from mesh.runtime import expert_owner_hosts as OH
from mesh.runtime.backbone.server import BackboneServicer

RUN = "r" * 32
HOST = b"\x07" * 32
LEARNER_COMPOSER = 16384          # the first composer id of the learner tier: never an owner slot


def _relay(view):
    srv = BackboneServicer.__new__(BackboneServicer)
    srv._owner_host_view = lambda run_id: view if str(run_id) == RUN else None
    return srv


def _view(holders):
    m = OH.OwnerHostMap(run_id=RUN, seq=3, issued_at_ms=1, holders=tuple(holders), terms=tuple(1 for _ in holders))
    return SimpleNamespace(slots=len(holders), current=lambda force=False: m)


def test_without_owner_hosting_the_existing_rules_judge_the_row():
    assert _relay(None)._owner_host_evidence_refusal(RUN, 0) is None
    assert _relay(_view([HOST, HOST]))._owner_host_evidence_refusal("another-run", 0) is None


def test_a_slot_the_map_assigns_is_accepted():
    assert _relay(_view([HOST, HOST]))._owner_host_evidence_refusal(RUN, 1) == ""


def test_a_slot_the_map_gives_to_nobody_is_refused_whether_or_not_ownership_epochs_are_sealed():
    # the function takes no ownership epoch input at all: the refusal cannot depend on it
    assert "epoch" not in inspect.signature(BackboneServicer._owner_host_evidence_refusal).parameters
    assert _relay(_view([HOST, OH.EMPTY_HOST]))._owner_host_evidence_refusal(RUN, 1) == "retryable:block_unowned:owner_slot_unassigned"


def test_a_destination_that_is_no_owner_slot_is_refused_and_never_judged_by_the_epoch_record():
    srv = _relay(_view([HOST, HOST]))
    for dest in (2, LEARNER_COMPOSER, -1):
        assert srv._owner_host_evidence_refusal(RUN, dest) == "retryable:block_unowned:not_an_owner_slot"


def test_the_delivery_handler_asks_the_owner_host_map_first_and_the_epoch_record_only_without_it():
    handler = next(fn for _n, fn in inspect.getmembers(BackboneServicer, inspect.isfunction)
                   if "evidence_refused_block_unowned" in inspect.getsource(fn) and "_dyn_resolve_epoch_at_store_rev(" in inspect.getsource(fn)
                   and "DeliverAck" in inspect.getsource(fn))
    src = inspect.getsource(handler)
    ask = src.index("self._owner_host_evidence_refusal(")
    epoch = src.index("self._dyn_resolve_epoch_at_store_rev(", ask)
    assert ask < epoch
    between = src[ask:epoch]
    assert "if _ev_owner_why:" in between and "return pb.DeliverAck(accepted=False, error=_ev_owner_why)" in between
    assert "if _ev_owner_why is None and" in between          # the epoch record: only when owner hosting is not sealed
