"""The census cohort rule as a RELAY may apply it at its evidence ingress (sealed MESH_EVL_CENSUS with
owner_verify_cohort): never stricter than the owner slot.

The slot admits a row of expert e, base version v, learner c when, for one of the learner counts of the
census it holds,

    rank(e, v, c) * 1000 * learners  <  2**64 * sample_k * oversample_milli * 2**widen

with widen = (the slot's census epoch - the census epoch at which the slot MADE version v) // redraw
epochs (mesh/runtime/expert_census.py: `cohort_member`, `SlotCohortBook.admits`). The membership grows
with `widen` and shrinks with `learners`.

A relay does not know the epoch at which the slot made a version (it is in the slot's journal, in no
signed head), and the slot judges the row later than the relay does. So the relay takes, for each
unknown, the value that admits MORE:

  * the version's start epoch: the one given (`start_epoch`, for when the slot's start epoch is carried
    in the version's signed head: it is not today), else 1, the first epoch of the run;
  * the slot's census epoch: the relay's own plus `EPOCH_SLACK` (the row reaches the slot later);
  * one more re-draw (`WIDEN_SLACK`): a later census with up to half the learners admits what one more
    doubling admits;
  * the learner counts: the smallest of the relay's census (this record's and the one before it).

What this gives TODAY, said plainly: with the start epoch unknown the bound on `widen` grows with the
run's census epoch, so the relay refuses outside-cohort rows only while
`epoch + EPOCH_SLACK < redraw_epochs * (re-draws until everyone - WIDEN_SLACK)`: the first minutes of a
run (1,000 learners, 16 a version, factor 2, re-draws every 2 epochs of 30 s: the first 7 epochs, about
3.5 minutes; `epochs_the_relay_rule_bites`). After that the cohort the relay must assume holds every learner and it refuses nothing for
the cohort (the slot still drops the row). With the slot's start epoch in the version's signed head the
same function is exact to within the two slacks for the whole run.

The census module is the census lane's; it is handed in (`census_module`) so that this file imports
nothing that is not on its own branch.
"""
from __future__ import annotations

from typing import Any

EPOCH_SLACK = 1
WIDEN_SLACK = 1


def relay_widen_bound(census_module: Any, rule: Any, census_epoch: int, start_epoch: int | None) -> int:
    """The largest number of re-draws the slot can be counting for a version when it judges a row that
    is at a relay now."""
    start = 1 if start_epoch is None else max(1, int(start_epoch))
    widen = census_module.widen_steps(int(census_epoch) + EPOCH_SLACK, start, int(rule.redraw_epochs)) + WIDEN_SLACK
    return max(0, min(int(census_module.MAX_WIDEN), int(widen)))


def relay_cohort_member(census_module: Any, rule: Any, census: Any, *, layer_ordinal: int, expert_id: int,
                        base_version: int, composer_id: int, start_epoch: int | None = None) -> bool | None:
    """True/False: whether the row's learner can be in the cohort the slot will judge it under; None
    when no census was issued yet (everybody is in: no rule to apply)."""
    if census is None or int(getattr(census, "epoch", 0) or 0) <= 0:
        return None
    counts = [int(n) for n in census.counts()]
    learners = min(counts) if counts else 0
    widen = relay_widen_bound(census_module, rule, int(census.epoch), start_epoch)
    return bool(census_module.cohort_member(
        rule, layer_ordinal=int(layer_ordinal), expert_id=int(expert_id), base_version=int(base_version),
        composer_id=int(composer_id), learners=learners, widen=widen))


def epochs_the_relay_rule_bites(census_module: Any, rule: Any, learners: int, start_epoch: int | None = None) -> int:
    """The last census epoch, counted from the run's first (start epoch 1), at which the relay's bound
    still leaves somebody out of a cohort: 0 when it never does (a fleet at or under the cohort)."""
    until = int(census_module.widen_until_everyone(rule, int(learners)))
    return max(0, int(rule.redraw_epochs) * (until - WIDEN_SLACK) - EPOCH_SLACK)
