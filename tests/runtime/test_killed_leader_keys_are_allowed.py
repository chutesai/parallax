"""The two keys of the killed heads leader may be sealed by a production run.

``legacy_trunk_home.outage.heads_orphan_import`` and ``heads_journal_resume`` were PROOF-ONLY: a production run
could seal what protects a heads leader that is STOPPED (``heads_finish_publication_on_stop``,
``heads_leader_give_up_s``) and nothing for one that is KILLED. The proof that classes them ALLOWED is
an unpublished measurement (the fourteenth shift's ten assertions, real processes, both keys sealed).
Neither was proved alone: the row of each names the other.
"""
from __future__ import annotations

import pytest

from mesh.control import production_policy as PP
from mesh.control import trunk_outage

KEYS = ("heads_orphan_import", "heads_journal_resume")


@pytest.mark.parametrize("key", KEYS)
def test_the_key_is_allowed_in_production(key):
    row = PP.classify_key(f"outage.{key}")
    assert row.policy_class == PP.PolicyClass.ALLOWED, (key, row.policy_class)


def test_no_outage_key_is_left_proof_only():
    left = [k for k in sorted(trunk_outage.FIELDS)
            if PP.classify_key(f"outage.{k}").policy_class == PP.PolicyClass.PROOF_ONLY]
    assert left == []


def test_the_sealed_values_are_still_the_parsers():
    assert trunk_outage.parse_flag("heads_orphan_import=on,heads_journal_resume=on") == {
        "heads_orphan_import": True, "heads_journal_resume": True}
    for bad in ({"heads_orphan_import": 1}, {"heads_journal_resume": "on"}):
        with pytest.raises(ValueError):
            trunk_outage.validate(bad)
