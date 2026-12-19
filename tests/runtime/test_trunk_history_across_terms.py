"""Sealed ``history_across_terms``: a learner behind a home move installs the versions committed before it.

Seen on real hardware (run a hardware run): after the trunk homes had been moved, a restarted learner at version 0
against homes at versions 5 to 8 installed nothing in 30 updates and its interface received 168 GB in 17
minutes. The learner adopts the newest term it sees in a head; every record it still had to install was
published under an older term and was refused as a deposed home's publication; it then asked for the same
record and its blob again on every poll. It would have got out only once the head was more than
``keep_blobs`` versions ahead.

Real ``TrunkLearner`` objects against a home in simulated time (the harness of the exact publication tests).
"""
from __future__ import annotations

import torch

from mesh.control import trunk_authority as TA
from mesh.runtime.trunk_syncer.learner import LearnerConfig
from tests.runtime.test_trunk_exact_publication import _real_learner_run


def test_without_the_key_a_learner_behind_a_home_move_installs_nothing_and_downloads_the_same_blob_again_and_again():
    """The behaviour at defaults, unchanged: this is the failure, kept as a test of what the key is for."""
    _recs, _bits, home = _real_learner_run(True, zstd_level=1, late_keep_blobs=(64,), late_head_term=3)
    late = home.late[64]
    assert home.head_version >= 6
    assert late["version"] == 0 and late["installs_staged"] == 0, "the learner installed across the home move without the key"
    assert late["term"] == 3 and late["records_ignored_term"] >= 10
    # every poll fetched the first record's blob again: many times what the whole chain weighs
    assert late["blob_bytes_polled"] > 3 * home.chain_blob_bytes


def test_with_the_key_it_installs_the_history_by_the_chain_and_downloads_it_once():
    recs, _bits, home = _real_learner_run(True, zstd_level=1, late_keep_blobs=(64,), late_head_term=3,
                                          late_history_across_terms=True)
    late = home.late[64]
    assert late["version"] == home.head_version and late["digest"] == home.state(0).digest
    assert torch.equal(late["bits"], home.state(0).pub.reshape(-1).view(torch.int16))
    assert late["records_installed_across_terms"] >= home.head_version - 1 and late["records_ignored_term"] == 0
    assert late["absolutes_fetched"] == 0 and late["digest_mismatches"] == 0 and late["term"] == 3
    assert late["blob_bytes_polled"] <= 2 * home.chain_blob_bytes          # the chain, not the chain again and again


def test_a_lower_term_record_above_every_fresh_head_stays_refused_with_the_key():
    """The fence itself is kept: what was published under a lower term beyond the head the learner was shown
    is not history. Here the fresh head the learner is shown stops two versions short of what the relay
    serves (the learner's own record of it is held back; everything else is the learner's own code)."""
    from mesh.runtime.trunk_syncer import learner as L

    _recs, _bits, home = _real_learner_run(True, zstd_level=1)
    head = int(home.state(0).version)
    real_rule = L.TrunkLearner._is_history

    def shown_a_short_head(self, slot, record):
        if self.cfg.history_across_terms and slot.fresh_head_version > head - 2:
            slot.fresh_head_version = head - 2
        return real_rule(self, slot, record)

    L.TrunkLearner._is_history = shown_a_short_head
    try:
        _recs, _bits, home2 = _real_learner_run(True, zstd_level=1, late_keep_blobs=(64,), late_head_term=3,
                                                late_history_across_terms=True)
    finally:
        L.TrunkLearner._is_history = real_rule
    late = home2.late[64]
    assert late["version"] == head - 2                              # the history up to the shown head, and no further
    assert late["records_ignored_term"] >= 1


def test_key_is_absent_by_default_and_validated():
    assert LearnerConfig().history_across_terms is False
    assert "history_across_terms" in TA._OPTIONAL_CONFIG_KEYS and "history_across_terms" in TA.SEALED_SCALE_LEARNER_FLAG_KEYS
    assert TA.sealed_scale_env({"legacy_trunk_home": {"history_across_terms": True}}) == {}
    from pathlib import Path

    from mesh.runtime import legacy_trunk_binding as LTB
    assert 'history_across_terms=bool(policy.get("history_across_terms", False))' in Path(LTB.__file__).read_text()
    assert '"history_across_terms",\n    ):\n        if bkey in cfg:\n            _check_bool(cfg[bkey], bkey)' in Path(TA.__file__).read_text()
