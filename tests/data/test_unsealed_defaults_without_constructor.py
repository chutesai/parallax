"""A stream or a grant client that is built without its constructor behaves as on a run that seals
neither ``outage.refused_completion_abandon_s`` nor ``outage.no_progress_exit_s``.

The hardware lane made the stream read ``_abandon_refused_sealed`` and ``_no_progress_exit_s`` and the
grant client read ``_abandon_refused_s``; the constructors set them from the sealed run object. Many
older tests build the object with ``object.__new__`` and ended in AttributeError on the merge
(tests/dyn/fin_corpus/test_s45_transient_refusals.py and
tests/dyn/fin_backendmount2/test_s46_grant_predecessor_bound_and_auth.py among them). The classes now
carry the value of the key being absent. This file pins three things: the class value IS what the
constructor computes for a run object without the key; a constructor-free object reads it; and the
constructors still assign the sealed value themselves (so a class default never stands in for a real
object: tests/data/test_refused_completion_abandon.py builds the real client with the key
sealed and sees the range given up).

Stand-ins: no object here is a working stream or client; only the three attributes are read.
"""
from __future__ import annotations

import inspect

from mesh.control import trunk_outage
from mesh.data import canon_stream as CS
from mesh.data.trainer import TrainerDataClient

_UNSEALED = ({}, {"legacy_trunk_home": {}}, {"legacy_trunk_home": {"outage": {}}},
             {"legacy_trunk_home": {"outage": {"relay_loss_wait_s": 600}}})


def test_the_class_values_are_the_values_of_a_run_that_does_not_seal_the_keys() -> None:
    for ro in _UNSEALED:
        assert TrainerDataClient._abandon_refused_s is trunk_outage.sealed_int(ro, "refused_completion_abandon_s") is None
        assert CS.CanonFleetStream._abandon_refused_sealed is (
            trunk_outage.sealed_int(ro, "refused_completion_abandon_s") is not None) is False
        assert CS.CanonFleetStream._no_progress_exit_s is trunk_outage.sealed_int(ro, "no_progress_exit_s") is None


def test_an_object_built_without_its_constructor_reads_the_unsealed_values() -> None:
    stream = object.__new__(CS.CanonFleetStream)
    client = object.__new__(TrainerDataClient)
    assert stream._abandon_refused_sealed is False and stream._no_progress_exit_s is None
    assert client._abandon_refused_s is None
    assert "_abandon_refused_sealed" not in vars(stream) and "_abandon_refused_s" not in vars(client)


def test_the_constructors_still_set_the_sealed_values_themselves() -> None:
    stream_init = inspect.getsource(CS.CanonFleetStream.__init__)
    assert 'self._abandon_refused_sealed = _trunk_outage.sealed_int(run_object, "refused_completion_abandon_s") is not None' in stream_init
    assert 'self._no_progress_exit_s = _trunk_outage.sealed_int(run_object, "no_progress_exit_s")' in stream_init
    client_init = inspect.getsource(TrainerDataClient.__init__)
    assert "self._abandon_refused_s = _trunk_outage.sealed_int(run_object, 'refused_completion_abandon_s')" in client_init
    # A sealed value is an integer (0 included: give up at the first refusal), never the class value.
    sealed = {"legacy_trunk_home": {"outage": {"refused_completion_abandon_s": 0, "no_progress_exit_s": 60}}}
    assert trunk_outage.sealed_int(sealed, "refused_completion_abandon_s") == 0
    assert trunk_outage.sealed_int(sealed, "no_progress_exit_s") == 60
