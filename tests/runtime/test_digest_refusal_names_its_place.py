"""A digest refusal of the shared ``require`` names the place that raised it, in one rate-limited log line.

Before the change the refusal carried a status and the words 'committed join inputs' only: the first test
fails there (no line names the place).
"""
from __future__ import annotations

import logging

import pytest

from mesh.runtime import join_control_pack as J
from mesh.wire.status import DynError, DynStatus as D


def _refuse_here():
    J.require(False, D.REFUSED_DIGEST)


def test_a_digest_refusal_logs_the_file_function_and_line_that_raised_it(caplog):
    getattr(J, "_DIGEST_SITES", {}).clear()
    with caplog.at_level(logging.WARNING, logger=J.__name__):
        with pytest.raises(DynError) as err:
            _refuse_here()
    assert err.value.status == D.REFUSED_DIGEST and "committed join inputs" in str(err.value)
    lines = [r.getMessage() for r in caplog.records if "DIGEST_REFUSED_AT" in r.getMessage()]
    assert len(lines) == 1, f"no line names the place of the refusal: {[r.getMessage() for r in caplog.records]}"
    assert "test_digest_refusal_names_its_place.py:_refuse_here:" in lines[0]
    assert "called_from=" in lines[0] and "test_a_digest_refusal_logs" in lines[0]


def test_the_line_is_rate_limited_per_place_and_other_refusals_log_nothing(caplog):
    getattr(J, "_DIGEST_SITES", {}).clear()
    with caplog.at_level(logging.WARNING, logger=J.__name__):
        for _ in range(300):
            with pytest.raises(DynError):
                _refuse_here()
        with pytest.raises(DynError):
            J.require(False, D.REFUSED_BINDING)
        with pytest.raises(DynError):
            J.require(False)
        J.require(True, D.REFUSED_DIGEST)
    lines = [r.getMessage() for r in caplog.records if "DIGEST_REFUSED_AT" in r.getMessage()]
    assert 1 <= len(lines) <= 2, len(lines)
    assert len(caplog.records) == len(lines)
