"""Found by the first run on Linux x86_64: the expert owner's independent check could not follow an honest
fold on that host.

The check restates, in NumPy, the order in which the tensor library adds single precision numbers
(``expert_fold_oracle._library_sum_f32``), because the kit's scale update is a mean taken by one library
call and one unit in the last place of it decides bytes.  The restatement was measured on a build that
reads 4 numbers a vector.  The Linux host's build (and a newer build on the Mac) reads 8, and there the
numbers left over after the last full vector, when there are 5 to 7 of them, are added one by one from
zero; the restatement put them through four interleaved sums instead.  17 of the 18 cases of
tests/runtime/test_expert_owner_host_check_differential.py failed on Linux with "the tensor library's mean
on this machine follows none of the restated orders".

With 4 numbers a vector there are at most 3 left over and the two orders are the same additions: nothing
changes for a check sealed with 4 lanes.
"""
from __future__ import annotations

import numpy as np
import pytest
import torch

from mesh.runtime import expert_fold_oracle as O

BIG = np.float32(1e20)


def _values(n: int) -> np.ndarray:
    """The same numbers on every host (integer arithmetic), magnitudes spread over five decades."""
    i = np.arange(n, dtype=np.int64)
    return (((i * 2654435761) % 1000003 - 500000).astype(np.float64) / 7.0 * np.power(10.0, (i % 5) - 2)).astype(np.float32)


@pytest.mark.parametrize("ones", [3, 4, 5])
def test_after_a_full_vector_the_numbers_left_over_are_added_one_by_one(ones):
    # one vector of 8 zeros, then BIG, 1 ... 1, -BIG.  One by one from zero: every 1 is lost in BIG and the
    # sum is 0.  Through four interleaved sums BIG and -BIG would meet first and three 1s would survive.
    v = np.array([0.0] * 8 + [BIG] + [1.0] * ones + [-BIG], dtype=np.float32)
    assert float(O._library_sum_f32(v, 8)) == 0.0


def test_a_run_shorter_than_one_vector_keeps_the_four_interleaved_sums():
    v = np.array([BIG, 1.0, 1.0, 1.0, -BIG], dtype=np.float32)          # 5 numbers, no full vector of 8
    assert float(O._library_sum_f32(v, 8)) == 3.0


def _order_before(values: np.ndarray, lanes: int) -> np.float32:
    """The restatement as it was: the numbers left over always through the four interleaved sums."""
    v = np.ascontiguousarray(values, dtype=np.float32).reshape(-1)

    def four(rows):
        groups = rows.shape[0] // 4
        body = rows[:groups * 4].reshape((groups, 4) + rows.shape[1:])
        sums = [O._library_cascade_f32(body[:, k]) for k in range(4)]
        for row in rows[groups * 4:]:
            sums[0] = sums[0] + row
        total = sums[0]
        for k in range(1, 4):
            total = total + sums[k]
        return total

    full = (v.size // lanes) * lanes
    total = np.float32(four(v[full:].reshape(-1, 1))[0])
    if full:
        vector_sum = four(v[:full].reshape(-1, lanes))
        for lane in range(lanes):
            total = np.float32(total + vector_sum[lane])
    return total


def test_with_four_lanes_nothing_changes():
    for n in list(range(1, 260)) + [3077, 65543]:
        v = _values(n)
        assert O._library_sum_f32(v, 4) == _order_before(v, 4), n
    v = np.array([0.0] * 4 + [BIG, 1.0, 1.0, -BIG], dtype=np.float32)   # at most 3 are ever left over
    assert O._library_sum_f32(v[:7], 4) == _order_before(v[:7], 4)


def test_the_tensor_library_of_this_host_is_followed_at_every_length():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        def library(v):
            return np.float32(torch.from_numpy(v).sum().item())

        whole = [_values(n) for n in (64, 128, 192, 1024)]              # multiples of every lane count
        fits = [lanes for lanes in (4, 8) if all(O._library_sum_f32(v, lanes) == library(v) for v in whole)]
        if len(fits) != 1:
            pytest.skip(f"NOT RUN: this build's sum follows {fits or 'neither'} of 4 and 8 lanes on whole vectors")
        lanes = fits[0]
        wrong = [n for n in list(range(1, 400)) + [3077, 65541, 65542, 65543, 262151]
                 if O._library_sum_f32(_values(n), lanes) != library(_values(n))]
        assert not wrong, f"{lanes} lanes: the restated sum differs from the library's at lengths {wrong[:20]}"
    finally:
        torch.set_num_threads(previous)
