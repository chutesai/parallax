"""Static CudaMemoryBudget (b129 OOM RCA, mesh/runtime/cuda_memory_guard.py).

A fake backend stands in for torch.cuda so the one startup check, the fixed
cap and the capture brackets are exact and GPU-free.
"""

from __future__ import annotations

import inspect

import pytest

from mesh.runtime import cuda_memory_guard as cmg
from mesh.runtime.cuda_memory_guard import CudaMemoryBudget, CudaMemoryBudgetConfig

MIB = 1 << 20
GIB = 1 << 30


class FakeBackend:
    def __init__(self, *, total=32 * GIB, free=4 * GIB, reserved=27 * GIB, allocated=11 * GIB):
        self.total = total
        self.free = free
        self._reserved = reserved
        self._allocated = allocated
        self.fractions: list[float] = []
        self.mem_queries = 0

    def mem_get_info(self):
        self.mem_queries += 1
        return self.free, self.total

    def reserved(self):
        return self._reserved

    def allocated(self):
        return self._allocated

    def set_fraction(self, fraction):
        self.fractions.append(float(fraction))

    def reusable_cache_bytes(self):
        return getattr(self, "reusable", 0)

    def memory_stats(self):
        self.stats_queries = getattr(self, "stats_queries", 0) + 1
        return {
            "allocated_bytes.all.current": self._allocated,
            "reserved_bytes.all.current": self._reserved,
            "num_alloc_retries": getattr(self, "retries", 0),
            "num_ooms": 0,
        }


def _budget(backend, **overrides):
    config = CudaMemoryBudgetConfig(**{"warm_steps": 2, "log_every": 0, **overrides})
    lines: list[str] = []
    budget = CudaMemoryBudget(config, backend=backend, log=lines.append)
    return budget, lines


def _lane(budget, per_key=int(2.8e6), slots=272, cohort=128):
    budget.configure_lane(per_key_bytes=per_key, slots=slots, max_cohort=cohort)


def test_inactive_without_cuda_device():
    budget = CudaMemoryBudget(CudaMemoryBudgetConfig(), device=None)
    assert not budget.active
    assert budget.observe_step(1) == {"cuda_budget_enabled": 0.0}
    budget.note_capture_begin()
    budget.note_capture_end(1)


def test_lane_provisioning_is_fixed_arithmetic():
    budget, _ = _budget(FakeBackend())
    _lane(budget, per_key=3 * MIB, slots=100, cohort=40)
    assert budget.slots_bytes == 300 * MIB
    assert budget.merge_headroom == 40 * 3 * MIB          # 1x: the merged copy only
    assert budget.required_free_bytes() == 300 * MIB + 120 * MIB + (768 + 512) * MIB


def test_one_check_after_warm_steps_then_a_fixed_cap():
    be = FakeBackend()
    budget, lines = _budget(be)
    _lane(budget)
    budget.observe_step(0)
    budget.observe_step(1)
    assert not budget.checked and be.fractions == []
    budget.observe_step(2)
    assert budget.checked
    cap = be.free + be._reserved - 768 * MIB
    assert budget.cap_bytes == cap
    assert be.fractions == [pytest.approx(cap / be.total)]
    queries, stats = be.mem_queries, be.stats_queries
    for step in range(3, 40):
        budget.observe_step(step)
    assert be.mem_queries == queries          # no per-step driver query ...
    assert be.stats_queries == stats          # ... nor allocator query
    assert be.fractions == [pytest.approx(cap / be.total)]
    assert any(line.startswith("cuda_budget=checked") for line in lines)


def test_capture_defers_the_check_and_brackets_restore_the_same_cap():
    be = FakeBackend()
    budget, _ = _budget(be)
    _lane(budget)
    budget.observe_step(0)
    budget.note_capture_begin()
    budget.observe_step(1)
    budget.observe_step(5)                    # capture running: no check
    assert not budget.checked
    budget.note_capture_end(5)
    budget.observe_step(6)
    assert not budget.checked
    budget.observe_step(7)
    assert budget.checked
    fixed = be.fractions[-1]
    budget.note_capture_begin()               # a later capture/eviction
    assert be.fractions[-1] == 1.0
    be.free -= 1 * GIB                        # the new pool moved 1 GiB free -> reserved
    be._reserved += 1 * GIB
    budget.note_capture_end(100)
    assert be.fractions[-1] == fixed          # the SAME cap comes back
    assert budget.checked


def test_a_later_capture_that_eats_the_provisioning_fails_loud():
    be = FakeBackend()
    budget, _ = _budget(be)
    _lane(budget, per_key=3 * MIB, slots=100, cohort=40)
    for step in range(3):
        budget.observe_step(step)
    assert budget.checked
    budget.note_capture_begin()
    be.free, be._reserved = 900 * MIB, be._reserved + be.free - 900 * MIB
    with pytest.raises(cmg.CudaBudgetUnderprovisioned, match="after a graph capture"):
        budget.note_capture_end(50)


def test_underprovisioned_device_fails_loud_at_the_check():
    be = FakeBackend(free=1 * GIB)
    budget, lines = _budget(be)
    _lane(budget, per_key=3 * MIB, slots=272, cohort=128)
    budget.observe_step(0)
    budget.observe_step(1)
    with pytest.raises(cmg.CudaBudgetUnderprovisioned, match="cannot hold this configuration"):
        budget.observe_step(2)
    assert be.fractions == []
    assert any("UNDERPROVISIONED" in line for line in lines)
    assert getattr(cmg.CudaBudgetUnderprovisioned("x"), "fatal", False)


def test_failure_to_install_the_cap_is_fatal():
    class Broken(FakeBackend):
        def set_fraction(self, fraction):
            raise RuntimeError("driver said no")

    budget, _ = _budget(Broken())
    _lane(budget)
    budget.observe_step(0)
    budget.observe_step(1)
    with pytest.raises(cmg.CudaBudgetCapFailed):
        budget.observe_step(2)


def test_not_enforced_checks_without_setting_the_fraction():
    be = FakeBackend()
    budget, _ = _budget(be, enforce=False)
    _lane(budget)
    for step in range(3):
        budget.observe_step(step)
    assert budget.checked and be.fractions == []


def test_row_and_periodic_line_carry_bytes_and_failed_cohorts(monkeypatch):
    be = FakeBackend()
    budget, lines = _budget(be, log_every=5, warm_steps=100)
    import mesh.runtime.async_expert_state as aes

    monkeypatch.setattr(aes, "_PROCESS_FAILED_COHORTS", 7)
    metrics = budget.observe_step(0)
    assert metrics["cuda_budget_failed_cohorts"] == 7.0
    assert metrics["cuda_budget_allocated_mb"] == pytest.approx(11 * GIB / 1e6)
    assert metrics["cuda_budget_reserved_mb"] == pytest.approx(27 * GIB / 1e6)
    for token in ("rank=0", "alloc_mb=", "reserved_mb=", "free_mb=", "cap_mb=",
                  "alloc_retries=0", "ooms=0", "failed_cohorts=7"):
        assert token in lines[-1]
    stats = be.stats_queries
    row = budget.observe_step(1)                  # between log steps: cached, no query
    assert len(lines) == 1 and be.stats_queries == stats
    assert row["cuda_budget_allocated_mb"] == metrics["cuda_budget_allocated_mb"]
    be.retries = 3
    budget.observe_step(5)
    assert len(lines) == 2 and "alloc_retries=3" in lines[-1]


def test_config_from_env_validates():
    assert CudaMemoryBudgetConfig.from_env({}) == CudaMemoryBudgetConfig()
    cfg = CudaMemoryBudgetConfig.from_env({cmg.ENV_DRIVER_RESERVE: "1024", cmg.ENV_ENFORCE: "0"})
    assert cfg.driver_reserve_mb == 1024 and not cfg.enforce
    with pytest.raises(ValueError):
        CudaMemoryBudgetConfig.from_env({cmg.ENV_ENABLED: "yes"})
    with pytest.raises(ValueError):
        CudaMemoryBudgetConfig.from_env({cmg.ENV_MARGIN: "-1"})
    with pytest.raises(ValueError):
        CudaMemoryBudgetConfig.from_env({cmg.ENV_WARM_STEPS: "0"})


def test_no_empty_cache_and_no_runtime_admission_state():
    src = inspect.getsource(cmg)
    assert "empty_cache(" not in src.replace("``torch.cuda.empty_cache()``", "")
    for gone in ("lane_room_bytes", "admission_closed", "recalibrat" + "e("):
        assert gone not in src


def test_resident_lane_bytes_are_credited_at_a_check():
    be = FakeBackend(free=1 * GIB)
    budget, _ = _budget(be)
    budget.configure_lane(per_key_bytes=3 * MIB, slots=100, max_cohort=0,
                          resident_bytes=lambda: 240 * MIB)   # resident ready states
    # need = 300 + 0 + 1280 MiB = 1580 MiB; free 1024 + held 240 = 1264 -> short
    budget.observe_step(0)
    budget.observe_step(1)
    with pytest.raises(cmg.CudaBudgetUnderprovisioned):
        budget.observe_step(2)
    be2 = FakeBackend(free=1400 * MIB)
    ok, _ = _budget(be2)
    ok.configure_lane(per_key_bytes=3 * MIB, slots=100, max_cohort=0,
                      resident_bytes=lambda: 10 * GIB)       # capped at the slots' bytes
    for step in range(3):
        ok.observe_step(step)
    assert ok.checked                                   # 1400 + min(10 GiB, 300 MiB) >= 1580


def test_residency_is_sampled_before_free_memory():
    order = []

    class Ordered(FakeBackend):
        def mem_get_info(self):
            order.append("free")
            return super().mem_get_info()

    be = Ordered()
    budget, _ = _budget(be)
    budget.configure_lane(per_key_bytes=MIB, slots=10, max_cohort=0,
                          resident_bytes=lambda: order.append("resident") or 0)
    for step in range(3):
        budget.observe_step(step)
    i = order.index("resident")
    assert "free" in order[i + 1:]                 # the check's free read follows residency


def test_reserved_is_sampled_before_free_so_the_cap_can_only_be_low():
    class Racing(FakeBackend):
        def reserved(self):
            value = self._reserved
            # a 500 MiB segment is mapped right after this read
            self._reserved += 500 * MIB
            self.free -= 500 * MIB
            return value

    be = Racing()
    budget, _ = _budget(be)
    budget.configure_lane(per_key_bytes=MIB, slots=10, max_cohort=0)
    true_sum = be.free + be._reserved
    for step in range(3):
        budget.observe_step(step)
    assert budget.cap_bytes <= true_sum - 768 * MIB


# --- production values (zeta b130 sealed caps; b129 measured memory) ------------

ZETA_PER_KEY = 6_799_368   # prepared_state_bytes_bound() measured on the zeta config (bench drill, v13 tree)
B129_FREE_AFTER_CAPTURE = int(1.6 * GIB)    # lowest steady free observed on b129 ranks (RCA)


def _zeta_need(learner: bool) -> int:
    budget, _ = _budget(FakeBackend())
    budget.configure_lane(per_key_bytes=ZETA_PER_KEY, slots=128 + 16, max_cohort=64, learner=learner)
    return budget.required_free_bytes()


def test_production_caps_need_is_computed_and_reported():
    owner, learner = _zeta_need(False), _zeta_need(True)
    # 144 x 6.36 MB + 64 x 6.36 MB + 768 MiB driver + 512 MiB margin; no
    # adoption reserve on learners (b131: the adopter's vote is a sanity floor)
    assert owner == 208 * ZETA_PER_KEY + (768 + 512) * MIB
    assert learner == owner
    # the sealed caps still exceed b129's lowest post-capture free memory:
    # b129-shaped ranks cannot pass -- see REPORT.md
    assert owner > B129_FREE_AFTER_CAPTURE


@pytest.mark.parametrize("learner", [False, True])
def test_production_values_fail_loud_by_default_and_warn_mode_keeps_training(learner):
    need = _zeta_need(learner)
    be = FakeBackend(free=B129_FREE_AFTER_CAPTURE, reserved=30 * GIB, allocated=12 * GIB)
    budget, lines = _budget(be)
    budget.configure_lane(per_key_bytes=ZETA_PER_KEY, slots=144, max_cohort=64, learner=learner)
    budget.observe_step(0)
    budget.observe_step(1)
    with pytest.raises(cmg.CudaBudgetUnderprovisioned):
        budget.observe_step(2)
    assert need > B129_FREE_AFTER_CAPTURE
    be2 = FakeBackend(free=B129_FREE_AFTER_CAPTURE, reserved=30 * GIB, allocated=12 * GIB)
    warn, lines = _budget(be2, underprovisioned="warn")
    warn.configure_lane(per_key_bytes=ZETA_PER_KEY, slots=144, max_cohort=64, learner=learner)
    for step in range(3):
        warn.observe_step(step)
    assert warn.checked and warn.underprovisioned_events == 1
    assert warn.cap_bytes == 30 * GIB + B129_FREE_AFTER_CAPTURE - 768 * MIB   # driver reserve still kept
    assert any("UNDERPROVISIONED" in line for line in lines)
