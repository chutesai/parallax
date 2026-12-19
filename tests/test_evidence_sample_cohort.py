"""Sampled evidence cohorts: deterministic, owner-inclusive, rotating.

With MESH_FEDERATED_RELORA_EVIDENCE_SAMPLE=k, each key version's evidence
comes from the owner plus a k-composer cohort that every composer computes
identically (pure function of layer, expert, base_version, world) and that
rotates when the version advances. Default 0 = census (everyone, always).
"""

import importlib
import os


class _Stub:
    world_size = 24

    def __init__(self, composer_id: int) -> None:
        self.composer_id = composer_id


def _cohort(module, layer: int, expert: int, version: int) -> list[int]:
    f = module.FederatedReLoRAAsyncController._in_evidence_cohort
    return [c for c in range(24) if f(_Stub(c), layer, expert, version)]


def _reload(sample: str):
    # NO importlib.reload (2026-08-23 burn-down): reloading the controller
    # module poisons class identity for every later test in the process --
    # the full-suite state-batch order-dependence bisected to exactly this
    # helper. The sample size is now read lazily at call time, so setting
    # the env suffices.
    os.environ["MESH_FEDERATED_RELORA_EVIDENCE_SAMPLE"] = sample
    import mesh.model.federated_relora_controller as m

    return m


def test_sampled_cohort_properties() -> None:
    m = _reload("8")
    try:
        seen = {}
        for version in (0, 1, 2, 9):
            for layer, expert in ((0, 24), (11, 17), (31, 79)):
                members = _cohort(m, layer, expert, version)
                owner = expert % 24
                assert owner in members, "owner is structural, always samples"
                assert len(members) == 9, members
                seen[(version, layer, expert)] = tuple(members)
        assert seen[(0, 11, 17)] != seen[(1, 11, 17)], "must rotate per fold"
        assert seen[(0, 11, 17)] != seen[(0, 0, 24)], "must differ per key"
    finally:
        _reload("0")


def test_census_default_includes_everyone() -> None:
    m = _reload("0")
    assert len(_cohort(m, 5, 40, 3)) == 24


def test_oversized_sample_degrades_to_census() -> None:
    m = _reload("40")
    try:
        assert len(_cohort(m, 5, 40, 3)) == 24
    finally:
        _reload("0")
