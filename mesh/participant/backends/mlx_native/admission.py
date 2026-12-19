"""Class-specific full-smoke resource policy, without device imports."""
from dataclasses import asdict, dataclass

from mesh.runtime.fleet_formats.tensors import require


@dataclass(frozen=True)
class SmokePolicy:
    capacity_class: str
    minimum_available_gib: int
    device_cap_gib: int
    reserve_gib: int
    cache_cap_gib: int = 0
    max_swap_growth_bytes: int = 0
    max_seconds: int = 1800

    def __post_init__(self):
        require(self.minimum_available_gib >= self.device_cap_gib > self.reserve_gib > 0,
                'invalid smoke memory policy')
        require(0 <= self.cache_cap_gib < self.device_cap_gib and self.max_swap_growth_bytes >= 0
                and self.max_seconds > 0, 'invalid smoke resource policy')

    def admit(self, *, available_bytes):
        require(available_bytes >= self.minimum_available_gib * 2**30,
                f'{self.capacity_class} full smoke requires {self.minimum_available_gib}GiB available')

    def allocation_budget(self, *, available_bytes):
        self.admit(available_bytes=available_bytes)
        return min(self.device_cap_gib * 2**30, available_bytes-self.reserve_gib * 2**30)

    def guard(self, *, active_bytes, available_bytes, swap_growth_bytes, elapsed_seconds,
              cached_bytes=0, peak_bytes=0):
        require(active_bytes+cached_bytes < self.device_cap_gib * 2**30 and
                peak_bytes <= self.device_cap_gib * 2**30, 'native active-memory cap exceeded')
        require(available_bytes >= self.reserve_gib * 2**30, 'host reserve reached')
        require(swap_growth_bytes <= self.max_swap_growth_bytes, 'smoke swap growth cap reached')
        require(elapsed_seconds < self.max_seconds, 'smoke deadline exceeded')

    def as_dict(self):
        return asdict(self)


# R-MLXADMIT. This is a smoke admission policy, not signed owner capacity.
POLICIES = {'m5max-128': SmokePolicy('m5max-128', 100, 96, 8)}


def for_class(capacity_class, *, cache_cap_gib=None):
    require(capacity_class in POLICIES, 'unknown full-smoke capacity class')
    policy = POLICIES[capacity_class]
    if cache_cap_gib is None:
        return policy
    return SmokePolicy(
        policy.capacity_class,
        policy.minimum_available_gib,
        policy.device_cap_gib,
        policy.reserve_gib,
        cache_cap_gib=cache_cap_gib,
        max_swap_growth_bytes=policy.max_swap_growth_bytes,
        max_seconds=policy.max_seconds,
    )
