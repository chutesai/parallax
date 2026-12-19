"""Caller-owned current artifact pins, checked before every released effect.

These are local bindings to existing signed artifacts, not a new wire format or
an authorization issued by the hardware runner. No value inside a received
seal selects the root, clock, current seal, package, or accepted CRL.
"""

from dataclasses import dataclass

from mesh.wire import cbor, envelope, ids
from ops.qual.dyn_hardware.bounds import _txn_limit_restore, _txn_limit_snapshot


class BindingRefusal(ValueError):
    pass


def require(ok, reason):
    if not ok:
        raise BindingRefusal(reason)


def digest(value, label):
    require(type(value) is bytes and len(value) == 32, label + " needs 32 raw bytes")
    return value


@dataclass(frozen=True)
class CurrentPins:
    trusted_root: bytes
    seal_sha256: bytes
    run_object_sha256: bytes
    source_sha256: bytes
    accepted_crl_cid: bytes
    head_time_unix_ms: int
    crl_seq_floor: int
    shape: str
    classes: tuple[str, ...]
    packages: tuple[tuple[str, bytes], ...]

    def __post_init__(self):
        for name in ('trusted_root', 'seal_sha256', 'run_object_sha256', 'source_sha256'):
            digest(getattr(self, name), name)
        require(ids.is_cid(self.accepted_crl_cid), 'accepted CRL CID required')
        require(type(self.head_time_unix_ms) is int and self.head_time_unix_ms >= 0,
                'accepted head time required')
        require(type(self.crl_seq_floor) is int and self.crl_seq_floor > 0, 'CRL floor required')
        require(type(self.classes) is tuple and bool(self.classes) and
                len(set(self.classes)) == len(self.classes) and
                set(self.classes) <= {'spark-gb10-128', 'm5max-128'}, 'production classes required')
        require(type(self.packages) is tuple and len(self.packages) == len(self.classes) and
                {name for name, _ in self.packages} == set(self.classes), 'one package per class required')
        for _, value in self.packages:
            digest(value, 'package')


@dataclass(frozen=True, init=False)
class VerifiedInputs:
    pins: CurrentPins
    seal: bytes
    run_object: bytes
    checked_at_ms: int

    def __init__(self, pins, seal, run_object, *, source_sha256, now_ms):
        from ops.fleet.artifacts import verify_seal

        require(type(pins) is CurrentPins, 'independent current pins required')
        require(type(now_ms) is int and now_ms >= 0, 'independent clock required')
        require(type(seal) is bytes and ids.sha256(seal) == pins.seal_sha256, 'current seal differs')
        require(type(run_object) is bytes and ids.sha256(run_object) == pins.run_object_sha256,
                'current run object differs')
        require(source_sha256 == pins.source_sha256, 'current source differs')
        # verify_plan installs process-global limits. Validation here must be
        # observational even when a later class/package/current-head check fails.
        previous = _txn_limit_snapshot()
        try:
            for class_id, package in pins.packages:
                result = verify_seal(seal, now_ms, trusted_root=pins.trusted_root,
                    accepted_crl_cid=pins.accepted_crl_cid,
                    head_time_unix_ms=pins.head_time_unix_ms, crl_seq_floor=pins.crl_seq_floor,
                    package_digest=package)
                require(result.get('verified') is True, 'seal/root/CRL/package verification refused: ' + class_id)
                require(result.get('shape') == pins.shape and
                        set(result.get('classes') or ()) >= set(pins.classes), 'seal class/shape differs')
                require(result.get('run_object_sha256') == pins.run_object_sha256.hex() and
                        result.get('package_sha256') == package.hex(), 'seal run/package differs')
            doc = cbor.decode(seal)
            require(doc['run_object'] == run_object, 'seal run bytes differ')
            run = envelope.open_envelope(run_object)['_body']
            require(run['rank_count'] == 1 and set(pins.classes) <= set(run['allowed_capacity_classes']),
                    'run class/rank differs')
            skew = run['timing']['max_skew']
            require(type(skew) is int and skew >= 0 and
                    abs(now_ms - pins.head_time_unix_ms) <= skew, 'stale accepted clock/head')
        finally:
            _txn_limit_restore(previous)
        for name, value in dict(pins=pins, seal=seal, run_object=run_object, checked_at_ms=now_ms).items():
            object.__setattr__(self, name, value)

    @property
    def run(self):
        return envelope.open_envelope(self.run_object)['_body']

    def recheck(self, *, current_pins, source_sha256, now_ms):
        require(current_pins == self.pins, 'current authority pins changed')
        require(now_ms >= self.checked_at_ms, 'clock regressed')
        return VerifiedInputs(current_pins, self.seal, self.run_object,
                              source_sha256=source_sha256, now_ms=now_ms)

    def check_receipt(self, *, class_id, package_digest, seal_sha256, run_object_sha256,
                      time_unix_ms, now_ms):
        require(class_id in self.pins.classes, 'receipt class differs')
        require(package_digest == dict(self.pins.packages)[class_id], 'receipt package differs')
        require(seal_sha256 == self.pins.seal_sha256 and
                run_object_sha256 == self.pins.run_object_sha256, 'receipt current seal/run differs')
        require(type(time_unix_ms) is int and type(now_ms) is int and
                0 <= now_ms - time_unix_ms <= self.run['timing']['max_skew'], 'stale receipt')
