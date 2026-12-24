"""Sealed ``relay_tier_policy.relay_capacity``: a relay process does less interpreter work per learner.

Without the key nothing here runs and every byte and every call is the base's.

Measured at 1,024 learners on 12 relays (unpublished engineering notes, an unpublished measurement): every relay process
is one interpreter at its limit (1.07 to 1.14 processor cores with about 85 learners and one grant shard).
Each sub-key below removes interpreter time from that process. None changes a byte that is signed,
recorded or recomputed by the independent checker.

* ``native_encoder`` (true): the relay process encodes canonical values with the tree's own compiled
  encoder (``mesh/wire/_cbor_native.c``) loaded from the sibling file ``libmesh_wire_math_sealed.so`` of
  ``mesh/wire`` (built by ``ops/build/wire_math.py``). The compiled encoder accepts exact built-in values
  only and returns nothing for anything else, in which case the pure encoder runs as before; its bytes are
  the pure encoder's bytes (tests/control/test_native_encoder_identical.py: every value a real
  relay fleet encoded, both encoders, identical bytes). With it present the decoder's existing compiled
  path is used as well: a compiled parse whose re-encoding must equal the ENTIRE input, and the pure
  parser for everything else. A missing or unusable library leaves the pure encoder in place and logs one
  warning line: the relay is slower, never different.
* ``native_encoder_sha256`` (64 hex characters, optional): the library file must have this SHA-256 or it
  is not loaded (the pure encoder stays, one error line).
* ``shard_follower_poll_ms`` (100 to 2000): a relay runs one data service per grant shard and leads one of
  them. Each of the others asks the control store 20 times a second whether its shard still has a leader
  (``DataService._tick``: "data election is occupied", then the 50 ms poll): with twelve shards that is 220
  reads a second per relay, 2,640 for the fleet, for an answer that changes when a leader's lease runs
  out (6 or 15 s). Measured in a relay process of the 1,024 rung: the data service threads use 0.22 to
  0.29 of a processor core, with no learner at all as with 85 (an unpublished measurement). Sealed, a service
  whose shard is led by another relay waits this long before it asks again. Everything it does when the
  shard is vacant (the candidate guard, the vacancy order of the shard balance, the election) is
  unchanged and runs at the base's pace; a vacancy is seen at most this much later.
* ``shard_leader_tick_ms`` (100 to 1000): the leading data service proves its relay role and reads its
  own leader row on every tick, 20 times a second while it has work, although the work of a tick (the
  fence scan, the retention pass) is due at most every 0.5 to 1 s. Sealed, a leader with nothing due
  sleeps until the next piece of work is due, at most this long; a fence written to the control store
  still wakes it at once (the existing wake), and no check of a tick is skipped when it runs.
* ``mirror_pull_min_ms`` (1000 to 10000): a relay that is not the home of a trunk fragment answers a
  learner's fetch from its own copy and first pulls the home's records above its head, at most once per
  fragment per second (``TrunkHome.mirror_pull_min_s``, 1.0 in the base). Learners ask about every
  fragment all the time, so every relay pulls every foreign fragment from its home relay once a second:
  about twenty relay-to-relay fetch calls a second out of each relay and as many into it, each with a
  signed per-call statement, for a head that moves once per trunk round (minutes). Sealed, the least
  time between two pulls of one fragment is this long; a learner sees a new version at most this much
  later through a relay that is not its home. Nothing else of the pull, of its verification or of the
  stale-chain guard changes.
* ``switch_interval_us`` (500 to 5000): the interpreter's switch interval of the relay process. A sealed
  relay tier policy sets 0.5 ms (``server.apply_sealed_switch_interval``; 1 ms without one). A thread that
  waits for the interpreter wakes once per interval to ask for it, so with many runnable threads the
  process spends its time on those wake-ups: on the proving host, 96 threads of pure interpreter work do
  202,000 units a second at 0.5 ms and 389,000 at 1 ms, 32 threads 329,000 and 463,000
  (an unpublished measurement), and a relay of the 1,024 rung spends a fifth of
  its processor time in the kernel. Sealed, the relay sets this interval instead. A scheduling quantum
  only: no deadline, lease or check reads it.
* ``store_deadline_watch`` (true): the control store client closes a request's socket at its deadline and
  a watch stream's socket when no frame came for the store's timeout, each with a ``threading.Timer``: a
  new thread for every request that has a deadline and for EVERY FRAME of every watch stream. A relay
  follows a dozen and more watch streams that carry every grant and learner session row of the fleet: its
  watch threads are found inside ``Thread.start`` in 1.3 of every sample, and 0.13 to 0.18 of a core per
  relay is used by threads that live under a tenth of a second (an unpublished measurement). Sealed, every
  control store client of the relay process arms those deadlines on one shared thread
  (``mesh/control/deadline_watch.py``); what happens at a deadline (the socket is shut down) is unchanged.
* ``worker_health_probe_ms`` (500 to 10000; only with sealed ``worker_processes``): the relay's supervisor
  starts a worker again when its process EXITS. A worker that is alive and does not serve (stopped, hung)
  keeps its share of the public port: the kernel goes on handing it its share of new connections, and the
  learners on them get no answer. Sealed, every worker also listens on a local socket of its own, the
  supervisor calls it once per period, and a worker that gives no answer at all to three calls in a row
  is ended by its pid (its share of the port goes to the other workers at once) and started again.
* ``forward_close_grace_ms`` (250 to 10000): a relay's channel to another relay is replaced by a new
  generation when it fails, and the retired one is closed as soon as its last user returns it. A user
  that has just asked the channel whether it is ready leaves the network library's connectivity thread
  behind for a moment; closed under it, that thread dies with ``ValueError: ... Channel closed!`` and a
  traceback that no component logs and no rule of the ladder explains (the one line that failed rung
  ``s02_s202``, four seconds after a relay was killed). Sealed, a retired channel is closed this long
  after its last user returned it. No request uses a retired channel either way.
"""
from __future__ import annotations

import hashlib
import logging
from collections.abc import Mapping
from pathlib import Path

from mesh.wire.status import DynError, DynStatus as D

KEY = "relay_capacity"
LIBRARY = "libmesh_wire_math_sealed.so"
SUB_KEYS = ("v", "native_encoder", "native_encoder_sha256", "shard_follower_poll_ms", "shard_leader_tick_ms",
            "mirror_pull_min_ms", "switch_interval_us", "store_deadline_watch", "worker_health_probe_ms",
            "forward_close_grace_ms")
WORKER_HEALTH_PROBE_MS = (500, 10000)
FORWARD_CLOSE_GRACE_MS = (250, 10000)
MIRROR_PULL_MIN_MS = (1000, 10000)
SWITCH_INTERVAL_US = (500, 5000)
SHARD_FOLLOWER_POLL_MS = (100, 2000)
SHARD_LEADER_TICK_MS = (100, 1000)

log = logging.getLogger(__name__)


def _refuse(detail: str):
    raise DynError(D.RECORD_REJECTED, f"relay_tier_policy.{KEY}: {detail}")


def validate(value) -> dict:
    """The sealed block: ``{"v": 1}`` plus any of the sub-keys of the module text, nothing else."""
    if not isinstance(value, Mapping) or type(value.get("v")) is not int or value["v"] != 1:
        _refuse("must be a map with v: 1")
    extra = sorted(set(value) - set(SUB_KEYS))
    if extra:
        _refuse(f"unknown keys {extra}")
    if len(value) < 2:
        _refuse("seals nothing: at least one sub-key beside v")
    if "native_encoder" in value and value["native_encoder"] is not True:
        _refuse("native_encoder must be true when present")
    if "native_encoder_sha256" in value:
        h = value["native_encoder_sha256"]
        if value.get("native_encoder") is not True:
            _refuse("native_encoder_sha256 without native_encoder")
        if type(h) is not str or len(h) != 64 or any(c not in "0123456789abcdef" for c in h):
            _refuse("native_encoder_sha256 must be 64 lower-case hex characters")
    if "store_deadline_watch" in value and value["store_deadline_watch"] is not True:
        _refuse("store_deadline_watch must be true when present")
    for name, (lo, hi) in (("shard_follower_poll_ms", SHARD_FOLLOWER_POLL_MS),
                           ("shard_leader_tick_ms", SHARD_LEADER_TICK_MS),
                           ("mirror_pull_min_ms", MIRROR_PULL_MIN_MS),
                           ("switch_interval_us", SWITCH_INTERVAL_US),
                           ("worker_health_probe_ms", WORKER_HEALTH_PROBE_MS),
                           ("forward_close_grace_ms", FORWARD_CLOSE_GRACE_MS)):
        if name in value and (type(value[name]) is not int or not lo <= value[name] <= hi):
            _refuse(f"{name} must be an integer in {lo}..{hi}")
    return dict(value)


def worker_health_probe_s(run_object) -> float | None:
    """The sealed period of the relay's probe of its worker processes in seconds; None when not sealed."""
    block = settings(run_object)
    if block is None or "worker_health_probe_ms" not in block:
        return None
    return block["worker_health_probe_ms"] / 1000.0


def switch_interval_s(run_object) -> float | None:
    """The sealed interpreter switch interval of a relay process in seconds; None when it is not sealed."""
    block = settings(run_object)
    if block is None or "switch_interval_us" not in block:
        return None
    return block["switch_interval_us"] / 1e6


def mirror_pull_min_s(run_object) -> float | None:
    """The sealed least time between two pulls of one fragment's records from its home, in seconds; None
    when it is not sealed."""
    block = settings(run_object)
    if block is None or "mirror_pull_min_ms" not in block:
        return None
    return block["mirror_pull_min_ms"] / 1000.0


def shard_poll(run_object) -> tuple[float | None, float | None] | None:
    """(follower poll seconds or None, leader tick seconds or None) of the sealed block; None when neither
    is sealed. What ``DataService`` takes as ``capacity_poll``."""
    block = settings(run_object)
    if block is None or not ("shard_follower_poll_ms" in block or "shard_leader_tick_ms" in block):
        return None
    f, l = block.get("shard_follower_poll_ms"), block.get("shard_leader_tick_ms")
    return (None if f is None else f / 1000.0, None if l is None else l / 1000.0)


def settings(run_object) -> dict | None:
    """The validated sealed block of a run object (or policy copy), or None when it is not sealed."""
    pol = run_object.get("relay_tier_policy") if isinstance(run_object, Mapping) else None
    block = pol.get(KEY) if isinstance(pol, Mapping) else None
    return None if block is None else validate(block)


def library_path() -> Path:
    from mesh.wire import _cbor_native
    return Path(_cbor_native.__file__).with_name(LIBRARY)


def _install_native_encoder(block: Mapping, *, require_digest: bool = False) -> str:
    """Returns what this process encodes with now: 'native', 'native (already)' or 'pure'.

    When ``require_digest`` is True (production runs), refuses to load without a sealed
    ``native_encoder_sha256``. Always refuses symlinks and mismatched SHA-256 digests.
    """
    from mesh.wire import _cbor_native, cbor
    if cbor._native_container_encode is not None:
        return "native (already)"
    path = library_path()
    want = block.get("native_encoder_sha256")
    if require_digest and not want:
        log.error("RELAY_CAPACITY native_encoder: sealed without native_encoder_sha256 in production; "
                  "refusing unpinned library (the pure encoder stays)")
        return "pure"
    if path.is_symlink():
        log.error("RELAY_CAPACITY native_encoder: %s is a symlink; refusing to load (the pure encoder stays)", path)
        return "pure"
    if want is not None:
        try:
            have = hashlib.sha256(path.read_bytes()).hexdigest()
        except OSError:
            have = None
        if have != want:
            log.error("RELAY_CAPACITY native_encoder: %s does not have the sealed SHA-256 (found %s); "
                      "the pure encoder stays", path.name, have)
            return "pure"
    encoder = _cbor_native.container_encoder(cbor.MAX_DEPTH, LIBRARY)
    if encoder is None:
        log.warning("RELAY_CAPACITY native_encoder is sealed and %s is missing or unusable; "
                    "the pure encoder stays (slower, same bytes)", path)
        return "pure"
    cbor._native_container_encode = encoder
    log.info("RELAY_CAPACITY native_encoder: canonical encoding by %s", path.name)
    return "native"


def activate(run_object) -> dict | None:
    """Called once by a relay process with its verified run object. Sealed: applies the sub-keys in this
    process and returns what was applied. Not sealed: does nothing at all and returns None."""
    block = settings(run_object)
    if block is None:
        return None
    applied = {}
    is_prod = isinstance(run_object, Mapping) and not bool(run_object.get("proof_run"))
    if block.get("native_encoder") is True:
        applied["native_encoder"] = _install_native_encoder(block, require_digest=is_prod)
    if block.get("store_deadline_watch") is True:
        applied["store_deadline_watch"] = _install_store_deadline_watch()
    if "forward_close_grace_ms" in block:
        from mesh.runtime.backbone.dyn_relay import failover as _failover
        _failover.RelayChannel.close_grace_s = block["forward_close_grace_ms"] / 1000.0
        applied["forward_close_grace_ms"] = block["forward_close_grace_ms"]
    return applied


_STORE_DEADLINE_WATCH = None


def uninstall_store_deadline_watch() -> None:
    """Tests only: the control store client builds timer threads again."""
    from mesh.control import client as _client
    import threading as _threading
    _client.EtcdControlStore._deadline_watch = None
    _client.EtcdControlStore._deadline_timer = staticmethod(lambda delay, fn: _client.threading.Timer(delay, fn))


def _install_store_deadline_watch() -> str:
    """Every control store client of this process arms its deadlines on one shared thread."""
    global _STORE_DEADLINE_WATCH
    from mesh.control import client as _client
    from mesh.control.deadline_watch import DeadlineWatch
    if _STORE_DEADLINE_WATCH is None:
        _STORE_DEADLINE_WATCH = DeadlineWatch()
    if getattr(_client.EtcdControlStore, "_deadline_watch", None) is not _STORE_DEADLINE_WATCH:
        _client.EtcdControlStore._deadline_watch = _STORE_DEADLINE_WATCH
        _client.EtcdControlStore._deadline_timer = staticmethod(_STORE_DEADLINE_WATCH.timer)
        log.info("RELAY_CAPACITY store_deadline_watch: control store deadlines on one thread")
        return "one thread"
    return "one thread (already)"
