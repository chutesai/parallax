"""Sealed ``relay_tier_policy.wide_area``: time limits for links that cross regions and home internet.

Without the key nothing here runs: every reader gets ``None`` and keeps the value it had before the key.

Every real test of this system before 2026-12-18 ran on one machine or one LAN. With a delay proxy on every
link (ops/launch/fine3/wan_shim; unpublished engineering notes, unpublished engineering notes) the limits below were found to hold
only for round trips of a few tens of milliseconds. Each field replaces ONE such limit; a field that is
absent leaves its limit as it was. All are integers.

* ``connect_deadline_ms`` (1000 to 30000): the time ONE connection attempt (TCP, TLS and the HTTP/2 opening
  together: three round trips) is given on the learner's relay client (mesh/participant/rpc.py) and on the
  relays' routes to each other (mesh/runtime/backbone/dyn_relay/failover.py). Before: 250 ms, because the
  library takes its connection attempt deadline from ``grpc.min_reconnect_backoff_ms`` and both files set
  that to 250 to reconnect quickly; a learner more than about 110 ms from its relay never connected. The
  wait BETWEEN attempts (250 ms at first, at most 5 s) is not changed by this field: a refused connection is
  still tried again after 250 ms.
* ``join_fanout`` (2 to 16): at a learner's start, exchanges that do not depend on each other go out
  together, at most this many at once, instead of one after the other: the connections to the relays of
  its pool are opened together and waited for (mesh/participant/session.py, RelayPool), the trunk
  lane's connections to every relay are opened together (mesh/runtime/backbone/trunk_transport.py,
  open_channels), and the simulator's learner reads all trunk heads in one batched request and the
  fragments' records side by side. The same signed objects are fetched and verified; only the order in
  time changes. Before: about 130 exchanges one after the other before the first training step
  (unpublished engineering notes has the count by phase).
* ``relay_band_ms`` (5 to 500): the learner measures its round trip to every relay of the signed relay set
  at its start (two requests each, all relays at once) and uses relays nearest first, in steps of this
  many ms counted from the nearest; relays in one step are equally near and the learner's key chooses
  among them
  (mesh/participant/relay_latency.py). Its session, its grant requests, its expert lane and its trunk
  lane then go to near relays, and a relay that fails or is full (sealed
  learner_tier.max_learners_per_relay) is followed by the next nearest. Before: a hash of the learner's
  key chose among ALL relays.
* ``relay_probe_s`` (10 to 3600; with ``relay_band_ms``): the measurement is repeated this often, and a
  learner whose relays are a whole step farther than the nearest that answers moves back.
* ``nearest_relays`` (1 to 64; with ``relay_band_ms``): the trunk lane reads from and sends to this many of
  the nearest relays instead of all of them (absent: 3), and keeps connections to those only.
* ``head_reads_together`` (1): a head publication's control store reads that are at one revision anyway
  are made in fewer requests: the key inventory of ALL partitions in one read-only transaction per 64
  ranges (mesh/control/heads.py; needs relay_tier_policy.head_sections.batched_inventory, which already
  does so per partition), and the change token of all partitions in one request with pages of 2,048 keys
  instead of one request per partition with pages of 128 (mesh/runtime/backbone/dyn_relay/runtime.py).
  The same rows at the same revision. Before: about 125 reads one after the other per publication, each
  a round trip to a control store voter and, with voters in several regions, a round among the voters.
* ``member_reads_together`` (1): the corpus server's check of a request's signer (kept 5 s per signer) reads
  its control store rows (the participant row, the fences, the learner session, the admission log head, the
  revocation and the admission record) in one read-only transaction instead of seven reads one after the
  other (mesh/data/canon_server.py). The same rows at one revision. With voters in several regions each
  read is a round among the voters. (Measured: 7 requests become 2. It did NOT by itself make a 256 learner
  fleet with voters in three regions train: unpublished engineering notes section 5.3.)
* ``keepalive_s`` (10 to 120): the learner's relay client and its trunk lane send a transport ping on an
  otherwise silent connection this often (mesh/participant/rpc.py, mesh/runtime/backbone/trunk_transport.py).
  A home router forgets a connection that was silent for 30 to 120 s and tells nobody; the next request on
  it then waits for its whole deadline. Before: the relay client sent none; the trunk lane one every 20 s.
* ``keepalive_timeout_s`` (10 to 300; with ``keepalive_s``): how long a ping may go unanswered before the
  connection is given up. Before: the library's 20 s, which a large upload on a slow uplink exceeds (the
  answer waits behind the upload) and so ends the upload.
* ``store_attempt_ms`` (500 to 60000): the longest ONE control store voter may take to accept a relay's
  connection, and to answer a READ, before the relay asks the next voter (mesh/control/client.py). Before:
  the whole deadline of the call, or with no deadline the sealed ``limits.rpc_query_deadline_ms`` (540 s in
  the production template): a voter host that is switched off answers nothing, and every call of a relay
  that lists it first waited that long and never reached the voters that were up. A request that changes
  the store is not cut short after it was sent (its outcome would be unknown); only its connection is.
* ``store_home_s`` (5 to 3600): a relay whose calls moved to another control store voter than the first of
  its list (the nearest, when the list is given nearest first) tries the first again after this long
  (mesh/runtime/backbone/dyn_relay/runtime.py, MeteredControlStore). Before: the voter that answered last
  stayed first until it failed itself, so one slow moment of the near voter left the relay on a voter in
  another region for good.
* ``relay_store_fanout`` (2 to 16): control store operations of a relay that are independent of each other
  are made side by side, at most this many at once: the compare-and-delete of each departed session's
  pointer at the end of a vouch commit (mesh/control/learner_tier.py). Before: one after the other, two
  store round trips each, while the next vouch (every learner's session proof on that relay) waited.
* ``peer_probe_ms`` (250 to 10000): the least time a relay gives the first probe of another relay
  (mesh/runtime/backbone/dyn_relay/failover.py, peer_alive) and the time of the grant shard balance's
  reachability probe (dyn_relay/shard_balance_wiring.py). Before: 0.25 s and 0.4 s; a first request on a
  new connection to a relay 230 ms away needs 0.92 s, so far relays were skipped as candidates and never
  given a shard.
* ``admit_connect_retry_s`` (1 to 600): the join command's admission request that got NO answer (connection
  refused, cut or timed out) is followed by a freshly signed request, after pauses doubling from 1 s, for at
  most this long (mesh/control/open_admission_cli.py). Before: one stall on a home link ended the join; only
  the service's own "busy" answers (429, 503) were waited out.
* ``grant_queue_ms`` (1000 to 30000): the longest a grant Issue or Complete waits in a relay's grant queue
  and its commit before it is answered "deadline" (mesh/runtime/backbone/dyn_handlers/g.py,
  ``_effective_deadline``). Before: a fixed 4.2 s (0.85 of a 5 s query deadline), whatever the run sealed as
  ``limits.rpc_query_deadline_ms``; the bound stays under 0.85 of that sealed deadline as before. With the
  control store's voters in several regions one commit is a round among the voters and a batch of
  completions waited longer than 4.2 s (unpublished engineering notes). A CLIENT that gives a grant call less time than
  this must be given more, or it asks again while its first request is still in the queue.
* ``anchor_reads_together`` (1): a process that checks admissions against the signed head (the corpus
  servers, the trunk homes, the validators' readers: mesh/control/open_admission.py,
  ``make_store_head_log_head_provider``) reads a NEW head's delivery once: the callers that arrive while one
  of them reads wait for its answer. Before: every caller read the same delivery for itself (with sealed
  head sections: up to ``full_every`` documents each), and with 64 checking threads and a store whose rounds
  take 50 to 250 ms the corpus origin answered nobody. The same bytes are verified; nothing is kept longer.
  And the admission reader's question "does any log entry exist" (asked on every check while the run has no
  admission log head) is put to the store BEFORE the reader's lock is taken, not while holding it: before,
  that one read was a line the whole process stood in.
"""
from __future__ import annotations

from collections.abc import Mapping

from mesh.wire.status import DynError, DynStatus as D

KEY = "wide_area"
# field -> (lowest, highest). Every field but "v" is optional.
FIELDS: dict[str, tuple[int, int]] = {
    "connect_deadline_ms": (1000, 30000),
    "join_fanout": (2, 16),
    "relay_band_ms": (5, 500),
    "relay_probe_s": (10, 3600),
    "nearest_relays": (1, 64),
    "head_reads_together": (1, 1),
    "member_reads_together": (1, 1),
    "keepalive_s": (10, 120),
    "keepalive_timeout_s": (10, 300),
    "store_attempt_ms": (500, 60000),
    "store_home_s": (5, 3600),
    "relay_store_fanout": (2, 16),
    "peer_probe_ms": (250, 10000),
    "admit_connect_retry_s": (1, 600),
    "grant_queue_ms": (1000, 30000),
    "anchor_reads_together": (1, 1),
}
KEYS: tuple[str, ...] = ("v", *FIELDS)


def validate(value) -> dict:
    """The sealed block: ``{"v": 1, <field>: <integer in its range>, ...}``; at least one field, no other key."""
    ok = isinstance(value, Mapping) and type(value.get("v")) is int and value["v"] == 1 and len(value) > 1
    if ok:
        for name, v in value.items():
            if name == "v":
                continue
            bounds = FIELDS.get(name)
            if bounds is None or type(v) is not int or not bounds[0] <= v <= bounds[1]:
                ok = False
                break
    if not ok:
        raise DynError(D.RECORD_REJECTED,
                       f"relay_tier_policy.{KEY} must be {{v: 1, ...}} with at least one of "
                       + ", ".join(f"{k}: {lo}..{hi}" for k, (lo, hi) in FIELDS.items()))
    return dict(value)


def settings(run_object) -> dict | None:
    """The validated sealed block of a run object, or None when it is not sealed."""
    pol = run_object.get("relay_tier_policy") if isinstance(run_object, Mapping) else None
    block = pol.get(KEY) if isinstance(pol, Mapping) else None
    return None if block is None else validate(block)


def keepalive_options(run_object) -> list[tuple[str, int]]:
    """Channel options for the sealed keepalive (empty when ``keepalive_s`` is not sealed)."""
    block = settings(run_object) or {}
    if "keepalive_s" not in block:
        return []
    out = [("grpc.keepalive_time_ms", int(block["keepalive_s"]) * 1000),
           ("grpc.keepalive_permit_without_calls", 1),
           ("grpc.http2.max_pings_without_data", 0)]
    if "keepalive_timeout_s" in block:
        out.append(("grpc.keepalive_timeout_ms", int(block["keepalive_timeout_s"]) * 1000))
    return out


def value(run_object, field: str) -> int | None:
    """One sealed field, or None when the block or the field is not sealed (the reader keeps its old limit)."""
    if field not in FIELDS:
        raise KeyError(field)
    block = settings(run_object)
    return None if block is None else block.get(field)
