"""The commit-once single-writer "publish" merge mode (gdn2c prereduce arm).

The prereduce leader ships ONE reduced payload per boundary through a
"<tag>-pr" round; every other node fetches it instead of the (N-1)-scaled
gather fan-in. That only works if:

  1. A publish round commits the moment the payload lands -- no completion
     wait against a participant set the round will never have.
  2. The committed bytes are fetchable from EVERY relay, including regions
     that never saw a contribution (no local Round shell exists there).
  3. The fence/tombstone arbitration applies unchanged: fence-first
     tombstones the key durably (publish refused forever), publish-first
     wins the fence (committed=True).
  4. A lost-ack retry of the same publish acks idempotently, and a SECOND
     writer can neither concatenate into nor replace the committed bytes.
  5. Storeless relays refuse the mode outright: commit-once and fence
     arbitration are only sound with a durable linearization point.
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_backbone import Fleet, _free_port  # noqa: E402

from mesh.runtime.backbone.client import (  # noqa: E402
    BackboneError,
    BackboneRDACollective,
)
from mesh.runtime.backbone.server import BackboneConfig, serve  # noqa: E402


def _collectives(fleet, *, regions=("relay_c", "relay_d")):
    conns = [
        fleet.connect(0, regions[0], node_id=0, node_count=2, weight=8.0),
        fleet.connect(8, regions[1], node_id=1, node_count=2, weight=8.0),
    ]
    colls = [
        BackboneRDACollective(
            conn, world_size=2, rank=i, deadline_s=20,
            round_namespace="-gdn2c-g0",
        )
        for i, conn in enumerate(conns)
    ]
    return conns, colls


def test_publish_commits_immediately_and_serves_every_region(tmp_path):
    fleet = _DurableFleet(
        ["relay_c", "relay_d"], world_size=16, tmp_path=tmp_path,
        deadline_s=30.0,
    )
    try:
        conns, colls = _collectives(fleet)
        # Pin BOTH cross-relay directions deterministically (the committer
        # is a hash of the round key):
        #   near_tag -- committer IS the publisher's relay, so the far
        #   region can only serve via the shell-less "-pr" pull;
        #   far_tag  -- committer is the OTHER relay, so the publish must
        #   partial-forward before it can commit.
        relay_c_ep = fleet.endpoints["relay_c"]
        servicer = fleet.servicers["relay_c"]

        def tag_with_committer(endpoint):
            for step in range(100, 900, 4):
                tag = f"b{step}-pr"
                key = colls[0].round_key_for_tag(tag)
                if servicer.committer_for(key) == endpoint:
                    return tag
            raise AssertionError("no candidate tag hashed to the relay")

        near_tag = tag_with_committer(relay_c_ep)
        far_tag = tag_with_committer(fleet.endpoints["relay_d"])
        payload = b"\x47\x44\x4e\x43-reduced-consensus" * 64
        started = time.monotonic()
        for tag in (near_tag, far_tag):
            status = colls[0].publish_round(tag, payload, timeout_s=20)
            assert status in ("committed", "accepted")
            # Fetchable from the publishing region AND from the region
            # that never saw a contribution, well inside the 30s round
            # deadline -- the whole point of publish mode.
            assert colls[1].fetch_committed(tag, wait_s=20) == payload
            assert colls[0].fetch_committed(tag, wait_s=20) == payload
        elapsed = time.monotonic() - started
        assert elapsed < 20.0, (
            f"publish rounds took {elapsed:.1f}s to serve -- deadline-"
            "committed instead of completing on first contribution"
        )
        # The reduced hop is byte-accounted on its own lane.
        assert conns[0].metrics.get("wan_tx_bytes.gdn2c_pr") == float(
            2 * len(payload)
        )
        assert conns[1].metrics.get("wan_rx_bytes.gdn2c_pr") == float(
            2 * len(payload)
        )
    finally:
        fleet.close()


def test_publish_and_contribute_account_every_attempt():
    """Per-attempt wire accounting: retries and failures are measured --
    the wan_lanes ledger judges the arm and must not flatter it."""
    import threading
    from types import SimpleNamespace

    import grpc

    from mesh.runtime.backbone.client import BackboneConnection

    class _FlakyError(grpc.RpcError):
        def code(self):
            return "UNAVAILABLE"

    class _FlakyStub:
        def __init__(self, failures):
            self.failures = failures
            self.calls = 0

        def Contribute(self, frames, timeout=None):
            for _frame in frames:
                pass
            self.calls += 1
            if self.calls <= self.failures:
                raise _FlakyError()
            return SimpleNamespace(error="", committed=True)

    conn = object.__new__(BackboneConnection)
    conn.run_id = "run"
    conn.composer_id = 0
    conn.node_id = 0
    conn.membership_epoch = 0
    conn.metrics = {}
    conn._metrics_lock = threading.Lock()
    conn.stub = _FlakyStub(failures=2)
    coll = BackboneRDACollective(
        conn, world_size=2, rank=0, deadline_s=10,
        round_namespace="-gdn2c-g0",
    )
    payload = b"reduced-bytes" * 8
    assert coll.publish_round("b8-pr", payload, timeout_s=30) == "committed"
    assert conn.metrics["wan_tx_bytes.gdn2c_pr"] == float(3 * len(payload))
    assert conn.metrics["publish_failures"] == 2.0
    assert conn.metrics["publishes"] == 1.0
    # contribute_only: a hard failure still records the attempt's bytes.
    import torch as _torch

    conn.stub = _FlakyStub(failures=10)
    try:
        coll.contribute_only(
            "b8", _torch.zeros(16, dtype=_torch.uint8),
            contribute_timeout_s=1.0,
        )
        raise AssertionError("transport failure must raise")
    except TimeoutError:
        pass
    assert conn.metrics["wan_tx_bytes.gdn2c"] == 16.0


def test_publish_retry_is_idempotent_and_second_writer_refused(tmp_path):
    fleet = _DurableFleet(
        ["solo"], world_size=8, tmp_path=tmp_path, deadline_s=30.0
    )
    try:
        conn = fleet.connect(0, "solo", node_id=0, node_count=1, weight=8.0)
        coll = BackboneRDACollective(
            conn, world_size=1, rank=0, deadline_s=20,
            round_namespace="-gdn2c-g0",
        )
        payload = b"reduced" * 32
        first = coll.publish_round("b4-pr", payload, timeout_s=20)
        assert first in ("committed", "accepted")
        # Lost-ack retry of the SAME bytes: acked as committed, and the
        # committed result is the original payload exactly once.
        retry = coll.publish_round("b4-pr", payload, timeout_s=20)
        assert retry in ("committed", "already")
        assert coll.fetch_committed("b4-pr", wait_s=10) == payload
        # A SECOND writer (different composer) gets the terminal answer;
        # its bytes never concatenate into or replace the committed result.
        other = BackboneRDACollective(
            fleet.connect(1, "solo", node_id=1, node_count=1, weight=8.0),
            world_size=1, rank=1, deadline_s=20,
            round_namespace="-gdn2c-g0",
        )
        assert other.publish_round(
            "b4-pr", b"impostor-bytes", timeout_s=20
        ) == "already"
        assert coll.fetch_committed("b4-pr", wait_s=10) == payload
    finally:
        fleet.close()


def test_conflicting_cross_relay_writers_poison_not_wedge(tmp_path):
    """r4#4/r3#5: conflicting publish writers meeting at the committer --
    different composers with mismatched geometry, or the same composer
    with different bytes -- must POISON the key terminally (durable
    tombstone, retired, unmapped). The old behavior raised inside absorb()
    and left the round wedged in a 250ms sweeper retry loop forever."""
    import time as _time

    import numpy as np

    from mesh.runtime.backbone.aggregate import GatherAccumulator
    from mesh.runtime.backbone.server import Round

    fleet = _DurableFleet(["solo"], world_size=8, tmp_path=tmp_path)
    try:
        conn = fleet.connect(0, "solo", node_id=0, node_count=1, weight=8.0)
        servicer = fleet.servicers["solo"]
        state = servicer._run("run")
        scenarios = {
            # (key, partial composer, partial payload): geometry conflict
            "rda-gather-gdn2c-g0-b40-pr": (
                7, np.ones(24, dtype=np.uint8)
            ),
            # same-composer different-bytes conflict
            "rda-gather-gdn2c-g0-b44-pr": (
                0, np.ones(16, dtype=np.uint8)
            ),
        }
        for key, (composer, payload) in scenarios.items():
            local = GatherAccumulator(16)
            local.add(np.zeros(16, dtype=np.uint8), composer_id=0)
            partial = GatherAccumulator(payload.size)
            partial.add(payload, composer_id=composer)
            rnd = Round(
                round_key=key, numel=16, dtype="u8",
                created_at=_time.monotonic(),
                deadline=_time.monotonic() + 30.0,
                local=local, merge="publish",
            )
            rnd.peer_partials["peer:far"] = partial
            with state.lock:
                state.rounds[key] = rnd
            assert servicer._try_commit(state, rnd) is False
            assert rnd.fenced is True
            assert rnd.committing is False, (
                f"{key}: committing latched -- fences and eviction defeated"
            )
            with state.lock:
                assert key not in state.rounds, (
                    f"{key}: poisoned shell left mapped (ready-set spin)"
                )
            assert servicer._round_is_retired(state, key)
            # DURABLE tombstone -- the in-memory retired ledger alone would
            # not survive a relay restart.
            assert servicer.store.round_dtype(
                run_id="run", round_key=key
            ) == "tombstone"
        # The tombstone is durable and terminal for late writers.
        coll = BackboneRDACollective(
            conn, world_size=1, rank=0, deadline_s=10,
            round_namespace="-gdn2c-g0",
        )
        assert coll.publish_round("b40-pr", b"late", timeout_s=10) == "already"
        assert coll.fetch_committed("b40-pr", wait_s=2) is None
    finally:
        fleet.close()


def test_publish_refuses_storeless_relays():
    """Fail-closed like the fence: no durable store, no publish mode."""
    fleet = Fleet(["solo"], world_size=8, deadline_s=30.0)
    try:
        conn = fleet.connect(0, "solo", node_id=0, node_count=1, weight=8.0)
        coll = BackboneRDACollective(
            conn, world_size=1, rank=0, deadline_s=10,
            round_namespace="-gdn2c-g0",
        )
        try:
            coll.publish_round("b2-pr", b"bytes", timeout_s=10)
            raise AssertionError("storeless publish must refuse loudly")
        except BackboneError as exc:
            assert "durable store" in str(exc)
    finally:
        fleet.close()


class _DurableFleet(Fleet):
    """Fleet whose relays run with a durable store (fence arbitration
    requires one -- production relays always have it)."""

    def __init__(self, regions, *, world_size, tmp_path, deadline_s=30.0):
        self.ports = {region: _free_port() for region in regions}
        self.endpoints = {r: f"127.0.0.1:{p}" for r, p in self.ports.items()}
        self.servers = {}
        self.servicers = {}
        for region in regions:
            peers = tuple(
                ep for r, ep in self.endpoints.items() if r != region
            )
            config = BackboneConfig(
                region=region,
                self_endpoint=self.endpoints[region],
                peers=peers,
                port=self.ports[region],
                round_deadline_s=deadline_s,
                region_endpoints=dict(self.endpoints),
                workers=16,
                store_path=str(tmp_path / f"store-{region}.db"),
            )
            server, servicer = serve(config)
            self.servers[region] = server
            self.servicers[region] = servicer
        self.world_size = world_size
        self.connections = []


def test_fence_first_tombstones_publish_forever(tmp_path):
    fleet = _DurableFleet(
        ["relay_c", "relay_d"], world_size=16, tmp_path=tmp_path
    )
    try:
        conns, colls = _collectives(fleet)
        # A drain fences the pr key before any publish landed: tombstone.
        assert colls[1].fence_round("b8-pr", wait_s=20) is False
        # The late publish can never create a second truth.
        status = colls[0].publish_round(
            "b8-pr", b"late-reduced-bytes", timeout_s=20
        )
        assert status == "already"
        assert colls[0].fetch_committed("b8-pr", wait_s=2) is None
        assert colls[1].fetch_committed("b8-pr", wait_s=2) is None
    finally:
        fleet.close()


def test_publish_first_wins_the_fence(tmp_path):
    fleet = _DurableFleet(
        ["relay_c", "relay_d"], world_size=16, tmp_path=tmp_path
    )
    try:
        conns, colls = _collectives(fleet)
        payload = b"winner-reduced-bytes" * 16
        status = colls[0].publish_round("b12-pr", payload, timeout_s=20)
        assert status in ("committed", "accepted")
        # Wait until the commit is visible before arbitrating, then the
        # fence MUST report committed (never tombstone a served result).
        assert colls[1].fetch_committed("b12-pr", wait_s=20) == payload
        assert colls[1].fence_round("b12-pr", wait_s=20) is True
        assert colls[0].fetch_committed("b12-pr", wait_s=10) == payload
    finally:
        fleet.close()


def test_unknown_merge_mode_fails_loudly_for_old_relays():
    """A relay predating publish mode must refuse, and the client must
    surface a redeploy instruction -- never silently degrade the arm."""
    from mesh.runtime.backbone import client as client_mod

    fleet = Fleet(["solo"], world_size=8, deadline_s=30.0)
    try:
        conn = fleet.connect(0, "solo", node_id=0, node_count=1, weight=8.0)
        coll = BackboneRDACollective(
            conn, world_size=1, rank=0, deadline_s=10,
            round_namespace="-gdn2c-g0",
        )
        # Simulate the old relay by hitting the real error path: an
        # unsupported merge string produces the server's canonical
        # "unknown merge mode" refusal.
        original = coll._contribute_frames

        def frames_with_bogus_mode(round_key, payload, merge):
            return original(round_key, payload, "publish_v999")

        coll._contribute_frames = frames_with_bogus_mode
        try:
            coll.publish_round("b16-pr", b"bytes", timeout_s=10)
            raise AssertionError("old-relay publish must refuse loudly")
        except client_mod.BackboneError as exc:
            assert "unknown merge mode" in str(exc)
            assert "redeploy" in str(exc)
    finally:
        fleet.close()
