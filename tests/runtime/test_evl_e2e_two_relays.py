"""End-to-end Expert Version Log: REAL relays, REAL client, two regions.

Reproduces the two 51f5 launch failures with production components only
(no fake log, no fake stub):

  * a non-home relay (relay_a) fenced every legitimate owner because it held
    no assignment record and ran identity math fail-closed;
  * relay banks start EMPTY (wire-free genesis publishes nothing), so an
    owner's first patch parked forever and consumers got nothing.

Topology: two in-process BackboneServicers -- relay_d (the assignment /
plane home: it sorts first in the pinned relay set) and relay_a (non-home) --
peered over their transport endpoints with the logical identity pin
(MESH_BACKBONE_CSRDA_RELAYS), MESH_BACKBONE_EVL=1. An OWNER client
(mesh/runtime/backbone/client.py, MESH_EVL=1) registered on RELAY_A publishes
through send_state -> PublishState; a CONSUMER client registered on RELAY_D
syncs through the client's own SyncExperts entry (_evl_sync_once).

Run:  uv run python -m pytest -q tests/runtime/test_evl_e2e_two_relays.py
"""

from __future__ import annotations

import json
import socket
import threading
import time

import pytest
import torch

from mesh.runtime.async_expert_state import (
    ExpertStateArtifact,
    ExpertStateKey,
    active_state_root,
)
from mesh.runtime.backbone.client import (
    BackboneConnection,
    BackboneError,
    BackboneExpertMesh,
)
from mesh.runtime.backbone.server import BackboneConfig, serve
from mesh.runtime.federated_relora_state import (
    decode_federated_expert_state,
    encode_federated_expert_state,
    federated_expert_state_checksum,
)

RUN = "p8b-evl-e2e"
CODEC = "federated-relora-state-v2"
WORLD = 4                      # identity era: expert e is owned by composer e % 4
EXPERT = 1
KEY = ExpertStateKey(layer_index=1, expert_id=EXPERT)
OWNER = EXPERT % WORLD         # composer 1
STRANGER = (OWNER + 1) % WORLD  # composer 2, never the owner of EXPERT
CONSUMER = 3
NUMEL = 40
SCALE = 2
ALPHAS = torch.tensor([0.5, 0.25], dtype=torch.float32)
CARRY = torch.zeros(6, dtype=torch.bfloat16)
SEQS = torch.full((WORLD,), -1, dtype=torch.int64)


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def _wait(predicate, timeout=20.0, interval=0.05):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(interval)
    return bool(predicate())


def _codes(seed: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return torch.randint(-1, 2, (NUMEL,), dtype=torch.int8, generator=g)


def _checksum(codes: torch.Tensor) -> str:
    return federated_expert_state_checksum(codes, ALPHAS, CARRY, scale_version=SCALE)


def _keyframe(codes: torch.Tensor, *, version: int, update_id: str) -> ExpertStateArtifact:
    encoded = encode_federated_expert_state(
        torch.empty(0, dtype=torch.int8), codes, ALPHAS, CARRY, kind="keyframe",
        base_version=-1, new_version=version, scale_version=SCALE,
        contribution_sequences=SEQS,
    )
    return ExpertStateArtifact.create(
        run_id=RUN, membership_epoch=0, key=KEY, kind="keyframe", codec=CODEC,
        base_version=-1, new_version=version, update_id=update_id,
        source_step=version * 10, activation_step=version * 10,
        base_checksum="", new_checksum=encoded.state_checksum,
        payload=encoded.payload,
    )


def _patch(old: torch.Tensor, new: torch.Tensor, *, base_version: int,
           update_id: str) -> ExpertStateArtifact:
    encoded = encode_federated_expert_state(
        old, new, ALPHAS, CARRY, kind="patch", base_version=base_version,
        new_version=base_version + 1, scale_version=SCALE,
        contribution_sequences=SEQS,
    )
    return ExpertStateArtifact.create(
        run_id=RUN, membership_epoch=0, key=KEY, kind="patch", codec=CODEC,
        base_version=base_version, new_version=base_version + 1,
        update_id=update_id, source_step=(base_version + 1) * 10,
        activation_step=(base_version + 1) * 10,
        base_checksum=_checksum(old), new_checksum=encoded.state_checksum,
        payload=encoded.payload,
    )


# ------------------------------------------------------- trainer doubles --
# The controller is the trainer's fold engine (a torch model); the relay and
# the transport are the components under test. The receiver double installs
# through the SAME codec the trainer uses and exposes exactly what the real
# client reads: sync_view(), receive_state(), _repair_required, _known.


class _Receiver:
    def __init__(self) -> None:
        self._lock = threading.RLock()
        self.codes: dict[str, torch.Tensor] = {}
        self.versions: dict[str, int] = {}
        self.checksums: dict[str, str] = {}
        self._repair_required: set = set()
        self._known: dict[str, str] = {}
        self.installed: list = []

    def sync_view(self):
        with self._lock:
            have = sorted(
                (k, int(self.versions[k]), str(self.checksums[k]))
                for k in self.versions
            )
            return active_state_root(have), have, 0

    def root(self) -> str:
        return self.sync_view()[0]

    def install(self, artifact: ExpertStateArtifact) -> bool:
        manifest = artifact.manifest
        key = manifest.key.wire_key
        with self._lock:
            if manifest.idempotency_key in self._known:
                return False
            if manifest.kind == "keyframe":
                decoded = decode_federated_expert_state(
                    artifact.payload, torch.empty(0, dtype=torch.int8),
                    expected_kind="keyframe", expected_base_version=-1,
                    expected_new_version=int(manifest.new_version),
                    expected_state_checksum=str(manifest.new_checksum),
                    device="cpu",
                )
            else:
                if self.versions.get(key) != int(manifest.base_version):
                    return False
                decoded = decode_federated_expert_state(
                    artifact.payload, self.codes[key], expected_kind="patch",
                    expected_base_version=int(manifest.base_version),
                    expected_new_version=int(manifest.new_version),
                    expected_state_checksum=str(manifest.new_checksum),
                    device="cpu",
                )
            self.codes[key] = decoded.codes
            self.versions[key] = int(manifest.new_version)
            self.checksums[key] = str(decoded.state_checksum)
            self._known[manifest.idempotency_key] = manifest.payload_sha256
            self.installed.append((key, int(manifest.new_version), manifest.kind))
            return True


class _Bridge:
    def __init__(self) -> None:
        self._locations = {KEY: (0, EXPERT)}


class _Controller:
    """What the real client touches on a trainer: receive_state,
    state_receiver, bridge._locations, schedule_repair_keyframe."""

    def __init__(self) -> None:
        self.state_receiver = _Receiver()
        self.bridge = _Bridge()
        self.repair_requests: list = []
        self.repair_seen = threading.Event()

    def receive_state(self, artifact):
        return self.state_receiver.install(artifact)

    def receive_evidence(self, worker_id, artifact):
        return "ok"

    def schedule_repair_keyframe(self, key) -> bool:
        self.repair_requests.append(key)
        self.repair_seen.set()
        return True


# ----------------------------------------------------------------- fleet --


class _Fleet:
    def __init__(self, tmp_path, monkeypatch):
        ports = sorted((_free_port(), _free_port()))
        # The assignment / plane home is the FIRST sorted backbone: give
        # relay_d the endpoint that sorts first.
        eps = sorted(f"127.0.0.1:{p}" for p in ports)
        self.endpoints = {"relay_d": eps[0], "relay_a": eps[1]}
        monkeypatch.setenv("MESH_BACKBONE_EVL", "1")
        monkeypatch.setenv("MESH_BACKBONE_EVL_ANTI_ENTROPY_S", "2")
        monkeypatch.setenv("MESH_BACKBONE_EVL_GAP_REPAIR_COOLDOWN_S", "120")
        monkeypatch.setenv(
            "MESH_BACKBONE_CSRDA_RELAYS",
            ",".join(f"{r}={ep}" for r, ep in self.endpoints.items()),
        )
        monkeypatch.delenv("MESH_BACKBONE_VPC_ONLY", raising=False)
        monkeypatch.delenv("MESH_BACKBONE_VPC_SELF", raising=False)
        monkeypatch.delenv("MESH_EVL_BLOB_BASE_URL", raising=False)
        monkeypatch.setenv("MESH_EVL", "1")
        monkeypatch.delenv("MESH_EVL_RELAY", raising=False)
        self.servers = {}
        self.servicers = {}
        for region, ep in self.endpoints.items():
            peers = tuple(e for r, e in self.endpoints.items() if r != region)
            port = int(ep.rsplit(":", 1)[1])
            config = BackboneConfig(
                region=region, self_endpoint=ep, peers=peers, port=port,
                round_deadline_s=30.0, region_endpoints=dict(self.endpoints),
                workers=16, store_path=str(tmp_path / f"{region}.db"),
            )
            server, servicer = serve(config)
            self.servers[region] = server
            self.servicers[region] = servicer
        assert self.servicers["relay_a"]._assignment_authority() == self.endpoints["relay_d"]
        assert self.servicers["relay_d"].backbone_self == self.servicers["relay_d"]._assignment_authority()
        self.meshes: list = []

    def client(self, region: str, composer: int) -> BackboneExpertMesh:
        conn = BackboneConnection(
            endpoint=self.endpoints[region], run_id=RUN, composer_id=composer,
            node_id=composer, weight=1.0, region=region, world_size=WORLD,
            membership_epoch=0,
        )
        mesh = BackboneExpertMesh(conn, world_size=WORLD, poll_wait_ms=200)
        self.meshes.append((conn, mesh))
        return mesh

    def close(self):
        for conn, mesh in self.meshes:
            try:
                mesh.close()
            finally:
                conn.close()
        for region, server in self.servers.items():
            self.servicers[region].shutdown()
            server.stop(grace=0).wait()


def test_owner_on_non_home_relay_publishes_gap_repairs_and_consumer_syncs(tmp_path, monkeypatch):
    fleet = _Fleet(tmp_path, monkeypatch)
    relay_a = fleet.servicers["relay_a"]
    relay_d = fleet.servicers["relay_d"]
    try:
        owner_ctl = _Controller()
        owner = fleet.client("relay_a", OWNER)
        owner.attach_controller(owner_ctl)
        consumer_ctl = _Controller()
        consumer = fleet.client("relay_d", CONSUMER)
        consumer.attach_controller(consumer_ctl)

        # (a) Genesis gap: the owner's FIRST publication is v0->v1 against a
        # base no relay ever saw. It must be ACCEPTED (appended, parked),
        # never a NACK the owner would retry forever.
        codes0, codes1, codes2 = _codes(0), _codes(1), _codes(2)
        first = _patch(codes0, codes1, base_version=0, update_id="fold-1")
        result = owner.send_state(first)
        assert result["status"] == "stored" and result.get("evl") is True
        log_t = relay_a._evl[RUN]
        assert _wait(lambda: log_t.gapped_keys() == [KEY.wire_key])
        # Not fenced anywhere: relay_a runs the identity-era per-key check
        # with the roster the owner's Register carried.
        assert relay_a._metrics.get("evl_ingest_fenced", 0) == 0
        assert relay_a._metrics.get("evl_fence_roster_unknown_admitted", 0) == 0
        # The relay asked the owner for a keyframe through the mailbox lane
        # and the REAL client's poller handed it to the controller.
        assert _wait(lambda: relay_a._metrics.get("evl_gap_repair_requests", 0) >= 1)
        assert owner_ctl.repair_seen.wait(timeout=20.0)
        # Both relays can request the same repair after replication. Their
        # cooldowns are relay-local; delivery is not exactly once, and the
        # real controller deduplicates adoption by key.
        assert set(owner_ctl.repair_requests) == {KEY}
        assert owner.conn.metrics.get("repair_requests_enqueued", 0) >= 1
        # The parked patch replicated to the home relay too.
        assert _wait(lambda: RUN in relay_d._evl and relay_d._evl[RUN].last_lsn() >= 1)

        # (b) The owner answers with a (bumped) keyframe: base -1 seeds the
        # bank, the parked patch is superseded, the gap is gone -- on the
        # non-home relay AND, via replication, on the home relay.
        repair = _keyframe(codes2, version=2, update_id="repair-2")
        result = owner.send_state(repair)
        assert result["status"] == "stored"
        assert _wait(lambda: log_t.gapped_keys() == [] and log_t.tail().get(KEY.wire_key, (0, ""))[0] == 2)
        log_o = relay_d._evl[RUN]
        assert _wait(lambda: log_o.tail().get(KEY.wire_key, (0, ""))[0] == 2)
        assert log_o.root() == log_t.root()

        # (c) The consumer on the HOME relay: root-only probe (mismatch),
        # then want_all + have-vector -> the absolute lands through the
        # real client's install path; the next sync is a root match.
        installed, truncated = consumer._evl_sync_once()
        assert installed == 1 and not truncated
        assert consumer_ctl.state_receiver.installed == [(KEY.wire_key, 2, "keyframe")]
        assert consumer_ctl.state_receiver.checksums[KEY.wire_key] == _checksum(codes2)
        assert consumer_ctl.state_receiver.root() == log_o.root()
        again = consumer._evl_sync_once()
        assert again == (0, False)
        assert consumer.conn.metrics.get("evl_root_matches", 0) >= 1
        assert consumer.conn.metrics.get("evl_absolutes", 0) == 1

        # (d) A later owner patch v2->v3 reaches the consumer as the
        # owner's own single-step patch (a normal base+1 patch).
        codes3 = _codes(3)
        result = owner.send_state(_patch(codes2, codes3, base_version=2, update_id="fold-3"))
        assert result["status"] == "stored"
        assert _wait(lambda: log_o.tail().get(KEY.wire_key, (0, ""))[0] == 3)
        installed, _ = consumer._evl_sync_once()
        assert installed == 1
        assert consumer_ctl.state_receiver.versions[KEY.wire_key] == 3
        assert consumer_ctl.state_receiver.checksums[KEY.wire_key] == _checksum(codes3)
        assert consumer._evl_sync_once() == (0, False)
    finally:
        fleet.close()


def test_non_owner_is_fenced_on_both_relays_owner_is_not(tmp_path, monkeypatch):
    fleet = _Fleet(tmp_path, monkeypatch)
    relay_a = fleet.servicers["relay_a"]
    relay_d = fleet.servicers["relay_d"]
    try:
        frame = _keyframe(_codes(7), version=1, update_id="kf-1")
        for region in ("relay_a", "relay_d"):
            stranger = fleet.client(region, STRANGER)
            stranger.attach_controller(_Controller())
            with pytest.raises(BackboneError, match="evl_fenced"):
                stranger.send_state(frame)
        assert relay_a._metrics.get("evl_ingest_fenced_not_key_owner", 0) == 1
        assert relay_d._metrics.get("evl_ingest_fenced_not_key_owner", 0) == 1
        # Nothing entered either log.
        assert RUN not in relay_a._evl or relay_a._evl[RUN].keys_known() == 0
        assert RUN not in relay_d._evl or relay_d._evl[RUN].keys_known() == 0
        # The owner, on the NON-home relay, in the identity era: admitted.
        owner = fleet.client("relay_a", OWNER)
        owner.attach_controller(_Controller())
        assert owner.send_state(frame)["status"] == "stored"
        assert _wait(lambda: relay_a._evl[RUN].tail().get(KEY.wire_key, (0, ""))[0] == 1)
        assert relay_a._metrics.get("evl_ingest_fenced_not_key_owner", 0) == 1
    finally:
        fleet.close()
