"""EXPERT_VERSION_LOG.md client side: Stage A1-A4 and the §3.4 sync thread.

Unit tests drive `BackboneExpertMesh` internals with fake controllers and a
fake relay stub (no server): the shm hand-off storm fix, the sibling sweep
thread, the keyframe mail kind, repair requests in both directions, the
receiver root digest, and the SyncExperts consumer with inline payloads.
"""

from __future__ import annotations

import json
import threading
import time
import types

import pytest

from mesh.runtime.async_expert_state import (
    AsyncExpertStateReceiver,
    ExpertStateArtifact,
    ExpertStateKey,
    active_state_root,
)
from mesh.runtime.backbone import client as client_mod
from mesh.runtime.backbone.client import BackboneExpertMesh, _FANOUT_ALL_SLOT


# ------------------------------------------------------------------ helpers -


class _Conn:
    def __init__(self, composer_id=0, world_size=16, run_id="r1", epoch=0):
        self.composer_id = composer_id
        self.node_id = composer_id // 8
        self.run_id = run_id
        self.membership_epoch = epoch
        self.world_size = world_size
        self.metrics: dict[str, float] = {}
        self._metrics_lock = threading.Lock()
        self.stub = types.SimpleNamespace()
        self.endpoint = "127.0.0.1:9500"   # blob URLs on this host are allowed

    def record(self, name, value=1.0):
        with self._metrics_lock:
            self.metrics[name] = self.metrics.get(name, 0.0) + float(value)

    def record_wire(self, direction, lane, nbytes):
        self.record(f"wan_{direction}_bytes.{lane}", float(nbytes))


def _mesh(tmp_path, *, composer_id=0, world_size=16, shm=True, env=None,
          monkeypatch=None):
    if monkeypatch is not None:
        for k, v in (env or {}).items():
            monkeypatch.setenv(k, v)
    obj = object.__new__(BackboneExpertMesh)
    obj.conn = _Conn(composer_id=composer_id, world_size=world_size)
    obj.world_size = world_size
    obj.poll_wait_ms = 50
    obj.poll_interval_s = 0.05
    obj.deliver_timeout_s = 5.0
    obj._controller = None
    obj._stop = threading.Event()
    obj._shm_seen = set()
    obj._shm_dir = tmp_path if shm else None
    obj._mail_shm_dir = tmp_path if shm else None
    obj._node_poll = True
    obj._is_node_leader = composer_id % 8 == 0
    obj._sibling_poller = None
    obj._evl_enabled = (env or {}).get("MESH_EVL", "0") == "1"
    obj._evl_syncer = None
    obj._evl_last_relay_root = ""
    obj._repair_request_last_pass = 0.0
    obj._repair_request_sent_at = {}
    obj._wire_key_index = {}
    obj._epoch_nack_sent = {}
    obj._epoch_nackers = {}
    obj._launch_beacon_checked = time.time() + 1e9  # beacon check disabled
    obj._recv_split = False
    obj._decode_queue = None
    obj._relora_spill = False
    return obj


def _artifact(index: int, *, kind="patch", base=1, new=2, run="r1",
              payload=b"") -> ExpertStateArtifact:
    return ExpertStateArtifact.create(
        run_id=run,
        membership_epoch=0,
        key=ExpertStateKey(0, index),
        kind=kind,
        codec="test-codec",
        base_version=(base if kind == "patch" else -1),
        new_version=new,
        update_id=f"u{index}-{kind}-{new}",
        source_step=1,
        activation_step=2,
        base_checksum=(f"chk{index}-{base}" if kind == "patch" else ""),
        new_checksum=f"chk{index}-{new}",
        payload=payload or f"payload-{index}-{new}".encode(),
    )


class _Controller:
    """Fake controller: receive_state returns False for repeats (duplicate)."""

    def __init__(self):
        self.seen: list[str] = []
        self.closed = False
        self.scheduled: list[ExpertStateKey] = []
        self.state_receiver = types.SimpleNamespace(
            _repair_required=set(), _lock=threading.RLock()
        )
        self.bridge = types.SimpleNamespace(_locations={})

    def receive_state(self, artifact):
        idem = artifact.manifest.idempotency_key
        if idem in self.seen:
            return False
        self.seen.append(idem)
        return True

    def _drain_intake_closed(self):
        return self.closed

    def schedule_repair_keyframe(self, key):
        if key in self.scheduled:
            return False
        self.scheduled.append(key)
        return True


# ------------------------------------------------------------------- A1 -----


def test_shm_write_marks_own_file_seen_and_scan_never_reoffers(tmp_path):
    mesh = _mesh(tmp_path)
    ctl = _Controller()
    mesh._controller = ctl
    art = _artifact(3)
    mesh._shm_write(art.manifest.idempotency_key, art.to_bytes())
    # The writer holds this artifact already: its own scan must not offer it.
    assert len(list(tmp_path.glob("*.bin"))) == 1
    for _ in range(5):
        mesh._shm_scan()
    assert ctl.seen == []
    assert mesh.conn.metrics.get("state_shm_duplicates", 0) == 0


def test_shm_scan_marks_duplicate_seen_once_instead_of_retrying(tmp_path):
    """Another rank wrote the file; we install it once. A second offer
    (duplicate -> False with intake OPEN) is consumed, never retried."""
    mesh = _mesh(tmp_path)
    ctl = _Controller()
    mesh._controller = ctl
    art = _artifact(4)
    name = f"{art.manifest.idempotency_key}.bin"
    (tmp_path / name).write_bytes(art.to_bytes())
    mesh._shm_scan()
    assert ctl.seen == [art.manifest.idempotency_key]
    assert mesh.conn.metrics.get("state_received_shm") == 1.0
    # Pretend the seen-set was lost (bounded set pruning) -> re-offer once.
    mesh._shm_seen.clear()
    mesh._shm_scan()
    mesh._shm_scan()
    mesh._shm_scan()
    assert mesh.conn.metrics.get("state_shm_duplicates") == 1.0
    assert name in mesh._shm_seen
    assert len(ctl.seen) == 1


def test_shm_scan_keeps_refused_file_while_intake_closed(tmp_path):
    mesh = _mesh(tmp_path)
    ctl = _Controller()
    ctl.closed = True
    mesh._controller = ctl
    art = _artifact(5)
    name = f"{art.manifest.idempotency_key}.bin"
    (tmp_path / name).write_bytes(art.to_bytes())
    ctl.seen.append(art.manifest.idempotency_key)  # -> receive_state False
    mesh._shm_scan()
    assert name not in mesh._shm_seen
    assert mesh.conn.metrics.get("state_shm_deferred") == 1.0
    ctl.closed = False
    mesh._shm_scan()
    assert name in mesh._shm_seen


# ------------------------------------------------------------------- A2 -----


def test_sibling_sweep_runs_on_its_own_thread_and_poll_loop_skips_it(tmp_path):
    mesh = _mesh(tmp_path)
    calls = []

    def fake_sweep():
        calls.append(time.monotonic())
        return 1 if len(calls) < 3 else 0

    mesh._leader_poll_siblings = fake_sweep
    thread = threading.Thread(target=mesh._sibling_poll_loop, daemon=True)
    mesh._sibling_poller = thread
    thread.start()
    deadline = time.monotonic() + 3.0
    while len(calls) < 3 and time.monotonic() < deadline:
        time.sleep(0.02)
    mesh._stop.set()
    thread.join(timeout=2.0)
    assert len(calls) >= 3
    assert mesh.conn.metrics.get("sibling_poll_sweeps", 0) >= 3
    # The poll loop must not double-sweep when the thread exists.
    mesh._stop.clear()
    sweeps_before = len(calls)
    mesh._drain_once = lambda **kw: []
    mesh._ingest_poll_items = lambda items: mesh._stop.set()
    mesh._pump_repair_requests = lambda now: None
    mesh._ack_frozen_at = None
    mesh._poll_loop()
    assert len(calls) == sweeps_before


def test_leader_poll_siblings_returns_staged_count(tmp_path):
    mesh = _mesh(tmp_path)
    mesh._local_composer_ids = lambda: [0, 1]
    mesh._read_mail_ack = lambda cid: 0
    mesh._sibling_staged_through = lambda cid, ack: 0
    art = _artifact(6)
    mesh._drain_once = lambda **kw: [(1, types.SimpleNamespace(kind="state"), b"x")]
    mesh._write_poll_mail = lambda cid, seq, header, payload: None
    assert mesh._leader_poll_siblings() == 1
    mesh._mail_shm_dir = None
    assert mesh._leader_poll_siblings() == 0


# ------------------------------------------------------------------- A3 -----


def _capture_deliver(mesh):
    sent = []

    def fake_deliver(*, dest, payload, kind, idem, budget_s=None):
        if kind in ("repair_request", "epoch_nack"):
            assert budget_s == 30.0
        sent.append((dest, kind, idem, payload))
        return types.SimpleNamespace(accepted=True, duplicate=False, sequence=1, error="")

    mesh._deliver = fake_deliver
    return sent


def test_keyframes_travel_as_state_keyframe_and_patches_as_state(tmp_path, monkeypatch):
    monkeypatch.setenv("MESH_BACKBONE_STATE_FANOUT", "1")
    mesh = _mesh(tmp_path, shm=False)
    sent = _capture_deliver(mesh)
    mesh.send_state(_artifact(1, kind="keyframe", new=3))
    mesh.send_state(_artifact(2, kind="patch"))
    assert [(d, k) for d, k, _i, _p in sent] == [
        (_FANOUT_ALL_SLOT, "state_keyframe"),
        (_FANOUT_ALL_SLOT, "state"),
    ]


def test_send_state_batch_partitions_keyframes_out(tmp_path, monkeypatch):
    monkeypatch.setenv("MESH_BACKBONE_STATE_BATCH", "1")
    monkeypatch.setenv("MESH_BACKBONE_STATE_FANOUT", "1")
    mesh = _mesh(tmp_path, shm=False)
    sent = _capture_deliver(mesh)
    kf = _artifact(1, kind="keyframe", new=3)
    p1, p2 = _artifact(2), _artifact(3)
    mesh.send_state_batch([p1, p2, kf])
    kinds = [k for _d, k, _i, _p in sent]
    assert kinds == ["state_batch", "state_keyframe"]  # the run batches, then the keyframe
    # Order is preserved around a keyframe (Review r3 #5): a same-key patch
    # published AFTER the keyframe must still arrive after it.
    sent.clear()
    mesh.send_state_batch([p1, kf, p2])
    assert [k for _d, k, _i, _p in sent] == ["state", "state_keyframe", "state"]


def test_consumer_installs_state_keyframe_kind(tmp_path):
    mesh = _mesh(tmp_path, shm=False)
    ctl = _Controller()
    mesh._controller = ctl
    mesh._installed_through = 0
    mesh._ack_frozen_at = None
    art = _artifact(7, kind="keyframe", new=9)
    header = types.SimpleNamespace(kind="state_keyframe", idempotency_key="k7")
    mesh._install_item(11, header, art.to_bytes())
    assert ctl.seen == [art.manifest.idempotency_key]
    assert mesh._installed_through == 11


# ------------------------------------------------------------------- A4 -----


def test_repair_request_pump_sends_to_owner_with_cooldown(tmp_path, monkeypatch):
    monkeypatch.setenv("MESH_BACKBONE_REPAIR_REQUEST_S", "1")
    monkeypatch.setenv("MESH_BACKBONE_REPAIR_REQUEST_COOLDOWN_S", "100")
    mesh = _mesh(tmp_path, shm=False, composer_id=9, world_size=16)
    ctl = _Controller()
    mesh._controller = ctl
    sent = _capture_deliver(mesh)
    k_other = ExpertStateKey(0, 3)   # owner = physical_owner(3, 16)
    k_own = ExpertStateKey(0, 9)     # ours when physical_owner(9,16) == 9
    ctl.state_receiver._repair_required.update({k_other, k_own})
    owner_other = client_mod.physical_owner(3, 16)
    owner_own = client_mod.physical_owner(9, 16)
    mesh._pump_repair_requests(now=1000.0)
    dests = sorted(d for d, k, _i, _p in sent if k == "repair_request")
    expected = sorted({owner_other} | ({owner_own} if owner_own != 9 else set()))
    assert dests == expected
    body = json.loads([p for _d, k, _i, p in sent if k == "repair_request"][0])
    # start021: one mail per OWNER carrying every key asked of it (batched).
    assert body["requester"] == 9 and body["wire_keys"] and all(isinstance(k, str) for k in body["wire_keys"])
    assert mesh.conn.metrics.get("repair_requests_sent") == float(len(expected))
    # Within the cooldown: nothing new, even after the pass interval elapses.
    mesh._pump_repair_requests(now=1002.0)
    assert len([1 for _d, k, _i, _p in sent if k == "repair_request"]) == len(expected)
    # After the cooldown the key is asked for again.
    mesh._pump_repair_requests(now=1200.0)
    assert len([1 for _d, k, _i, _p in sent if k == "repair_request"]) == 2 * len(expected)


def test_repair_request_pump_is_rate_limited_and_bounded(tmp_path, monkeypatch):
    monkeypatch.setenv("MESH_BACKBONE_REPAIR_REQUEST_S", "30")
    mesh = _mesh(tmp_path, shm=False, composer_id=15, world_size=16)
    ctl = _Controller()
    mesh._controller = ctl
    sent = _capture_deliver(mesh)
    for i in range(200):
        ctl.state_receiver._repair_required.add(ExpertStateKey(0, i))
    mesh._pump_repair_requests(now=100.0)
    first = len(sent)
    assert 0 < first <= 64
    mesh._pump_repair_requests(now=110.0)   # inside the pass interval
    assert len(sent) == first


def test_owner_handles_repair_request_and_schedules_keyframe(tmp_path):
    mesh = _mesh(tmp_path, shm=False, composer_id=0)
    ctl = _Controller()
    key = ExpertStateKey(2, 5)
    ctl.bridge._locations[key] = (0, 5)
    mesh._controller = ctl
    mesh._installed_through = 0
    mesh._ack_frozen_at = None
    payload = json.dumps({"wire_key": key.wire_key, "requester": 9}).encode()
    header = types.SimpleNamespace(kind="repair_request", idempotency_key="rq")
    mesh._install_item(5, header, payload)
    assert ctl.scheduled == [key]
    assert mesh.conn.metrics.get("repair_requests_enqueued") == 1.0
    # The real scheduler is append-only (dedup happens at adoption on the
    # poll thread); a False return means "not our key".
    mesh._install_item(6, header, payload)
    assert mesh.conn.metrics.get("repair_requests_not_owner") == 1.0
    bad = json.dumps({"wire_key": "nope", "requester": 9}).encode()
    mesh._install_item(7, header, bad)
    assert mesh.conn.metrics.get("repair_requests_unknown_key") == 1.0
    mesh._install_item(8, header, b"garbage")
    assert mesh.conn.metrics.get("repair_requests_malformed") == 1.0
    assert mesh._installed_through == 8   # acked, never retained


# --------------------------------------------------------------- root() -----


def _receiver(n=4):
    keys = [ExpertStateKey(0, i) for i in range(n)]
    return AsyncExpertStateReceiver(
        active_versions={k: 1 for k in keys},
        active_checksums={k: f"c{k.expert_id}-1" for k in keys},
        prepare=lambda a: a,
        apply=lambda p: None,
    )


def test_receiver_root_matches_shared_function_and_tracks_installs():
    rx = _receiver()
    expected = active_state_root(
        (k.wire_key, 1, f"c{k.expert_id}-1") for k in rx.active_versions
    )
    assert rx.root() == expected
    assert rx.root() == expected  # cached
    key = ExpertStateKey(0, 2)
    # Staging advances the chain head (tail) before the apply lands; the
    # have-vector and root follow the head (r2 #3).
    staged = ExpertStateArtifact.create(
        run_id="r1", membership_epoch=0, key=key, kind="patch", codec="c",
        base_version=1, new_version=2, update_id="p2", source_step=1,
        activation_step=1, base_checksum="c2-1", new_checksum="c2-2", payload=b"q",
    )
    assert rx.stage(staged) is True
    changed = rx.root()
    assert changed != expected
    assert changed == active_state_root(
        (k.wire_key, rx._tail_versions[k], rx._tail_checksums[k])
        for k in rx._tail_versions
    )
    snap = dict((k, (v, c)) for k, v, c in rx.active_snapshot())
    assert snap[key.wire_key] == (2, "c2-2")
    root_now, snap2 = rx.root_and_snapshot()
    assert root_now == changed and snap2 == rx.active_snapshot()


# ----------------------------------------------------------- EVL sync -------


class _FakePb:
    class BlobRequest:
        def __init__(self, run_id="", cid=""):
            self.run_id, self.cid = run_id, cid

    class StateHave:
        def __init__(self, wire_key="", version=0, checksum=""):
            self.wire_key, self.version, self.checksum = wire_key, version, checksum

    class SyncExpertsRequest:
        def __init__(self, run_id="", composer_id=0, root="", want_all=False,
                     max_bytes=0, have=(), accept_jump_patches=False):
            self.run_id, self.composer_id, self.root = run_id, composer_id, root
            self.want_all, self.max_bytes, self.have = want_all, max_bytes, list(have)
            self.accept_jump_patches = accept_jump_patches


def _stream(root_match=False, items=(), truncated=False, relay_root="r", blob_base_url=""):
    """Relay contract: header first (root match ends there with done=true),
    then one message per ServeItem, then a done trailer."""
    head = types.SimpleNamespace(header=True, root_match=root_match, relay_root=relay_root,
                                 blob_base_url=blob_base_url, relay_lsn=1, keys_known=4,
                                 items=[], done=bool(root_match), truncated=False)
    msgs = [head]
    if root_match:
        return msgs
    for it in items:
        msgs.append(types.SimpleNamespace(header=False, items=[it], done=False, truncated=False))
    msgs.append(types.SimpleNamespace(header=False, items=[], done=True, truncated=truncated,
                                      total_bytes=sum(int(getattr(i, "nbytes", 0)) for i in items)))
    return msgs


def _serve_item(art: ExpertStateArtifact, inline=True):
    payload = art.to_bytes()
    return types.SimpleNamespace(
        wire_key=art.manifest.key.wire_key, kind=art.manifest.kind,
        cid="b2:" + __import__("hashlib").blake2b(payload, digest_size=32).hexdigest(),
        base_version=art.manifest.base_version, new_version=art.manifest.new_version,
        new_checksum=art.manifest.new_checksum, nbytes=len(payload),
        inline=inline, payload=payload if inline else b"",
    )


class _FakeStub:
    def __init__(self, responses):
        self.responses = list(responses)
        self.requests = []

    def SyncExperts(self, request, timeout=None):
        self.requests.append(request)
        resp = self.responses.pop(0)
        if isinstance(resp, types.SimpleNamespace):
            # Old flat shape in a test: render it as the relay's stream.
            resp = _stream(root_match=getattr(resp, "root_match", False),
                           items=list(getattr(resp, "items", []) or []),
                           truncated=getattr(resp, "truncated", False),
                           relay_root=getattr(resp, "relay_root", "r"))
        if isinstance(resp, Exception):
            raise resp
        return iter(resp)

    def PublishState(self, frames, timeout=None):
        frames = list(frames)
        self.requests.append(("publish", frames[0].header.kind if hasattr(frames[0], "header") else None))
        return types.SimpleNamespace(accepted=True, duplicate=False, sequence=25, error="")


def test_evl_sync_root_short_circuit_then_inline_install(tmp_path, monkeypatch):
    monkeypatch.setattr(client_mod, "pb", _FakePb)
    mesh = _mesh(tmp_path, shm=True, env={"MESH_EVL": "1"}, monkeypatch=monkeypatch)
    ctl = _Controller()
    rx = _receiver()
    ctl.state_receiver = rx
    mesh._controller = ctl
    cons = _artifact(1, kind="patch", base=1, new=5)     # consolidated 1 -> 5
    absolute = _artifact(2, kind="keyframe", new=7)
    stub = _FakeStub([
        types.SimpleNamespace(root_match=True, relay_root=rx.root(), items=[], truncated=False),
        types.SimpleNamespace(root_match=False, relay_root="x", items=[], truncated=False),
        types.SimpleNamespace(
            root_match=False, relay_root="y", truncated=False,
            items=[_serve_item(cons), _serve_item(absolute), _serve_item(_artifact(3), inline=False)],
        ),
    ])
    mesh.conn.stub = stub
    got, truncated = mesh._evl_sync_once()
    assert (got, truncated) == (0, False)
    assert mesh.conn.metrics.get("evl_root_matches") == 1.0
    got, truncated = mesh._evl_sync_once()
    assert got == 2
    assert [a for a in ctl.seen] == [cons.manifest.idempotency_key, absolute.manifest.idempotency_key]
    assert mesh.conn.metrics.get("evl_consolidated") == 1.0
    assert mesh.conn.metrics.get("evl_absolutes") == 1.0
    # The non-inline item had no url and the stub has no FetchBlob: counted
    # as a failed fetch, skipped, re-requested next sync.
    assert mesh.conn.metrics.get("evl_blob_fetch_failed") == 1.0
    assert "evl_item_failures" not in mesh.conn.metrics
    assert mesh.conn.metrics.get("evl_lag_versions_max") == 6.0  # keyframe 7 vs held 1
    # The second call carried the full have-vector.
    have = stub.requests[2].have
    assert len(have) == 4 and all(h.checksum for h in have)
    # Installed artifacts are handed to node-mates through shm.
    assert len(list(tmp_path.glob("*.bin"))) == 2


def test_evl_cid_mismatch_is_rejected(tmp_path, monkeypatch):
    monkeypatch.setattr(client_mod, "pb", _FakePb)
    mesh = _mesh(tmp_path, shm=False, env={"MESH_EVL": "1"}, monkeypatch=monkeypatch)
    ctl = _Controller()
    ctl.state_receiver = _receiver()
    mesh._controller = ctl
    item = _serve_item(_artifact(1))
    item.cid = "b2:" + "0" * 64
    stub = _FakeStub([
        types.SimpleNamespace(root_match=False, relay_root="x", items=[], truncated=False),
        types.SimpleNamespace(root_match=False, relay_root="x", items=[item], truncated=True),
    ])
    mesh.conn.stub = stub
    got, truncated = mesh._evl_sync_once()
    assert got == 0 and truncated is True
    assert mesh.conn.metrics.get("evl_cid_mismatches") == 1.0
    assert ctl.seen == []


def test_evl_legacy_state_rows_are_acked_and_ignored(tmp_path, monkeypatch):
    monkeypatch.setattr(client_mod, "pb", _FakePb)
    mesh = _mesh(tmp_path, shm=False, env={"MESH_EVL": "1"}, monkeypatch=monkeypatch)
    ctl = _Controller()
    ctl.state_receiver = _receiver()
    mesh._controller = ctl
    # Gating turns on only after the relay ANSWERED a SyncExperts (r2 #7).
    mesh.conn.stub = _FakeStub([
        types.SimpleNamespace(root_match=True, relay_root="r", items=[], truncated=False),
    ])
    assert mesh._evl_active() is False
    mesh._evl_sync_once()
    assert mesh._evl_active() is True
    assert mesh.conn.metrics.get("evl_confirmed") == 1.0
    mesh._installed_through = 0
    mesh._ack_frozen_at = None
    header = types.SimpleNamespace(kind="state", idempotency_key="legacy")
    mesh._install_item(3, header, _artifact(1).to_bytes())
    assert ctl.seen == []
    assert mesh.conn.metrics.get("evl_legacy_state_ignored") == 1.0
    assert mesh._installed_through == 3


def test_evl_gating_is_off_while_relay_lacks_sync_experts(tmp_path, monkeypatch):
    """Review r1 #8: never discard legacy rows the pull lane cannot replace."""
    mesh = _mesh(tmp_path, shm=False, env={"MESH_EVL": "1"}, monkeypatch=monkeypatch)
    mesh.conn.stub = types.SimpleNamespace()   # no SyncExperts
    ctl = _Controller()
    mesh._controller = ctl
    mesh._installed_through = 0
    mesh._ack_frozen_at = None
    art = _artifact(1)
    header = types.SimpleNamespace(kind="state", idempotency_key="legacy")
    mesh._install_item(3, header, art.to_bytes())
    assert ctl.seen == [art.manifest.idempotency_key]
    assert "evl_legacy_state_ignored" not in mesh.conn.metrics


def test_evl_publish_uses_publish_state_once(tmp_path, monkeypatch):
    mesh = _mesh(tmp_path, shm=False, env={"MESH_EVL": "1"}, monkeypatch=monkeypatch)
    stub = _FakeStub([])
    mesh.conn.stub = stub
    sent = _capture_deliver(mesh)
    result = mesh.send_state(_artifact(1, kind="keyframe", new=3))
    assert result["evl"] is True and result["destinations"] == 25
    assert sent == []  # no legacy fan-out
    assert stub.requests == [("publish", "state_keyframe")]


def test_evl_publish_refuses_when_relay_lacks_rpc(tmp_path, monkeypatch):
    """Review r1 #8: a legacy fan-out under MESH_EVL=1 would be ACK-discarded
    by every EVL consumer -- refuse loudly instead of losing state."""
    mesh = _mesh(tmp_path, shm=False, env={"MESH_EVL": "1"}, monkeypatch=monkeypatch)
    mesh.conn.stub = types.SimpleNamespace()  # no PublishState
    mesh._evl_stub_obj = types.SimpleNamespace()  # the EVL relay lacks it too
    sent = _capture_deliver(mesh)
    with pytest.raises(client_mod.BackboneError, match="PublishState"):
        mesh.send_state(_artifact(2))
    assert sent == []
    assert mesh.conn.metrics.get("evl_publish_unsupported") == 1.0


def test_evl_items_must_be_addressed_and_bound_to_their_metadata(tmp_path, monkeypatch):
    monkeypatch.setattr(client_mod, "pb", _FakePb)
    mesh = _mesh(tmp_path, shm=False, env={"MESH_EVL": "1"}, monkeypatch=monkeypatch)
    ctl = _Controller()
    ctl.state_receiver = _receiver()
    mesh._controller = ctl
    good = _serve_item(_artifact(1))
    unaddressed = _serve_item(_artifact(2)); unaddressed.cid = ""
    relabeled = _serve_item(_artifact(3)); relabeled.wire_key = "moe0.expert9"
    wrong_version = _serve_item(_artifact(4)); wrong_version.new_version = 99
    stub = _FakeStub([
        types.SimpleNamespace(root_match=False, relay_root="x", items=[], truncated=False),
        types.SimpleNamespace(root_match=False, relay_root="x", truncated=False,
                              items=[good, unaddressed, relabeled, wrong_version]),
    ])
    mesh.conn.stub = stub
    mesh._evl_sync_once()
    assert ctl.seen == [_artifact(1).manifest.idempotency_key]
    assert mesh.conn.metrics.get("evl_items_unaddressed") == 1.0
    assert mesh.conn.metrics.get("evl_metadata_mismatches") == 2.0


def test_evl_root_match_clears_stale_repair_debt(tmp_path, monkeypatch):
    monkeypatch.setattr(client_mod, "pb", _FakePb)
    mesh = _mesh(tmp_path, shm=False, env={"MESH_EVL": "1"}, monkeypatch=monkeypatch)
    ctl = _Controller()
    rx = _receiver()
    key = ExpertStateKey(0, 1)
    rx._invalidate_patch_tail(key)
    assert key in rx._repair_required
    ctl.state_receiver = rx
    mesh._controller = ctl
    mesh.conn.stub = _FakeStub([
        types.SimpleNamespace(root_match=True, relay_root=rx.root(), items=[], truncated=False),
    ])
    mesh._evl_sync_once()
    assert key not in rx._repair_required
    assert mesh.conn.metrics.get("evl_debt_cleared_on_root_match") == 1.0


def test_receiver_admits_exact_base_patch_as_chain_reroot():
    """Review r1 #9: a relay-consolidated patch starting at the receiver's
    active (version, checksum) re-roots a broken chain like a keyframe."""
    rx = _receiver()
    key = ExpertStateKey(0, 1)
    rx._invalidate_patch_tail(key)
    assert key in rx._repair_required
    wrong = ExpertStateArtifact.create(
        run_id="r1", membership_epoch=0, key=key, kind="patch", codec="c",
        base_version=7, new_version=8, update_id="w", source_step=1,
        activation_step=1, base_checksum="nope", new_checksum="c1-8", payload=b"x",
    )
    assert rx.stage(wrong) is False
    assert key in rx._repair_required
    good = ExpertStateArtifact.create(
        run_id="r1", membership_epoch=0, key=key, kind="patch", codec="c",
        base_version=1, new_version=5, update_id="evl-cons-1-5-77", source_step=1,
        activation_step=1, base_checksum="c1-1", new_checksum="c1-5", payload=b"y",
    )
    assert rx.stage(good) is True
    assert key not in rx._repair_required
    assert rx.metrics().get("repair_rerooted_by_patch") == 1.0


def test_receiver_refuses_owner_patch_at_exact_base_while_in_debt():
    """Only relay consolidations (update_id evl-cons-*) re-root; an owner
    patch at the same base stays refused until a keyframe (pinned legacy
    invariant, tests/runtime/test_async_expert_state.py)."""
    rx = _receiver()
    key = ExpertStateKey(0, 1)
    rx._invalidate_patch_tail(key)
    owner_patch = ExpertStateArtifact.create(
        run_id="r1", membership_epoch=0, key=key, kind="patch", codec="c",
        base_version=1, new_version=2, update_id="fold-2", source_step=1,
        activation_step=1, base_checksum="c1-1", new_checksum="c1-2", payload=b"z",
    )
    assert rx.stage(owner_patch) is False
    assert key in rx._repair_required


def test_repair_pump_failure_keeps_key_eligible_and_orders_never_asked_first(tmp_path, monkeypatch):
    monkeypatch.setenv("MESH_BACKBONE_REPAIR_REQUEST_S", "1")
    monkeypatch.setenv("MESH_BACKBONE_REPAIR_REQUEST_COOLDOWN_S", "100")
    mesh = _mesh(tmp_path, shm=False, composer_id=15, world_size=16)
    ctl = _Controller()
    mesh._controller = ctl
    keys = [ExpertStateKey(0, i) for i in range(3)]
    ctl.state_receiver._repair_required.update(keys)
    outcomes = {"fail": True}
    sent = []

    def fake_deliver(*, dest, payload, kind, idem, budget_s=None):
        # start021: one mail per owner; flatten its keys in send order.
        sent.extend(json.loads(payload)["wire_keys"])
        return types.SimpleNamespace(accepted=not outcomes["fail"], duplicate=False, sequence=1, error="")

    mesh._deliver = fake_deliver
    mesh._pump_repair_requests(now=100.0)
    # three keys -> three distinct owners -> three mails, each refused
    assert len(sent) == 3 and mesh.conn.metrics.get("repair_requests_failed") == 3.0
    assert mesh._repair_request_sent_at == {}          # failure never consumes the cooldown
    outcomes["fail"] = False
    mesh._pump_repair_requests(now=102.0)
    assert len(sent) == 6
    # Least-recently ATTEMPTED first (r2 #5): a key attempted long ago must
    # be served before the fresh ones.
    mesh._repair_request_attempt_at[keys[2].wire_key] = 0.0
    sent.clear()
    mesh._pump_repair_requests(now=300.0)
    assert sent[0] == keys[2].wire_key


def test_receiver_rearms_invalidated_identities_for_relay_retry():
    """Review r2 #1: after a chain break the relay re-serves the SAME cached
    consolidation (same update_id); it must not be deduped forever."""
    rx = _receiver()
    key = ExpertStateKey(0, 1)
    cons = ExpertStateArtifact.create(
        run_id="r1", membership_epoch=0, key=key, kind="patch", codec="c",
        base_version=1, new_version=4, update_id="evl-cons-1-4-9", source_step=1,
        activation_step=1, base_checksum="c1-1", new_checksum="c1-4", payload=b"k",
    )
    assert rx.stage(cons) is True            # staged, queued, identity known
    rx._invalidate_patch_tail(key)           # e.g. prepare failure -> debt
    assert cons.manifest.idempotency_key not in rx._known
    assert rx.stage(cons) is True            # the relay's retry re-roots
    assert key not in rx._repair_required


def test_receiver_reroot_respects_poison_floor():
    rx = _receiver()
    key = ExpertStateKey(0, 1)
    rx._invalidate_patch_tail(key)
    rx._poison_floor[key] = 5
    low = ExpertStateArtifact.create(
        run_id="r1", membership_epoch=0, key=key, kind="patch", codec="c",
        base_version=1, new_version=5, update_id="evl-cons-1-5-1", source_step=1,
        activation_step=1, base_checksum="c1-1", new_checksum="c1-5", payload=b"a",
    )
    assert rx.stage(low) is False
    high = ExpertStateArtifact.create(
        run_id="r1", membership_epoch=0, key=key, kind="patch", codec="c",
        base_version=1, new_version=6, update_id="evl-cons-1-6-2", source_step=1,
        activation_step=1, base_checksum="c1-1", new_checksum="c1-6", payload=b"b",
    )
    assert rx.stage(high) is True


def test_clear_repair_debt_is_cas_on_root():
    rx = _receiver()
    key = ExpertStateKey(0, 1)
    rx._invalidate_patch_tail(key)
    stale_root = "not-the-root"
    assert rx.clear_repair_debt(stale_root) == 0
    assert key in rx._repair_required
    assert rx.clear_repair_debt(rx.root()) == 1
    assert key not in rx._repair_required


def test_stale_consolidation_is_refused_without_invalidating_the_tail():
    """Review r3 #3: a consolidation whose base is not the current head was
    built from a stale snapshot; refuse it, never mark a healthy chain."""
    rx = _receiver()
    key = ExpertStateKey(0, 1)
    stale = ExpertStateArtifact.create(
        run_id="r1", membership_epoch=0, key=key, kind="patch", codec="c",
        base_version=0, new_version=3, update_id="evl-cons-0-3-4", source_step=1,
        activation_step=1, base_checksum="c1-0", new_checksum="c1-3", payload=b"s",
    )
    assert rx.stage(stale) is False
    assert key not in rx._repair_required
    assert rx.metrics()["stale_consolidation_refused"] == 1.0


def test_poisoned_debt_is_kept_and_patches_below_floor_refused():
    rx = _receiver()
    key = ExpertStateKey(0, 1)
    rx._invalidate_patch_tail(key)
    rx._poison_floor[key] = 4
    assert rx.clear_repair_debt(rx.root(), rx.revision()) == 0
    assert key in rx._repair_required
    assert rx.metrics()["repair_debt_kept_poisoned"] == 1.0
    low = ExpertStateArtifact.create(
        run_id="r1", membership_epoch=0, key=ExpertStateKey(0, 2), kind="patch",
        codec="c", base_version=1, new_version=2, update_id="p", source_step=1,
        activation_step=1, base_checksum="c2-1", new_checksum="c2-2", payload=b"l",
    )
    rx._poison_floor[ExpertStateKey(0, 2)] = 2
    assert rx.stage(low) is False
    assert rx.metrics()["poisoned_redeliveries"] == 1.0


def test_failed_consolidation_is_rearmed_for_the_relay_retry():
    """Review r3 #2: a consolidation whose prepare failed never entered
    _invalidated_ids; the tail invalidation must still forget its identity."""
    rx = _receiver()
    key = ExpertStateKey(0, 1)
    cons = ExpertStateArtifact.create(
        run_id="r1", membership_epoch=0, key=key, kind="patch", codec="c",
        base_version=1, new_version=4, update_id="evl-cons-1-4-9", source_step=1,
        activation_step=1, base_checksum="c1-1", new_checksum="c1-4", payload=b"k",
    )
    assert rx.stage(cons) is True
    rx._queued.clear()                      # simulate: taken in flight, then failed
    rx._invalidate_patch_tail(key)          # the rollback path's invalidation
    assert cons.manifest.idempotency_key not in rx._known
    assert rx.stage(cons) is True


def test_debt_clear_cas_uses_receiver_revision():
    rx = _receiver()
    key = ExpertStateKey(0, 1)
    rx._invalidate_patch_tail(key)
    root, have, rev = rx.sync_view()
    other = ExpertStateArtifact.create(
        run_id="r1", membership_epoch=0, key=ExpertStateKey(0, 3), kind="patch",
        codec="c", base_version=1, new_version=2, update_id="p3", source_step=1,
        activation_step=1, base_checksum="c3-1", new_checksum="c3-2", payload=b"o",
    )
    assert rx.stage(other) is True          # receiver moved: revision bumped
    assert rx.clear_repair_debt(root, rev) == 0
    assert key in rx._repair_required
    root2, _h, rev2 = rx.sync_view()
    assert rx.clear_repair_debt(root2, rev2) == 1


def test_evl_dials_a_dedicated_stub_when_the_transport_stub_lacks_evl(tmp_path, monkeypatch):
    """Review r4 #3: the fabric transport stub has no EVL RPCs; EVL uses a
    direct gRPC stub to MESH_EVL_RELAY (default: the entry relay)."""
    monkeypatch.setattr(client_mod, "pb", _FakePb)
    monkeypatch.setenv("MESH_EVL_RELAY", "10.0.1.1:9500")
    dialed = []

    class _Stub:
        def __init__(self, channel):
            dialed.append(channel)
            self.SyncExperts = lambda request, timeout=None: iter(_stream(root_match=True))

    monkeypatch.setattr(client_mod, "_channel", lambda endpoint: f"chan:{endpoint}")
    monkeypatch.setattr(client_mod.pb_grpc, "BackboneStub", _Stub)
    mesh = _mesh(tmp_path, shm=False, env={"MESH_EVL": "1"}, monkeypatch=monkeypatch)
    mesh.conn.stub = types.SimpleNamespace(Deliver=lambda *a, **k: None)  # fabric-like
    ctl = _Controller(); ctl.state_receiver = _receiver(); mesh._controller = ctl
    assert mesh._evl_stub_has("SyncExperts") is True
    assert dialed == ["chan:10.0.1.1:9500"]
    mesh._evl_sync_once()
    assert mesh.conn.metrics.get("evl_confirmed") == 1.0
    assert mesh.conn.metrics.get("evl_stub_dialed") == 1.0
    assert len(dialed) == 1  # cached, dialed once


# ----------------------------------------------------------- blob fetch ------

import http.server as _http
import hashlib as _hashlib


class _BlobHandler(_http.BaseHTTPRequestHandler):
    """Serves <blob_dir>/<cid>; paths in `forbidden` answer 403 (a bad or
    expired secure_link signature); `truncate` serves short bodies."""
    blob_dir = None
    forbidden: set = set()
    truncate: set = set()
    hits: list = []

    def log_message(self, *a):
        pass

    def do_GET(self):
        cid = self.path.split("?", 1)[0].rsplit("/", 1)[-1]
        type(self).hits.append(cid)
        if cid in self.forbidden:
            self.send_error(403)
            return
        path = self.blob_dir / cid
        if not path.exists():
            self.send_error(404)
            return
        body = path.read_bytes()
        if cid in self.truncate:
            body = body[:-5]
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


@pytest.fixture()
def blob_server(tmp_path):
    blob_dir = tmp_path / "blobs"
    blob_dir.mkdir()
    _BlobHandler.blob_dir = blob_dir
    _BlobHandler.forbidden = set()
    _BlobHandler.truncate = set()
    _BlobHandler.hits = []
    srv = _http.ThreadingHTTPServer(("127.0.0.1", 0), _BlobHandler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield srv, blob_dir, f"http://127.0.0.1:{srv.server_address[1]}/evl/blobs"
    srv.shutdown()


def _remote_item(art, base_url, blob_dir=None, *, nbytes=None, url=True):
    payload = art.to_bytes()
    cid = "b2:" + _hashlib.blake2b(payload, digest_size=32).hexdigest()
    if blob_dir is not None:
        (blob_dir / cid).write_bytes(payload)
    item = types.SimpleNamespace(
        wire_key=art.manifest.key.wire_key, kind=art.manifest.kind, cid=cid,
        base_version=art.manifest.base_version, new_version=art.manifest.new_version,
        new_checksum=art.manifest.new_checksum,
        nbytes=len(payload) if nbytes is None else nbytes, inline=False, payload=b"",
    )
    if url:
        item.url = f"{base_url}/{cid}?md5=signed&expires=9999999999"
    return item, payload


class _FetchBlobStub(_FakeStub):
    """SyncExperts + a FetchBlob that streams from a dict; missing cids raise."""

    def __init__(self, responses, blobs=None):
        super().__init__(responses)
        self.blobs = dict(blobs or {})
        self.fetches = []

    def FetchBlob(self, request, timeout=None):
        self.fetches.append(request.cid)
        data = self.blobs.get(request.cid)
        if data is None:
            raise RuntimeError("no such blob")
        for off in range(0, len(data), 7):
            yield types.SimpleNamespace(payload=data[off:off + 7])


def _sync_with(mesh, monkeypatch, items, blobs=None):
    stub = _FetchBlobStub([
        types.SimpleNamespace(root_match=False, relay_root="x", items=[], truncated=False),
        types.SimpleNamespace(root_match=False, relay_root="y", items=items, truncated=False),
    ], blobs)
    mesh.conn.stub = stub
    return stub, mesh._evl_sync_once()


def test_blob_fetch_over_signed_url_installs_and_counts(tmp_path, monkeypatch, blob_server):
    _srv, blob_dir, base = blob_server
    monkeypatch.setattr(client_mod, "pb", _FakePb)
    monkeypatch.setenv("MESH_EVL_BLOB_TIMEOUT_S", "5")
    mesh = _mesh(tmp_path, shm=False, env={"MESH_EVL": "1"}, monkeypatch=monkeypatch)
    ctl = _Controller(); ctl.state_receiver = _receiver(); mesh._controller = ctl
    arts = [_artifact(i, kind="patch", base=1, new=3 + i) for i in range(6)]
    items = [_remote_item(a, base, blob_dir)[0] for a in arts]
    monkeypatch.setenv("MESH_EVL_BLOB_WORKERS", "4")
    stub, (got, _t) = _sync_with(mesh, monkeypatch, items)
    assert got == 6
    assert sorted(ctl.seen) == sorted(a.manifest.idempotency_key for a in arts)  # independent keys may complete out of order
    assert mesh.conn.metrics.get("evl_blob_fetch_ok") == 6.0
    assert mesh.conn.metrics.get("evl_blob_fetch_bytes") == float(sum(len(a.to_bytes()) for a in arts))
    assert "evl_blob_fetch_fallback" not in mesh.conn.metrics
    assert stub.fetches == []
    assert sorted(_BlobHandler.hits) == sorted(i.cid for i in items)


def test_blob_fetch_403_falls_back_to_fetchblob(tmp_path, monkeypatch, blob_server):
    _srv, blob_dir, base = blob_server
    monkeypatch.setattr(client_mod, "pb", _FakePb)
    mesh = _mesh(tmp_path, shm=False, env={"MESH_EVL": "1"}, monkeypatch=monkeypatch)
    ctl = _Controller(); ctl.state_receiver = _receiver(); mesh._controller = ctl
    art = _artifact(1, kind="keyframe", new=9)
    item, payload = _remote_item(art, base, blob_dir)
    _BlobHandler.forbidden = {item.cid}          # expired/bad signature
    stub, (got, _t) = _sync_with(mesh, monkeypatch, [item], blobs={item.cid: payload})
    assert got == 1 and ctl.seen == [art.manifest.idempotency_key]
    assert stub.fetches == [item.cid]
    assert mesh.conn.metrics.get("evl_blob_fetch_fallback") == 1.0
    assert mesh.conn.metrics.get("evl_blob_fetch_retries") == 1.0     # one HTTP retry first
    assert mesh.conn.metrics.get("evl_blob_fetch_http_failures") == 1.0
    assert "evl_blob_fetch_failed" not in mesh.conn.metrics


def test_blob_fetch_truncated_body_and_dead_fallback_is_skipped(tmp_path, monkeypatch, blob_server):
    _srv, blob_dir, base = blob_server
    monkeypatch.setattr(client_mod, "pb", _FakePb)
    mesh = _mesh(tmp_path, shm=False, env={"MESH_EVL": "1"}, monkeypatch=monkeypatch)
    ctl = _Controller(); ctl.state_receiver = _receiver(); mesh._controller = ctl
    art = _artifact(2, kind="patch")
    item, payload = _remote_item(art, base, blob_dir)
    _BlobHandler.truncate = {item.cid}           # length != nbytes
    stub, (got, _t) = _sync_with(mesh, monkeypatch, [item], blobs={})   # FetchBlob has nothing
    assert got == 0 and ctl.seen == []
    assert stub.fetches == [item.cid]
    assert mesh.conn.metrics.get("evl_blob_fetch_failed") == 1.0
    assert "evl_item_failures" not in mesh.conn.metrics
    # Next sync re-serves it; a healthy server now installs it.
    _BlobHandler.truncate = set()
    stub, (got, _t) = _sync_with(mesh, monkeypatch, [item], blobs={})
    assert got == 1 and ctl.seen == [art.manifest.idempotency_key]


def test_blob_fetch_without_url_uses_fetchblob_and_rejects_bad_content(tmp_path, monkeypatch, blob_server):
    _srv, blob_dir, base = blob_server
    monkeypatch.setattr(client_mod, "pb", _FakePb)
    mesh = _mesh(tmp_path, shm=False, env={"MESH_EVL": "1"}, monkeypatch=monkeypatch)
    ctl = _Controller(); ctl.state_receiver = _receiver(); mesh._controller = ctl
    art = _artifact(3, kind="patch")
    item, payload = _remote_item(art, base, None, url=False)   # pb2 skew: no url field
    stub, (got, _t) = _sync_with(mesh, monkeypatch, [item], blobs={item.cid: payload})
    assert got == 1 and mesh.conn.metrics.get("evl_blob_fetch_fallback") == 1.0
    assert _BlobHandler.hits == []
    # A fallback that returns the wrong bytes is refused by the cid check.
    art2 = _artifact(4, kind="patch")
    item2, _p2 = _remote_item(art2, base, None, url=False)
    stub, (got, _t) = _sync_with(mesh, monkeypatch, [item2], blobs={item2.cid: b"not-the-blob"})
    assert got == 1 - 1 and mesh.conn.metrics.get("evl_blob_fetch_failed") == 1.0
    assert ctl.seen == [art.manifest.idempotency_key]


def test_blob_fetch_pacing_covers_fetched_bytes(tmp_path, monkeypatch, blob_server):
    _srv, blob_dir, base = blob_server
    monkeypatch.setattr(client_mod, "pb", _FakePb)
    monkeypatch.setenv("MESH_EVL_MAX_MBPS", "0.05")   # 6.25 KB/s target
    mesh = _mesh(tmp_path, shm=False, env={"MESH_EVL": "1"}, monkeypatch=monkeypatch)
    ctl = _Controller(); ctl.state_receiver = _receiver(); mesh._controller = ctl
    art = _artifact(1, kind="patch", payload=b"x" * 4000)
    item, _payload = _remote_item(art, base, blob_dir)
    t0 = time.monotonic()
    _stub, (got, _t) = _sync_with(mesh, monkeypatch, [item])
    assert got == 1
    # ~4.4 KB at 6.25 KB/s -> the rolling deadline holds the sync ~0.7 s.
    assert time.monotonic() - t0 >= 0.5


def test_explicit_evl_relay_wins_over_a_capable_transport_stub(tmp_path, monkeypatch):
    """Review r5 #2: MESH_EVL_RELAY always selects the dedicated channel."""
    monkeypatch.setattr(client_mod, "pb", _FakePb)
    monkeypatch.setenv("MESH_EVL_RELAY", "10.0.1.2:9500")
    dialed = []

    class _Stub:
        def __init__(self, channel):
            dialed.append(channel)
            self.SyncExperts = lambda request, timeout=None: iter(_stream(root_match=True))

    class _Chan:
        closed = False

        def close(self):
            _Chan.closed = True

    monkeypatch.setattr(client_mod, "_channel", lambda endpoint: _Chan())
    monkeypatch.setattr(client_mod.pb_grpc, "BackboneStub", _Stub)
    mesh = _mesh(tmp_path, shm=False, env={"MESH_EVL": "1"}, monkeypatch=monkeypatch)
    mesh.conn.stub = _FakeStub([])   # capable, but the explicit relay must win
    ctl = _Controller(); ctl.state_receiver = _receiver(); mesh._controller = ctl
    assert mesh._evl_stub() is not mesh.conn.stub
    assert len(dialed) == 1
    mesh._evl_sync_once()
    assert mesh.conn.stub.requests == []
    mesh._poller = None; mesh._decoder = None; mesh._evidence_outboxes = {}
    mesh._evidence_outbox_lock = threading.Lock()
    mesh.close()
    assert _Chan.closed is True and mesh._evl_stub_obj is None


def test_oversize_and_over_budget_items_are_skipped_or_deferred(tmp_path, monkeypatch, blob_server):
    _srv, blob_dir, base = blob_server
    monkeypatch.setattr(client_mod, "pb", _FakePb)
    monkeypatch.setenv("MESH_EVL_SYNC_MAX_BYTES", "3000")
    mesh = _mesh(tmp_path, shm=False, env={"MESH_EVL": "1"}, monkeypatch=monkeypatch)
    ctl = _Controller(); ctl.state_receiver = _receiver(); mesh._controller = ctl
    small = [_remote_item(_artifact(i, kind="patch", payload=b"a" * 400), base, blob_dir)[0] for i in range(6)]
    huge, _p = _remote_item(_artifact(7, kind="patch", payload=b"h" * 5000), base, blob_dir)
    zero, _p = _remote_item(_artifact(8, kind="patch"), base, blob_dir, nbytes=0)
    _stub, (got, _t) = _sync_with(mesh, monkeypatch, [huge, zero] + small)
    # 6 x ~900 B items against a 3000 B page: the first three fit, the rest defer.
    assert mesh.conn.metrics.get("evl_items_oversize") == 2.0
    assert mesh.conn.metrics.get("evl_items_deferred") == 3.0
    assert got == 3


def test_body_longer_than_nbytes_is_refused(tmp_path, monkeypatch, blob_server):
    _srv, blob_dir, base = blob_server
    monkeypatch.setattr(client_mod, "pb", _FakePb)
    mesh = _mesh(tmp_path, shm=False, env={"MESH_EVL": "1"}, monkeypatch=monkeypatch)
    ctl = _Controller(); ctl.state_receiver = _receiver(); mesh._controller = ctl
    art = _artifact(1, kind="patch", payload=b"z" * 300)
    item, payload = _remote_item(art, base, blob_dir)
    item.nbytes = len(payload) - 100      # server body exceeds the declared size
    item.cid = "b2:" + _hashlib.blake2b(payload[:-100], digest_size=32).hexdigest()
    _stub, (got, _t) = _sync_with(mesh, monkeypatch, [item], blobs={})
    assert got == 0 and ctl.seen == []
    assert mesh.conn.metrics.get("evl_blob_fetch_failed") == 1.0


def test_relay_snapshot_retry_after_invalidation_is_not_tombstoned():
    """Review r5 #1: an invalidated evl-snap-* keyframe re-served by the relay
    is a fresh staging -- neither deduped nor discarded at completion."""
    rx = _receiver()
    key = ExpertStateKey(0, 1)
    snap = ExpertStateArtifact.create(
        run_id="r1", membership_epoch=0, key=key, kind="keyframe", codec="c",
        base_version=-1, new_version=6, update_id="evl-snap-42", source_step=1,
        activation_step=1, base_checksum="", new_checksum="c1-6", payload=b"snap",
    )
    assert rx.stage(snap) is True
    rx._invalidate_patch_tail(key)          # queued snapshot invalidated
    ident = snap.manifest.idempotency_key
    # A merely-queued relay artifact leaves no tombstone (r6 #1) and is
    # forgotten from _known, so the relay's retry is a fresh staging.
    assert ident not in rx._invalidated_ids and ident not in rx._known
    assert rx.stage(snap) is True           # relay retry
    assert ident not in rx._invalidated_ids and ident in rx._known


def test_blob_url_outside_the_relay_origin_or_redirected_is_not_followed(tmp_path, monkeypatch, blob_server):
    """Review r6 #5: relay URLs are data. Foreign hosts, non-http schemes and
    redirects are never followed; the item falls back to FetchBlob."""
    _srv, blob_dir, base = blob_server
    monkeypatch.setattr(client_mod, "pb", _FakePb)
    mesh = _mesh(tmp_path, shm=False, env={"MESH_EVL": "1"}, monkeypatch=monkeypatch)
    ctl = _Controller(); ctl.state_receiver = _receiver(); mesh._controller = ctl
    art = _artifact(1, kind="patch")
    foreign, payload = _remote_item(art, base, blob_dir)
    foreign.url = foreign.url.replace("127.0.0.1", "169.254.169.254")
    art2 = _artifact(2, kind="patch")
    scheme, payload2 = _remote_item(art2, base, blob_dir)
    scheme.url = "file:///etc/passwd"
    stub, (got, _t) = _sync_with(mesh, monkeypatch, [foreign, scheme],
                                 blobs={foreign.cid: payload, scheme.cid: payload2})
    assert got == 2
    assert mesh.conn.metrics.get("evl_blob_url_rejected") == 2.0
    assert mesh.conn.metrics.get("evl_blob_fetch_fallback") == 2.0
    assert _BlobHandler.hits == []
    # A redirect from the relay origin is not followed either.
    class _Redirect(_BlobHandler):
        def do_GET(self):
            self.send_response(302)
            self.send_header("Location", f"http://127.0.0.1:{_srv.server_address[1]}/evl/blobs/other")
            self.end_headers()
    rsrv = _http.ThreadingHTTPServer(("127.0.0.1", 0), _Redirect)
    threading.Thread(target=rsrv.serve_forever, daemon=True).start()
    try:
        art3 = _artifact(3, kind="patch")
        item3, payload3 = _remote_item(art3, f"http://127.0.0.1:{rsrv.server_address[1]}/evl/blobs", None)
        stub, (got, _t) = _sync_with(mesh, monkeypatch, [item3], blobs={item3.cid: payload3})
        assert got == 1 and mesh.conn.metrics.get("evl_blob_fetch_fallback") == 3.0
        assert mesh.conn.metrics.get("evl_blob_fetch_http_failures") == 1.0
    finally:
        rsrv.shutdown()


def test_malformed_items_and_item_count_cap(tmp_path, monkeypatch, blob_server):
    _srv, blob_dir, base = blob_server
    monkeypatch.setattr(client_mod, "pb", _FakePb)
    monkeypatch.setenv("MESH_EVL_SYNC_MAX_ITEMS", "2")
    mesh = _mesh(tmp_path, shm=False, env={"MESH_EVL": "1"}, monkeypatch=monkeypatch)
    ctl = _Controller(); ctl.state_receiver = _receiver(); mesh._controller = ctl
    bad, payload = _remote_item(_artifact(1, kind="patch"), base, blob_dir)
    bad.payload = payload          # non-inline item carrying bytes: refused
    good = _serve_item(_artifact(2, kind="patch"))
    extra = _serve_item(_artifact(3, kind="patch"))
    _stub, (got, _t) = _sync_with(mesh, monkeypatch, [bad, good, extra])
    assert got == 1 and ctl.seen == [_artifact(2, kind="patch").manifest.idempotency_key]
    assert mesh.conn.metrics.get("evl_items_malformed") == 1.0
    assert mesh.conn.metrics.get("evl_items_deferred") == 1.0


def test_closed_client_never_redials_the_evl_channel(tmp_path, monkeypatch):
    monkeypatch.setattr(client_mod, "pb", _FakePb)
    monkeypatch.setenv("MESH_EVL_RELAY", "10.0.1.1:9500")
    dialed = []
    monkeypatch.setattr(client_mod, "_channel", lambda endpoint: dialed.append(endpoint) or types.SimpleNamespace(close=lambda: None))
    monkeypatch.setattr(client_mod.pb_grpc, "BackboneStub", lambda ch: types.SimpleNamespace(SyncExperts=lambda *a, **k: None))
    mesh = _mesh(tmp_path, shm=False, env={"MESH_EVL": "1"}, monkeypatch=monkeypatch)
    mesh._evl_stub()
    assert dialed == ["10.0.1.1:9500"]
    mesh._poller = None; mesh._decoder = None; mesh._evidence_outboxes = {}
    mesh._evidence_outbox_lock = threading.Lock()
    mesh.close()
    with pytest.raises(client_mod.BackboneError, match="closed"):
        mesh._evl_stub()
    assert dialed == ["10.0.1.1:9500"]


def test_pacing_sleep_does_not_consume_the_fetch_deadline(tmp_path, monkeypatch, blob_server):
    """Review r6 #4: a rate-limited blob must still complete within its I/O
    deadline; pacing sleeps are excluded from it."""
    _srv, blob_dir, base = blob_server
    monkeypatch.setattr(client_mod, "pb", _FakePb)
    monkeypatch.setenv("MESH_EVL_MAX_MBPS", "0.05")       # ~6 KB/s
    monkeypatch.setenv("MESH_EVL_BLOB_TIMEOUT_S", "0.4")  # shorter than the pacing sleep
    mesh = _mesh(tmp_path, shm=False, env={"MESH_EVL": "1"}, monkeypatch=monkeypatch)
    ctl = _Controller(); ctl.state_receiver = _receiver(); mesh._controller = ctl
    art = _artifact(1, kind="patch", payload=b"x" * 5000)
    item, _payload = _remote_item(art, base, blob_dir)
    t0 = time.monotonic()
    _stub, (got, _t) = _sync_with(mesh, monkeypatch, [item], blobs={})
    assert got == 1 and mesh.conn.metrics.get("evl_blob_fetch_ok") == 1.0
    assert time.monotonic() - t0 >= 0.5


# ------------------------------------------------- streaming contract -------


class _RpcError(Exception):
    def __init__(self, code, details=""):
        super().__init__(details)
        self._code, self._details = code, details

    def code(self):
        return self._code

    def details(self):
        return self._details


def test_sync_consumes_the_relay_stream_and_sends_want_all_with_jump_patches(tmp_path, monkeypatch):
    monkeypatch.setattr(client_mod, "pb", _FakePb)
    mesh = _mesh(tmp_path, shm=False, env={"MESH_EVL": "1"}, monkeypatch=monkeypatch)
    ctl = _Controller(); rx = _receiver(); ctl.state_receiver = rx; mesh._controller = ctl
    a1, a2 = _artifact(1, kind="patch", base=1, new=4), _artifact(2, kind="keyframe", new=3)
    stub = _FakeStub([
        _stream(root_match=False),                                    # probe: header + done
        _stream(items=[_serve_item(a1), _serve_item(a2)], truncated=True),
    ])
    mesh.conn.stub = stub
    got, truncated = mesh._evl_sync_once()
    assert (got, truncated) == (2, True)
    assert ctl.seen == [a1.manifest.idempotency_key, a2.manifest.idempotency_key]
    probe, full = stub.requests
    assert probe.have == [] and probe.want_all is False and probe.accept_jump_patches is True
    assert full.want_all is True and full.accept_jump_patches is True and len(full.have) == 4
    assert mesh.conn.metrics.get("evl_confirmed") == 1.0


def test_stream_without_trailer_is_not_trusted(tmp_path, monkeypatch):
    monkeypatch.setattr(client_mod, "pb", _FakePb)
    mesh = _mesh(tmp_path, shm=False, env={"MESH_EVL": "1"}, monkeypatch=monkeypatch)
    ctl = _Controller(); ctl.state_receiver = _receiver(); mesh._controller = ctl
    head = _stream(root_match=False)[0]
    mesh.conn.stub = _FakeStub([[head]])          # header, then the stream dies
    with pytest.raises(client_mod.BackboneError, match="trailer"):
        mesh._evl_sync_once()
    assert "evl_confirmed" not in mesh.conn.metrics
    assert mesh._evl_active() is False


def test_relay_with_evl_disabled_leaves_legacy_lane_on(tmp_path, monkeypatch):
    monkeypatch.setattr(client_mod, "pb", _FakePb)
    monkeypatch.setattr(client_mod.grpc, "RpcError", _RpcError, raising=False)
    mesh = _mesh(tmp_path, shm=False, env={"MESH_EVL": "1"}, monkeypatch=monkeypatch)
    ctl = _Controller(); ctl.state_receiver = _receiver(); mesh._controller = ctl
    err = _RpcError(client_mod.grpc.StatusCode.UNAVAILABLE, "evl_disabled: relay runs with MESH_BACKBONE_EVL off")
    mesh.conn.stub = _FakeStub([err])
    assert mesh._evl_sync_once() == (0, False)
    assert mesh.conn.metrics.get("evl_sync_unavailable") == 1.0
    assert mesh._evl_active() is False
    # Legacy rows still install.
    mesh._installed_through = 0; mesh._ack_frozen_at = None
    art = _artifact(5)
    mesh._install_item(1, types.SimpleNamespace(kind="state", idempotency_key="l"), art.to_bytes())
    assert ctl.seen == [art.manifest.idempotency_key]


def test_node_mates_learn_evl_confirmation_from_the_leader_marker(tmp_path, monkeypatch):
    """Review r7 #1: the leader's confirmation is shared via shm."""
    monkeypatch.setattr(client_mod, "pb", _FakePb)
    leader = _mesh(tmp_path, shm=True, env={"MESH_EVL": "1"}, monkeypatch=monkeypatch)
    ctl = _Controller(); ctl.state_receiver = _receiver(); leader._controller = ctl
    leader.conn.stub = _FakeStub([_stream(root_match=True)])
    mate = _mesh(tmp_path, shm=True, composer_id=3, env={"MESH_EVL": "1"}, monkeypatch=monkeypatch)
    mate._controller = _Controller()
    assert mate._evl_active() is False
    leader._evl_sync_once()
    assert mate._evl_active() is True
    assert mate.conn.metrics.get("evl_confirmed_via_marker") == 1.0


def test_refused_frames_are_not_forwarded_to_node_mates(tmp_path, monkeypatch):
    """Review r7 #2: only accepted frames or benign duplicates reach shm."""
    monkeypatch.setattr(client_mod, "pb", _FakePb)
    mesh = _mesh(tmp_path, shm=True, env={"MESH_EVL": "1"}, monkeypatch=monkeypatch)
    ctl = _Controller(); rx = _receiver(); ctl.state_receiver = rx; mesh._controller = ctl
    art = _artifact(1, kind="patch", base=1, new=2)
    ctl.seen.append(art.manifest.idempotency_key)          # controller refuses (False)
    item = _serve_item(art)
    mesh.conn.stub = _FakeStub([_stream(), _stream(items=[item])])
    mesh._evl_sync_once()
    assert list(tmp_path.glob("*.bin")) == []                # refused: not forwarded
    assert mesh.conn.metrics.get("evl_items_refused") == 1.0
    # baseskew: the identical item re-served while the key's chain is
    # unchanged is not fetched again (tests/runtime/test_evl_baseskew.py
    # pins the memo); this test's second phase forges a known identity
    # without a chain change, so it clears the memo by hand.
    mesh._evl_skip_items.clear()
    # A benign duplicate (known identity, same bytes) IS forwarded.
    rx._known[art.manifest.idempotency_key] = art.manifest.payload_sha256
    mesh.conn.stub = _FakeStub([_stream(), _stream(items=[item])])
    mesh._evl_sync_once()
    assert len(list(tmp_path.glob("*.bin"))) == 1
    assert mesh.conn.metrics.get("evl_items_duplicate") == 1.0


def test_inline_budget_is_checked_before_it_is_debited(tmp_path, monkeypatch):
    """Review r7 #3: an inline item just over half the page must be admitted."""
    monkeypatch.setattr(client_mod, "pb", _FakePb)
    mesh = _mesh(tmp_path, shm=False, env={"MESH_EVL": "1"}, monkeypatch=monkeypatch)
    ctl = _Controller(); ctl.state_receiver = _receiver(); mesh._controller = ctl
    art = _artifact(1, kind="patch", payload=b"p" * 700)
    item = _serve_item(art)
    monkeypatch.setenv("MESH_EVL_SYNC_MAX_BYTES", str(item.nbytes + 100))
    mesh.conn.stub = _FakeStub([_stream(), _stream(items=[item])])
    got, _t = mesh._evl_sync_once()
    assert got == 1 and "evl_items_deferred" not in mesh.conn.metrics


def test_evl_slow_blob_does_not_block_other_expert_install(tmp_path, monkeypatch):
    """A WAN outlier used to hold all successful blobs until page completion."""
    from concurrent.futures import ThreadPoolExecutor
    monkeypatch.setattr(client_mod, "pb", _FakePb)
    monkeypatch.setenv("MESH_EVL_BLOB_WORKERS", "2")
    mesh = _mesh(tmp_path, shm=False)
    ctl = _Controller(); ctl.state_receiver = _receiver(); mesh._controller = ctl
    slow, fast = _artifact(1), _artifact(2)
    pairs = [_remote_item(a, "http://127.0.0.1") for a in (slow, fast)]
    release = threading.Event(); fast_installed = threading.Event(); started = threading.Event()
    writer_threads = set()
    original = ctl.receive_state

    def receive(artifact):
        writer_threads.add(threading.get_ident())
        result = original(artifact)
        if artifact.manifest.key == fast.manifest.key:
            fast_installed.set()
        return result

    ctl.receive_state = receive

    def fetch(item):
        if item.wire_key == slow.manifest.key.wire_key:
            started.set()
            assert release.wait(5), "test failed to release blocked blob"
            return pairs[0][1]
        return pairs[1][1]

    mesh._evl_fetch_blob = fetch
    with ThreadPoolExecutor(1) as caller:
        work = caller.submit(_sync_with, mesh, monkeypatch, [p[0] for p in pairs])
        try:
            assert started.wait(2)
            assert fast_installed.wait(2), "unrelated expert waited behind slow blob"
            assert not work.done()
        finally:
            release.set()
        assert work.result()[1] == (2, False)
    assert len(writer_threads) == 1
    assert ctl.seen == [fast.manifest.idempotency_key, slow.manifest.idempotency_key]


def test_evl_duplicate_key_retains_order_without_blocking_other_keys(tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    monkeypatch.setattr(client_mod, "pb", _FakePb)
    monkeypatch.setenv("MESH_EVL_BLOB_WORKERS", "3")
    mesh = _mesh(tmp_path, shm=False)
    ctl = _Controller(); ctl.state_receiver = _receiver(); mesh._controller = ctl
    old, new, independent = _artifact(1), _artifact(1, base=2, new=3), _artifact(2)
    pairs = [_remote_item(a, "http://127.0.0.1") for a in (old, new, independent)]
    release = threading.Event(); independent_installed = threading.Event()
    original = ctl.receive_state

    def receive(artifact):
        result = original(artifact)
        if artifact.manifest.key == independent.manifest.key:
            independent_installed.set()
        return result

    ctl.receive_state = receive

    def fetch(item):
        index = next(i for i, (it, _) in enumerate(pairs) if it.cid == item.cid)
        if index == 0:
            assert release.wait(5)
        return pairs[index][1]

    mesh._evl_fetch_blob = fetch
    with ThreadPoolExecutor(1) as caller:
        work = caller.submit(_sync_with, mesh, monkeypatch, [p[0] for p in pairs])
        try:
            assert independent_installed.wait(2)
            assert old.manifest.idempotency_key not in ctl.seen
            assert new.manifest.idempotency_key not in ctl.seen
        finally:
            release.set()
        assert work.result()[1] == (3, False)
    assert ctl.seen == [independent.manifest.idempotency_key,
                        old.manifest.idempotency_key, new.manifest.idempotency_key]


def test_evl_failed_fetch_does_not_discard_successful_page_items(tmp_path, monkeypatch):
    monkeypatch.setattr(client_mod, "pb", _FakePb)
    mesh = _mesh(tmp_path, shm=False)
    ctl = _Controller(); ctl.state_receiver = _receiver(); mesh._controller = ctl
    failed, good = _artifact(1), _artifact(2)
    pairs = [_remote_item(a, "http://127.0.0.1") for a in (failed, good)]

    def fetch(item):
        if item.cid == pairs[0][0].cid:
            raise OSError("bounded HTTP timeout")
        return pairs[1][1]

    mesh._evl_fetch_blob = fetch
    assert _sync_with(mesh, monkeypatch, [p[0] for p in pairs])[1] == (1, False)
    assert ctl.seen == [good.manifest.idempotency_key]


def test_expert_only_dial_override_bypasses_backbone_proxy_map(tmp_path, monkeypatch):
    monkeypatch.setenv('MESH_EVL_RELAY', '192.0.2.2:9500')
    monkeypatch.setenv('MESH_EVL_DIAL_ADDRESS', '192.0.2.2:9500')
    monkeypatch.setattr(client_mod, '_DIAL_MAP', None)
    monkeypatch.setenv('MESH_BACKBONE_DIAL_MAP', '192.0.2.2:9500=192.0.2.4:9513')
    targets = []
    monkeypatch.setattr(client_mod.grpc, 'insecure_channel',
                        lambda endpoint, **kw: targets.append(endpoint) or object())
    monkeypatch.setattr(client_mod, '_grpc_intercepted', lambda channel: channel)
    monkeypatch.setattr(client_mod.pb_grpc, 'BackboneStub', lambda channel: object())
    mesh = _mesh(tmp_path, shm=False)
    mesh._evl_stub()
    assert targets == ['192.0.2.2:9500']
    assert client_mod._dial_address('192.0.2.2:9500') == '192.0.2.4:9513'
    client_mod._channel('192.0.2.2:9500')
    assert targets[-1] == '192.0.2.4:9513'  # other lanes retain their proxy route


# ------------------------------------------------ r38 chain pages ----------


def test_page_installs_a_key_chain_in_order(tmp_path, monkeypatch):
    """The relay may serve one key as several base+1 links (r38 logged
    chain); the page installs them in order and each counts."""
    monkeypatch.setattr(client_mod, "pb", _FakePb)
    mesh = _mesh(tmp_path, shm=False, env={"MESH_EVL": "1"}, monkeypatch=monkeypatch)
    ctl = _Controller(); ctl.state_receiver = _receiver(); mesh._controller = ctl
    l1 = _artifact(1, kind="patch", base=1, new=2)
    l2 = _artifact(1, kind="patch", base=2, new=3)
    stub = _FakeStub([_stream(root_match=False), _stream(items=[_serve_item(l1), _serve_item(l2)])])
    mesh.conn.stub = stub
    got, truncated = mesh._evl_sync_once()
    assert (got, truncated) == (2, False)
    assert ctl.seen == [l1.manifest.idempotency_key, l2.manifest.idempotency_key]
    assert mesh.conn.metrics.get("evl_chain_tail_skipped") is None
    assert mesh.conn.metrics.get("evl_lag_versions_max") == 2.0


def test_page_drops_the_rest_of_a_key_chain_after_a_refused_link(tmp_path, monkeypatch):
    """A refused (non-duplicate) link leaves the receiver's tail behind it:
    later links of that key are dropped from the page instead of being
    offered as base mismatches, while other keys still install."""
    monkeypatch.setattr(client_mod, "pb", _FakePb)
    mesh = _mesh(tmp_path, shm=False, env={"MESH_EVL": "1"}, monkeypatch=monkeypatch)
    ctl = _Controller(); ctl.state_receiver = _receiver(); mesh._controller = ctl
    l1 = _artifact(1, kind="patch", base=1, new=2)
    l2 = _artifact(1, kind="patch", base=2, new=3)
    other = _artifact(2, kind="patch", base=1, new=2)
    refuse = {l1.manifest.idempotency_key}
    real = ctl.receive_state

    def receive_state(artifact):
        if artifact.manifest.idempotency_key in refuse:
            return False          # refused, not a known duplicate
        return real(artifact)

    ctl.receive_state = receive_state
    mesh.conn.stub = _FakeStub([
        _stream(root_match=False),
        _stream(items=[_serve_item(l1), _serve_item(l2), _serve_item(other)]),
    ])
    got, _ = mesh._evl_sync_once()
    assert got == 1
    assert ctl.seen == [other.manifest.idempotency_key]
    assert mesh.conn.metrics.get("evl_chain_tail_skipped") == 1.0
    assert mesh.conn.metrics.get("evl_items_refused") == 1.0
    # A benign duplicate does not break the chain. (Fresh receiver and a
    # cleared refusal memo: the memoised refusal of l1 above would, correctly,
    # drop l2 as the successor of a skipped link.)
    ctl2 = _Controller(); ctl2.state_receiver = _receiver(); mesh._controller = ctl2
    mesh._evl_skip_items = {}
    ctl2.seen.append(l1.manifest.idempotency_key)      # already held -> duplicate
    ctl2.state_receiver._known = {l1.manifest.idempotency_key: l1.manifest.payload_sha256}
    mesh.conn.stub = _FakeStub([
        _stream(root_match=False),
        _stream(items=[_serve_item(l1), _serve_item(l2)]),
    ])
    got, _ = mesh._evl_sync_once()
    assert got == 1 and ctl2.seen[-1] == l2.manifest.idempotency_key
    assert mesh.conn.metrics.get("evl_chain_tail_skipped") == 1.0


def test_page_cuts_a_key_chain_after_a_failed_fetch_or_an_omitted_link(tmp_path, monkeypatch):
    """Review #3: any unresolved predecessor (failed fetch here; an item left
    out at admission below) blocks the successors of its key."""
    monkeypatch.setattr(client_mod, "pb", _FakePb)
    mesh = _mesh(tmp_path, shm=False, env={"MESH_EVL": "1"}, monkeypatch=monkeypatch)
    ctl = _Controller(); ctl.state_receiver = _receiver(); mesh._controller = ctl
    l1 = _artifact(1, kind="patch", base=1, new=2)
    l2 = _artifact(1, kind="patch", base=2, new=3)
    other = _artifact(2, kind="patch", base=1, new=2)
    monkeypatch.setattr(mesh, "_evl_fetch_blob", lambda item: (_ for _ in ()).throw(OSError("blob down")))
    mesh.conn.stub = _FakeStub([
        _stream(root_match=False),
        _stream(items=[_serve_item(l1, inline=False), _serve_item(l2), _serve_item(other)]),
    ])
    got, _ = mesh._evl_sync_once()
    assert got == 1 and ctl.seen == [other.manifest.idempotency_key]
    assert mesh.conn.metrics.get("evl_chain_tail_skipped") == 1.0
    # Admission: a link over the page budget is deferred and its successor
    # is dropped with it, while an unrelated key still passes.
    have = [(l1.manifest.key.wire_key, 1, "chk1-1"), (other.manifest.key.wire_key, 1, "chk2-1")]
    i1, i2, i3 = _serve_item(l1), _serve_item(l2), _serve_item(other)
    # i1 is over the page cap (omitted), so i2 -- its successor -- is dropped
    # before any fetch; i3 (another key) is judged on its own.
    addressed, _ = mesh._evl_admit_page([i1, i2, i3], have, max_bytes=i1.nbytes - 1)
    assert all(a.wire_key == other.manifest.key.wire_key for a in addressed)
    assert mesh.conn.metrics.get("evl_items_oversize", 0) >= 1
    assert mesh.conn.metrics.get("evl_chain_tail_skipped") == 2.0


def test_page_continues_a_chain_whose_link_outcome_the_receiver_already_holds(tmp_path, monkeypatch):
    """Review #2: a concurrent lane staged v2 before the page's v1->v2 link
    arrived. The link is refused as stale (no tail invalidation) and, since
    the receiver holds its outcome, v2->v3 still installs."""
    monkeypatch.setattr(client_mod, "pb", _FakePb)
    mesh = _mesh(tmp_path, shm=False, env={"MESH_EVL": "1"}, monkeypatch=monkeypatch)
    rx = _receiver()
    ctl = _Controller(); ctl.state_receiver = rx; mesh._controller = ctl
    key = ExpertStateKey(0, 1)

    def _link(update_id, base, new, payload):
        # Checksums follow the real receiver's naming (c<expert>-<version>).
        return ExpertStateArtifact.create(
            run_id="r1", membership_epoch=0, key=key, kind="patch", codec="test-codec",
            base_version=base, new_version=new, update_id=update_id, source_step=1,
            activation_step=2, base_checksum=f"c1-{base}", new_checksum=f"c1-{new}",
            payload=payload,
        )

    l1 = _link("owner-2", 1, 2, b"owner v2")
    l2 = _link("owner-3", 2, 3, b"owner v3")
    # The other lane's v2 under a different identity, same checksum.
    twin = _link("twin-2", 1, 2, b"twin")
    assert rx.stage(twin) is True and rx._tail_versions[key] == 2
    real = ctl.receive_state

    def receive_state(artifact):
        if artifact.manifest.idempotency_key == l1.manifest.idempotency_key:
            return rx.stage(artifact)      # the real receiver: stale, refused, tail intact
        return real(artifact)

    ctl.receive_state = receive_state
    mesh.conn.stub = _FakeStub([_stream(root_match=False), _stream(items=[_serve_item(l1), _serve_item(l2)])])
    got, _ = mesh._evl_sync_once()
    assert got == 1 and ctl.seen == [l2.manifest.idempotency_key]
    assert rx._tail_versions[key] == 2 and key not in rx._repair_required
    assert rx.metrics()["stale_patch_behind_tail"] == 1.0
    assert mesh.conn.metrics.get("evl_items_held_outcome") == 1.0
    assert mesh.conn.metrics.get("evl_chain_tail_skipped") is None


def test_repair_debt_keys_report_no_base_in_the_have_vector(tmp_path, monkeypatch):
    """Review #1: a key in repair debt asks for an absolute (version -1)
    instead of a chain it would refuse."""
    monkeypatch.setattr(client_mod, "pb", _FakePb)
    mesh = _mesh(tmp_path, shm=False, env={"MESH_EVL": "1"}, monkeypatch=monkeypatch)
    rx = _receiver(); ctl = _Controller(); ctl.state_receiver = rx; mesh._controller = ctl
    debt = ExpertStateKey(0, 2)
    rx._repair_required.add(debt)
    assert rx.holds_at_least(debt, 1, "c2-1") is False
    mesh.conn.stub = _FakeStub([_stream(root_match=False), _stream(items=[])])
    mesh._evl_sync_once()
    _probe, full = mesh.conn.stub.requests
    have = {h.wire_key: (h.version, h.checksum) for h in full.have}
    assert have[debt.wire_key] == (-1, "")
    assert have[ExpertStateKey(0, 1).wire_key] == (1, "c1-1")
