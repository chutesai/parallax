"""Relay LOGICAL identity vs TRANSPORT address (EXPERT_VERSION_LOG.md C3).

The csrda topology digest, committer election, partial origins and the
Register `peer_backbones` advertisement must all derive from the
trainer-facing PUBLIC relay set (what trainers pin in
MESH_BACKBONE_CSRDA_RELAYS), never from `--peer` transport addresses.
With VPC-only peers (`--peer 10.x:9500=<region>`) the digest would
otherwise differ from the trainers' and every csrda contribution would be
rejected fleet-wide (ops Review C3 blocker, 2026-09-03).
"""

import pytest

from mesh.runtime.backbone import csrda_wire
from mesh.runtime.backbone.server import BackboneConfig, BackboneServicer

PUBLIC = {
    "relay_d": "192.0.2.4:9500",
    "relay_c": "192.0.2.3:9500",
    "relay_a": "192.0.2.1:9500",
    "relay_b": "192.0.2.2:9500",
}
VPC = {
    "relay_d": "10.0.1.4:9500",
    "relay_c": "10.0.1.3:9500",
    "relay_a": "10.0.1.1:9500",
    "relay_b": "10.0.1.2:9500",
}
PIN = ",".join(f"{name}={ep}" for name, ep in PUBLIC.items())


def _servicer(monkeypatch, *, region, peers_form, pin=PIN, vpc_only=False):
    """A servicer for `region` launched in the public-peer or VPC-peer form."""
    peers = {r: (PUBLIC if peers_form == "public" else VPC)[r]
             for r in PUBLIC if r != region}
    region_endpoints = {region: PUBLIC[region], **peers}
    if pin is None:
        monkeypatch.delenv("MESH_BACKBONE_CSRDA_RELAYS", raising=False)
    else:
        monkeypatch.setenv("MESH_BACKBONE_CSRDA_RELAYS", pin)
    monkeypatch.delenv("MESH_BACKBONE_ENDPOINTS", raising=False)
    monkeypatch.setenv("MESH_BACKBONE_VPC_ONLY", "1" if vpc_only else "0")
    if peers_form == "vpc":
        monkeypatch.setenv("MESH_BACKBONE_VPC_SELF", VPC[region])
    else:
        monkeypatch.delenv("MESH_BACKBONE_VPC_SELF", raising=False)
    config = BackboneConfig(
        region=region,
        self_endpoint=PUBLIC[region],
        peers=tuple(peers.values()),
        port=0,
        region_endpoints=region_endpoints,
        workers=2,
    )
    return BackboneServicer(config)


def _trainer_digest() -> int:
    # The trainer's parse, verbatim (c_sweep ~31221 / tracker genesis
    # `_relay_endpoints`): strip `name=` chunks, sort, digest.
    relays = sorted(chunk.split("=", 1)[-1] for chunk in PIN.split(","))
    return csrda_wire.topology_digest(relays)


def test_public_and_vpc_launch_forms_share_the_trainer_digest(monkeypatch):
    public = _servicer(monkeypatch, region="relay_d", peers_form="public")
    vpc = _servicer(monkeypatch, region="relay_d", peers_form="vpc",
                    vpc_only=True)
    try:
        assert public._topology_digest == vpc._topology_digest
        assert vpc._topology_digest == _trainer_digest()
        assert public.backbones == vpc.backbones == sorted(PUBLIC.values())
        assert vpc.backbone_self == PUBLIC["relay_d"]
        # Committer election indexes the SAME sorted public list on every
        # relay and on the trainers.
        for key in ("csrda-x-f0b1", "csrda-x-f7b3", "tree-y"):
            assert public.committer_for(key) == vpc.committer_for(key)
            assert vpc.committer_for(key) in PUBLIC.values()
        # Dialing translates identity -> VPC transport only under the VPC
        # form; the public form dials the identity itself.
        for name, ep in PUBLIC.items():
            if name == "relay_d":
                continue
            assert vpc._transport_endpoint(ep) == VPC[name]
            assert public._transport_endpoint(ep) == ep
        # Transport addresses never leak into the identity set or the
        # Register advertisement.
        assert not any(ep.startswith("10.") for ep in vpc.backbones)
    finally:
        public.shutdown()
        vpc.shutdown()


def test_every_relay_computes_one_fleet_digest_under_vpc(monkeypatch):
    digests = set()
    servicers = []
    try:
        for region in PUBLIC:
            s = _servicer(monkeypatch, region=region, peers_form="vpc",
                          vpc_only=True)
            servicers.append(s)
            digests.add(s._topology_digest)
            assert s.backbone_self == PUBLIC[region]
            assert s.backbones == sorted(PUBLIC.values())
        assert digests == {_trainer_digest()}
    finally:
        for s in servicers:
            s.shutdown()


def test_legacy_launch_without_pin_is_unchanged(monkeypatch):
    s = _servicer(monkeypatch, region="relay_d", peers_form="public", pin=None)
    try:
        assert s.backbones == sorted(PUBLIC.values())
        assert s._topology_digest == csrda_wire.topology_digest(
            sorted(PUBLIC.values())
        )
        assert s._transport_for == {}
    finally:
        s.shutdown()


def test_vpc_peer_without_public_identity_refuses_to_start(monkeypatch):
    # A pin that names three relays while this relay has three VPC peers:
    # relay_b has no public identity -> refuse (a silent digest mismatch would
    # reject every csrda contribution fleet-wide).
    short_pin = ",".join(f"{n}={PUBLIC[n]}" for n in ("relay_d", "relay_c", "relay_a"))
    with pytest.raises(SystemExit, match="no public identity"):
        _servicer(monkeypatch, region="relay_d", peers_form="vpc", pin=short_pin)


def test_self_outside_the_pin_refuses_to_start(monkeypatch):
    """Strict under the VPC-only production launch: a --self outside the
    trainers' pinned set is a fleet-wide digest mismatch, refuse to start."""
    bad_pin = PIN.replace(PUBLIC["relay_d"], "1.2.3.4:9500")
    with pytest.raises(SystemExit, match="not in the pinned relay set"):
        _servicer(monkeypatch, region="relay_d", peers_form="vpc", pin=bad_pin, vpc_only=True)


def test_self_outside_the_pin_warns_without_vpc_only(monkeypatch, caplog):
    """Harnesses pin logical hostnames and bind 127.0.0.1: outside the
    VPC-only launch the relay keeps its transport identity and warns."""
    monkeypatch.delenv("MESH_BACKBONE_VPC_ONLY", raising=False)
    bad_pin = PIN.replace(PUBLIC["relay_d"], "1.2.3.4:9500")
    import logging
    with caplog.at_level(logging.WARNING):
        servicer = _servicer(monkeypatch, region="relay_d", peers_form="vpc", pin=bad_pin)
    assert servicer is not None
    assert any("not in the pinned relay set" in r.getMessage() for r in caplog.records)


def test_vpc_only_guard_refuses_a_public_peer(monkeypatch):
    monkeypatch.setenv("MESH_BACKBONE_CSRDA_RELAYS", PIN)
    monkeypatch.setenv("MESH_BACKBONE_VPC_ONLY", "1")
    monkeypatch.setenv("MESH_BACKBONE_VPC_SELF", VPC["relay_d"])
    peers = {r: VPC[r] for r in PUBLIC if r != "relay_d"}
    peers["relay_b"] = PUBLIC["relay_b"]  # one public leg smuggled in
    config = BackboneConfig(
        region="relay_d", self_endpoint=PUBLIC["relay_d"],
        peers=tuple(peers.values()), port=0,
        region_endpoints={"relay_d": PUBLIC["relay_d"], **peers}, workers=2,
    )
    with pytest.raises(SystemExit, match="not a private VPC address"):
        BackboneServicer(config)


def test_identity_era_evl_fence_requires_the_physical_owner(monkeypatch, tmp_path):
    """Review EVL r2 P0: without an active assignment the key-holder fence
    is open (claimed term 0), so the log applies physical_owner(expert_id,
    world_size) directly: only the key's owner may publish it."""
    import time

    import torch

    from mesh.runtime.active_assignment import physical_owner
    from mesh.runtime.async_expert_state import ExpertStateArtifact, ExpertStateKey
    from mesh.runtime.federated_relora_state import encode_federated_expert_state

    monkeypatch.setenv("MESH_BACKBONE_EVL", "1")
    monkeypatch.delenv("MESH_BACKBONE_CSRDA_RELAYS", raising=False)
    monkeypatch.delenv("MESH_BACKBONE_VPC_ONLY", raising=False)
    run = "p8b-evlfence"
    s = BackboneServicer(BackboneConfig(
        region="relay_d", self_endpoint=PUBLIC["relay_d"], peers=(), port=0,
        workers=2, store_path=str(tmp_path / "state.db"),
    ))
    try:
        state = s._run(run)
        state.world_size = 8
        codes = torch.randint(-1, 2, (40,), dtype=torch.int8)
        encoded = encode_federated_expert_state(
            torch.empty(0, dtype=torch.int8), codes,
            torch.tensor([0.5, 0.25]), torch.zeros(6, dtype=torch.bfloat16),
            kind="keyframe", base_version=-1, new_version=1, scale_version=0,
            contribution_sequences=torch.full((8,), -1, dtype=torch.int64),
        )
        frame = ExpertStateArtifact.create(
            run_id=run, membership_epoch=0,
            key=ExpertStateKey(layer_index=1, expert_id=7), kind="keyframe",
            codec="federated-relora-state-v2", base_version=-1, new_version=1,
            update_id="kf-1", source_step=0, activation_step=0,
            base_checksum="", new_checksum=encoded.state_checksum,
            payload=encoded.payload,
        ).to_bytes()
        owner = int(physical_owner(7, 8))
        stranger = (owner + 1) % 8
        assert s._evl_fence_frames(run, stranger, [frame]) == []
        assert s._evl_fence_frames(run, owner, [frame]) == [frame]
        # The anti-entropy sentinel never passes INGRESS (a public caller
        # stamping it would bypass every fence); peer pulls append to the
        # log directly, not through this fence.
        from mesh.runtime.backbone.expert_log import EVL_JOURNAL_CID

        assert s._evl_fence_frames(run, EVL_JOURNAL_CID, [frame]) == []
        assert s._metrics.get("evl_ingest_fenced_sentinel_composer", 0) == 1
        assert s._metrics.get("evl_ingest_fenced_not_key_owner", 0) == 1
        # Unknown roster (world_size 0, no MESH_BACKBONE_WORLD_SIZE pin):
        # ADMITTED and counted -- never fail closed (51f5: relay_a/relay_b/relay_c
        # refused every owner behind them).
        state.world_size = 0
        monkeypatch.delenv("MESH_BACKBONE_WORLD_SIZE", raising=False)
        assert s._evl_fence_frames(run, stranger, [frame]) == [frame]
        assert s._metrics.get("evl_fence_roster_unknown_admitted", 0) == 1
        # The pinned roster size restores the per-key check.
        monkeypatch.setenv("MESH_BACKBONE_WORLD_SIZE", "8")
        assert s._evl_fence_frames(run, stranger, [frame]) == []
        assert s._evl_fence_frames(run, owner, [frame]) == [frame]
        monkeypatch.delenv("MESH_BACKBONE_WORLD_SIZE")
        state.world_size = 8
        # Zombie: a claimed writer term above the identity era's 0 is
        # refused even from the owner.
        zombie = ExpertStateArtifact.create(
            run_id=run, membership_epoch=0,
            key=ExpertStateKey(layer_index=1, expert_id=7), kind="keyframe",
            codec="federated-relora-state-v2", base_version=-1, new_version=1,
            update_id="kf-1-t1", source_step=0, activation_step=0,
            base_checksum="", new_checksum=encoded.state_checksum,
            payload=encoded.payload, writer_term=1,
        ).to_bytes()
        assert s._evl_fence_frames(run, owner, [zombie]) == []
        assert s._metrics.get("evl_ingest_fenced_term_above_slot", 0) == 1
        time.sleep(0)
    finally:
        s.shutdown()


# ---------------------------------------------- nginx signed blob urls --


def test_secure_link_signature_matches_nginx_byte_for_byte(monkeypatch):
    """The relay's signer must equal nginx's ``secure_link_md5
    "$secure_link_expires$uri$secret"`` (base64url, no padding). Vectors
    derived with the nginx-documented recipe
    ``printf '%s' "<expires><uri><secret>" | openssl md5 -binary |
    openssl base64 | tr +/ -_ | tr -d =``."""
    from mesh.runtime.backbone.server import (
        _evl_blob_uri,
        _evl_secure_link_md5,
        _evl_signed_blob_url,
    )

    # The nginx docs example (uri /s/link, secret "127.0.0.1 secret").
    assert _evl_secure_link_md5(2147483647, "/s/link", "127.0.0.1 secret") == (
        "_e4Nc3iduzkWRm01TBBNYw"
    )
    hexid = "0123456789abcdef" * 4
    cid = "b2:" + hexid
    assert _evl_blob_uri(cid) == "/evl/blobs/" + hexid
    assert _evl_blob_uri("b2:short") == "" and _evl_blob_uri("") == ""
    assert _evl_secure_link_md5(1893456000, "/evl/blobs/" + hexid, "s3cr3t") == (
        "YuMWFf6yrG1vqiJFLWnhMg"
    )
    monkeypatch.setenv("MESH_EVL_BLOB_SECRET", "s3cr3t")
    monkeypatch.setenv("MESH_EVL_BLOB_URL_TTL_S", "3600")
    url = _evl_signed_blob_url("http://192.0.2.4:9602/", cid, now=1893456000 - 3600)
    assert url == (
        "http://192.0.2.4:9602/evl/blobs/" + hexid
        + "?md5=YuMWFf6yrG1vqiJFLWnhMg&expires=1893456000"
    )
    # No secret -> unsignable -> '' (the relay falls back to inline).
    monkeypatch.delenv("MESH_EVL_BLOB_SECRET")
    assert _evl_signed_blob_url("http://192.0.2.4:9602", cid) == ""



def test_non_authority_relay_resolves_the_assignment_before_fencing(monkeypatch, tmp_path):
    """51f5: a relay that is NOT the assignment authority (backbones[0])
    holds no active record locally; it must pull the authority's record
    over the peer leg (mirror-installed, cached) before fencing, and an
    unreachable authority leaves the local view standing (identity era),
    counted, never a fleet-wide refusal."""
    import json

    from mesh.runtime.backbone import backbone_pb2 as pb
    from mesh.runtime.owner_assignment import identity_assignment

    monkeypatch.setenv("MESH_BACKBONE_EVL", "1")
    monkeypatch.delenv("MESH_BACKBONE_CSRDA_RELAYS", raising=False)
    monkeypatch.delenv("MESH_BACKBONE_VPC_ONLY", raising=False)
    monkeypatch.setenv("MESH_BACKBONE_EVL_ASSIGNMENT_TTL_S", "30")
    run = "p8b-evlresolve"
    peers = (PUBLIC["relay_c"], PUBLIC["relay_a"])  # relay_c sorts first: authority
    s = BackboneServicer(BackboneConfig(
        region="relay_d", self_endpoint=PUBLIC["relay_d"], peers=peers, port=0,
        workers=2, store_path=str(tmp_path / "state.db"),
        region_endpoints={"relay_d": PUBLIC["relay_d"], "relay_c": peers[0], "relay_a": peers[1]},
    ))
    try:
        assert s._assignment_authority() == PUBLIC["relay_a"] or s._assignment_authority() == sorted(s.backbones)[0]
        assert s.backbone_self != s._assignment_authority()
        record = identity_assignment(
            run_id=run, generation="evlresolve", owner_modulus=8, node_span=8,
        )
        active_json = json.dumps(record.to_json_dict(), sort_keys=True)
        calls = []

        class _Stub:
            def GetAssignment(self, request, timeout=None):
                calls.append(request.run_id)
                return pb.AssignmentState(active_json=active_json, pending_json="")

        monkeypatch.setattr(s, "_peer_stub", lambda endpoint, **kw: _Stub())
        assert s._evl_resolve_assignment(run) == active_json
        assert calls == [run]
        # Cached: a second resolve inside the TTL does not ask again, and
        # the mirror install made the record local for the put fence.
        assert s._evl_resolve_assignment(run) == active_json
        assert calls == [run]
        assert s.store.load_assignments(run)[0] == active_json
        assert s._metrics.get("evl_assignment_resolved", 0) == 1

        # Unreachable authority, empty local store -> identity era stands.
        run2 = "p8b-evlresolve2"

        class _Dead:
            def GetAssignment(self, request, timeout=None):
                raise RuntimeError("authority unreachable")

        monkeypatch.setattr(s, "_peer_stub", lambda endpoint, **kw: _Dead())
        assert s._evl_resolve_assignment(run2) == ""
        assert s._metrics.get("evl_assignment_resolve_failures", 0) == 1
    finally:
        s.shutdown()
