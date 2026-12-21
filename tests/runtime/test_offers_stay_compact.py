"""Sealed ``legacy_trunk_home.offers_stay_compact``: relays keep an offer frame in the coding it was uploaded in.

Without the key a relay expands a compact offer frame on upload and from then on handles the expanded
frame: it stores it, copies it to two other relays and hands it to the home (about 2.8 times the
bytes of the upload at the launch shape). With the key every relay still expands the frame in memory
and makes every check it makes today on the expanded frame (the author's signature over the upload
first, then the signature over the frames, their content ids, lengths and identity, every limit
counted in expanded bytes); what it stores, copies and hands on is the frame as uploaded. The home
expands a frame when it reads it and checks length and content id against the signed envelope, as it
checks every packet.

Real here: three real relays (``serve``, durable stores, Ed25519 trunk auth required), a real trunk home (``TrunkSyncer`` over the relay transport, configured
by ``apply_sealed_home_flags`` as the home process does), two real learner clients on the CPU backend
(the harness of test_trunk_transport_keys_real_client.py, which steps both runs identically). The
hostile uploads come from a SEPARATE process holding one key (tests/runtime/_offer_client.py).
The process-level proof (kit relays, kit homes, learner client processes) is
scripts/prove_trunk_keys_real_client_kit.py with ``--trunk-home-flag offers_stay_compact``.
"""
from __future__ import annotations

import hashlib
import json
import os
import socket
import sqlite3
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from mesh.control import open_admission as OA
from mesh.control import production_policy as PP
from mesh.control import trunk_authority as TA
from mesh.runtime.backbone import csrc_compact as CC
from mesh.runtime.backbone import trunk_auth as TAUTH
from mesh.runtime.backbone.server import BackboneConfig, serve
from mesh.runtime.backbone.store import BlobStore

REPO = Path(__file__).resolve().parents[2]
CODED = {"offer_coding": "compact1"}
KEPT = {"offer_coding": "compact1", "offers_stay_compact": True}


# ----------------------------------------------------------------------------------------------------------
# the key itself
# ----------------------------------------------------------------------------------------------------------

def _run_object(**keys) -> dict:
    pol = TA.lambda_profile_policy(
        run_id="r", relays=["127.0.0.1:1"], home_map="0=127.0.0.1:1", home_pubkeys={"100": "00" * 32},
        router_family=True, expert_lane=False, small_fleet_cohort=True, install_mode="safe_point_journaled",
        auth_mode="fleet_ed25519")
    pol.update(keys)
    return {"run_id": "r", "execution_profile": "production", "trunk_authority": "legacy_home", "legacy_trunk_home": pol}


def test_the_key_is_absent_by_default_needs_the_coding_and_is_proof_only():
    assert "offers_stay_compact" not in _run_object()["legacy_trunk_home"]
    TA.validate(_run_object(**KEPT))
    for bad in (_run_object(offers_stay_compact=True),                      # nothing to keep without the coding
                _run_object(offer_coding="compact1", offers_stay_compact=1),
                _run_object(offer_coding="compact1", offers_stay_compact="yes")):
        with pytest.raises(Exception):
            TA.validate(bad)
    # no environment variable is derived: the relays and the home read the sealed run object
    assert TA.sealed_scale_env(_run_object(**KEPT)) == TA.sealed_scale_env(_run_object(**CODED))
    assert PP.classify_key("legacy_trunk_home.offers_stay_compact").policy_class == PP.PolicyClass.PROOF_ONLY


# ----------------------------------------------------------------------------------------------------------
# the same offers with and without the key: the same published versions, bit for bit
# ----------------------------------------------------------------------------------------------------------

def _stored_packets(db: Path) -> list[dict]:
    """Every retained offer packet of a relay store: its manifest row and the size of the blob kept for it."""
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True, timeout=5.0)
    rows = con.execute("SELECT packets_json, nbytes FROM trunk_envelopes").fetchall()
    con.close()
    out = []
    for packets_json, nbytes in rows:
        for pkt in json.loads(packets_json):
            out.append(dict(pkt, row_nbytes=int(nbytes)))
    return out


def seen_syncer_class():
    from mesh.runtime.trunk_syncer.syncer import TrunkSyncer
    return TrunkSyncer


def _home_run(tmp_path: Path, monkeypatch, keys: dict) -> dict:
    import tests.runtime.test_trunk_transport_keys_real_client as RC
    from ops.a1.run_syncer_home import apply_sealed_home_flags

    # copies to the other relays need the relays' signed statements to each other (a sealed relay policy):
    # that leg is proven with the kit's relay processes, not here
    monkeypatch.delenv("MESH_TRUNK_ENVELOPE_REPLICATE", raising=False)
    # The two runs must receive the SAME offers. The harness makes a fresh key per learner, and the key
    # decides the node id, which is in every frame and orders the merge: here each learner's key comes
    # from its directory name, so both runs have the same two learners.
    from mesh.node_supervisor.node_key import create_node_key as real_key
    monkeypatch.setattr(RC, "create_node_key", lambda vol: real_key(vol, seed=hashlib.sha256(Path(vol).name.encode()).digest()))
    real_syncer = seen_syncer_class()
    seen: dict = {}

    def syncer_as_the_home_process_builds_it(*a, **k):
        s = real_syncer(*a, **k)
        ro = {"legacy_trunk_home": dict(keys)}
        seen["home_flags"] = apply_sealed_home_flags(s, ro) if keys.get("offers_stay_compact") else {}
        seen["syncer"] = s
        return s

    monkeypatch.setattr(RC, "TrunkSyncer", syncer_as_the_home_process_builds_it)
    out = RC._run(tmp_path, monkeypatch, keys)
    RC._check_common(out)
    out["home_flags"] = seen["home_flags"]
    out["home_transport_metrics"] = dict(seen["syncer"].transport.metrics)
    out["home_metrics"] = dict(seen["syncer"].metrics)
    out["stores"] = [_stored_packets(tmp_path / f"relay{i}.sqlite") for i in range(3)]
    return out


def _records_of(out: dict) -> list:
    """Every committed record: fragment, version, kind, the digest of the published state, the content id of
    the published blob (from the record and of the bytes themselves), and who was merged with what weight and
    statistics. (An offer id is a random name the learner gives its upload: it is not compared.)"""
    rows = []
    for p, rec, blob in out["records"]:
        merged = [{k: v for k, v in c.items() if k != "offer_id"} for c in rec.get("contributors", [])]
        rows.append((int(p), int(rec["version"]), str(rec["kind"]), str(rec["digest"]), str(rec.get("blob_cid", "")),
                     BlobStore.cid_of(blob) if blob else "", json.dumps(merged, sort_keys=True)))
    return sorted(rows)


def test_the_same_offers_publish_the_same_versions_and_the_relays_keep_what_was_uploaded(tmp_path: Path, monkeypatch):
    base_dir, kept_dir = tmp_path / "expanded", tmp_path / "kept"
    base_dir.mkdir()
    kept_dir.mkdir()
    base = _home_run(base_dir, monkeypatch, dict(CODED))
    kept = _home_run(kept_dir, monkeypatch, dict(KEPT))

    # without the key: every stored packet is the expanded frame, named by the envelope's own content id
    base_pkts = [p for store in base["stores"] for p in store]
    assert base_pkts and not any("frame_cid" in p for p in base_pkts)
    assert "pull_kept_frames_expanded" not in base["home_transport_metrics"]
    assert base["home_flags"] == {}

    # with the key the home was configured from the sealed run object, as the home process does it
    assert kept["home_flags"] == {"offers_stay_compact": True}
    # the same offers were merged into the same versions: every committed record and every published blob
    # is identical, fragment by fragment (the router fragment included)
    assert kept["home_versions"] == base["home_versions"]
    assert kept["home_digests"] == base["home_digests"]
    assert _records_of(kept) == _records_of(base)
    assert kept["digests"] == base["digests"]

    # the home relay kept what the learners uploaded (a learner that dialled another relay was forwarded
    # in the uploaded coding and checked again by the home relay)
    store = kept["stores"][0]
    coded = [p for p in store if "frame_cid" in p]
    assert coded, "the home relay's store holds no offer packet in the uploaded coding"
    for p in coded:
        assert p["nbytes"] < p["frame_nbytes"]
    # the row's own size, which every limit and the home's page budget count, is the expanded one
    assert all(p["row_nbytes"] >= p.get("frame_nbytes", p["nbytes"]) for p in store)
    frames = sum(p.get("frame_nbytes", p["nbytes"]) for p in kept["stores"][0])
    held = sum(p["nbytes"] for p in kept["stores"][0])
    assert held < frames
    assert sum(p["nbytes"] for p in base["stores"][0]) == frames          # the same offers, expanded
    # every relay made today's checks: each compact frame was expanded in memory where it arrived
    assert int(kept["relay_metrics"].get("trunk_env_frames_expanded", 0)) >= 1
    assert int(kept["relay_metrics"].get("trunk_env_compact_malformed", 0)) == 0
    # the home expanded what it pulled, and nothing it pulled failed to expand
    hm = kept["home_transport_metrics"]
    assert int(hm.get("pull_kept_frames_expanded", 0)) >= 1 and int(hm.get("pull_kept_frames_malformed", 0)) == 0
    assert hm["pull_kept_bytes"] < hm["pull_kept_expanded_bytes"]
    print("OFFERS_STAY_COMPACT " + json.dumps({
        "versions": kept["home_versions"], "records_identical": _records_of(kept) == _records_of(base),
        "home_relay_packet_bytes_expanded": frames, "home_relay_packet_bytes_kept": held,
        "ratio": round(frames / max(1, held), 3),
        "home_pulled_bytes_kept": hm["pull_kept_bytes"], "home_pulled_bytes_expanded": hm["pull_kept_expanded_bytes"],
    }, sort_keys=True), flush=True)


def test_a_home_that_reads_frames_back_by_content_id_gets_the_frames(tmp_path: Path, monkeypatch):
    """A home that folds offers as they arrive keeps only content ids when its spool is full and reads the
    frames back from its relay when the round closes (merge.py). Under the key the relay holds a frame
    under the content id of the bytes it kept: the home's transport asks for those and expands them. Here
    the spool is given no room, so every frame is read back that way, in both runs."""
    monkeypatch.setenv("MESH_TRUNK_ROUND_SPOOL_MAX_BYTES", "0")
    base_dir, kept_dir = tmp_path / "expanded", tmp_path / "kept"
    base_dir.mkdir()
    kept_dir.mkdir()
    base = _home_run(base_dir, monkeypatch, dict(CODED, fold_at_intake=True))
    kept = _home_run(kept_dir, monkeypatch, dict(KEPT, fold_at_intake=True))
    assert int(base["home_transport_metrics"].get("blobs_fetched", 0)) >= 1, base["home_transport_metrics"]
    assert int(kept["home_transport_metrics"].get("blobs_fetched", 0)) == int(base["home_transport_metrics"]["blobs_fetched"])
    assert kept["home_versions"] == base["home_versions"] and kept["home_digests"] == base["home_digests"]
    assert _records_of(kept) == _records_of(base)


# ----------------------------------------------------------------------------------------------------------
# nothing is accepted under the key that is refused without it (a separate hostile client process)
# ----------------------------------------------------------------------------------------------------------

RUN = "run-hier-kept"
SEED = b"\x37" * 32


def _relay(tmp_path: Path, monkeypatch, keys: dict):
    monkeypatch.setenv("MESH_DYN_LISTEN_HOST", "127.0.0.1")
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        port = int(sock.getsockname()[1])
    ep = f"127.0.0.1:{port}"
    srv, svc = serve(BackboneConfig(region="r0", self_endpoint=ep, peers=(), port=port,
                                    region_endpoints={"r0": ep}, store_path=str(tmp_path / "r0" / "store.sqlite")))
    ro = {"run_id": RUN, "trunk_authority": "legacy_home", "legacy_trunk_home": dict({"expert_lane": True}, **keys)}
    svc.dyn_dispatcher = SimpleNamespace(
        context=SimpleNamespace(relay_runtime=SimpleNamespace(ro=ro)),
        close_store_when_idle=lambda store: store.close(),
    )
    pub = OA.public_from_seed(SEED)
    svc._trunk_auth_verifier = TAUTH.RelayTrunkAuthVerifier(
        require_auth=True, admitted_nodes={TAUTH.node_id_for_pubkey(pub): pub})
    seed_file = tmp_path / "learner.seed"
    seed_file.write_bytes(SEED)
    return SimpleNamespace(endpoint=ep, svc=svc, srv=srv, seed_file=seed_file, db=tmp_path / "r0" / "store.sqlite")


def _client(relay, mode: str) -> dict:
    env = dict(os.environ, PYTHONPATH=str(REPO), PYTHONDONTWRITEBYTECODE="1")
    res = subprocess.run(
        [sys.executable, str(REPO / "tests/runtime/_offer_client.py"), "--endpoint", relay.endpoint,
         "--run-id", RUN, "--mode", mode, "--seed-file", str(relay.seed_file)],
        cwd=str(REPO), env=env, capture_output=True, text=True, timeout=120,
    )
    assert res.returncode == 0, res.stderr[-2000:]
    return [json.loads(line) for line in res.stdout.splitlines() if line.startswith("{")][-1]


HOSTILE = ("no_wire_sig", "swapped_body", "signed_other_frame", "frame_not_the_envelopes")


@pytest.mark.parametrize("keys", [CODED, KEPT], ids=["expanded", "kept"])
def test_what_a_relay_refuses_without_the_key_it_refuses_with_it(tmp_path: Path, monkeypatch, keys):
    relay = _relay(tmp_path, monkeypatch, keys)
    try:
        answers = {mode: _client(relay, mode) for mode in HOSTILE}
        for mode, out in answers.items():
            assert out["accepted"] is False, (mode, out)
        # the two uploads whose signed header does not cover the uploaded bytes are refused before expansion
        assert "auth_rejected" in answers["no_wire_sig"]["reason"] and "auth_rejected" in answers["swapped_body"]["reason"]
        # an upload the author DID sign, of a frame the signed envelope does not name: expanded, then refused
        # by the check on the expanded frame (signature over the frames, then content id), never stored
        assert "auth_rejected" in answers["signed_other_frame"]["reason"], answers["signed_other_frame"]
        assert answers["frame_not_the_envelopes"]["reason"] == "packet_mismatch", answers["frame_not_the_envelopes"]
        assert int(relay.svc._metrics.get("trunk_env_frames_expanded", 0)) == 2      # those two, and no other
        assert _stored_packets(relay.db) == []
        root = Path(relay.svc.trunk_home().store.blobs.root)
        left = [p for p in root.rglob("*") if p.is_file() and not p.name.startswith(".")]
        assert not left, "a refused upload left bytes in the relay's blob store"
        honest = _client(relay, "honest")
        assert honest["accepted"] is True, honest
        stored = _stored_packets(relay.db)
        assert len(stored) == 1
        if keys.get("offers_stay_compact"):
            # the one accepted offer is held as uploaded, under the content id of those bytes
            assert stored[0]["nbytes"] == honest["wire_bytes"] and stored[0]["frame_nbytes"] == honest["built_bytes"]
            data = relay.svc.trunk_home().store.blobs.get(stored[0]["cid"])
            assert CC.is_compact(data) and BlobStore.cid_of(CC.expand(data, max_bytes=honest["built_bytes"])) == stored[0]["frame_cid"]
        else:
            assert stored[0]["nbytes"] == honest["built_bytes"] and "frame_cid" not in stored[0]
        assert stored[0]["row_nbytes"] == honest["built_bytes"]
    finally:
        relay.svc.shutdown()
        relay.srv.stop(grace=0.2)
