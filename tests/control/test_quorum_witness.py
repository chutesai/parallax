"""The validators' own re-entry authorization after a control store stall (mesh/control/blackout_quorum.py).

Every test runs against the REAL control store binary. Each validator here is one ``Witness`` object with
its own key, its own record file and its own clock (the attacker tests use a separate object that holds
only what that attacker holds). Nothing pre-admitted; no test signs with more than one validator's key
except through the witnesses themselves.
"""
from __future__ import annotations

import hashlib
import shutil
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path

import pytest
from nacl.signing import SigningKey

sys.path.insert(0, str(Path(__file__).resolve().parent))

from _real_etcd import _free_ports, etcd_binary, running_etcd  # noqa: E402

from mesh.control import blackout_quorum as BQ  # noqa: E402
from mesh.control import open_admission as OA  # noqa: E402
from mesh.control import schema as S  # noqa: E402
from mesh.control.client import Put  # noqa: E402
from mesh.wire import cbor, ids  # noqa: E402
from mesh.wire.status import DynError, DynStatus as D  # noqa: E402

T0 = 1_800_000_000_000
T_STALE, MAX_SKEW = 60_000, 5_000
OPERATOR_SEED = bytes(SigningKey.generate())


def make_run(*, block: dict | None = {"v": 1, "max_outage_s": 1800}, validators: int = 4, threshold: int = 3,
             operator: bool = True, tag: int = 0x41):
    seeds = {f"val-{i:02d}": bytes(SigningKey.generate()) for i in range(validators)}
    ro = {
        "v": 2,
        "run_genesis_id": f"{tag:02x}" * 16, "run_id": f"{tag + 1:02x}" * 16, "lineage_id": f"{tag + 2:02x}" * 16,
        "execution_profile": "production", "rank_count": 1, "max_nodes": 8,
        "allowed_capacity_classes": ["spark-gb10-128"],
        "timing": {"T_stale": T_STALE, "max_skew": MAX_SKEW},
        "open_admission": {"v": 1, "enabled": True, "allow_zero_learners": True, "require_attestation": False, "max_nodes": 8},
        "validator_quorum": {"v": 1, "threshold": threshold, "validators": [
            {"validator_id": v, "pubkey": OA.public_from_seed(s)} for v, s in sorted(seeds.items())]},
        "relay_tier_policy": {"v": 1},
        "legacy_trunk_home": {},
    }
    if block is not None:
        ro["relay_tier_policy"]["blackout_reentry"] = dict(block)
    if operator:
        ro["legacy_trunk_home"]["halt_resume_pubkey"] = OA.public_from_seed(OPERATOR_SEED).hex()
    return ro, seeds


@contextmanager
def etcd_keeping_its_data(data_dir: Path):
    """The real single-node store on ``data_dir``, which is KEPT when the process is stopped (by exact
    pid): the store can be stopped, copied, started again, and put back from the copy."""
    from mesh.control.client import EtcdControlStore
    data_dir.parent.mkdir(parents=True, exist_ok=True)
    cport, pport = _free_ports(2)
    curl, purl = f"http://127.0.0.1:{cport}", f"http://127.0.0.1:{pport}"
    log_f = open(data_dir.parent / f"etcd-{cport}.log", "wb")
    proc = subprocess.Popen([
        str(etcd_binary()), "--name", "e0", "--data-dir", str(data_dir), "--listen-client-urls", curl,
        "--advertise-client-urls", curl, "--listen-peer-urls", purl, "--initial-advertise-peer-urls", purl,
        "--initial-cluster", f"e0={purl}", "--initial-cluster-token", "blackout-rollback",
        "--initial-cluster-state", "new", "--log-level", "error", "--heartbeat-interval", "50",
        "--election-timeout", "500"], stdout=log_f, stderr=subprocess.STDOUT)
    store = EtcdControlStore([curl], timeout=5.0)
    try:
        deadline = time.monotonic() + 20.0
        while True:
            assert proc.poll() is None, "the store exited at start"
            try:
                store.revision()
                break
            except Exception:
                assert time.monotonic() < deadline, "the store did not answer in 20 s"
                time.sleep(0.05)
        yield store
    finally:
        store.close()
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5.0)
        log_f.close()


class Heads:
    """Writes committed heads the way the head service leaves them in the store (body + heads/current)."""

    def __init__(self, store, ro):
        self.store, self.ro = store, ro
        self.sp = S.Partition(ro["run_id"], "services")
        self.seq, self.digest = 0, bytes(32)

    def publish(self, time_ms: int) -> int:
        self.seq += 1
        body = S.CONTROL_HEAD.encode({
            "v": 1, **S.binding_of(self.ro), "lineage_generation": 0, "seq": self.seq,
            "predecessor_digest": self.digest, "time_unix_ms": int(time_ms), "signer_key_id": ids.kid(bytes(32)),
            **{f: ids.cid(f.encode() + bytes([self.seq % 251])) for f in S.SNAPSHOT_FIELDS},
            "head_bundle_cid": ids.cid(b"hb"), "single_region": True})
        self.digest = hashlib.sha256(body).digest()
        cur = S.HEADS_CURRENT.encode({"v": 1, "term": 1, "lineage_id": self.ro["lineage_id"], "seq": self.seq,
                                      "body_cid": ids.cid(body), "body_digest": self.digest})
        assert self.store.txn([], [Put(self.sp.key(f"heads/{self.seq}"), body), Put(self.sp.key("heads/current"), cur)]).succeeded
        return self.seq


class Clock:
    def __init__(self, t: int = T0):
        self.t = t

    def __call__(self) -> int:
        return self.t


def witnesses(ro, seeds, store, tmp_path, clock, *, only=None):
    out, lines = {}, []
    for vid in sorted(seeds):
        if only is not None and vid not in only:
            continue
        out[vid] = BQ.Witness(run_object=ro, store=store, validator_id=vid, seed=seeds[vid],
                              state_path=tmp_path / vid / f"{vid}.blackout-witness.json",
                              clock_ms=clock, say=lines.append)
    return out, lines


def authorization(store, ro, clock, notes=None):
    sp = S.Partition(ro["run_id"], "services")
    return BQ.find_authorization(store, sp, ro, binding=S.binding_of(ro), etcd_cluster_id=BQ.cluster_id_hex(store),
                                 now_ms=clock(), note=(notes.append if notes is not None else None))


def stall(heads, clock, ws, *, seconds: int):
    """Heads every 5 s, every witness looks; then the store stands still for ``seconds``."""
    for _ in range(3):
        clock.t += 5_000
        heads.publish(clock.t)
        for w in ws.values():
            assert w.tick()["reason"] == "fresh"
    clock.t += seconds * 1000


# ---------------------------------------------------------------------------------------------

def test_three_of_four_validators_authorize_a_plain_outage_and_the_record_stays(tmp_path):
    ro, seeds = make_run()
    with running_etcd(tmp_path / "etcd") as (store, _url, _proc):
        heads, clock = Heads(store, ro), Clock()
        ws, lines = witnesses(ro, seeds, store, tmp_path, clock, only={"val-00", "val-01", "val-02"})
        stall(heads, clock, ws, seconds=300)
        assert authorization(store, ro, clock) is None          # nobody has signed yet
        results = [w.tick() for w in ws.values()]
        assert [r["signed"] for r in results] == [True, True, True], lines
        # every validator signed the SAME payload: the first one's proposal
        assert len({cbor.encode(r["payload"]) for r in results}) == 1
        auth = authorization(store, ro, clock)
        assert auth is not None and auth["authority"] == "validators" and auth["signers"] == ("val-00", "val-01", "val-02")
        body = auth["body"]
        assert body["durable_head_seq"] == heads.seq == 3
        cur_row, _ = store.get(heads.sp.key("heads/current"))
        assert body["heads_current_mod_revision"] == cur_row.mod_revision
        # the relay's step after it committed head 4: the authorization is logged and its row is gone
        clock.t += 2_000
        heads.publish(clock.t)
        assert BQ.log_and_consume(store, heads.sp, from_seq=3, new_seq=4, authorization=auth) is True
        row, _ = store.get(heads.sp.key(BQ.PROPOSAL_KEY))
        assert row is None
        logged, _ = store.get(heads.sp.key(BQ.LOG_PREFIX + "3"))
        seen = BQ.verify_logged(ro, logged.value)
        assert seen["authority"] == "validators" and seen["from_seq"] == 3 and seen["new_seq"] == 4
        assert set(seen["signers"]) == {"val-00", "val-01", "val-02"}
        # a second log entry for the same gap is refused by the store (create only)
        assert BQ.log_and_consume(store, heads.sp, from_seq=3, new_seq=4, authorization=auth) is False
        # the head is fresh again: every validator takes its own signature out
        for w in ws.values():
            assert w.tick()["reason"] == "fresh"
        assert store.range_prefix(heads.sp.key(BQ.SIG_PREFIX))[0] == []


def test_two_of_four_is_not_a_quorum(tmp_path):
    ro, seeds = make_run()
    with running_etcd(tmp_path / "etcd") as (store, _url, _proc):
        heads, clock = Heads(store, ro), Clock()
        ws, _ = witnesses(ro, seeds, store, tmp_path, clock, only={"val-00", "val-03"})
        stall(heads, clock, ws, seconds=300)
        assert all(w.tick()["signed"] for w in ws.values())
        notes: list[str] = []
        assert authorization(store, ro, clock, notes) is None
        assert any("quorum not met: got 2 < 3" in n for n in notes), notes


def test_one_compromised_validator_cannot_authorize_alone_nor_for_a_fresh_head(tmp_path):
    ro, seeds = make_run()
    with running_etcd(tmp_path / "etcd") as (store, _url, _proc):
        heads, clock = Heads(store, ro), Clock()
        ws, _ = witnesses(ro, seeds, store, tmp_path, clock)
        stall(heads, clock, ws, seconds=0)
        # the attacker holds val-03's key and the store: it writes a proposal for the newest head and signs it
        sp = heads.sp
        durable = BQ.read_durable_head(store, sp)
        payload = BQ.build_payload(authority="validators", binding=S.binding_of(ro),
                                   etcd_cluster_id=BQ.cluster_id_hex(store), durable=durable, issued_unix_ms=clock())
        sig = OA.sign_partial(BQ.DOMAIN_QUORUM, payload, validator_seed=seeds["val-03"])
        rows = [Put(sp.key(BQ.PROPOSAL_KEY), cbor.encode(payload)),
                Put(sp.key(BQ.SIG_PREFIX + "val-03"), BQ._sig_row(payload, sig))]
        # it also writes its own signature under the three honest names
        rows += [Put(sp.key(BQ.SIG_PREFIX + v), BQ._sig_row(payload, sig)) for v in ("val-00", "val-01", "val-02")]
        assert store.txn([], rows).succeeded
        notes: list[str] = []
        assert authorization(store, ro, clock, notes) is None
        assert any("quorum not met: got 1 < 3" in n for n in notes), notes
        # the honest validators see a fresh head and sign nothing, whatever the proposal says
        assert [w.tick()["reason"] for v, w in ws.items() if v != "val-03"] == ["fresh"] * 3
        assert authorization(store, ro, clock) is None


def test_one_relay_with_the_store_but_no_validator_key_cannot_make_or_spoil_one(tmp_path):
    ro, seeds = make_run()
    with running_etcd(tmp_path / "etcd") as (store, _url, _proc):
        heads, clock = Heads(store, ro), Clock()
        ws, _ = witnesses(ro, seeds, store, tmp_path, clock, only={"val-00", "val-01", "val-02"})
        stall(heads, clock, ws, seconds=200)
        sp = heads.sp
        durable = BQ.read_durable_head(store, sp)
        forged = BQ.build_payload(authority="validators", binding=S.binding_of(ro),
                                  etcd_cluster_id=BQ.cluster_id_hex(store), durable=durable, issued_unix_ms=clock())
        relay_key = bytes(SigningKey.generate())
        junk = OA.sign_partial(BQ.DOMAIN_QUORUM, forged, validator_seed=relay_key)
        assert store.txn([], [Put(sp.key(BQ.PROPOSAL_KEY), cbor.encode(forged)),
                              *[Put(sp.key(BQ.SIG_PREFIX + v), BQ._sig_row(forged, junk)) for v in sorted(seeds)],
                              Put(sp.key(BQ.SIG_PREFIX + "x" * 200), b"\xff" * 100),
                              Put(sp.key(BQ.OPERATOR_KEY), cbor.encode({"payload": dict(forged, authority="operator"),
                                  "operator": {"pubkey": OA.public_from_seed(relay_key), "sig": junk}}))]).succeeded
        notes: list[str] = []
        assert authorization(store, ro, clock, notes) is None
        assert any("not signed by the sealed operator key" in n for n in notes), notes
        # the validators' own signatures replace the junk; the relay's proposal names the true head, so it is
        # the payload they sign (they checked every field themselves): a real quorum, for the real head only
        assert all(w.tick()["signed"] for w in ws.values())
        auth = authorization(store, ro, clock)
        assert auth is not None and auth["authority"] == "validators" and len(auth["signers"]) == 3
        assert auth["body"]["durable_head_seq"] == heads.seq
        # a proposal for a head that is NOT the committed one is never signed and never serves
        lie = dict(forged, durable_head_seq=forged["durable_head_seq"] - 1)
        assert store.txn([], [Put(sp.key(BQ.PROPOSAL_KEY), cbor.encode(lie))]).succeeded
        assert authorization(store, ro, clock) is None
        results = [w.tick() for w in ws.values()]
        assert all(r["signed"] and r["payload"]["durable_head_seq"] == heads.seq for r in results)
        assert authorization(store, ro, clock)["body"]["durable_head_seq"] == heads.seq


def test_an_old_store_put_back_is_refused_by_every_witness(tmp_path):
    """The real rollback: the store's data directory copied while stopped, the run goes on, the copy is put
    back. Same cluster id, lower revision, older head."""
    ro, seeds = make_run()
    data = tmp_path / "etcd" / "data"
    clock = Clock()
    with etcd_keeping_its_data(data) as store:
        heads = Heads(store, ro)
        ws, _ = witnesses(ro, seeds, store, tmp_path, clock)
        stall(heads, clock, ws, seconds=0)
        old_seq, old_digest, cluster = heads.seq, heads.digest, BQ.cluster_id_hex(store)
    shutil.copytree(data, tmp_path / "old-copy")
    with etcd_keeping_its_data(data) as store:
        assert BQ.cluster_id_hex(store) == cluster
        heads = Heads(store, ro)
        heads.seq, heads.digest = old_seq, old_digest
        ws, _ = witnesses(ro, seeds, store, tmp_path, clock)       # the same record files: validators restarted
        stall(heads, clock, ws, seconds=0)
        assert heads.seq == old_seq + 3
    shutil.rmtree(data)
    shutil.copytree(tmp_path / "old-copy", data)
    clock.t += 300_000
    with etcd_keeping_its_data(data) as store:
        assert BQ.cluster_id_hex(store) == cluster                 # the SAME cluster, as far as its id goes
        ws, lines = witnesses(ro, seeds, store, tmp_path, clock)
        results = [w.tick() for w in ws.values()]
        assert all(not r["signed"] for r in results)
        assert {r["reason"] for r in results} <= {"store_revision_went_backwards", "head_went_backwards"}, results
        assert all("BLACKOUT_WITNESS_REFUSED" in ln for ln in lines) and len(lines) == 4
        assert authorization(store, ro, clock) is None
        assert store.range_prefix(S.Partition(ro["run_id"], "services").key("blackout-reentry/"))[0] == []


def test_a_recorded_authorization_serves_no_later_head_and_no_other_store(tmp_path):
    ro, seeds = make_run()
    with running_etcd(tmp_path / "etcd") as (store, _url, _proc):
        heads, clock = Heads(store, ro), Clock()
        ws, _ = witnesses(ro, seeds, store, tmp_path, clock, only={"val-00", "val-01", "val-02"})
        stall(heads, clock, ws, seconds=300)
        assert all(w.tick()["signed"] for w in ws.values())
        sp = heads.sp
        recorded = [(r.key, r.value) for r in store.range_prefix(sp.key("blackout-reentry/"))[0]]
        assert len(recorded) == 4
        # the run goes on (head 4), then stands still again at head 5: the old rows are put back
        for _ in range(2):
            clock.t += 5_000
            heads.publish(clock.t)
        clock.t += 100_000
        assert store.txn([], [Put(k, v) for k, v in recorded]).succeeded
        notes: list[str] = []
        assert authorization(store, ro, clock, notes) is None
        assert any("another_head" in n for n in notes), notes
        # the same head written again (the same bytes at a new store revision) is another write of the store
        cur_row, _ = store.get(sp.key("heads/current"))
        durable = BQ.read_durable_head(store, sp)
        payload = BQ.build_payload(authority="validators", binding=S.binding_of(ro),
                                   etcd_cluster_id=BQ.cluster_id_hex(store), durable=durable, issued_unix_ms=clock())
        assert store.txn([], [Put(sp.key("heads/current"), cur_row.value)]).succeeded
        assert BQ.payload_matches_store(payload, binding=S.binding_of(ro), etcd_cluster_id=BQ.cluster_id_hex(store),
                                        durable=BQ.read_durable_head(store, sp)) == "another_store_revision"
    # another cluster holding a copy of every row: the witnesses refuse it, and the payload names the first
    with running_etcd(tmp_path / "etcd2") as (store2, _url, _proc):
        heads2 = Heads(store2, ro)
        for _ in range(3):
            heads2.publish(T0)
        ws2, _ = witnesses(ro, seeds, store2, tmp_path, clock, only={"val-00"})
        assert ws2["val-00"].tick()["reason"] == "another_cluster"


def test_an_outage_longer_than_the_sealed_bound_is_left_to_the_operator_key(tmp_path):
    ro, seeds = make_run(block={"v": 1, "max_outage_s": 600})
    with running_etcd(tmp_path / "etcd") as (store, _url, _proc):
        heads, clock = Heads(store, ro), Clock()
        ws, lines = witnesses(ro, seeds, store, tmp_path, clock)
        stall(heads, clock, ws, seconds=900)
        results = [w.tick() for w in ws.values()]
        assert [r["reason"] for r in results] == ["outage_longer_than_sealed_bound"] * 4
        assert any("the operator decides" in ln for ln in lines)
        assert authorization(store, ro, clock) is None
        cid = BQ.cluster_id_hex(store)
        # not the root key, not a validator key, not any other key: only the sealed operator key
        for seed in (bytes(SigningKey.generate()), seeds["val-00"]):
            with pytest.raises(DynError) as exc:
                BQ.authorize_operator(store, ro, operator_seed=seed, etcd_cluster_id=cid, now_ms=clock())
            assert exc.value.status == D.CERT_INVALID
        with pytest.raises(DynError) as exc:
            BQ.authorize_operator(store, ro, operator_seed=OPERATOR_SEED, etcd_cluster_id="deadbeef", now_ms=clock())
        assert exc.value.status == D.WRONG_RUN
        out = BQ.authorize_operator(store, ro, operator_seed=OPERATOR_SEED, etcd_cluster_id=cid, now_ms=clock())
        assert out["authority"] == "operator" and out["durable_head_seq"] == heads.seq
        # NOT a race: 40 minutes later (a slow restart) the same record still serves the same stale head
        clock.t += 2_400_000
        auth = authorization(store, ro, clock)
        assert auth is not None and auth["authority"] == "operator"
        # ... and stops serving the moment the head moves
        heads.publish(clock.t)
        assert BQ.log_and_consume(store, heads.sp, from_seq=heads.seq - 1, new_seq=heads.seq, authorization=auth)
        logged, _ = store.get(heads.sp.key(BQ.LOG_PREFIX + str(heads.seq - 1)))
        assert BQ.verify_logged(ro, logged.value)["signers"] == ("operator",)
        clock.t += 200_000
        assert store.txn([], [Put(heads.sp.key(BQ.OPERATOR_KEY), auth["record"])]).succeeded
        notes: list[str] = []
        assert authorization(store, ro, clock, notes) is None and any("another_head" in n for n in notes)
        # a fresh head: the operator's command refuses (nothing to resolve)
        heads.publish(clock.t)
        with pytest.raises(DynError) as exc:
            BQ.authorize_operator(store, ro, operator_seed=OPERATOR_SEED, etcd_cluster_id=cid, now_ms=clock())
        assert exc.value.status == D.REFUSED_STATE and "not stale" in str(exc.value)


def test_a_validator_without_a_witness_signs_nothing_and_a_witness_survives_a_restart(tmp_path):
    ro, seeds = make_run()
    with running_etcd(tmp_path / "etcd") as (store, _url, _proc):
        heads, clock = Heads(store, ro), Clock()
        ws, _ = witnesses(ro, seeds, store, tmp_path, clock, only={"val-00", "val-01"})
        stall(heads, clock, ws, seconds=300)
        # val-02 and val-03 start now, during the outage, with empty disks
        late, lines = witnesses(ro, seeds, store, tmp_path, clock, only={"val-02", "val-03"})
        assert [w.tick()["reason"] for w in late.values()] == ["no_witness", "no_witness"]
        assert any("cannot vouch" in ln for ln in lines)
        # val-00 and val-01 are restarted (new objects, the same record files): they still vouch
        again, _ = witnesses(ro, seeds, store, tmp_path, clock, only={"val-00", "val-01"})
        assert all(w.tick()["signed"] for w in again.values())
        assert authorization(store, ro, clock) is None           # two of four
        # a record that cannot be read is not "no record": the witness does not start
        (tmp_path / "val-00" / "val-00.blackout-witness.json").write_text("{")
        with pytest.raises(DynError) as exc:
            witnesses(ro, seeds, store, tmp_path, clock, only={"val-00"})
        assert exc.value.status == D.REFUSED_STATE


def test_signatures_are_renewed_while_the_head_stays_stale_and_capped_per_day(tmp_path):
    ro, seeds = make_run(block={"v": 1, "max_outage_s": 1800, "max_per_day": 2})
    with running_etcd(tmp_path / "etcd") as (store, _url, _proc):
        heads, clock = Heads(store, ro), Clock()
        ws, lines = witnesses(ro, seeds, store, tmp_path, clock, only={"val-00", "val-01", "val-02"})
        stall(heads, clock, ws, seconds=120)
        assert all(w.tick()["signed"] for w in ws.values())
        first = authorization(store, ro, clock)["body"]["issued_unix_ms"]
        # a relay that looks ten minutes later (a slow start) finds no old signature set in its way ...
        clock.t += 600_000
        notes: list[str] = []
        assert authorization(store, ro, clock, notes) is None and any("older than 120 s" in n for n in notes)
        # ... because the validators sign again at their next look, for the same head
        assert all(w.tick()["signed"] for w in ws.values())
        auth = authorization(store, ro, clock)
        assert auth["body"]["issued_unix_ms"] == clock() > first and auth["body"]["durable_head_seq"] == heads.seq
        # second and third outage of the day: the third is the operator's
        for expect in (True, False):
            clock.t += 5_000
            heads.publish(clock.t)
            for w in ws.values():
                assert w.tick()["reason"] == "fresh"
            clock.t += 200_000
            assert [w.tick()["signed"] for w in ws.values()] == [expect] * 3
        assert any("too_many_reentries_in_24_h" in ln for ln in lines)


def test_nothing_runs_unless_the_block_is_sealed_and_its_bounds_hold(tmp_path):
    ro, seeds = make_run(block=None)
    assert BQ.policy(ro) is None and BQ.automatic(ro) is False
    assert BQ.start_witness_if_sealed(ro, None, validator_id="val-00", seed=seeds["val-00"], state_dir=tmp_path) is None
    assert BQ.start_witness_for_signer(ro, None, validator_id="val-00", seed=seeds["val-00"], state_dir=tmp_path) is None
    manual, seeds2 = make_run(block={"v": 1})
    assert BQ.policy(manual) == {"v": 1} and BQ.automatic(manual) is False
    with pytest.raises(DynError):
        BQ.Witness(run_object=manual, store=None, validator_id="val-00", seed=seeds2["val-00"], state_path=tmp_path / "w.json")
    for bad in ({"v": 2}, {"v": 1, "max_outage_s": 59}, {"v": 1, "max_outage_s": 86_401}, {"v": 1, "max_per_day": 3},
                {"v": 1, "max_outage_s": 600, "max_per_day": 0}, {"v": 1, "max_outage_s": 600, "other": 1}, [1]):
        with pytest.raises(DynError):
            BQ.validate_policy(bad)
    BQ.validate_policy({"v": 1, "max_outage_s": 1800, "max_per_day": 12})
    # a key that is not the validator's own starts no witness
    sealed, seeds3 = make_run()
    with pytest.raises(DynError) as exc:
        BQ.Witness(run_object=sealed, store=None, validator_id="val-00", seed=seeds3["val-01"], state_path=tmp_path / "w.json")
    assert exc.value.status == D.CERT_INVALID
    # without a sealed operator key no operator record is made or accepted
    nokey, _ = make_run(operator=False)
    assert BQ.operator_pubkey(nokey) is None
    with pytest.raises(DynError) as exc:
        BQ.verify_operator(nokey, b"\xa0")
    assert exc.value.status == D.REFUSED_POLICY


def test_the_sealed_block_passes_the_run_schema_and_has_policy_rows():
    from mesh.control import production_policy as PP
    assert PP.classify_key("relay_tier_policy.blackout_reentry").policy_class is PP.PolicyClass.ALLOWED
    for k in ("v", "max_outage_s", "max_per_day"):
        assert PP.classify_key(f"blackout_reentry.{k}").policy_class is PP.PolicyClass.ALLOWED
    assert "blackout_reentry" in PP.schema_relay_tier_policy_keys()
    S._relay_tier_policy_check({"relay_tier_policy": {"v": 1, "blackout_reentry": {"v": 1, "max_outage_s": 1800}}})
    with pytest.raises(DynError):
        S._relay_tier_policy_check({"relay_tier_policy": {"v": 1, "blackout_reentry": {"v": 1, "max_outage_s": 5}}})


# ---------------------------------------------------------------------------------------------
# the same attacks from a SEPARATE attacker process (tests/control/_attacker.py)
# ---------------------------------------------------------------------------------------------

def _attack(role, url, ro, key: bytes, tmp_path, *extra) -> dict:
    import json
    import os
    ro_file, key_file = tmp_path / "attacker-run-object.cbor", tmp_path / f"attacker-{role}.key"
    ro_file.write_bytes(cbor.encode(ro))
    key_file.write_bytes(key)
    env = dict(os.environ, PYTHONPATH=str(Path(__file__).resolve().parents[2]))
    done = subprocess.run([sys.executable, str(Path(__file__).resolve().parent / "_attacker.py"),
                           role, url, str(ro_file), str(key_file), *[str(x) for x in extra]],
                          capture_output=True, text=True, timeout=60, env=env)
    assert done.returncode == 0, done.stderr[-800:]
    return json.loads(done.stdout.strip().splitlines()[-1])


@pytest.mark.parametrize("role", ["relay", "validator"])
def test_an_attacker_process_with_one_relay_or_one_validator_gets_no_reentry(tmp_path, role):
    ro, seeds = make_run()
    with running_etcd(tmp_path / "etcd") as (store, url, _proc):
        heads, clock = Heads(store, ro), Clock()
        ws, _ = witnesses(ro, seeds, store, tmp_path, clock, only={"val-00", "val-01", "val-02"})
        # (1) while the head is FRESH: the attacker wants the relays to accept a re-entry for it
        stall(heads, clock, ws, seconds=0)
        key = seeds["val-03"] if role == "validator" else bytes(SigningKey.generate())
        extra = ("val-03", clock()) if role == "validator" else ("-", clock())
        out = _attack(role, url, ro, key, tmp_path, *extra)
        assert out["committed"] and out["head_seq"] == heads.seq
        notes: list[str] = []
        assert authorization(store, ro, clock, notes) is None
        assert any("not signed by the sealed operator key" in n for n in notes), notes
        assert any(("quorum not met: got 1 < 3" in n) if role == "validator" else ("no validator signature" in n)
                   for n in notes), notes
        assert [w.tick()["reason"] for w in ws.values()] == ["fresh"] * 3      # honest validators: nothing to sign
        assert authorization(store, ro, clock) is None
        # (2) during a real outage: its rows are in the way; the honest quorum still forms, for the true head
        clock.t += 300_000
        _attack(role, url, ro, key, tmp_path, *(("val-03", clock()) if role == "validator" else ("-", clock())))
        assert authorization(store, ro, clock) is None
        assert all(w.tick()["signed"] for w in ws.values())
        auth = authorization(store, ro, clock)
        assert auth is not None and auth["authority"] == "validators" and auth["body"]["durable_head_seq"] == heads.seq
        # three honest validators checked the head themselves; the attacker's own signature over the payload
        # they agreed to adds nothing it could not get by being honest
        assert {"val-00", "val-01", "val-02"} <= set(auth["signers"])
