"""A control store put back from an older copy: refused by every validator's witness and by the relays'
authorization, with and without the automatic quorum, unless the operator's signed statement names exactly
this store and covers what each validator saw (mesh/control/store_recovery.py).

REAL control store binary; the store is really stopped, its data directory really replaced by an older copy.
Each validator is one ``Witness`` with its own key, record file and clock. The attacker tests run a separate
process that holds the store's address and recorded rows and no key.
"""
from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from nacl.signing import SigningKey

sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_quorum_witness import (OPERATOR_SEED, Clock, Heads, authorization, etcd_keeping_its_data,  # noqa: E402
                                             make_run, stall, witnesses)

from mesh.control import blackout_quorum as BQ  # noqa: E402
from mesh.control import schema as S  # noqa: E402
from mesh.control import store_recovery as SR  # noqa: E402
from mesh.control.client import Put  # noqa: E402
from mesh.wire import cbor  # noqa: E402
from mesh.wire.status import DynError, DynStatus as D  # noqa: E402

ATTACKER = Path(__file__).resolve().parent / "_attacker_b.py"


def run_with_recovery(*, max_lost_heads=4, recovery=True, **kw):
    ro, seeds = make_run(**kw)
    if recovery:
        ro["relay_tier_policy"]["store_recovery"] = {"v": 1, "max_lost_heads": max_lost_heads}
    return ro, seeds


def lose_three_heads(tmp_path, ro, seeds, clock):
    """Heads 1..3, a copy of the store, heads 4..6 seen fresh by every validator, then the copy is put back.
    Returns (data dir, cluster id, the witnesses' highest revision)."""
    data = tmp_path / "etcd" / "data"
    with etcd_keeping_its_data(data) as store:
        heads = Heads(store, ro)
        ws, _ = witnesses(ro, seeds, store, tmp_path, clock)
        stall(heads, clock, ws, seconds=0)
        old_seq, old_digest, cluster = heads.seq, heads.digest, BQ.cluster_id_hex(store)
    shutil.copytree(data, tmp_path / "old-copy")
    with etcd_keeping_its_data(data) as store:
        heads = Heads(store, ro)
        heads.seq, heads.digest = old_seq, old_digest
        ws, _ = witnesses(ro, seeds, store, tmp_path, clock)
        stall(heads, clock, ws, seconds=0)
        assert heads.seq == 6
        seen = max(w.state["max_revision"] for w in ws.values())
    put_back(tmp_path, data)
    return data, cluster, seen


def put_back(tmp_path, data):
    shutil.rmtree(data)
    shutil.copytree(tmp_path / "old-copy", data)


def say(store, ro, *, lost_head, lost_revision, clock, seed=OPERATOR_SEED):
    return SR.authorize(store, ro, operator_seed=seed, etcd_cluster_id=BQ.cluster_id_hex(store),
                        last_lost_head_seq=lost_head, last_lost_revision=lost_revision, now_ms=clock())


def test_an_old_copy_without_the_statement_is_refused_with_the_block_sealed(tmp_path):
    ro, seeds = run_with_recovery()
    clock = Clock()
    data, cluster, _seen = lose_three_heads(tmp_path, ro, seeds, clock)
    clock.t += 300_000
    with etcd_keeping_its_data(data) as store:
        assert BQ.cluster_id_hex(store) == cluster
        ws, lines = witnesses(ro, seeds, store, tmp_path, clock)
        results = [w.tick() for w in ws.values()]
        assert all(not r["signed"] for r in results)
        assert {r["reason"] for r in results} <= {"store_revision_went_backwards", "head_went_backwards"}, results
        assert not any("STORE_RESTORE_ACCEPTED" in ln for ln in lines)
        assert authorization(store, ro, clock) is None


def test_the_operators_statement_lets_every_validator_and_the_relays_take_the_restored_store_once(tmp_path):
    ro, seeds = run_with_recovery()
    clock = Clock()
    data, _cluster, seen = lose_three_heads(tmp_path, ro, seeds, clock)
    clock.t += 300_000
    with etcd_keeping_its_data(data) as store:
        sp = S.Partition(ro["run_id"], "services")
        said = say(store, ro, lost_head=6, lost_revision=seen, clock=clock)
        assert said["restored_head_seq"] == 3 and said["heads_declared_lost"] == 3 and said["publication_resumes_at_seq"] == 8
        ws, lines = witnesses(ro, seeds, store, tmp_path, clock)
        for w in ws.values():
            w.tick()
            assert w.state["head_seq"] == 3 and w.state["store_restores"] == [said["statement_id"]]
        assert sum("STORE_RESTORE_ACCEPTED" in ln for ln in lines) == 4, lines
        # the relays' authorization for the stale restored head is the statement itself, the operator's
        auth = authorization(store, ro, clock)
        assert auth is not None and auth["authority"] == BQ.STORE_RESTORE_AUTHORITY
        assert auth["body"]["durable_head_seq"] == 3 and auth["store_restore"]["last_lost_head_seq"] == 6
        # used and logged: the statement stays in the store, the log entry verifies with the sealed keys
        assert BQ.log_and_consume(store, sp, from_seq=3, new_seq=8, authorization=auth) is True
        assert store.get(sp.key(SR.STATEMENT_KEY))[0] is not None
        logged = BQ.verify_logged(ro, store.get(sp.key(BQ.LOG_PREFIX + "3"))[0].value)
        assert logged["authority"] == BQ.STORE_RESTORE_AUTHORITY and logged["new_seq"] == 8
        rows = [{"k": r.key, "v": r.value} for r in store.range_prefix(sp.key("store-restore/"))[0]]
        (tmp_path / "recorded.cbor").write_bytes(cbor.encode(rows))
        # the fleet goes on: head 8 (4..7 are given up), seen fresh by every validator
        import hashlib
        heads = Heads(store, ro)
        heads.seq, heads.digest = 7, hashlib.sha256(store.get(sp.key("heads/3"))[0].value).digest()
        clock.t += 5_000
        heads.publish(clock.t)
        assert [w.tick()["reason"] for w in ws.values()] == ["fresh"] * 4, lines
    # THE SAME COPY PUT BACK A SECOND TIME, the recorded statement written into it by a process without any key
    put_back(tmp_path, data)
    clock.t += 300_000
    with etcd_keeping_its_data(data) as store:
        out = subprocess.run([sys.executable, str(ATTACKER), store.endpoints[0], str(tmp_path / "recorded.cbor")],
                             capture_output=True, text=True, timeout=60)
        assert out.returncode == 0, out.stderr[-800:]
        ws, lines = witnesses(ro, seeds, store, tmp_path, clock)
        results = [w.tick() for w in ws.values()]
        assert all(not r["signed"] for r in results)
        assert {r["reason"] for r in results} <= {"store_revision_went_backwards", "head_went_backwards"}, results
        assert sum("statement_already_used_by_this_holder" in ln for ln in lines) == 4, lines
        # the relays: the recorded statement names the head that is committed again, so the store offers it;
        # what stops a relay is its own floor (head 8, above what the statement gave up): the relay test
        auth = authorization(store, ro, clock)
        assert auth is None or auth["store_restore"]["last_lost_head_seq"] == 6


def test_a_statement_that_gives_up_less_than_a_validator_saw_does_not_move_it(tmp_path):
    ro, seeds = run_with_recovery()
    clock = Clock()
    data, _cluster, seen = lose_three_heads(tmp_path, ro, seeds, clock)
    clock.t += 300_000
    with etcd_keeping_its_data(data) as store:
        say(store, ro, lost_head=5, lost_revision=seen, clock=clock)      # the validators saw head 6
        ws, lines = witnesses(ro, seeds, store, tmp_path, clock)
        assert all(not w.tick()["signed"] for w in ws.values())
        assert any("head_floor_above_the_statement floor_seq=6 last_lost_head_seq=5" in ln for ln in lines), lines
        # and one that names too low a revision
        say(store, ro, lost_head=6, lost_revision=0, clock=clock)
        ws, lines = witnesses(ro, seeds, store, tmp_path, clock)
        assert all(not w.tick()["signed"] for w in ws.values())
        assert any("revision_floor_above_the_statement" in ln for ln in lines), lines


def test_no_other_key_and_no_larger_loss_than_sealed_makes_a_statement(tmp_path):
    ro, seeds = run_with_recovery(max_lost_heads=2)
    clock = Clock()
    data, _cluster, seen = lose_three_heads(tmp_path, ro, seeds, clock)
    clock.t += 300_000
    with etcd_keeping_its_data(data) as store:
        sp = S.Partition(ro["run_id"], "services")
        with pytest.raises(DynError) as exc:                  # three heads; the run seals two
            say(store, ro, lost_head=6, lost_revision=seen, clock=clock)
        assert exc.value.status == D.REFUSED_LIMIT
        for seed in (seeds["val-00"], bytes(SigningKey.generate())):   # a validator's key; any other key
            with pytest.raises(DynError) as exc:
                say(store, ro, lost_head=5, lost_revision=seen, clock=clock, seed=seed)
            assert exc.value.status == D.CERT_INVALID
        # a record over the sealed bound, correctly signed by the operator key but written past the command
        durable = BQ.read_durable_head(store, sp)
        payload = {"v": 1, "authority": "operator", **{k: str(ro[k]) for k in ("run_genesis_id", "run_id", "lineage_id")},
                   "etcd_cluster_id": BQ.cluster_id_hex(store), "restored_revision": durable["revision"],
                   "restored_head_seq": 3, "restored_head_body_cid": durable["cur"]["body_cid"],
                   "restored_head_body_digest": durable["cur"]["body_digest"], "last_lost_head_seq": 6,
                   "last_lost_revision": seen, "issued_unix_ms": clock()}
        assert store.txn([], [Put(sp.key(SR.STATEMENT_KEY), SR.sign_statement(payload, OPERATOR_SEED))]).succeeded
        ws, lines = witnesses(ro, seeds, store, tmp_path, clock)
        assert all(not w.tick()["signed"] for w in ws.values())
        assert any("REFUSED_LIMIT" in ln for ln in lines), lines
        assert authorization(store, ro, clock) is None


def test_a_run_that_does_not_seal_the_block_ignores_a_statement(tmp_path):
    sealed_ro, seeds = run_with_recovery()
    plain = {**sealed_ro, "relay_tier_policy": {k: v for k, v in sealed_ro["relay_tier_policy"].items() if k != "store_recovery"}}
    clock = Clock()
    data, _cluster, seen = lose_three_heads(tmp_path, plain, seeds, clock)
    clock.t += 300_000
    with etcd_keeping_its_data(data) as store:
        say(store, sealed_ro, lost_head=6, lost_revision=seen, clock=clock)   # made for a run that seals it
        with pytest.raises(DynError) as exc:
            say(store, plain, lost_head=6, lost_revision=seen, clock=clock)
        assert exc.value.status == D.REFUSED_POLICY
        ws, lines = witnesses(plain, seeds, store, tmp_path, clock)
        results = [w.tick() for w in ws.values()]
        assert all(not r["signed"] for r in results)
        assert not any("STORE_RESTORE" in ln for ln in lines)
        assert authorization(store, plain, clock) is None


def test_after_the_restore_the_witness_follows_the_chain_over_the_sequences_given_up(tmp_path):
    ro, seeds = run_with_recovery()
    clock = Clock()
    data, _cluster, seen = lose_three_heads(tmp_path, ro, seeds, clock)
    clock.t += 300_000
    with etcd_keeping_its_data(data) as store:
        said = say(store, ro, lost_head=6, lost_revision=seen, clock=clock)
        ws, lines = witnesses(ro, seeds, store, tmp_path, clock)
        for w in ws.values():
            w.tick()
        heads = Heads(store, ro)
        body3, _ = store.get(heads.sp.key("heads/3"))
        import hashlib
        heads.seq, heads.digest = said["publication_resumes_at_seq"] - 1, hashlib.sha256(body3.value).digest()
        for _ in range(2):                                   # heads 8 and 9; 4..7 do not exist
            clock.t += 5_000
            heads.publish(clock.t)
            assert [w.tick()["reason"] for w in ws.values()] == ["fresh"] * 4, lines
        assert all(w.state["head_seq"] == 9 for w in ws.values())
        # a gap that no statement explains is still a broken chain
        heads.seq += 3
        clock.t += 5_000
        heads.publish(clock.t)
        assert {w.tick()["reason"] for w in ws.values()} == {"head_chain_missing"}


def test_a_restored_store_that_lost_no_head_still_waits_for_the_operator(tmp_path):
    """The restore tool's marker. The store here did not go backwards at all by anything a validator can
    see (same heads, a higher revision): without the marker the validators would sign for the stale head."""
    ro, seeds = run_with_recovery()
    clock = Clock()
    data = tmp_path / "etcd" / "data"
    with etcd_keeping_its_data(data) as store:
        heads = Heads(store, ro)
        sp = heads.sp
        ws, lines = witnesses(ro, seeds, store, tmp_path, clock)
        stall(heads, clock, ws, seconds=300)
        SR.mark_restored(store, ro, content_revision=store.revision(), bump_revision=1000, now_ms=clock())
        results = [w.tick() for w in ws.values()]
        assert {r["reason"] for r in results} == {"store_restored_awaiting_the_operator"} and not any(r["signed"] for r in results)
        notes: list[str] = []
        assert authorization(store, ro, clock, notes) is None and any("waits for the operator" in n for n in notes)
        # an operator's ORDINARY re-entry record does not stand in for the statement
        BQ.authorize_operator(store, ro, operator_seed=OPERATOR_SEED, etcd_cluster_id=BQ.cluster_id_hex(store), now_ms=clock())
        assert authorization(store, ro, clock) is None
        said = say(store, ro, lost_head=3, lost_revision=0, clock=clock)
        assert said["heads_declared_lost"] == 0 and store.get(sp.key(SR.PENDING_KEY))[0] is None
        auth = authorization(store, ro, clock)
        assert auth is not None and auth["authority"] == BQ.STORE_RESTORE_AUTHORITY


def test_a_validator_that_looks_only_after_publication_resumed_takes_the_statement_then(tmp_path):
    """Seen with real processes (an unpublished measurement: one validator answered
    head_chain_missing for the rest of the run): the restored store's revision is ABOVE what the validator saw
    (the restore raised it), the marker is gone, and the first new head is already committed when it looks."""
    import hashlib
    ro, seeds = run_with_recovery()
    clock = Clock()
    data, _cluster, seen = lose_three_heads(tmp_path, ro, seeds, clock)
    with etcd_keeping_its_data(data) as store:
        sp = S.Partition(ro["run_id"], "services")
        while store.revision() <= seen:                      # the restore tool's raised revision, in small
            store.txn([], [Put("/store/raise", b"x")])
        said = say(store, ro, lost_head=6, lost_revision=store.revision(), clock=clock)
        heads = Heads(store, ro)
        heads.seq, heads.digest = said["publication_resumes_at_seq"] - 1, hashlib.sha256(store.get(sp.key("heads/3"))[0].value).digest()
        clock.t += 5_000
        heads.publish(clock.t)                               # head 8, before any validator looks
        ws, lines = witnesses(ro, seeds, store, tmp_path, clock)
        assert [w.tick()["reason"] for w in ws.values()] == ["fresh"] * 4, lines
        assert sum("STORE_RESTORE_ACCEPTED" in ln and "after=head_chain_missing" in ln for ln in lines) == 4, lines
        assert all(w.state["head_seq"] == 8 for w in ws.values())
    # WITHOUT a statement the same store (heads 1..3, then a head 8 that names head 3) is refused: a gap nobody explains
    ro2, seeds2 = run_with_recovery(tag=0x51)
    clock2 = Clock()
    data2, _c2, seen2 = lose_three_heads(tmp_path / "second", ro2, seeds2, clock2)
    with etcd_keeping_its_data(data2) as store:
        sp = S.Partition(ro2["run_id"], "services")
        while store.revision() <= seen2:
            store.txn([], [Put("/store/raise", b"x")])
        heads = Heads(store, ro2)
        heads.seq, heads.digest = 7, hashlib.sha256(store.get(sp.key("heads/3"))[0].value).digest()
        clock2.t += 5_000
        heads.publish(clock2.t)
        ws, lines = witnesses(ro2, seeds2, store, tmp_path / "second", clock2)
        assert {w.tick()["reason"] for w in ws.values()} == {"head_chain_missing"}, lines
