"""The signed head's admission log anchor is read ONCE per new head when the run seals
``relay_tier_policy.wide_area.anchor_reads_together`` (mesh/control/open_admission.py,
``make_store_head_log_head_provider``); unsealed every caller reads for itself, as before.

Why: with the control store's voters in three regions the corpus origin answered nobody
(an unpublished measurement: 23,112 learner timeouts with 64 checking threads).
Each of its checking threads calls this provider; when the head has changed each one read the head's whole
delivery for itself. Counted here with a store double that answers after a delay, as a far store does: the
delivery reads for ONE new head asked by 16 callers at once.
"""
import hashlib
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import pytest

from mesh.control import head_delivery, open_admission as OA, schema as S
from mesh.wire import envelope, ids

RUN = {"run_genesis_id": "a1" * 16, "run_id": "b2" * 16, "lineage_id": "c3" * 16}
SEED = hashlib.sha256(b"store-anchor").digest()


def head_env(seq: int) -> tuple[bytes, bytes]:
    body = S.CONTROL_HEAD.encode({
        "v": 1, **RUN, "lineage_generation": 0, "seq": seq, "predecessor_digest": bytes(32), "time_unix_ms": 1,
        "signer_key_id": ids.kid(envelope.pubkey_of_seed(SEED)), **{f: ids.cid(f.encode()) for f in S.SNAPSHOT_FIELDS},
        "head_bundle_cid": ids.cid(b"hb"), "single_region": True})
    return body, envelope.sign("control-head", body, SEED)


class Row:
    def __init__(self, value):
        self.value, self.mod_revision = value, 1


class FarStore:
    """heads/current at a sequence the test moves; every request takes ``delay`` s."""

    def __init__(self, delay=0.05):
        self.delay, self.seq, self.current_reads = delay, 1, 0
        self.lock = threading.Lock()

    def get(self, key, *, revision=0):
        time.sleep(self.delay)
        with self.lock:
            self.current_reads += 1
        body, _env = head_env(self.seq)
        return Row(S.HEADS_CURRENT.encode({"v": 1, "term": 1, "lineage_id": RUN["lineage_id"], "seq": self.seq,
                                           "body_cid": ids.cid(body), "body_digest": hashlib.sha256(body).digest()})), 7


def provider(monkeypatch, *, sealed: bool, read_s: float = 0.4):
    ro = {**RUN, "relay_tier_policy": {"v": 1, **({"wide_area": {"v": 1, "anchor_reads_together": 1}} if sealed else {})}}
    store, reads = FarStore(), []

    def read(_store, _part, seq, _rev, **_kw):
        reads.append(seq)
        time.sleep(read_s)                   # the delivery of a head: several documents from a far store
        return {"head": head_env(seq)[1], "blobs": []}
    monkeypatch.setattr(head_delivery, "read", read)
    # (the anchor's own decoding from the head's bundle is not what is counted here)
    monkeypatch.setattr(OA, "log_head_anchor_from_head_bundle", lambda *_a, **_k: b"anchor")
    return OA.make_store_head_log_head_provider(store, ro), store, reads


def ask_together(prov, n=16):
    with ThreadPoolExecutor(n) as ex:
        return list(ex.map(lambda _: prov(), range(n)))


def test_unsealed_every_caller_reads_the_new_heads_delivery_for_itself(monkeypatch):
    prov, _store, reads = provider(monkeypatch, sealed=False)
    assert ask_together(prov) == [b"anchor"] * 16
    assert len(reads) == 16
    _store.seq = 2                                  # the next head: again every caller
    time.sleep(1.1)
    ask_together(prov)
    assert len(reads) == 32


def test_sealed_one_caller_reads_and_the_others_take_its_answer(monkeypatch):
    prov, store, reads = provider(monkeypatch, sealed=True)
    assert ask_together(prov) == [b"anchor"] * 16
    assert reads == [1]
    before = store.current_reads
    assert ask_together(prov) == [b"anchor"] * 16 and store.current_reads == before     # within the second: no request at all
    store.seq = 2
    time.sleep(1.1)
    ask_together(prov)
    assert reads == [1, 2]


def test_sealed_a_read_longer_than_the_answer_is_kept_still_answers_the_callers_that_waited(monkeypatch):
    prov, store, reads = provider(monkeypatch, sealed=True, read_s=1.5)            # the answer is kept 1 s
    t0 = time.monotonic()
    assert ask_together(prov) == [b"anchor"] * 16
    assert reads == [1] and time.monotonic() - t0 < 2.5, "the waiting callers each read again"
    assert store.current_reads == 1


def test_a_refusal_is_never_kept_as_an_answer(monkeypatch):
    prov, _store, reads = provider(monkeypatch, sealed=True)

    def refuse(_store, _part, seq, _rev, **_kw):
        reads.append(seq)
        raise OA.DynError(OA.D.RETRY_UNAVAILABLE, "original head delivery unavailable")
    monkeypatch.setattr(head_delivery, "read", refuse)
    for _ in range(3):
        with pytest.raises(OA.DynError):
            prov()
    assert reads == [1, 1, 1]


def test_the_field_is_sealed_closed():
    from mesh.control import wide_area as W
    assert W.value({"relay_tier_policy": {"v": 1}}, "anchor_reads_together") is None
    for bad in (0, 2, True):
        with pytest.raises(Exception):
            W.validate({"v": 1, "anchor_reads_together": bad})
