"""The learner start check and relay time (review of the fourth round, section 3 item 1).

The start check let ONE relay's signed time override a healthy local measurement: a compromised or
misconfigured relay made every learner that booted against it end with "clock is not within
max_skew/2", and, with the outside time servers silent, passed a learner with any clock.

Now relay time is used only when the outside query gave no measurement, and relays' own signatures
are a reference only from three distinct relays (every relay of the accepted set when the run has
fewer than three), by their median.

Real here: the supervisor's start check and acceptance (``_start_clock_check``, ``_accept_boot``),
``relay_clock_status``, the boot's ``vouch_time_sample`` over replies built with the production
builders and signed by separate relay keys. Stand-in: the outside time query is a ``ClockStatus``
value; no supervisor process and no relay process runs here (the boot itself samples ONE relay
today: see the status file for what that means on a run with several relays).
"""
from __future__ import annotations

from pathlib import Path

import pytest

from mesh.control import learner_tier as LT
from mesh.node_supervisor import self_check as SC
from mesh.node_supervisor import supervisor as S
from mesh.node_supervisor.seams import BootResult
from mesh.node_supervisor.self_check import ClockStatus
from mesh.participant import boot as B
from mesh.wire import envelope, ids

NOW_MS = 1_800_000_000_000
GOOD = ClockStatus(offset_ms=0.0, synchronized=True, source="chrony", error=None, uncertainty_ms=1.0)
SILENT = ClockStatus(None, False, "sntp", "sntp query failed")
RUN = {"run_genesis_id": "aa" * 32, "run_id": "bb" * 32, "lineage_id": "cc" * 32,
       "timing": {"max_skew": 5000, "T_stale": 60_000},
       "learner_tier": {"v": 1, "enabled": True, "mode": "two_tier", "session_lease_ms": 30_000,
                        "vouch_period_ms": 5_000, "max_learners_per_relay": 500, "allow_zero_learners": True}}
RELAY_SEEDS = [bytes([0x31 + i]) * 32 for i in range(3)]
RELAY_PEERS = [ids.peer_id(envelope.pubkey_of_seed(s)) for s in RELAY_SEEDS]
NONCE = b"\x07" * 16
LEARNER_SEED = b"\x21" * 32


class _RelayBoot:
    supplies_relay_clock = True


def _result(relay_clock=None) -> BootResult:
    return BootResult(relay_peer_id="relay-1", head_seq=1, head_cid="c" * 64, participant_id="p1", incarnation=1,
                      run_id="r" * 32, run_genesis_id="g" * 32, lineage_id="l" * 32,
                      timing_ms={"max_skew": 5000, "T_hb": 10000, "T_hb_max": 30000},
                      heartbeat_sink=object(), relay_clock=relay_clock)


def _start(clock, result, tmp_path: Path) -> None:
    deferred = S._start_clock_check(clock, "prod", _RelayBoot())
    config = S.SupervisorConfig(bootstrap="/ip4/127.0.0.1/tcp/0", volume=tmp_path)
    S._accept_boot(result, b"t" * 32, config, clock, "prod", clock_deferred=deferred)


def _vouch_sample(relay_index: int, *, clock_ahead_ms: int, relay_set_size: int = 3):
    """One relay's signed answer to this boot's session open, through the boot's own verification."""
    seed = RELAY_SEEDS[relay_index]
    peer = RELAY_PEERS[relay_index]
    pub = envelope.pubkey_of_seed(LEARNER_SEED)
    pid = ids.participant_id(pub)
    leaf = {"v": 1, "participant_id": pid, "incarnation": 1, "node_pubkey": pub,
            "admission_record_digest": b"\x05" * 32, "relay_peer_id": peer, "session_nonce": NONCE,
            "session_epoch": 1, "session_seq": 1,
            "session_token": LT.derive_session_token(peer, pid, 1, 1, NONCE), "session_expires_ms": NOW_MS + 30_000}
    root, levels, index = LT.build_merkle_tree([leaf])
    sent, received = NOW_MS, NOW_MS + 60
    issued = (sent + received) // 2 - clock_ahead_ms
    vouch = LT.build_relay_vouch(RUN, relay_seed=seed, vouch_seq=3, session_set_root=root, session_count=1,
                                 revocation_epoch=0, issued_unix_ms=issued, expires_unix_ms=issued + 30_000,
                                 relay_lease_id=77)
    proof = LT.encode_session_proof(vouch_bytes=vouch, leaf=leaf,
                                    merkle_path=LT.merkle_proof_for_index(levels, index[(pid, 1)]))
    relay_set = {"entries": [{"peer_id": p} for p in RELAY_PEERS[:relay_set_size]]}
    return B.vouch_time_sample(proof, run_object=RUN, relay_set=relay_set, participant_id=pid, session_nonce=NONCE,
                               sent_ms=sent, received_ms=received, with_signer=True)


def test_one_relay_whose_signed_time_is_off_does_not_stop_a_learner_with_a_healthy_measurement(tmp_path):
    """The reviewer's scene (``test_s4_new_single_malicious_relay_vouch_dos_honest_learner_with_good_ntp``):
    it ended with INTERNAL "clock is not within max_skew/2"."""
    skewed = SC.relay_clock_status([(1_700_000_000_000, 1_700_000_000_010, 1_700_000_010_000)])
    assert SC.clock_measured_off(skewed, 5000)
    _start(GOOD, _result(skewed), tmp_path)


@pytest.mark.parametrize("ahead_ms", [4000, -4000, 3_600_000])
def test_the_same_through_the_boots_own_verification_of_a_relays_vouch(tmp_path, ahead_ms):
    sample = _vouch_sample(0, clock_ahead_ms=ahead_ms)
    assert sample is not None and sample[3] == RELAY_PEERS[0]
    status = SC.relay_clock_status((sample,), signers_required=1)
    assert SC.clock_measured_off(status, 5000)
    _start(GOOD, _result(status), tmp_path)


def test_with_the_outside_query_silent_one_relay_of_three_is_no_reference(tmp_path):
    """The other half: a single relay must not pass a learner whose clock nothing else measured."""
    sample = _vouch_sample(0, clock_ahead_ms=10)
    need = SC.relay_signers_required(3)
    assert need == 3
    status = SC.relay_clock_status((sample,), signers_required=need)
    assert status.offset_ms is None and status.synchronized is False and "1 relay(s), 3 required" in status.error
    with pytest.raises(S.SupervisorFailure, match="clock is not within max_skew/2"):
        _start(SILENT, _result(status), tmp_path)
    # the same relay answering three times is still one relay
    status = SC.relay_clock_status((sample, sample, sample), signers_required=need)
    assert status.offset_ms is None


def test_with_the_outside_query_silent_the_median_of_three_distinct_relays_decides(tmp_path):
    honest = [_vouch_sample(i, clock_ahead_ms=120) for i in range(3)]
    status = SC.relay_clock_status(honest, signers_required=3)
    assert status.offset_ms == 120.0 and status.uncertainty_ms == 30.0
    _start(SILENT, _result(status), tmp_path)
    # one of the three lies, either way: the median is an honest relay's
    for lie in (3_600_000, -3_600_000):
        mixed = [_vouch_sample(0, clock_ahead_ms=lie), honest[1], honest[2]]
        status = SC.relay_clock_status(mixed, signers_required=3)
        assert status.offset_ms == 120.0
        _start(SILENT, _result(status), tmp_path)
    # a clock that really is off is refused by the three
    off = [_vouch_sample(i, clock_ahead_ms=4000) for i in range(3)]
    with pytest.raises(S.SupervisorFailure, match="clock is not within max_skew/2"):
        _start(SILENT, _result(SC.relay_clock_status(off, signers_required=3)), tmp_path)


def test_a_proof_run_with_fewer_than_three_relays_needs_all_of_them(tmp_path):
    assert [SC.relay_signers_required(n) for n in (0, 1, 2, 3, 4, 9)] == [1, 1, 2, 3, 3, 3]
    one = _vouch_sample(0, clock_ahead_ms=50, relay_set_size=1)
    _start(SILENT, _result(SC.relay_clock_status((one,), signers_required=SC.relay_signers_required(1))), tmp_path)
    two = [_vouch_sample(i, clock_ahead_ms=50, relay_set_size=2) for i in range(2)]
    assert SC.relay_clock_status(two[:1], signers_required=SC.relay_signers_required(2)).offset_ms is None
    _start(SILENT, _result(SC.relay_clock_status(two, signers_required=2)), tmp_path)


def test_samples_without_a_signer_do_not_count_where_signers_are_required():
    plain = (NOW_MS, NOW_MS + 40, NOW_MS + 20)
    assert SC.relay_clock_status((plain, plain, plain), signers_required=3).offset_ms is None
    assert SC.relay_clock_status((plain,)).offset_ms == 0.0          # the join certificate's time: unchanged
    assert SC.relay_clock_status((plain,), signers_required=0).offset_ms is None


def test_the_production_boot_asks_for_the_signers_of_the_accepted_relay_set():
    """The boot's source: the session open's sample carries its signer and the status is built with the
    number of signers the accepted relay set demands; the join path's stays the control-service time."""
    import inspect

    src = inspect.getsource(B.DynParticipantBoot)
    assert "with_signer=True" in src
    assert 'relay_signers_required(len(accepted.relay_set["entries"]))' in src
    assert "signers_required=relay_time_signers" in src
