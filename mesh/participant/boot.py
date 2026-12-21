"""D's ParticipantBoot for the dynamic fleet (package L1).

``DynParticipantBoot.boot(ctx)``: local sidecar discovery -> B4.6 head acceptance
(A1 HeadAcceptor, B TrustStore over the image root + the head's CRL, floor
persisted in the volume) -> Y relay selection over the accepted RelaySet -> Join
with ``ctx.token`` -> JoinCertificate verification -> ``BootResult`` with a
signing heartbeat sink and a running verified-TrainerView poller.

Every wait honours ``ctx.cancel`` and ``ctx.deadline_monotonic``. The join token
is sent only inside the JoinReq frame; it never reaches argv, env, logs, or
exception text.

Supervisor wiring: ``PARALLAX_BOOT_FACTORY=mesh.participant.boot:DynParticipantBoot``
(D instantiates a type; ``factory()`` returns the same object for callers that
want a function).
"""

from __future__ import annotations

import logging
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from mesh import participant as P
from mesh.discovery.client import DiscoveryClient
from mesh.identity.join import build_join_request
from mesh.node_supervisor.seams import BootContext, BootResult, validate_target_policy
from mesh.node_supervisor.self_check import (
    relay_clock_status, relay_majority_clock_status, relay_majority_sampled, relay_signers_required,
)
from mesh.node_supervisor.status_codes import (
    ConfigError,
    FirstContactError,
    FirstContactStatus,
)
from mesh.control import wide_area as _wide_area
from mesh.participant import relay_latency as _relay_latency
from mesh.participant import session as SS
from mesh.participant.rpc import (
    MAX_RPC_TIMEOUT_S,
    PROTOCOL_VERSION,
    DynRpcClient,
    client_factory,
    JoinOutcome,
    RpcReply,
    join_preimage,
    verify_join_reply,
)
from mesh.wire import cbor, envelope, ids
from mesh.wire.status import DynError, DynStatus

log = logging.getLogger("mesh.participant")

ENV_TRUST_DIR = "PARALLAX_TRUST_DIR"
DEFAULT_TRUST_DIR = "/opt/parallax/trust"

# B4.5 exit table: which head/closure refusal becomes which first-contact status.
_HEAD_STATUS = {
    DynStatus.HEAD_EQUIVOCATION: FirstContactStatus.HEAD_EQUIVOCATION,
    DynStatus.DIVERSITY_UNMET: FirstContactStatus.DIVERSITY_UNMET,
    DynStatus.CERT_INVALID: FirstContactStatus.CERT_INVALID,
    DynStatus.REVOKED: FirstContactStatus.CERT_INVALID,
    DynStatus.EXPIRED: FirstContactStatus.CERT_INVALID,
    DynStatus.NOT_YET_VALID: FirstContactStatus.CERT_INVALID,
    DynStatus.ROLE_DENIED: FirstContactStatus.ROLE_REFUSED,
    DynStatus.HEAD_STALE: FirstContactStatus.HEAD_UNACCEPTABLE,
    DynStatus.HEAD_SKEW: FirstContactStatus.HEAD_UNACCEPTABLE,
    DynStatus.HEAD_BELOW_FLOOR: FirstContactStatus.HEAD_UNACCEPTABLE,
    DynStatus.WRONG_RUN: FirstContactStatus.HEAD_UNACCEPTABLE,
    DynStatus.NOT_IN_RELAY_SET: FirstContactStatus.HEAD_UNACCEPTABLE,
}
# [DECISION] Inside the one B4.5 attempt these are re-fetched until the deadline: the
# sidecar may still be bootstrapping, or may serve a newer head a moment later. Any
# other refusal ends the attempt at once with its mapped status.
_HEAD_RETRY = frozenset({
    DynStatus.RETRY_UNAVAILABLE, DynStatus.RETRY_NOT_LEADER, DynStatus.REFUSED_STATE,
    DynStatus.HEAD_STALE, DynStatus.HEAD_SKEW, DynStatus.HEAD_BELOW_FLOOR,
    DynStatus.DIVERSITY_UNMET,
})


class _Gate:
    """ctx.cancel + ctx.deadline_monotonic, checked before and during every wait."""

    def __init__(self, ctx: BootContext):
        self.ctx = ctx

    def remaining(self) -> float:
        return self.ctx.deadline_monotonic - time.monotonic()

    def check(self) -> None:
        if self.ctx.cancel.is_set():
            raise FirstContactError(FirstContactStatus.TIMEOUT, "boot cancelled")
        if self.remaining() <= 0:
            raise FirstContactError(FirstContactStatus.TIMEOUT, "boot deadline reached")

    def wait(self, seconds: float) -> None:
        self.ctx.cancel.wait(max(0.0, min(seconds, self.remaining())))
        self.check()


# C-RC2-25: how many fresh envelopes one Join may sign after REPLAY (16) before the refusal is
# terminal. [DECISION] Each re-sign reserves a durable per-genesis Join sequence (B2.5), so the
# count is bounded independently of the deadline; the backoff between re-signs doubles from
# ``retry_interval_s`` up to ``JOIN_RESIGN_BACKOFF_MAX_S`` and never outlives the Join deadline.
JOIN_RESIGN_MAX = 16
JOIN_RESIGN_BACKOFF_MAX_S = 2.0


def run_join(pool: SS.RelayPool, *, signed_rpc_auth: bytes, join_request: bytes, join_token: bytes,
             ctx: BootContext, retry_interval_s: float = 0.25,
             resign: Callable[[], bytes] | None = None,
             resign_backoff_max_s: float = JOIN_RESIGN_BACKOFF_MAX_S) -> RpcReply:
    """Send one signed Join until a definite result.

    The same signed bytes go to every relay on a retry-class refusal (B6.3). ``REPLAY`` (16) is the
    identity layer's envelope anti-replay refusal (C-RC2-25): the Join is re-signed as a FRESH
    envelope through ``resign`` and resubmitted after a bounded backoff; the transaction layer then
    answers by T-01.R with ``IDEMPOTENT_REPLAY`` (33, success-equivalent) carrying the original
    decision, which is returned like OK. Without ``resign`` a 16 is terminal (the caller cannot
    produce a new envelope). Any other refusal raises exactly one DynStatus; running out of time
    raises FirstContactError(TIMEOUT).
    """
    gate = _Gate(ctx)
    resigns = 0
    backoff = max(0.0, float(retry_interval_s))
    while True:
        gate.check()
        remaining = gate.remaining()
        auth = signed_rpc_auth
        try:
            peer, reply = pool.call(
                lambda c, t, cn: c.join(auth, join_request, join_token, timeout_s=t, cancel=cn),
                budget_s=min(remaining, 3 * MAX_RPC_TIMEOUT_S), attempt_s=min(remaining, MAX_RPC_TIMEOUT_S),
                cancel=ctx.cancel, tick=False)
        except DynError as exc:
            gate.check()          # a cancelled/expired call is TIMEOUT, not a refusal
            if exc.status not in SS.RETRYABLE:
                raise DynError(exc.status, "Join refused") from None
            log.info("parallax join retry: %s", exc.status.name)
            gate.wait(retry_interval_s)
            continue
        gate.check()              # P1-4: a reply that lands after the deadline/cancel is not used
        if reply.ok:
            log.info("parallax join accepted via relay %s (%s)", peer.hex(), reply.status.name)
            return reply
        if reply.status == DynStatus.REPLAY and resign is not None and resigns < JOIN_RESIGN_MAX:
            # C-RC2-25: never the same bytes again; a fresh envelope, then T-01.R answers 33.
            resigns += 1
            log.info("parallax join envelope replay refused by relay %s: re-signing (%d/%d)",
                     peer.hex(), resigns, JOIN_RESIGN_MAX)
            gate.wait(min(backoff, gate.remaining()))
            backoff = min(float(resign_backoff_max_s), max(backoff, 0.001) * 2)
            signed_rpc_auth = bytes(resign())
            continue
        raise DynError(reply.status, "Join refused")


def validate_launch_target(ctx, run_object, join_class=None):
    """Compare a local request with an already authenticated accepted run/Join."""
    policy = ctx.target_policy
    if run_object['v'] == 1:
        if policy is not None and validate_target_policy(policy).version != 1:
            raise ConfigError('target version differs from accepted run')
        return
    if policy is None or validate_target_policy(policy).version != 2:
        raise ConfigError('v2 requires an explicit target policy')
    if (policy.rank_count != run_object['rank_count'] or ctx.rank_count != policy.rank_count
            or policy.capacity_class not in run_object['allowed_capacity_classes']):
        raise ConfigError('target differs from accepted run')
    profile = run_object['execution_profile']
    cpu = ctx.self_check.mode == 'cpu'
    if (profile == 'production' and (cpu or ctx.self_check.image_class != 'prod')) or (
            profile in ('cpu', 'sim') and (not cpu or ctx.self_check.image_class != 'sim')):
        raise ConfigError('execution profile differs from authenticated run')
    if join_class is not None and join_class != policy.capacity_class:
        raise ConfigError('Join class differs from requested class')


@dataclass
class Session:
    anchors: SS.TrustAnchors
    keeper: SS.HeadKeeper
    pool: SS.RelayPool
    sink: SS.DynHeartbeatSink
    poller: SS.ViewPoller
    join: JoinOutcome

    def stop(self) -> None:
        try:
            self.poller.stop()
        finally:
            self.pool.close()


def join_time_sample(certificate, *, sent_ms: int, received_ms: int):
    """The fleet's wall time of this boot's own Join, as ``(sent, received, signed)``, or None.

    ``certificate`` is the JoinCertificate body ``verify_join_reply`` returned: signed with the
    control-service key under the image's pinned root, and inside a reply that names this process
    start's ``launch_generation``. So it was issued after this boot began to send its Join and
    before the reply arrived, also when an earlier attempt of this same boot was answered again.
    """
    try:
        issued = certificate["issued_unix_ms"]
    except (KeyError, TypeError):
        return None
    if type(issued) is not int or issued <= 0:
        return None
    return (int(sent_ms), int(received_ms), issued)


def vouch_time_sample(proof, *, run_object, relay_set, participant_id: str, session_nonce: bytes,
                      sent_ms: int, received_ms: int, with_signer: bool = False):
    """The relay's wall time of this boot's own session open, as ``(sent, received, signed)``, or None.

    The session proof carries the relay's signed vouch over the set of sessions it serves, with
    the wall time the relay wrote when it signed. The time is used only if the vouch is signed by
    a relay of the accepted relay set and its session set contains this boot's own session leaf
    with the nonce this boot drew after ``sent_ms``: a vouch signed before the request left cannot
    contain that nonce. The vouch's own expiry is not judged here, since that would use the very
    clock being measured. Anything that does not verify is None, never a reference.
    """
    from mesh.control import learner_tier as _LT

    try:
        doc = _LT.decode_session_proof(bytes(proof))
        relays = {bytes(row["peer_id"]): ids.pubkey_from_peer_id(row["peer_id"]) for row in relay_set["entries"]}
        vouch = _LT.verify_relay_vouch(doc["vouch_bytes"], run_object=run_object, active_relays=relays,
                                       check_expiry=False)
        leaf = doc["leaf"]
        if (leaf["participant_id"] != participant_id or bytes(leaf["session_nonce"]) != bytes(session_nonce)
                or len(bytes(session_nonce)) != 16 or bytes(leaf["relay_peer_id"]) != bytes(vouch["relay_peer_id"])):
            return None
        if not _LT.verify_merkle_proof(leaf, doc["merkle_path"], bytes(vouch["session_set_root"])):
            return None
        if with_signer:
            # the relay that signed: relay time is a reference only from enough DISTINCT relays
            return (int(sent_ms), int(received_ms), int(vouch["issued_unix_ms"]), bytes(vouch["relay_peer_id"]))
        return (int(sent_ms), int(received_ms), int(vouch["issued_unix_ms"]))
    except Exception:  # noqa: BLE001 - an unverifiable reply is no reference; the boot itself goes on
        return None


def outside_clock_gave_no_measurement(self_check) -> bool:
    """Whether the supervisor's outside time query gave no usable measurement (it will then judge the start
    on relay time), by the supervisor's own rule over what it reported to this boot."""
    from mesh.node_supervisor.self_check import ClockStatus, clock_within_bound

    try:
        if str(getattr(self_check, "image_class", "")) == "sim":
            return False
        return not clock_within_bound(ClockStatus(
            getattr(self_check, "clock_offset_ms", None), bool(getattr(self_check, "clock_synchronized", False)),
            str(getattr(self_check, "clock_source", "unavailable")), getattr(self_check, "clock_error", None),
            getattr(self_check, "clock_uncertainty_ms", None)), 5000)
    except Exception:  # noqa: BLE001 - unknown is "no measurement"
        return True


def sample_of_the_answered_request(sample, learner_client, *, clock):
    """``sample`` with its first local reading moved to just before the ONE request its signer answered.

    The session client fails over inside one call: a relay that does not answer costs its timeout (12 s
    or more) before the next relay is asked. The time a relay signed lies between the request it answered
    and its reply, so the seconds spent on OTHER relays before that request are not part of its
    uncertainty. The client's own reading for that request is used only when all of this holds, else the
    sample is returned as it is (the wider bracket, never a narrower one on a guess): the client reads
    the same clock as the caller; the request went to the relay that signed the sample; it was the first
    request of a fresh session nonce (so no vouch signed before it can hold the nonce); and the reading
    lies between the sample's two readings. The second reading is never moved."""
    try:
        if sample is None or len(sample) != 4:
            return sample
        sent, received, signed, signer = sample
        at = getattr(learner_client, "last_attempt_sent_ms", None)
        peer = getattr(learner_client, "last_attempt_peer", None)
        if (type(at) is not int or getattr(learner_client, "last_attempt_opened_session", None) is not True
                or not isinstance(peer, (bytes, bytearray)) or bytes(peer) != bytes(signer)
                or getattr(learner_client, "_clock_ms", None) != clock
                or not int(sent) <= at <= int(received)):
            return sample
        return (at, received, signed, signer)
    except Exception:  # noqa: BLE001 - anything unexpected keeps the wider bracket
        return sample


def more_relay_time_samples(learner_client, first_sample, *, run_object, relay_set, participant_id: str,
                            clock, need: int, check=None):
    """Relay time from ``need`` DISTINCT relays for a learner whose outside time query gave no measurement.

    One relay's signed time is no reference (a relay is trusted to be available, not to tell the time).
    The session this boot just opened is moved from relay to relay the way a failover moves it (a fresh
    nonce on the next relay of the list, ``LearnerSessionClient.reopen_on_next_relay``); each relay's vouch
    over the session set that holds the fresh nonce carries the time it signed, bracketed by two local
    readings. Stops when ``need`` distinct relays have answered or every relay of the list was asked once.
    Returns ``(samples, last proof or None)``: fewer samples than needed are simply fewer (the status built
    from them is then no reference). Never raises: a relay that cannot be reached is one sample less."""
    samples = [first_sample] if first_sample is not None else []
    last_proof = None
    signers = {bytes(s[3]) for s in samples if len(s) == 4}
    tries = max(0, len(getattr(learner_client, "_relays", ()) or ()) - 1)
    while len(signers) < int(need) and tries > 0:
        tries -= 1
        if callable(check):
            check()
        sent = int(clock())
        try:
            proof = learner_client.reopen_on_next_relay()
        except Exception:  # noqa: BLE001 - no further relay answered
            break
        last_proof = proof
        sample = vouch_time_sample(
            proof, run_object=run_object, relay_set=relay_set, participant_id=participant_id,
            session_nonce=getattr(learner_client, "_nonce", b""), sent_ms=sent, received_ms=int(clock()),
            with_signer=True)
        # its bracket: the one request this relay answered, not the wait on relays tried before it
        sample = sample_of_the_answered_request(sample, learner_client, clock=clock)
        if sample is not None:
            samples.append(sample)
            signers.add(bytes(sample[3]))
    return samples, last_proof


# One request of the majority rule's sampling waits this long at most. The round trip of a valid sample
# is under max_skew (twice the largest uncertainty the bound can pass), so a relay that has not answered
# after this time is one sample less and costs the start no more.
RELAY_TIME_SAMPLE_TIMEOUT_S = 3.0


def start_relay_majority_sealed(run_object) -> bool:
    """The run seals ``legacy_trunk_home.outage.start_relay_majority``: a learner's start survives a
    minority of relays that do not answer (the start clock here, the trunk client's protocol check)."""
    from mesh.control import trunk_outage as _TO

    return _TO.sealed_true(run_object, "start_relay_majority")


def start_clock_bound_ms(timing) -> int:
    """The bound the supervisor judges this start's clock by (``_accept_boot``: never looser than the
    seal of 5000 ms, else the run's own sealed ``timing.max_skew``), so that the majority rule counts a
    sample as valid by the same number. A timing map the supervisor would refuse gives the seal."""
    from mesh.node_supervisor.seams import resolve_timing

    try:
        return max(1, min(5000, int(resolve_timing(timing)["max_skew"])))
    except Exception:  # noqa: BLE001 - the supervisor refuses such a map itself
        return 5000


def majority_relay_time_samples(learner_client, *, run_object, relay_set, participant_id: str, clock,
                                sampled: int, check=None, timeout_s: float = RELAY_TIME_SAMPLE_TIMEOUT_S):
    """Open the session and take the signed time of ``sampled`` relays, for the majority rule.

    The relays are the first ``sampled`` of the client's own order. Each is asked ONCE with a short bound
    (``LearnerSessionClient.open_on``), one after the other: a learner holds one session, and an open on
    another relay replaces it, so the requests cannot run side by side. A relay that does not answer in
    time, or whose reply does not verify as its own signed time of this request, is one sample less.
    The session ends open on the last relay that answered (opened once more there if a later relay
    failed); when none of the sampled answered, the plain open with its failover over every relay is made
    and raises as it always did. Returns ``(samples, proof of the open session)``."""
    order = list(learner_client.relays_from_active())[:max(1, int(sampled))]
    samples: list = []
    answered: list[bytes] = []
    for peer in order:
        if callable(check):
            check()
        sent = int(clock())
        try:
            proof = learner_client.open_on(peer, timeout_s=timeout_s)
        except Exception:  # noqa: BLE001 - this relay gave no sample
            continue
        answered.append(bytes(peer))
        sample = vouch_time_sample(
            proof, run_object=run_object, relay_set=relay_set, participant_id=participant_id,
            session_nonce=getattr(learner_client, "_nonce", b""), sent_ms=sent, received_ms=int(clock()),
            with_signer=True)
        sample = sample_of_the_answered_request(sample, learner_client, clock=clock)
        if sample is not None and bytes(sample[3]) == bytes(peer):
            samples.append(sample)
    proof = learner_client.current_proof
    for peer in reversed(answered):
        if proof is not None:
            break
        if callable(check):
            check()
        try:
            proof = learner_client.open_on(peer, timeout_s=timeout_s)
        except Exception:  # noqa: BLE001 - try the one that answered before it
            proof = None
    if proof is None:
        proof = learner_client.heartbeat()
    return samples, proof


class DynParticipantBoot:
    """Implements ``mesh.node_supervisor.seams.ParticipantBoot``."""

    # The result carries ``relay_clock``: the supervisor may judge the start on it (self_check).
    supplies_relay_clock = True

    def __init__(self, *, trust_dir: str | os.PathLike | None = None,
                 discovery_factory: Callable[[str], object] | None = None,
                 rpc_factory: Callable[[str], object] = DynRpcClient,
                 clock: Callable[[], int] | None = None, view_interval_s: float | None = None,
                 retry_interval_s: float = 0.25):
        self.trust_dir = Path(trust_dir or os.environ.get(ENV_TRUST_DIR) or DEFAULT_TRUST_DIR)
        self.discovery_factory = discovery_factory or (lambda api: DiscoveryClient(api, timeout=MAX_RPC_TIMEOUT_S))
        self.rpc_factory = rpc_factory
        self.clock = clock or (lambda: time.time_ns() // 1_000_000)
        self.view_interval_s = view_interval_s
        self.retry_interval_s = retry_interval_s
        self.session: Session | None = None
        self.last_boot_status: str = ""

    # -- B4.5 / B4.6 ---------------------------------------------------------------

    def _first_contact(self, keeper: SS.HeadKeeper, gate: _Gate):
        last: DynError | None = None
        while True:
            try:
                gate.check()
            except FirstContactError:
                if last is not None and last.status in _HEAD_STATUS and not gate.ctx.cancel.is_set():
                    raise FirstContactError(_HEAD_STATUS[last.status], last.status.name) from None
                raise
            try:
                return keeper.adopt()
            except DynError as exc:
                self.last_boot_status = str(exc)
                if exc.status not in _HEAD_RETRY:
                    raise FirstContactError(_HEAD_STATUS.get(exc.status, FirstContactStatus.RECORD_REJECTED),
                                            exc.status.name) from None
                if exc.status in _HEAD_STATUS:
                    last = exc
                gate.ctx.cancel.wait(max(0.0, min(self.retry_interval_s, gate.remaining())))

    def _trust_anchors(self, root: bytes, discovery, gate: _Gate) -> SS.TrustAnchors:
        """Genesis + control cert from the sidecar (X2 fetch_trust_anchors), verified under the
        image root; retried (bounded by the boot deadline/cancel) while the sidecar has not adopted."""

        def bounded(fn):
            return SS.run_bounded(fn, timeout_s=min(SS.REMOTE_CAP_S, gate.remaining()), cancel=gate.ctx.cancel)

        last = None
        while True:
            try:
                gate.check()
            except FirstContactError:
                if last is not None and not gate.ctx.cancel.is_set():
                    raise FirstContactError(_HEAD_STATUS[last.status], last.status.name) from None
                raise
            try:
                return SS.TrustAnchors.from_discovery(root, discovery, now_ms=self.clock(), bounded=bounded)
            except DynError as exc:
                self.last_boot_status = str(exc)
                body = getattr(exc, "body", None)
                last_rej = body.get("last_rejection") if isinstance(body, dict) else None
                if last_rej is None and exc.status == DynStatus.DIVERSITY_UNMET and hasattr(discovery, "status"):
                    try:
                        st_doc = bounded(discovery.status)
                        if isinstance(st_doc, dict):
                            last_rej = st_doc.get("last_rejection")
                    except Exception:
                        last_rej = None
                if (
                    isinstance(last_rej, dict)
                    and last_rej.get("non_retryable") is True
                    and last_rej.get("all_tried_same_rejection") is True
                ):
                    rej_st = str(last_rej.get("status") or "RECORD_REJECTED")
                    rej_det = str(last_rej.get("detail") or "")
                    detail = f"{rej_st}: {rej_det}" if rej_det else rej_st
                    self.last_boot_status = f"RECORD_REJECTED: {detail}"
                    raise FirstContactError(FirstContactStatus.RECORD_REJECTED, detail) from None
                if exc.status not in _HEAD_RETRY:
                    raise FirstContactError(_HEAD_STATUS.get(exc.status, FirstContactStatus.RECORD_REJECTED),
                                            exc.status.name) from None
                if exc.status in _HEAD_STATUS:
                    last = exc
                gate.ctx.cancel.wait(max(0.0, min(self.retry_interval_s, gate.remaining())))

    def _joined_cut(self, keeper, gate, outcome):
        """Observe the committed Join in a later complete head before rank IO.

        The signed JoinReply names its pre-commit head. It cannot manufacture
        a participant term, session, or projection in that earlier snapshot.
        Refresh only reads, retaining the original launch/Join/deadline.
        """
        from mesh.runtime.committed_reads import CommittedReadCut, ReadBudget
        reply, cert = outcome.reply, outcome.certificate
        while True:
            gate.check()
            try:
                keeper.adopt()
                cut = CommittedReadCut(keeper, binding=keeper.anchors.binding,
                    participant_id=reply['participant_id'], incarnation=reply['incarnation'],
                    budget=ReadBudget(gate.ctx.deadline_monotonic, gate.ctx.cancel))
                from mesh.control import open_admission as _OA
                if _OA.light_heads_enabled(cut._run):
                    # Under light heads, per-learner part/sess/pterm rows are intentionally
                    # excluded from signed ControlHeads to keep head publish cost O(1) in N;
                    # CommittedReadCut still verifies the signed head closure and fence absence.
                    gate.check()
                    return cut
                member = cut.current_participant(reply['participant_id']).value
                if member['incarnation'] < reply['incarnation']:
                    gate.wait(self.retry_interval_s)
                    continue
                session = cut.session(reply['participant_id'], reply['incarnation']).value
            except DynError as exc:
                gate.check()
                pending = (
                    (exc.status == DynStatus.REFUSED_STATE
                     and str(exc) == 'REFUSED_STATE: record absent from complete accepted source')
                    or (exc.status == DynStatus.WRONG_INCARNATION and reply['incarnation'] > 1)
                )
                if not pending and exc.status not in (_HEAD_RETRY - {DynStatus.REFUSED_STATE}):
                    raise
                gate.wait(self.retry_interval_s)
                continue
            if (member['node_pubkey'] != cert['node_pubkey']
                    or member['capacity_class'] != cert['capacity_class']
                    or member['status'] != 'live' or member['term'] != reply['term']
                    or member['package_digest'] != bytes(gate.ctx.package_digest)
                    or member['launch_nonce_digest'] != ids.sha256(gate.ctx.identity.launch_nonce)
                    or any(member[k] != reply[k] for k in ('participant_id', 'incarnation',
                        'launch_generation', 'composer_base', 'composer_count'))
                    or session['incarnation'] != reply['incarnation']):
                raise DynError(DynStatus.REFUSED_BINDING, 'committed Join differs from original signed reply')
            if self.clock() >= session['fresh_until']:
                raise DynError(DynStatus.REFUSED_AUTH, 'joined session expired before source publication')
            gate.check()
            return cut

    # -- ParticipantBoot -------------------------------------------------------------

    def boot(self, ctx: BootContext) -> BootResult:
        if not isinstance(ctx, BootContext):
            raise ConfigError("mesh.participant.boot.DynParticipantBoot requires a BootContext")
        gate = _Gate(ctx)
        gate.check()
        # Round 3 D seam: the per-boot handoff key arrives in memory only.
        handoff_key = getattr(ctx, "handoff_key", None)
        if not isinstance(handoff_key, (bytes, bytearray)) or len(handoff_key) != 32:
            raise ConfigError("BootContext.handoff_key must be 32 bytes (package D round 8 seam)")
        rank_channel = getattr(ctx, "rank_channel", None)
        if not callable(getattr(rank_channel, "send", None)):
            raise ConfigError("BootContext.rank_channel.send(frame) is required (package D round 8 seam)")
        root = SS.read_image_root(self.trust_dir)
        identity = ctx.identity
        seed = getattr(identity, "seed", None)
        if not isinstance(seed, (bytes, bytearray)) or len(seed) != 32:
            raise ConfigError("node identity has no Ed25519 seed (package B NodeIdentity required)")
        seed = bytes(seed)
        pubkey = envelope.pubkey_of_seed(seed)
        if pubkey != bytes(identity.node_pubkey):
            raise ConfigError("node identity public key does not match its seed")
        package = bytes(ctx.package_digest)
        if len(package) != 32:
            raise ConfigError("package digest must be 32 bytes")
        participant_id = ids.participant_id(pubkey)
        dyn_dir = Path(ctx.volume) / "dyn"
        dyn_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
        api = ctx.sidecar_ctl.removeprefix("http://")
        try:
            discovery = self.discovery_factory(api)
        except DynError as exc:
            raise ConfigError(f"sidecar control API refused: {exc.status.name}") from None
        anchors = self._trust_anchors(root, discovery, gate)
        binding = anchors.binding
        keeper = SS.HeadKeeper(anchors, discovery, floor_path=dyn_dir / SS.HEAD_FLOOR_FILE,
                               store=SS.ClosureStore(dyn_dir / SS.CLOSURE_DIR), clock=self.clock,
                               supported_run_versions=(1, 2) if ctx.target_policy is not None
                               and ctx.target_policy.version == 2 else (1,))
        keeper.cancel, keeper.deadline = ctx.cancel, ctx.deadline_monotonic
        accepted = self._first_contact(keeper, gate)
        gate.check()
        ro = accepted.run_object
        validate_launch_target(ctx, ro)
        from mesh.runtime.backbone.tls import set_sealed_transport_security
        set_sealed_transport_security(ro)
        from mesh.participant.protect import start as _protect_start
        protected = None      # set below for a LEARNER of a run that seals learner_protection
        timing = dict(ro["timing"])
        if int(ro["rank_count"]) != int(ctx.rank_count):
            raise ConfigError(f"rank_count {ctx.rank_count} differs from the run's {ro['rank_count']}")
        pool = SS.RelayPool(accepted.relay_set, selection=ro.get("selection") or None, clock=self.clock,
                            # the run's sealed connection deadline (relay_tier_policy.wide_area), when the
                            # caller did not bring a client class of its own
                            rpc_factory=(client_factory(ro) if self.rpc_factory is DynRpcClient else self.rpc_factory),
                            seed=int.from_bytes(ids.sha256(pubkey)[:8], "big"),
                            participant_key=pubkey, run_object=ro,
                            # sealed wide_area.join_fanout: the pool's first clients connected together
                            fanout=int(_wide_area.value(ro, "join_fanout") or 0))
        poller = None
        try:
            floor_path = dyn_dir / SS.PARTICIPANT_FLOOR_FILE
            floor = SS.read_participant_floor(floor_path, binding["run_genesis_id"])
            from mesh.control import learner_tier as _LT
            tier_enabled = _LT.is_enabled(ro)
            # Mixed-fleet support: owners listed in native_initialization.owners
            # join Tier-1 so they can own expert blocks; all other learners enter Tier-2.
            is_tier1_owner = any(
                o.get("participant_id") == participant_id
                for o in (ro.get("native_initialization") or {}).get("owners", ())
            )
            use_learner_tier = tier_enabled and not is_tier1_owner
            learner_client = None
            proof0: bytes | None = None
            # None on the Join path: the join certificate's time is signed with the run's control-service key
            relay_time_signers: int | None = None
            relay_times: list = []
            relay_majority_of: int | None = None   # set only under the sealed majority rule (learner tier)
            if use_learner_tier:
                # Two-tier learner entry (N1): skip DynJoin.Join completely (0 part/pterm/session/lease rows).
                from types import SimpleNamespace as _NS
                from mesh.control import open_admission as _OA
                from mesh.participant.learner_session import LearnerSessionClient

                incarnation = max(1, int(identity.launch_generation), floor + 1 if floor >= int(identity.launch_generation) else int(identity.launch_generation))
                signer = SS.make_signer(seed, binding, incarnation=incarnation, package_digest=package)
                pool.set_signer(signer)
                raw_peers = list(pool.peers())
                # Sealed learner_protection only (absent: None, nothing is loaded): THE protected start of
                # this process: the protection library from the installed bundle, init with the sealed
                # release pins, startup verification against the signed manifest, the session commitment.
                # The same function on every platform. For LEARNERS only: an expert owner host is the
                # operator's own machine and joins the other way. Refuses BY NAME; a learner that is refused
                # does not train.
                try:
                    protected = _protect_start.begin(ro)
                except _protect_start.ProtectionRefused as exc:
                    raise DynError(DynStatus.REFUSED_AUTH, str(exc)) from None
                # Sealed wide_area.relay_band_ms: the session opens on the nearest relay by this learner's own
                # measurement and fails over nearest first; a full relay refuses and the next is taken.
                _latency = _relay_latency.for_run(ro, key=bytes(pubkey))
                if _latency is not None:
                    _eps = [pool.endpoint(p) for p in raw_peers]
                    _relay_latency.measure_endpoints(
                        _latency, _eps, parallel=int(_wide_area.value(ro, "join_fanout") or 8))
                    raw_peers = _relay_latency.order_peers(_latency, pool, raw_peers)
                admit_bytes: bytes | None = None
                # sealed validator rotation only: the validator set links kept beside the admission record
                # (each verified from the sealed set); nothing happens in any other run
                from mesh.control import validator_set as _VS
                if _VS.enabled(ro) and getattr(ctx, "volume", None):
                    _VS.feed_links_file(ro, Path(str(ctx.volume)) / _VS.LINKS_FILE)
                if ctx.token and not _OA.is_open_admit_token(ctx.token):
                    _OA.verify_admission_record(
                        bytes(ctx.token),
                        run_object=ro,
                        participant_id=participant_id,
                        incarnation=incarnation,
                        now_ms=self.clock(),
                        attestation_verifier=None,
                    )
                    admit_bytes = bytes(ctx.token)
                if protected is not None and protected.native:
                    # Sealed learner_protection only: the record must name THIS process's library session.
                    # The join command's record names the join process's; this process is admitted again
                    # from inside itself (same validators, same evidence path, its own commitment), binds
                    # the validators' launch claim, and uses the new record. Refuses by name.
                    from mesh.participant.attest import client as _attest_client
                    try:
                        admit_bytes = _attest_client.admission_in_this_process(
                            ctx.volume, run_object=ro, node_seed=seed, held_record=admit_bytes)
                    except _protect_start.ProtectionRefused as exc:
                        raise DynError(DynStatus.REFUSED_AUTH, str(exc)) from None
                opened_ms = self.clock()   # before the session nonce is drawn
                learner_client = LearnerSessionClient(
                    ro,
                    seed=seed,
                    incarnation=incarnation,
                    relays=raw_peers,
                    admission_record=admit_bytes,
                    pool=pool,
                    signer=signer,
                    clock_ms=self.clock,
                    shuffle_relays=_latency is None,
                    composer_count=int(ctx.rank_count),
                )
                # sealed attestation only: the session's heartbeats carry this learner's continuity proofs
                from mesh.participant.attest.client import attach_continuity as _attach_continuity
                _attach_continuity(learner_client, ctx.volume, run_object=ro, node_seed=seed)
                # Sealed outage.start_relay_majority and no outside measurement: the session is opened by
                # the sampling itself (each relay asked once, with a short bound) and the start is judged
                # on the majority rule. Otherwise everything below is as it was.
                relay_majority_of = (
                    relay_majority_sampled(len(accepted.relay_set["entries"]))
                    if start_relay_majority_sealed(ro) and outside_clock_gave_no_measurement(ctx.self_check)
                    else None)
                if relay_majority_of is not None:
                    relay_times, proof0 = majority_relay_time_samples(
                        learner_client, run_object=ro, relay_set=accepted.relay_set,
                        participant_id=participant_id, clock=self.clock, sampled=relay_majority_of,
                        check=gate.check)
                    relay_time = relay_times[0] if relay_times else None
                    relay_time_signers = 1   # not used by the majority rule; the old sampling below is skipped
                else:
                    proof0 = learner_client.heartbeat()
                    relay_time = vouch_time_sample(
                        proof0, run_object=ro, relay_set=accepted.relay_set, participant_id=participant_id,
                        session_nonce=getattr(learner_client, "_nonce", b""), sent_ms=opened_ms,
                        received_ms=self.clock(), with_signer=True)
                    # the open may have failed over past relays that did not answer: bracket the answered request
                    relay_time = sample_of_the_answered_request(relay_time, learner_client, clock=self.clock)
                    # A relay's own signature: a reference only from three distinct relays, or from every
                    # relay of the accepted set when the run has fewer (self_check, the module text).
                    relay_time_signers = relay_signers_required(len(accepted.relay_set["entries"]))
                    relay_times = [relay_time] if relay_time is not None else []
                if relay_majority_of is None and relay_time_signers > 1 and outside_clock_gave_no_measurement(ctx.self_check):
                    # The start will be judged on relay time: ask enough distinct relays (the session ends on
                    # the last relay asked, exactly as after a failover).
                    relay_times, moved_proof = more_relay_time_samples(
                        learner_client, relay_time, run_object=ro, relay_set=accepted.relay_set,
                        participant_id=participant_id, clock=self.clock, need=relay_time_signers, check=gate.check)
                    if moved_proof is not None:
                        proof0 = moved_proof
                gate.check()
                # Extract validator-signed capacity_class from the proof's admission record.
                proof_doc = cbor.decode(proof0)
                admit_payload = _OA.verify_admission_record(
                    bytes(proof_doc["admission_record_bytes"]),
                    run_object=ro,
                    participant_id=participant_id,
                    incarnation=incarnation,
                    now_ms=self.clock(),
                    attestation_verifier=None,
                )
                admitted_class = str(admit_payload["capacity_class"])
                validate_launch_target(ctx, ro, admitted_class)
                if protected is not None and protected.native:
                    # The record the RELAY holds for this session must name this process's library session
                    # wherever the record's class presents one (a class that is never handed the release
                    # secret presents no commitment and its record names none): checked again here, on the
                    # record the relay returned, so a learner that could never prove is refused by name
                    # now and not later as an overdue session.
                    import hashlib as _hashlib
                    from mesh.control import attestation as _attestation
                    from mesh.control import learner_protection as _learner_protection
                    _ref = _attestation.decode_ref(admit_payload.get("attestation_ref"))
                    if _learner_protection.secret_may_be_released(ro, str(_ref["class"])) and \
                            bytes(_ref["runtime"]) != _hashlib.sha256(protected.commitment or b"").digest():
                        raise DynError(DynStatus.REFUSED_AUTH,
                                       "learner protection refused: guard_admission_other_process (the admission "
                                       "record was not obtained by the process that holds the protection library's session)")
                SS.write_participant_floor(floor_path, binding["run_genesis_id"], incarnation)
                composer_base = int(learner_client.composer_base)
                if composer_base < _LT.TIER_COMPOSER_BASE_START:
                    raise DynError(DynStatus.REFUSED_STATE, "relay reply missing collision-free composer_base")
                outcome = _NS(
                    reply={
                        "participant_id": participant_id,
                        "incarnation": incarnation,
                        "composer_base": composer_base,
                        "composer_count": int(ctx.rank_count),
                    },
                    certificate={
                        **binding,
                        "participant_id": participant_id,
                        "incarnation": incarnation,
                        "capacity_class": admitted_class,
                    },
                    reply_envelope=b"",
                )
            else:
                # Join (B3.5.2): incarnation 0, node-derived participant id, durable Join sequence.
                request = build_join_request(seed, **binding, launch_generation=int(identity.launch_generation),
                                             launch_nonce=bytes(identity.launch_nonce), expected_participant_floor=floor,
                                             protocol_version=PROTOCOL_VERSION, package_digest=package)
                token = bytes(ctx.token)
                join_signer = SS.make_signer(seed, binding, incarnation=0, package_digest=package, node_identity=identity)
                preimage = join_preimage(request, token)
                auth = join_signer.sign("Join", preimage)
                opened_ms = self.clock()
                reply = run_join(pool, signed_rpc_auth=auth, join_request=request, join_token=token, ctx=ctx,
                                 retry_interval_s=self.retry_interval_s,
                                 # C-RC2-25: a fresh envelope (next durable Join sequence) over the SAME request
                                 # and token, so T-01.R returns the original decision as IDEMPOTENT_REPLAY.
                                 resign=lambda: join_signer.sign("Join", preimage))
                gate.check()
                outcome = verify_join_reply(
                    reply.body, control_pubkey=anchors.control_pubkey, trust=keeper.trust, binding=binding,
                    participant_id=participant_id, node_pubkey=pubkey, launch_generation=int(identity.launch_generation),
                    capacity_classes=set(ro["allowed_capacity_classes"]),
                    fenced=SS.fenced_set(keeper.accepted, keeper.fetch))
                relay_time = join_time_sample(outcome.certificate, sent_ms=opened_ms, received_ms=self.clock())
                validate_launch_target(ctx, ro, outcome.certificate["capacity_class"])
                if outcome.reply["composer_count"] != int(ctx.rank_count):
                    raise DynError(DynStatus.RECORD_REJECTED, "JoinReply composer_count differs from rank_count")
                gate.check()              # P1-4: nothing is persisted after cancel/deadline
                SS.write_participant_floor(floor_path, binding["run_genesis_id"], int(identity.launch_generation))
                incarnation = int(outcome.reply["incarnation"])
                if ro.get('cpu_lifecycle',{}).get('v') == 2:
                    SS.retain_join_evidence(dyn_dir/'cpu-causal',request,outcome.reply_envelope)
                if ro['v'] == 2:
                    self._joined_cut(keeper, gate, outcome)
                signer = SS.make_signer(seed, binding, incarnation=incarnation, package_digest=package)
                pool.set_signer(signer)
            sink = SS.DynHeartbeatSink(pool, seed=seed, binding=binding, participant_id=participant_id,
                                       incarnation=incarnation, signer=signer, rank_count=int(ctx.rank_count),
                                       timing_ms=timing, cancel=ctx.cancel,
                                       evidence_path=(dyn_dir/'cpu-causal'/'heartbeat.cbor'
                                           if ro.get('cpu_lifecycle',{}).get('v') == 2 else None),
                                       learner_session_client=learner_client)
            primary0 = learner_client.active_relay if learner_client is not None else pool.primary()
            writer = SS.HandoffSender(rank_channel, bytes(handoff_key), binding=binding,
                                      participant_id=participant_id, incarnation=incarnation,
                                      relay=(pool.endpoint(primary0), primary0.hex()),
                                      learner_proof=proof0)
            if learner_client is not None:
                learner_client.on_proof_update = lambda pf, peer: writer.set_learner_proof(
                    pf, relay_endpoint=pool.endpoint(peer), relay_peer_hex=peer.hex()
                )
            pool.on_primary_change(lambda peer, endpoint: writer.set_relay(endpoint, peer.hex()))
            # The first frame (no view yet) carries the relay (and learner_proof when tier is on), so every rank D
            # starts gets it with the key (D replays the last frame); ranks never read a relay from the environment.
            writer.withdraw(reason="no view delivered yet")
            interval = self.view_interval_s if self.view_interval_s is not None else timing["T_hb"] / 1000.0
            poller = SS.ViewPoller(pool, keeper, signer=signer, participant_id=participant_id, incarnation=incarnation,
                                   writer=writer, interval_s=interval, attempt_s=MAX_RPC_TIMEOUT_S,
                                   cancel=ctx.cancel, native_head_marker=Path(ctx.volume) / "head-available",
                                   learner_tier=use_learner_tier, learner_session_client=learner_client)
            primary = primary0
            rank_env = {
                P.ENV_PARTICIPANT_ID: participant_id,
                P.ENV_INCARNATION: str(incarnation),
                P.ENV_RUN_ID: binding["run_id"],
                P.ENV_RUN_GENESIS_ID: binding["run_genesis_id"],
                P.ENV_LINEAGE_ID: binding["lineage_id"],
                P.ENV_COMPOSER_BASE: str(outcome.reply["composer_base"]),
                P.ENV_COMPOSER_COUNT: str(outcome.reply["composer_count"]),
                P.ENV_RUN_VERSION: str(accepted.run_object['v']),
            }
            P.read_rank_env(rank_env)
            gate.check()
            keeper.deadline = None    # after boot: per-call caps only (cancel still applies)
            poller.start()
            owned_session = Session(anchors, keeper, pool, sink, poller, outcome)
            head = keeper.accepted.head
            result = BootResult(
                relay_peer_id=primary.hex(),
                head_seq=int(head["seq"]),
                head_cid=keeper.accepted.head_cid.hex(),
                participant_id=participant_id,
                incarnation=incarnation,
                run_id=binding["run_id"],
                run_genesis_id=binding["run_genesis_id"],
                lineage_id=binding["lineage_id"],
                rank_env=rank_env,
                timing_ms=timing,
                heartbeat_sink=sink,
                single_operator=bool(keeper.accepted.single_operator),
                run_failpoints=bool(ro["failpoints"]),
                relay_clock=(
                    relay_majority_clock_status(relay_times, sampled=relay_majority_of,
                                                max_skew_ms=start_clock_bound_ms(timing))
                    if relay_majority_of is not None else relay_clock_status(
                        relay_times if relay_time_signers is not None else ((relay_time,) if relay_time is not None else ()),
                        signers_required=relay_time_signers)),
            )
            # In-process authority for rank_bridge.open; never serialized to env/argv.
            result._participant_session = owned_session
            result._participant_state_dir = Path(ctx.volume) / "trainer"
            self.session = owned_session
            return result
        except BaseException:
            for cleanup in ((poller.stop,) if poller is not None else ()) + (pool.close,):
                try:
                    cleanup()
                except Exception:
                    pass  # Preserve the boot failure while attempting every cleanup.
            raise


def factory() -> DynParticipantBoot:
    """A boot configured from the environment (``PARALLAX_TRUST_DIR``)."""
    return DynParticipantBoot()


__all__ = ["DynParticipantBoot", "Session", "factory", "run_join"]
