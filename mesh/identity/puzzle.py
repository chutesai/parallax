"""T4 RunObject-sourced admission evidence and SHA-256 work.

R4 owns dispatch and ASN rate limiting. This module never treats work as an
identity, never mints Join credentials and never imports an unmerged R4 module.
"""
from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace
from typing import Mapping

from mesh.wire import cbor, envelope, ids
from mesh.wire.status import SUCCESS_EQUIVALENT, DynError, DynStatus as S
from .certificates import CONTEXT, TrustStore, context_check, digest_check, reject, schema
from .join import JoinDecision, JoinVerifier, RetainedJoinOutcome, decide_join
from .keys import guard_fixture_key
from .vouch import Voucher, require_domain, sybil_policy


CHALLENGE_DOMAIN = 'admission-challenge'
SOLUTION_DOMAIN = 'admission-puzzle'
CHALLENGE_SCHEMA = {'v': int, **CONTEXT, 'run_object_cid': bytes,
    'node_pubkey_digest': bytes, 'join_request_digest': bytes, 'relay_peer_id': bytes, 'nonce': bytes,
    'cost_bits': int, 'not_before_unix_ms': int, 'expiry_unix_ms': int}
SOLUTION_SCHEMA = {'v': int, 'challenge_cid': bytes, 'nonce': int}
UINT64_MAX = (1 << 64) - 1
PUZZLE_EVIDENCE_FIELDS = ('challenge', 'solution', 'relay_role_cert', 'relay_peer_id')


def work_digest(challenge_cid: bytes, nonce: int) -> bytes:
    """One work attempt; shared B1 encoding, independent of solver machinery."""
    if not ids.is_cid(challenge_cid) or type(nonce) is not int or not 0 <= nonce <= UINT64_MAX:
        reject(S.RECORD_REJECTED, 'work challenge CID/nonce')
    return ids.sha256(cbor.encode({'domain': 'parallax/admission-work/v1',
                                  'challenge_cid': challenge_cid, 'nonce': nonce}))


def meets_target(digest: bytes, cost_bits: int) -> bool:
    if len(digest) != 32 or type(cost_bits) is not int or not 0 <= cost_bits <= 256:
        reject(S.RECORD_REJECTED, 'SHA-256 work target')
    return int.from_bytes(digest, 'big') < (1 << (256 - cost_bits))


def launch_binding_digest(body: Mapping) -> bytes:
    """SHA-256 of the canonical Join body with `evidence` omitted.

    [DECISION C-RC2-42.4] evidence.vouch and evidence.puzzle sit in the signed
    body, so this digest cannot cover the evidence bytes that carry a challenge
    already bound to the digest. The envelope signature and the RpcAuth
    preimage still bind those bytes. B's retained-launch identity stays
    launch_generation plus the launch-nonce digest.
    """
    if type(body) is not dict or 'v' not in body:
        reject(S.RECORD_REJECTED, 'Join body')
    covered = {key: body[key] for key in body if key != 'evidence'}
    return ids.sha256(cbor.encode(covered))


EVIDENCE_FIELDS = frozenset({'v', 'policy_cid', 'vouch', 'puzzle'})
ADMISSION_ARMS = frozenset({'vouch-only', 'open-ish'})


def parse_join_evidence(body: Mapping, *, policy_cid: bytes, arm: str) -> dict:
    """C-RC2-46.1: one Join-body field, `evidence`.

    The map is `{v:1, policy_cid, vouch?, puzzle?}`. `policy_cid` is the sealed
    R4 policy CID. `puzzle` stays the nested map. `vouch` is required only when
    `arm` is `vouch-only`; under plain `open-ish` it is optional. Unknown keys
    are RECORD_REJECTED. A wrong `policy_cid` is REFUSED_POLICY. A missing
    required vouch is REFUSED_AUTH.

    [DECISION C-RC2-46.1] T4 does not add an admission_policy enum value.
    The caller that holds the sealed policy passes `arm`. A missing `v` or
    `policy_cid`, or `v` other than 1, is the same REFUSED_POLICY as a CID
    that does not match. An absent evidence map on the vouch-only arm is
    REFUSED_AUTH; on plain open-ish it is REFUSED_POLICY because the policy
    binding itself is missing.
    """
    if arm not in ADMISSION_ARMS:
        reject(S.REFUSED_POLICY, 'admission arm')
    if not ids.is_cid(policy_cid):
        reject(S.RECORD_REJECTED, 'sealed policy CID')
    if type(body) is not dict or 'evidence' not in body:
        if arm == 'vouch-only':
            reject(S.REFUSED_AUTH, 'vouch-only requires evidence.vouch in the Join body')
        reject(S.REFUSED_POLICY, 'open-ish requires evidence.policy_cid')
    evidence = body['evidence']
    if type(evidence) is not dict or evidence.keys() - EVIDENCE_FIELDS:
        reject(S.RECORD_REJECTED, 'evidence')
    # [DECISION] Incomplete or wrong policy commitment, including a non-CID
    # policy_cid, is REFUSED_POLICY. Unknown keys were already refused above.
    if (evidence.get('v') != 1 or type(evidence.get('v')) is not int
            or evidence.get('policy_cid') != bytes(policy_cid)):
        reject(S.REFUSED_POLICY, 'evidence version/policy_cid')
    if 'vouch' in evidence and (type(evidence['vouch']) is not bytes or not evidence['vouch']):
        reject(S.RECORD_REJECTED, 'evidence.vouch')
    if arm == 'vouch-only' and 'vouch' not in evidence:
        reject(S.REFUSED_AUTH, 'vouch-only requires evidence.vouch in the Join body')
    if 'puzzle' in evidence:
        puzzle = evidence['puzzle']
        if type(puzzle) is not dict or set(puzzle) != set(PUZZLE_EVIDENCE_FIELDS):
            reject(S.RECORD_REJECTED, 'evidence.puzzle')
        if any(type(puzzle[key]) is not bytes or not puzzle[key] for key in PUZZLE_EVIDENCE_FIELDS):
            reject(S.RECORD_REJECTED, 'evidence.puzzle')
    return evidence


class Puzzle:
    def __init__(self, trust_store: TrustStore, *, run_object: Mapping, run_object_cid: bytes,
                 policy_cid: bytes | None = None):
        context_check(run_object, trust_store.binding)
        if not ids.is_cid(run_object_cid):
            reject(S.RECORD_REJECTED, 'authenticated RunObject CID required')
        if policy_cid is not None and not ids.is_cid(policy_cid):
            reject(S.RECORD_REJECTED, 'sealed policy CID')
        policy = sybil_policy(run_object)
        self.cost_bits = policy['puzzle_cost_bits']
        self.max_record_bytes = policy['puzzle_max_record_bytes']
        self.challenge_ttl_ms = policy['puzzle_challenge_ttl_ms']
        # No hard-coded runtime cost. Rates are R4 buckets (C-RC2-46.2), not fields here.
        self.trust_store = trust_store
        self.binding = dict(trust_store.binding)
        self.run_object_cid = bytes(run_object_cid)
        self.policy_cid = None if policy_cid is None else bytes(policy_cid)
        self.voucher = Voucher(trust_store, run_object=run_object)

    def _challenge_body(self, b: dict) -> None:
        schema(b, CHALLENGE_SCHEMA)
        digest_check(b['node_pubkey_digest'], 'node_pubkey_digest')
        digest_check(b['join_request_digest'], 'join_request_digest')
        if (not ids.is_cid(b['run_object_cid']) or len(b['nonce']) != 32
                or not 0 <= b['cost_bits'] <= 256
                or b['expiry_unix_ms'] - b['not_before_unix_ms'] != self.challenge_ttl_ms):
            reject(S.REFUSED_AUTH, 'challenge binding/lifetime')

    def challenge(self, *, node_pubkey: bytes, relay_seed: bytes,
                  role_certificate: bytes, nonce: bytes, join_request_digest: bytes) -> bytes:
        """Nonce must be 32 fresh random bytes from the relay's CSPRNG."""
        require_domain(CHALLENGE_DOMAIN)
        digest_check(node_pubkey, 'node_pubkey')
        digest_check(join_request_digest, 'join_request_digest')
        relay_pub = envelope.pubkey_of_seed(relay_seed)
        relay_peer = ids.peer_id(relay_pub)
        guard_fixture_key(relay_pub, 'relay', testing=self.trust_store.testing)
        _, subject = self.trust_store.verify_role_with_subject(
            role_certificate, handshake_peer_id=relay_peer, role='relay')
        if subject != relay_pub:
            reject(S.REFUSED_AUTH, 'challenge signer differs from certified relay')
        now = self.trust_store.clock()
        b = {'v': 1, **self.binding, 'run_object_cid': self.run_object_cid,
             'node_pubkey_digest': ids.sha256(node_pubkey), 'relay_peer_id': relay_peer,
             'join_request_digest': join_request_digest,
             'nonce': nonce, 'cost_bits': self.cost_bits, 'not_before_unix_ms': now,
             'expiry_unix_ms': now + self.challenge_ttl_ms}
        self._challenge_body(b)
        return envelope.sign(CHALLENGE_DOMAIN, b, relay_seed, max_size=self.max_record_bytes)

    def solve(self, challenge: bytes, node_seed: bytes, *, max_attempts: int) -> bytes | None:
        """Bounded untrusted-client helper; does not authenticate the challenge.

        Returns None when its work budget is exhausted. Server verify() performs
        the certificate, context, subject and sealed-cost checks independently.
        """
        require_domain(SOLUTION_DOMAIN)
        if type(max_attempts) is not int or not 0 <= max_attempts <= UINT64_MAX:
            reject(S.RECORD_REJECTED, 'solver work budget')
        b = envelope.open_envelope(challenge, max_size=self.max_record_bytes)['_body']
        self._challenge_body(b)
        challenge_cid = ids.cid(challenge)
        for nonce in range(max_attempts):
            if meets_target(work_digest(challenge_cid, nonce), b['cost_bits']):
                return envelope.sign(SOLUTION_DOMAIN, {'v': 1, 'challenge_cid': challenge_cid,
                    'nonce': nonce}, node_seed, max_size=self.max_record_bytes)
        return None

    def verify(self, challenge: bytes, solution: bytes, *, node_pubkey: bytes,
               role_certificate: bytes, relay_peer_id: bytes, join_request_digest: bytes) -> None:
        """Proves work only. Call admit() for the credential-additive path."""
        require_domain(CHALLENGE_DOMAIN)
        require_domain(SOLUTION_DOMAIN)
        try:
            _, relay_pub = self.trust_store.verify_role_with_subject(
                role_certificate, handshake_peer_id=relay_peer_id, role='relay')
            cv = envelope.verify(CHALLENGE_DOMAIN, challenge, relay_pub, max_size=self.max_record_bytes)
            b = cv.body
            self._challenge_body(b)
            context_check(b, self.binding)
            if (len(node_pubkey) != 32 or b['node_pubkey_digest'] != ids.sha256(node_pubkey)
                    or b['relay_peer_id'] != relay_peer_id or b['run_object_cid'] != self.run_object_cid
                    or b['join_request_digest'] != join_request_digest
                    or b['cost_bits'] != self.cost_bits):
                reject(S.REFUSED_AUTH, 'challenge does not match sealed admission context')
            self.trust_store.receipt_time_live(b)
            sv = envelope.verify(SOLUTION_DOMAIN, solution, node_pubkey, max_size=self.max_record_bytes)
            schema(sv.body, SOLUTION_SCHEMA)
            challenge_cid = ids.cid(challenge)
            if (sv.body['challenge_cid'] != challenge_cid
                    or not meets_target(work_digest(challenge_cid, sv.body['nonce']), self.cost_bits)):
                reject(S.REFUSED_AUTH, 'work does not satisfy this challenge')
        except DynError as exc:
            if exc.status in {S.BAD_SIGNATURE, S.CERT_INVALID, S.ROLE_DENIED, S.EXPIRED,
                              S.NOT_YET_VALID, S.REVOKED, S.WRONG_RUN}:
                raise DynError(S.REFUSED_AUTH, 'puzzle is not authorized') from None
            raise

    def admit(self, vouch: bytes | None, challenge: bytes, solution: bytes, *,
              node_pubkey: bytes, role_certificate: bytes, relay_peer_id: bytes,
              join_request_digest: bytes) -> envelope.Verified:
        """R4 dispatch seam: credential first, then work; R4 separately rate-limits."""
        credential = self.voucher.verify(vouch, node_pubkey=node_pubkey)
        self.verify(challenge, solution, node_pubkey=node_pubkey,
                    role_certificate=role_certificate, relay_peer_id=relay_peer_id,
                    join_request_digest=join_request_digest)
        return credential

    def verify_evidence(self, body: Mapping, *, node_pubkey: bytes,
                        arm: str = 'vouch-only') -> envelope.Verified | None:
        """Verify the single evidence map after Join/RpcAuth authenticates body.

        Admission owns transport source, token, policy selection and retained-launch
        checks. None is a successful plain open-ish result without a vouch; it is
        never an authorization boolean. Errors always raise DynError.
        """
        if self.policy_cid is None:
            reject(S.REFUSED_POLICY, 'sealed policy CID required')
        if (type(body) is not dict or body.get('node_pubkey') != node_pubkey
                or type(node_pubkey) is not bytes or len(node_pubkey) != 32):
            reject(S.REFUSED_AUTH, 'evidence subject differs from authenticated Join')
        context_check(body, self.binding)
        evidence = parse_join_evidence(body, policy_cid=self.policy_cid, arm=arm)
        credential = None
        if 'vouch' in evidence:
            credential = self.voucher.verify(evidence['vouch'], node_pubkey=node_pubkey)
        if 'puzzle' in evidence:
            piece = evidence['puzzle']
            self.verify(piece['challenge'], piece['solution'], node_pubkey=node_pubkey,
                        role_certificate=piece['relay_role_cert'],
                        relay_peer_id=piece['relay_peer_id'],
                        join_request_digest=launch_binding_digest(body))
        return credential

    def admission_verifier(self, *, arm: str = 'vouch-only'):
        """R4 callback; True only after the original signed Join evidence verifies.

        R4 calls this after JoinVerifier authenticates the envelope and RpcAuth.
        Capture only the arm selected from the authenticated admission policy.
        """
        if arm not in ADMISSION_ARMS:
            reject(S.REFUSED_POLICY, 'admission arm')

        def verify(evidence, *, node_pubkey, signed_join_request):
            body = envelope.verify('join-request', signed_join_request, node_pubkey).body
            if body.get('evidence') != evidence:
                reject(S.REFUSED_AUTH, 'evidence differs from signed Join')
            self.verify_evidence(body, node_pubkey=node_pubkey, arm=arm)
            return True

        return verify

    def admit_openish(self, signed_join_request: bytes, signed_join_token: bytes, *,
                      rpc_auth, capacity_class: str, capacity_classes: set[str],
                      arm: str = 'vouch-only',
                      retained: RetainedJoinOutcome | None = None) -> 'OpenishJoin':
        """C-RC2-46.1/C-RC2-42.6 seam. JoinVerifier still owns PoP, digest and binding.

        The Join token is empty. The default arm is vouch-only, so `evidence.vouch`
        is required. Pass `arm='open-ish'` for the plain arm, where vouch is
        optional. `evidence.puzzle`, when present, stays the nested map and is
        verified even when vouch is absent. Work is not an identity: that path
        leaves `OpenishJoin.vouch` as None. B's field table must accept
        `evidence`; until the owner mount, an unpatched JoinVerifier refuses
        the field. A retained same-launch outcome is SUCCESS_EQUIVALENT (33).
        REPLAY (16) stays the envelope anti-replay code and is not returned here.
        """
        if arm not in ADMISSION_ARMS:
            reject(S.REFUSED_POLICY, 'admission arm')
        if not ids.is_cid(self.policy_cid):
            reject(S.REFUSED_POLICY, 'sealed policy CID required')
        credentials = _OpenishCredentials(self, signed_join_request, capacity_class, arm)
        verifier = JoinVerifier(credentials, binding=self.binding, capacity_classes=set(capacity_classes))
        admission = verifier.verify(signed_join_request, signed_join_token, rpc_auth=rpc_auth)
        decision = decide_join(admission, retained)
        if decision.action == 'RETAINED':
            # Same launch, including a re-signed puzzle-bearing Join. Not a new join.
            status = SUCCESS_EQUIVALENT
        elif decision.action in {'ADMIT', 'SUPERSEDE'}:
            status = S.OK
        else:
            reject(S.REFUSED_STATE, 'join decision')
        return OpenishJoin(status, admission, decision, credentials.vouch)


class _OpenishCredentials:
    """Credential strategy only. JoinVerifier retains the B3.5 checks."""

    def __init__(self, puzzle: Puzzle, signed_join_request: bytes, capacity_class: str, arm: str):
        self.puzzle = puzzle
        self.binding = puzzle.binding
        self.signed_join_request = signed_join_request
        self.capacity_class = capacity_class
        self.arm = arm
        self.vouch = None

    def verify_token(self, signed_join_token, *, node_pubkey, capacity_classes):
        if signed_join_token != b'':
            reject(S.TOKEN_REJECTED, 'C-RC2-46 open-ish requires an empty join_token')
        if self.capacity_class not in capacity_classes:
            reject(S.REFUSED_POLICY, 'learner class is not sealed')
        body = envelope.open_envelope(self.signed_join_request)['_body']
        self.vouch = self.puzzle.verify_evidence(body, node_pubkey=node_pubkey, arm=self.arm)
        token_id = ids.sha256(cbor.encode(dict(self.binding, node_pubkey=node_pubkey)))[:16].hex()
        return SimpleNamespace(body=dict(token_id=token_id, capacity_class=self.capacity_class))


@dataclass(frozen=True)
class OpenishJoin:
    status: S
    admission: object
    decision: JoinDecision
    vouch: envelope.Verified | None
