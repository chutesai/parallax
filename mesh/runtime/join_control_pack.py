"""B3.5.5/B3.6 committed install inputs, independent of legacy pack files."""
from __future__ import annotations

import logging
import sys
import time
from functools import lru_cache

from mesh.control import schema as S
from mesh.discovery.records import OWN, XFER
from mesh.identity.certificates import context_check, schema
from mesh.wire import cbor, envelope, ids
from mesh.wire.status import DynError, DynStatus as D

COMPONENTS = ('fp32_masters', 'optimizer_moments', 'optimizer_steps', 'adapter_weights',
              'adapter_optimizer', 'outer_momentum', 'fold_cadence', 'restart_book',
              'evidence_watermarks', 'consumed_sequences', 'router_balancing', 'publication_lineage')


_log = logging.getLogger(__name__)
_DIGEST_SITES: dict = {}        # (file, line) -> [time of the last line, refusals not logged since]
_DIGEST_SITE_EVERY_S = 1.0
_DIGEST_SITES_MAX = 512


def _name_digest_refusal(detail):
    """One warning line that names WHERE a digest refusal was raised (measurement only: the refusal and
    its reply are unchanged). ``require`` is the check of many modules and most of its digest refusals
    carry the default words 'committed join inputs', so the status alone does not say which comparison
    failed (unpublished engineering notes item 6: a relay refused 278 times and the place was never known). At most
    one line a second per place; the count of the ones left out is in the next line."""
    try:
        frames, frame = [], sys._getframe(2)
        while frame is not None and len(frames) < 5:
            code = frame.f_code
            frames.append(f"{code.co_filename.rsplit('/', 1)[-1]}:{code.co_name}:{frame.f_lineno}")
            frame = frame.f_back
        site, now = frames[0] if frames else "?", time.monotonic()
        entry = _DIGEST_SITES.get(site)
        if entry is None:
            if len(_DIGEST_SITES) >= _DIGEST_SITES_MAX:
                _DIGEST_SITES.clear()
            entry = _DIGEST_SITES[site] = [0.0, 0]
        if now - entry[0] < _DIGEST_SITE_EVERY_S:
            entry[1] += 1
            return
        left_out, entry[0], entry[1] = entry[1], now, 0
        _log.warning("DIGEST_REFUSED_AT %s detail=%r called_from=%s not_logged_since_last=%d",
                     site, detail, " < ".join(frames[1:]), left_out)
    except Exception:           # naming the place must never change the refusal
        pass


def require(condition, status=D.RECORD_REJECTED, detail='committed join inputs', *, refusal_reason=0):
    if not condition:
        if status == D.REFUSED_DIGEST:
            _name_digest_refusal(detail)
        raise DynError(status, detail, refusal_reason=refusal_reason)


@lru_cache(maxsize=4)
def _signed_native_run(run_env, policy_raw, control_key):
    """Only immutable structural and signature checks. No keeper or permission is retained."""
    signed = envelope.verify('run-object', run_env, control_key)
    run = S.RUN_OBJECTS.decode(signed.body_bytes)
    policy = S.POLICY_COPIES.decode(policy_raw)
    S.validate_policy_binding(policy, run, run_env)
    return signed.body_bytes


def authenticated_run(run_object, *, keeper=None, supported_run_versions=(1,)):
    """Explicit v2 consumer boundary over L1's live, authenticated closure.

    Opting in alone supplies no authority. Re-read both signed run bytes and
    the head-pinned PolicyCopy; legacy callers retain the strict v1 decoder.
    """
    native = run_object.get('native_initialization') if type(run_object) is dict else None
    matches = getattr(cbor._native_container_encode, 'matches', None)
    if (type(native) is dict and native.get('v') == 3 and run_object.get('v') == 2
            and 2 in supported_run_versions and keeper is not None and callable(matches)):
        accepted = keeper.current()
        require(accepted is not None, D.HEAD_STALE)
        # Fetch and CID-check both original documents and resolve the current
        # trust key every time. Only identical signed bytes can reuse the
        # schema and Ed25519 work. The exact-type comparison also covers
        # mutations of either in-memory RunObject at an unchanged head.
        run_env = blob(keeper.fetch, accepted.head['run_object_cid'])
        policy_raw = blob(keeper.fetch, accepted.head['policy_cid'])
        control_key = keeper.anchors.control_pubkey
        equal = False
        if all(type(value) is bytes for value in (run_env, policy_raw, control_key)):
            original = _signed_native_run(run_env, policy_raw, control_key)
            try:
                equal = matches(run_object, original) is True and matches(accepted.run_object, original) is True
            except Exception:
                pass  # Optional exact-type comparator. The full validator below owns refusals.
        if equal:
            current = keeper.current()
            require(current is not None and current.head_cid == accepted.head_cid, D.HEAD_BELOW_FLOOR)
            return run_object
        # Preserve the full schema's original refusal for malformed inputs.
    ro = S.RUN_OBJECTS.validate(run_object)
    require(ro['v'] in supported_run_versions, D.UNKNOWN_FIELD, 'unsupported run version')
    if ro['v'] == 1:
        return S.RUN_OBJECT.validate(ro)
    require(keeper is not None, D.REFUSED_AUTH, 'v2 requires authenticated L1 keeper')
    accepted = keeper.current()
    require(accepted is not None, D.HEAD_STALE)
    require(cbor.encode(accepted.run_object) == cbor.encode(ro), D.REFUSED_POLICY)
    raw = blob(keeper.fetch, accepted.head['run_object_cid'])
    signed = envelope.verify('run-object', raw, keeper.anchors.control_pubkey)
    require(S.RUN_OBJECTS.decode(signed.body_bytes) == ro, D.REFUSED_POLICY)
    policy = S.POLICY_COPIES.decode(blob(keeper.fetch, accepted.head['policy_cid']))
    S.validate_policy_binding(policy, ro, raw)
    current = keeper.current()
    require(current is not None and current.head_cid == accepted.head_cid, D.HEAD_BELOW_FLOOR)
    return ro


def blob(fetch, cid):
    data = fetch(cid)
    require(data is not None, D.RETRY_UNAVAILABLE, 'committed install blob absent')
    require(ids.cid(data) == cid, D.REFUSED_DIGEST, 'committed install CID mismatch')
    return data


def fields(row, required):
    """Nested manifest entries have no schema-v member (B3.6)."""
    require(isinstance(row, dict) and row.keys() == required.keys())
    require(all(type(row[k]) is kind for k, kind in required.items()))


def iarray(rows, keys):
    try:
        cbor.check_iarray(rows, keys)
    except cbor.CanonicalError:
        raise DynError(D.RECORD_REJECTED, 'install vector ordering') from None


class CommittedJoinPlan:
    """One immutable target/attempt/cut. Construct from a verified head's rows.

    The caller obtains own/xfer from L1's accepted snapshot, never from a roster.
    prepare() validates content sequentially before the first rank installs anything.
    Retain only CIDs/lengths; payload.fetch(cid) checks bytes on demand per rank. The
    learner's installer must return its computed rank and canonical-state digests.
    """
    def __init__(self, binding, own, xfer, payload, expected):
        self._binding, self._own, self._xfer = map(cbor.encode, (binding, own, xfer))
        self._payload, self._expected = cbor.encode(payload), cbor.encode(expected)
        self.digest = ids.sha256(cbor.encode([binding, own, xfer, payload, expected]))
        self._installed = None

    @property
    def binding(self):
        return cbor.decode(self._binding)

    @property
    def own(self):
        return cbor.decode(self._own)

    @property
    def xfer(self):
        return cbor.decode(self._xfer)

    @property
    def payload(self):
        return dict(cbor.decode(self._payload), fetch=lambda cid: blob(self._fetch, cid))

    @property
    def expected(self):
        return cbor.decode(self._expected)

    @classmethod
    def prepare(cls, run_object, own, xfer, *, participant_id, incarnation, fetch,
                source_pubkey, head=None, keeper=None, supported_run_versions=(1,)):
        ro = authenticated_run(run_object, keeper=keeper, supported_run_versions=supported_run_versions)
        own, xfer = OWN.validate(own), XFER.validate(xfer)
        require(xfer['status'] == 'OPEN' and xfer['attempt_active'], D.REFUSED_STATE)
        require((xfer['to_pid'], xfer['to_inc']) == (participant_id, incarnation), D.WRONG_INCARNATION)
        require(own['block'] == xfer['block'] < ro['geometry']['B']
                and own.get('xfer_attempt') == xfer['attempt_id']
                and own['term'] == xfer['expected_own_term'], D.REFUSED_TERM)
        require(xfer['rank_count'] == ro['rank_count'] == 8, D.RECORD_REJECTED, 'all eight ranks required')
        require('ready_digest' in xfer and 'state_digest' in xfer, D.REFUSED_PREDECESSOR)
        binding = S.binding_of(ro)
        require(isinstance(source_pubkey, bytes) and len(source_pubkey) == 32
                and ids.participant_id(source_pubkey) == xfer['from_pid'], D.CERT_INVALID)
        if 'manifest_cid' in xfer:
            raw = blob(fetch, xfer['manifest_cid'])
            require(ids.participant_id(source_pubkey) == xfer['from_pid'], D.CERT_INVALID)
            manifest = envelope.verify('handoff-manifest', raw, source_pubkey).body
            schema(manifest, {'v': int, **{k: str for k in binding}, 'block': int, 'term': int,
                'cut_fold_seq': int, 'components': list, 'expected_by_n': list,
                'consumed_vector_cid': bytes, 'install_digest': bytes})
            context_check(manifest, binding)
            require(manifest['v'] == 1 and manifest['block'] == xfer['block']
                    and manifest['cut_fold_seq'] == xfer['cut_fold_seq'], D.REFUSED_BINDING)
            components = manifest['components']
            require([r.get('name') for r in components if isinstance(r, dict)] == list(COMPONENTS))
            for component in components:
                fields(component, {'name': str, 'cid': bytes, 'byte_len': int, 'empty': bool})
                data = blob(fetch, component['cid'])
                require(len(data) == component['byte_len'] and component['empty'] == (len(data) == 0),
                        D.REFUSED_DIGEST)
            require(manifest['install_digest'] == ids.sha256(b''.join(r['cid'] for r in components)),
                    D.REFUSED_DIGEST)
            iarray(manifest['expected_by_n'], ('rank_count',))
            for row in manifest['expected_by_n']:
                fields(row, {'rank_count': int, 'digests': list})
                require(len(row['digests']) == row['rank_count']
                        and all(isinstance(d, bytes) and len(d) == 32 for d in row['digests']))
            expected = next((r['digests'] for r in manifest['expected_by_n']
                             if r['rank_count'] == ro['rank_count']), None)
            require(expected is not None, D.REFUSED_STATE, 'rank count absent: reconstruction required')
            require(ids.sha256(cbor.encode(expected)) == xfer['ready_digest'], D.REFUSED_DIGEST)
            vector = cbor.decode(blob(fetch, manifest['consumed_vector_cid']))
            iarray(vector, ('stream_id',))
            for row in vector:
                fields(row, {'stream_id': str, 'seq': int})
                require(row['seq'] >= 0)
            payload = dict(kind='handoff', manifest=raw, components=components,
                           consumed_vector_cid=manifest['consumed_vector_cid'],
                           consumed_vector=vector)
        else:
            require(head is not None, D.REFUSED_PREDECESSOR, 'reconstruction requires committed HeadRecord')
            schema(head, {'v': int, 'block': int, 'term': int, 'fold_seq': int, 'frame_cids': list,
                'chain_hash': bytes, 'consumed_vector': list, 'consumed_vector_cid': bytes,
                'consumed_vector_digest': bytes, 'previous_head_digest': bytes, 'frame_bindings': list,
                'durability_receipts': bytes, 'reset_flags': list})
            require(head['reset_flags'] == [], D.RECORD_REJECTED, 'Stage 1 reset flags')
            require(ids.sha256(cbor.encode(head)) == xfer['head_digest'], D.REFUSED_DIGEST)
            require(head.get('block') == xfer['block'] and head.get('fold_seq') == xfer['cut_fold_seq'],
                    D.REFUSED_BINDING)
            require(len(head.get('frame_cids', ())) == len(head.get('frame_bindings', ())))
            for cid, frame_binding in zip(head['frame_cids'], head['frame_bindings']):
                frame = blob(fetch, cid)
                require(len(frame) >= 4)
                size = int.from_bytes(frame[:4], 'big')
                require(0 < size <= len(frame)-4)
                header = envelope.verify('evl-frame', frame[4:4+size], source_pubkey).body
                schema(header, {'v': int, **{k: str for k in binding}, 'block': int, 'term': int,
                    'fold_seq': int, 'payload_digest': bytes, 'prev_chain_hash': bytes, 'chain_hash': bytes})
                require(all(len(header[k]) == 32 for k in ('payload_digest', 'prev_chain_hash', 'chain_hash')))
                context_check(header, binding)
                pins = {k: header[k] for k in (*binding, 'block', 'term', 'fold_seq')}
                require(header['block'] == head['block'] and header['term'] == head['term']
                        and header['fold_seq'] == head['fold_seq']
                        and ids.sha256(cbor.encode(pins)) == frame_binding, D.REFUSED_BINDING)
                require(header['payload_digest'] == ids.sha256(frame[4+size:]), D.REFUSED_DIGEST)
                chain = dict(pins, payload_digest=header['payload_digest'], prev_chain_hash=header['prev_chain_hash'])
                require(header['chain_hash'] == ids.sha256(cbor.encode(chain))
                        and header['chain_hash'] == head['chain_hash'], D.REFUSED_DIGEST)
            require(head.get('consumed_vector_cid') == ids.cid(cbor.encode(head.get('consumed_vector')))
                    and head.get('consumed_vector_digest') == ids.sha256(cbor.encode(head.get('consumed_vector'))),
                    D.REFUSED_DIGEST)
            iarray(head['consumed_vector'], ('stream_id',))
            for row in head['consumed_vector']:
                fields(row, {'stream_id': str, 'seq': int})
                require(row['seq'] >= 0)
            # [DECISION] Reconstruction checks the committed ready_digest after
            # installation; it has no manifest expected_by_n to check beforehand.
            expected = []
            payload = dict(kind='reconstruction', head=head,
                           consumed_vector=head['consumed_vector'])
        result = cls(binding, own, xfer, payload, expected)
        result._fetch = fetch
        result.source_pubkey = bytes(source_pubkey)
        result.collective_timeout_s = ro['timing']['T_coll']/1000
        return result

    def matches(self, own, xfer):
        return cbor.encode(own) == self._own and cbor.encode(xfer) == self._xfer
