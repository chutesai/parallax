"""ParallaxPeerRecord and RelayHealth (CONTRACTS.md B3.1, B3.2).

Schemas use the ``mesh.control.schema`` DSL. Cross-field rules that the DSL
cannot express live in the schema validators. Trust, certificates, and
sequence checks stay in the X1 validators on the sidecar.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from mesh.control.schema import (
    ARRAY,
    BSTR,
    CID,
    DIGEST,
    F,
    PEER_ID,
    PPM,
    TSTR,
    UINT,
    UNIX_MS,
    Schema,
    context_fields,
    endpoint_field,
)
from mesh.wire import envelope
from mesh.wire.status import DynError, DynStatus

_ROLES = frozenset({"relay", "control-member", "head-signer", "rendezvous", "trainer"})
_LABEL = re.compile(r"[a-z0-9-]{1,32}")
_HEX32 = re.compile(r"[0-9a-f]{32}")
_AUTONAT = ("public", "private", "unknown")

# Fixed-size multiaddr protocols this slice accepts, plus length-prefixed p2p.
_FIXED = {4: 4, 41: 16, 6: 2, 273: 2}  # ip4, ip6, tcp, udp
_EMPTY = {460, 461}  # quic, quic-v1
_P2P = 421
_CIRCUIT = 290


def _reject(msg: str) -> DynError:
    return DynError(DynStatus.RECORD_REJECTED, msg)


def _uvar(buf: bytes, i: int) -> tuple[int, int]:
    n = 0
    shift = 0
    while True:
        if i >= len(buf) or shift > 28:
            raise _reject("multiaddr")
        b = buf[i]
        i += 1
        n |= (b & 0x7F) << shift
        if b < 0x80:
            return n, i
        shift += 7


def _check_multiaddr(ma: bytes) -> None:
    """Reject ``/p2p-circuit`` and truncated addresses (B3.1.2, Stages 1–2)."""
    if not isinstance(ma, bytes) or not (1 <= len(ma) <= 256):
        raise _reject("multiaddr length")
    i = 0
    while i < len(ma):
        code, i = _uvar(ma, i)
        if code == _CIRCUIT:
            raise _reject("p2p-circuit is not a Stage 1 multiaddr")
        if code == _P2P:
            ln, i = _uvar(ma, i)
            if ln != 38:
                raise _reject("p2p peer id")
            i += ln
        elif code in _FIXED:
            i += _FIXED[code]
        elif code in _EMPTY:
            pass
        else:
            # [DECISION] Unknown protocols fail closed so a circuit cannot hide
            # behind an unparsed tail.
            raise _reject(f"multiaddr protocol {code}")
        if i > len(ma):
            raise _reject("multiaddr truncated")


def _multiaddrs_check(arr: list) -> None:
    if not (0 <= len(arr) <= 8):
        raise _reject("multiaddrs: 0..8")
    for a in arr:
        _check_multiaddr(a)


def _peer_validate(p: dict) -> None:
    if p["expiry_unix_ms"] < p["time_unix_ms"] or p["expiry_unix_ms"] - p["time_unix_ms"] > 600_000:
        raise _reject("peer expiry must be within 600000 ms of time_unix_ms")
    if any(r not in _ROLES for r in p["roles"]):
        raise _reject("roles")
    non_trainer = [r for r in p["roles"] if r != "trainer"]
    if len(p["role_cert_cids"]) != len(non_trainer):
        raise _reject("role_cert_cids must match non-trainer roles")
    if ("trainer" in p["roles"]) != ("join_cert_cid" in p):
        raise _reject("join_cert_cid is required iff trainer is a role")
    if _LABEL.fullmatch(p["region"]) is None or _LABEL.fullmatch(p["capacity_class"]) is None:
        raise _reject("region and capacity_class are labels")
    if len(p["run_ids"]) > 8:
        raise _reject("run_ids")
    if any(not _HEX32.fullmatch(r) for r in p["run_ids"]):
        raise _reject("run_ids")
    if "backend_endpoints" in p and ("trainer" in p["roles"] or "relay" not in p["roles"]):
        raise _reject("backend_endpoints require the relay role")


def _health_validate(h: dict) -> None:
    if h["expiry_unix_ms"] != h["time_unix_ms"] + 15_000:
        raise _reject("relay-health expiry must be time_unix_ms + 15000")


PARALLAX_PEER_RECORD = Schema(
    "peer-record",
    (
        F("v", UINT),
        F("peer_id", PEER_ID),
        F("node_pubkey", BSTR, length=32),
        F("seq", UINT),
        F("expiry_unix_ms", UNIX_MS),
        F("time_unix_ms", UNIX_MS),
        F("roles", ARRAY, elem=TSTR, order="set"),
        F("role_cert_cids", ARRAY, elem=CID),
        F("join_cert_cid", CID, required=False),
        F("multiaddrs", ARRAY, elem=BSTR, max_len=8, check=_multiaddrs_check),
        endpoint_field("backend_endpoints", "backend", required=False, max_len=8, min_len=0),
        F("protocol_version", UINT),
        F("package_digest", DIGEST),
        F("run_ids", ARRAY, elem=TSTR, order="set", max_len=8),
        F("region", TSTR),
        F("capacity_class", TSTR),
        F("load_ppm", PPM),
    ),
    max_size=16 * 1024,
    validator=_peer_validate,
)

# Effect-context ids use the shared hex32 fields (B1.4.1), same as ControlHead.
RELAY_HEALTH = Schema(
    "relay-health",
    (
        F("v", UINT),
        *context_fields(),
        F("peer_id", PEER_ID),
        F("seq", UINT),
        F("time_unix_ms", UNIX_MS),
        F("expiry_unix_ms", UNIX_MS),
        F("load_ppm", PPM),
        F("attached", UINT),
        F("capacity_slots", UINT),
        F("capacity_bps", UINT),
        F("mesh_rtt_us", UINT),
        F("autonat", TSTR, choices=_AUTONAT),
    ),
    validator=_health_validate,
)

_SCHEMAS = {
    PARALLAX_PEER_RECORD.record: PARALLAX_PEER_RECORD,
    RELAY_HEALTH.record: RELAY_HEALTH,
}


@dataclass(frozen=True)
class SignedRecord:
    """A schema-checked signed document. ``envelope`` is canonical envelope bytes."""

    record: str
    envelope: bytes
    body: dict

    @classmethod
    def sign(cls, record: str, body: dict, seed: bytes) -> "SignedRecord":
        schema = _SCHEMAS.get(record)
        if schema is None:
            raise _reject(record)
        schema.validate(body)
        return cls(record, envelope.sign(record, body, seed), dict(body))

    def verify(self, pubkey: bytes) -> dict:
        opened = envelope.verify(self.record, self.envelope, pubkey)
        return _SCHEMAS[self.record].validate(opened.body)

# B3.12 closure schema adapter: the owning A1 schemas remain the authority.
# These row schemas describe only the discovery closure boundary, not mutation APIs.
from mesh.control import schema as S
from mesh.wire import cbor, ids


def _replicas(row):
    rs = row['replicas']
    if len(rs) != len(set(rs)) or len(rs) > 3 or len(row['failure_domains']) != len(rs):
        raise _reject('replicas/failure_domains')
    if rs:
        if row.get('primary') not in rs or 'loss_incident_id' in row:
            raise _reject('primary/loss_incident_id')
        if len(rs) == 1 and not (row['degraded'] and row['single_copy']):
            raise _reject('single replica requires degraded and single_copy')
    elif 'primary' in row or not row.get('loss_incident_id'):
        raise _reject('quarantined double loss')


def _placement(name, id_field, typ, *extra):
    return Schema(name, (F('v', UINT), F(id_field, typ), F('epoch', UINT),
        F('replicas', ARRAY, elem=PEER_ID, max_len=3), F('failure_domains', ARRAY, elem=TSTR, max_len=3),
        F('primary', PEER_ID, required=False), F('degraded', S.BOOL), F('single_copy', S.BOOL),
        F('loss_incident_id', TSTR, required=False), *extra), validator=_replicas)


def _own(r):
    if r['replicas']:
        raise _reject('Stage 1 OwnRow replicas must be empty')
    if r.get('reason') == 'durability-gap' and r['state'] != 'FROZEN':
        raise _reject('durability gap must freeze')


OWN = Schema('own', (F('v', UINT), F('block', UINT), F('holder_pid', TSTR), F('holder_inc', UINT),
    F('term', UINT), F('state', TSTR, choices=('ACTIVE', 'HANDOFF', 'SEALED', 'ORPHANED', 'ADOPTING', 'FROZEN')),
    F('replicas', ARRAY, elem=S.MAP), F('xfer_attempt', TSTR, required=False),
    F('reason', TSTR, required=False, choices=('no-capacity', 'durability-gap', 'verify-mismatch')),
    F('retained_manifest_cid', CID, required=False)), validator=_own)
HOME = _placement('home', 'frag', UINT, F('open_round', UINT, required=False))
TILE = _placement('tile', 'cid', CID)
MBOX = _placement('mbox', 'owner_pid', TSTR)
PTERM = Schema('participant-term', (F('v', UINT), F('participant_id', TSTR), F('incarnation', UINT),
    F('participant_term', UINT), F('term', UINT), F('status', TSTR, choices=('live', 'revoked')),
    F('source_generation', UINT), F('source_revision', UINT), F('source_digest', DIGEST),
    F('role', TSTR), F('effect_scope', TSTR)))
FENCE = Schema('fence', (F('v', UINT), F('participant_id', TSTR), F('incarnation', UINT),
    F('participant_term', UINT), F('reason', TSTR, choices=('session-loss', 'supersede', 'retire', 'death', 'leave')),
    F('revoke_id', S.HEX32), F('fenced_unix_ms', UNIX_MS), F('destination_set_cid', CID),
    F('destination_count', UINT), F('route_generation', UINT), F('source_generation', UINT),
    F('source_revision', UINT), F('final_heartbeat_seq', UINT), F('term', UINT)))


def _xfer(r):
    if r['status'] == 'OPEN' and not r['attempt_active'] and 'parked_reason' not in r:
        raise _reject('parked_reason required')
    if ((r['status'] == 'OPEN' and r['attempt_active'] and 'parked_reason' in r)
            or (r['status'] == 'ABORTED' and r['attempt_active'])):
        raise _reject('parking applies only to an inactive OPEN attempt')
    if 'manifest_cid' not in r and 'head_digest' not in r:
        raise _reject('manifest or reconstruction head required')
    if r['rank_count'] != 8:
        raise _reject('Stage 1 rank_count=8')


XFER = Schema('xfer', (F('v', UINT), F('block', UINT), F('attempt_id', S.HEX32),
    F('kind', TSTR, choices=('handoff', 'failover')), F('from_pid', TSTR), F('from_inc', UINT),
    F('to_pid', TSTR), F('to_inc', UINT), F('term', UINT), F('expected_own_term', UINT),
    F('source_term', UINT), F('destination_term', UINT), F('attempt_active', S.BOOL),
    F('parked_reason', TSTR, required=False, choices=('no-capacity', 'retry-limit', 'elapsed-limit')),
    F('retry_count', UINT), F('deadline_unix_ms', UNIX_MS), F('started_at_unix_ms', UNIX_MS),
    F('elapsed_budget_ms', UINT), F('recovery_generation', UINT), F('manifest_cid', CID, required=False),
    F('head_digest', DIGEST, required=False), F('cut_fold_seq', UINT), F('rank_count', UINT),
    F('ready_digest', DIGEST, required=False), F('state_digest', DIGEST, required=False),
    F('prior_attempt_digest', DIGEST, required=False), F('status', TSTR, choices=('OPEN', 'DONE', 'ABORTED'))), validator=_xfer)


def _xfer_v2(r):
    if (r['rank_count'] != 1 or ('manifest_cid' in r) == ('head_digest' in r)
            or r['status'] in ('DONE', 'ABORTED') and r['attempt_active']
            or r['status'] == 'OPEN' and (('parked_reason' in r) == r['attempt_active'])):
        raise _reject('v2 transfer rank/extent/activity/parking')


XFER_V2 = Schema('xfer', tuple(
    F('parked_reason', TSTR, required=False,
      choices=('no-capacity', 'retry-limit', 'elapsed-limit', 'manifest-ineligible'))
    if f.name == 'parked_reason' else f for f in XFER.fields), version=2, validator=_xfer_v2)
XFERS = S.VersionedSchemas(XFER, XFER_V2)


def _order(r):
    if not r['reason'].isascii() or len(r['reason']) > 256 or (r['incarnation'] == 0) != (r['participant_id'] == '*'):
        raise _reject('order reason/incarnation')


ORDER = Schema('order', (F('v', UINT), F('order_id', S.HEX32), F('participant_id', TSTR),
    F('incarnation', UINT), F('participant_term', UINT), F('action', TSTR), F('order_seq', UINT),
    F('reason', TSTR), F('term', UINT), F('expiry_unix_ms', UNIX_MS)), validator=_order)
_CLOSURE = {s.record: s for s in (S.RUN_OBJECT, S.VOTER_LIST, S.POLICY_COPY, S.RELAY_SET, S.CRL_DOC,
    S.CLUSTER_GENESIS, S.HEAD_BUNDLE, S.CONTROL_HEAD, S.HEAD_POINTER, S.CLUSTER_MEMBERSHIP,
    S.QUORUM_CHANGE, S.MEMBERSHIP_CATCHUP, S.RELAY_RECORD, OWN, HOME, TILE, MBOX, PTERM, FENCE, XFER, ORDER)}
_CERT_WINDOW = (F('not_before_unix_ms', UNIX_MS), F('not_after_unix_ms', UNIX_MS))
_CLOSURE.update({s.record: s for s in (
    PARALLAX_PEER_RECORD, RELAY_HEALTH,
    Schema('operator-cert', (F('v', UINT), F('serial', UINT), F('operator_id', TSTR), F('subject_pubkey', BSTR, length=32),
        F('caps', ARRAY, elem=TSTR, order='set'), *_CERT_WINDOW)),
    Schema('role-cert', (F('v', UINT), F('serial', UINT), F('operator_id', TSTR), F('subject_pubkey', BSTR, length=32),
        F('subject_peer_id', PEER_ID), F('role', TSTR, choices=tuple(_ROLES)), F('run_id', TSTR), *_CERT_WINDOW)),
    Schema('control-service-cert', (F('v', UINT), F('serial', UINT), F('lineage_id', S.HEX32), F('subject_pubkey', BSTR, length=32),
        F('caps', ARRAY, elem=TSTR, order='set'), *_CERT_WINDOW)),
    Schema('lineage-succession', (F('v', UINT), F('run_genesis_id', S.HEX32), F('run_id', S.HEX32),
        F('cluster_id', S.HEX32), F('predecessor_lineage_id', S.HEX32), F('predecessor_final_seq', UINT),
        F('predecessor_head_cid', CID), F('predecessor_head_digest', DIGEST), F('new_lineage_id', S.HEX32),
        F('new_generation', UINT), F('successor_cluster_id', S.HEX32), F('reason', TSTR), F('terminal_run', S.BOOL)))
)})
_SNAPSHOT = {'own': ('ownership', OWN), 'home': ('placement', HOME), 'tile': ('placement', TILE),
    'mbox': ('placement', MBOX), 'pterm': ('members', PTERM), 'fence': (None, FENCE),
    'xfer': ('ownership', XFER), 'relay': ('relays', S.RELAY_RECORD)}
_FIELDS = {'own_snapshot_cid': 'own', 'home_snapshot_cid': 'home', 'tile_snapshot_cid': 'tile',
    'mbox_snapshot_cid': 'mbox', 'participant_term_snapshot_cid': 'pterm',
    'fence_snapshot_cid': 'fence', 'xfer_snapshot_cid': 'xfer'}
_SOURCE_DOCUMENTS = {s.record: s for s in (
    S.BOOTSTRAP_CONTRIBUTORS,
    S.OWNER_CAPABILITY_SOURCE, S.OWNER_CAPABILITY_EVIDENCE, S.QUALIFIED_ISSUER_SOURCE,
    S.NATIVE_BENCHMARK_RESULT,
    S.ADMISSION_POLICY, S.ADMISSION_ASN, S.ADMISSION_DECISION, S.ADMISSION_ALARM,
    S.RELAY_OPERATOR_POLICY, S.RELAY_ELIGIBILITY_SOURCE, S.ASSIGNMENT_EVIDENCE,
    S.ASSIGNMENT_CUT, S.CANDIDATE_PREIMAGE, S.CANDIDATE_CUT,
    S.AGGREGATION_DECISION_SOURCE, S.ASYNC_SOURCE, S.PROVEN_G_WINDOW,
    S.ISSUED_RANGE_SOURCE, S.TERMINAL_WORK, S.OPENING_SOURCE, S.OPENING_ASSIGNMENT,
    S.NATIVE_INITIAL_ORIGIN, S.NATIVE_OWNER_BOOTSTRAP, S.NATIVE_INITIAL_GROUP, S.NATIVE_INITIAL_PARENT,
    S.FAA_INITIAL_PARENT, S.DOCUMENT_SOURCE, S.ASYNC_INSTALL_SOURCE,
    S.CPU_THREE_STEP_RECIPE, S.PACKAGE_AMENDMENT, S.ROLLOUT_HEALTH_POLICY, S.INITIAL_RELAY_SESSION,
    S.CPU_HANDOFF_INPUT, S.CPU_WORK_BATCH, S.CPU_WORK_RESULT, S.CPU_WORK_PROGRESS, S.CPU_SCREEN_CUT, S.CPU_WORK_OBSERVATION,
    S.CPU_TRAINED_CONTRIBUTION, S.AGGREGATION_SET, S.TRUNK_PARENT_V2, S.CPU_TRUNK_SEED_V2, S.READINESS_PROOF,
    S.CPU_FAA_INITIAL_PROPOSAL, S.CPU_FAA_ROUND_PROPOSAL, S.FAA_RECORD_V2, S.FAA_AGGREGATION_SET,
)}
_SOURCE_DOCUMENTS[S.CPU_THREE_STEP_RECIPE.record] = S.CPU_RECIPES


def validate_closure_schema(record: str, value, *, keys: dict[bytes, bytes] | None = None,
                            run_object=None, control_key=None, route_spec=None, source_rows=None,
                            historical_root=False, historical_context=(), root_key=None, read_checkpoint=None) -> None:
    """B3.12: schema every closure member; authenticate signed dependency values.

    X1 passes already authenticated bodies for RunObject/VoterList. Dependency
    vectors pass envelopes, which this adapter verifies with the caller's
    root/control/operator keys. Unknown record names always reject.
    """
    return _validate_closure_schema(record, value, keys=keys, run_object=run_object,
        control_key=control_key, route_spec=route_spec, source_rows=source_rows,
        historical_root=historical_root, historical_context=historical_context, root_key=root_key, read_checkpoint=read_checkpoint)


def _validate_closure_schema(record, value, *, keys=None, run_object=None, control_key=None,
                             route_spec=None, source_rows=None, historical_root=False,
                             historical_context=(), root_key=None, batch_services=None, read_checkpoint=None, batch_checkpoint_parts=None):
    if run_object is not None:
        S.RUN_OBJECTS.validate(run_object)
    if record in ('native-trunk-seed','native-trunk-receiver','native-trunk-model',
                  'native-trunk-genesis','native-trunk-model-index'):
        from mesh.runtime.native_trunk_retention import validate_document
        if run_object is None:
            raise _reject('native trunk dependency requires its signed run')
        validate_document(record, value, run_object, source_rows)
        return
    if record == 'recompute-certification' and run_object is not None and 'native_numerical_work' in run_object:
        from mesh.control.native_numerical_policy import certification
        certification(run_object, cbor.encode(value))
        return
    if record == 'native-fold-certification-v1':
        from mesh.control.native_fold_policy import certification
        if run_object is None:
            raise _reject('native fold certificate requires the signed RunObject')
        certification(run_object, cbor.encode(value))
        return
    if record in ('native-first-history-v1', 'native-trained-history-v1'):
        from mesh.runtime.native_first_history import validate_closure
        validate_closure(value, run_object, source_rows, trained=record == 'native-trained-history-v1')
        return
    if record == 'native-checkpoint-metadata-part':
        from mesh.control.native_checkpoint_metadata import PART_BYTES, required_parts
        if type(value) is not bytes or not 0 < len(value) <= PART_BYTES or read_checkpoint is None or type(source_rows) is not list:
            raise _reject('bounded checkpoint fragment and its owning source required')
        parts = (batch_checkpoint_parts() if batch_checkpoint_parts is not None
                 else required_parts(source_rows, run_object, read_checkpoint))
        if parts.get(ids.cid(value)) != value:
            raise _reject('checkpoint metadata fragment absent from the signed inventory')
        return
    if record == 'native-training-record':
        from mesh.control.native_training_source import validate_document
        validate_document(value,run=run_object,rows=source_rows,read_checkpoint=read_checkpoint)
        return
    if record in ('native-export-inventory-v1','native-rank-export-v1'):
        from mesh.runtime.fleet_native_registry import inventory
        from mesh.runtime.fleet_native_artifacts import ROOT_BYTES, validate_export
        from mesh.runtime.fleet_formats.tensors import unpack
        if run_object is None or 'native_exports_cid' not in run_object:
            raise DynError(DynStatus.REFUSED_POLICY,'signed native initializer inventory required')
        raw = cbor.encode(value)
        if record == 'native-export-inventory-v1':
            if ids.cid(raw) != run_object['native_exports_cid']:
                raise DynError(DynStatus.REFUSED_DIGEST,'native initializer inventory differs')
            inventory(raw,run_object)
        else:
            if len(raw) > ROOT_BYTES:
                raise DynError(DynStatus.REFUSED_LIMIT,'native initializer root exceeds its signed-format limit')
            row = unpack(raw)
            if type(row) is not dict:
                raise DynError(DynStatus.REFUSED_BINDING)
            validate_export(row,run=run_object,participant_id=row.get('participant_id'),
                incarnation=row.get('incarnation'),capacity_class=row.get('capacity_class'))
            if row['v'] not in (2, 3):
                raise DynError(DynStatus.REFUSED_POLICY,'native initializer membership index required')
        return
    if record == 'cpu-corpus-tile':
        from mesh.data.cpu_corpus import validate
        validate(value,run_object=run_object,control_key=control_key or (keys or {}).get)
        return
    # A different CID is not evidence of history. Only a root-authorized final
    # predecessor head and its exact commitments may use the original lineage.
    root_fields = {'run-object': 'run_object_cid', 'policy-copy': 'policy_cid',
        'head-bundle': 'head_bundle_cid', 'voter-list': 'voter_list_cid',
        'relay-set': 'relay_set_cid', 'crl': 'crl_cid'}
    historical_cid = ids.cid(cbor.encode(value)) if historical_root else None
    eligible = False
    historical_binding = None
    if historical_root and run_object is not None and root_key is not None:
        for context in historical_context:
            succession = envelope.verify('lineage-succession', context['succession'], root_key).body
            _CLOSURE['lineage-succession'].validate(succession)
            cert = envelope.verify('control-service-cert', context['control_cert'], root_key).body
            _CLOSURE['control-service-cert'].validate(cert)
            previous = envelope.verify('control-head', context['head'], cert['subject_pubkey'])
            S.CONTROL_HEAD.validate(previous.body)
            if (any(succession[k] != run_object[k] or previous.body[k] != run_object[k]
                    for k in ('run_genesis_id', 'run_id'))
                    or cert['lineage_id'] != succession['predecessor_lineage_id']
                    or previous.body['lineage_id'] != succession['predecessor_lineage_id']
                    or previous.body['seq'] != succession['predecessor_final_seq']
                    or previous.record_cid != succession['predecessor_head_cid']
                    or ids.sha256(previous.body_bytes) != succession['predecessor_head_digest']):
                raise _reject('closure predecessor binding differs')
            expected = (previous.record_cid if record == 'control-head'
                        else previous.body.get(root_fields.get(record)))
            if historical_cid == expected:
                eligible = True
                historical_binding = S.binding_of(previous.body)
    historical_root = eligible
    if (record in ('model-shape', 'training-recipe') and run_object is not None
            and run_object.get('state_paging', {}).get('v') == 4):
        from mesh.runtime.fleet_native_shape import validate
        validate(record, value, run_object)
        return
    if (record in ('model-shape', 'training-recipe') and run_object is not None
            and run_object.get('execution_profile') == 'production'):
        S.validate_production_model_document(record, value, run_object)
        return
    if record == 'corpus-member-table':
        if not isinstance(value, dict) or 'sig' not in value:
            raise DynError(DynStatus.CERT_INVALID, 'signed corpus member table required')
        from mesh.data.tiles import CorpusMemberTable
        table = CorpusMemberTable(cbor.encode(value), control_key or (keys or {}).get)
        if run_object is not None and (S.binding_of(table.body) != S.binding_of(run_object)
                or table.body['corpus_manifest_cid'] != run_object.get('corpus_manifest_cid')):
            raise _reject('corpus member table/run binding')
        return
    if record in ('model-shape', 'training-recipe'):
        if run_object is None or run_object['v'] != 2 or run_object['execution_profile'] not in ('cpu', 'sim'):
            raise _reject('CPU model dependency requires authenticated CPU/sim RunObject')
        if record == 'model-shape':
            S.CPU_MODEL_SHAPE.validate(value)
            if (ids.cid(cbor.encode(value)) != run_object['model']['shape_cid']
                    or value['shape_id'] != run_object['model']['shape_id']
                    or value['sequence_length'] != run_object['model']['sequence_length']):
                raise _reject('CPU shape/run binding')
        else:
            S.validate_cpu_recipe(value, run_object=run_object)
        return
    if record == 'operation-receipt':
        from .source_schemas import _receipt
        S.OPERATION_RECEIPT.validate(value)
        _receipt(value, value['q'], run_object)
        return
    if record == 'ready-record':
        from .source_schemas import decode_ready_source
        raw = cbor.encode(value)
        body = decode_ready_source(raw,run_object,source_rows)
        key = S.rest('ready',body['block'],body['attempt_id'])
        matches = [e for e in source_rows if e['domain'] == 'ownership' and e['k'] == key and e['row'] == raw]
        if len(matches) != 1:
            raise _reject('signed READY is absent from its accepted ownership source')
        return
    if record == 'trunk-contribution':
        from mesh.runtime.backbone.dyn_handlers.trunk import CONTRIBUTION
        from mesh.control import members as M
        if run_object is None or 'cpu_ownership' not in run_object or type(source_rows) is not list:
            raise _reject('CPU contribution requires its original accepted source')
        signed = cbor.encode(value)
        body = CONTRIBUTION.decode(envelope.open_envelope(signed)['body'])
        member = [M.PARTICIPANT_RECORD.decode(e['row']) for e in source_rows if
            (e['domain'],e['partition'],e['k']) == ('members','0','part/'+body['participant_id'])]
        if len(member) != 1 or member[0]['incarnation'] != body['incarnation']:
            raise _reject('CPU contribution original member differs')
        CONTRIBUTION.decode(envelope.verify('trunk-contribution',signed,member[0]['node_pubkey']).body_bytes)
        if S.binding_of(body) != S.binding_of(run_object):
            raise _reject('CPU contribution original run differs')
        return
    from mesh.control.native_faa_paging import accepted_work
    if accepted_work(run_object) and record in ('native-faa-work-page', 'native-faa-packet-pages',
            'native-faa-update-inputs', 'native-faa-grant', 'native-faa-terminal',
            'productive-mask', 'productive-work-evidence'):
        from mesh.runtime.native_faa_work_pages import validate_document
        validate_document(record, value, rows=source_rows, run=run_object, batch_services=batch_services)
        return
    if record == 'native-faa-pending-keys':
        from mesh.runtime.native_faa_pending import validate_document
        validate_document(value, run=run_object, rows=source_rows)
        return
    if record == 'native-faa-state-index-v1':
        from mesh.runtime.native_faa_pages import validate_member
        validate_member(record, value, source_rows, run_object)
        return
    if record in ('native-faa-round-proposal','native-faa-round-cohort'):
        from mesh.runtime.native_faa_round_bundle import document
        document(record, value, source_rows, run_object)
        return
    if record == 'native-faa-initial-proposal':
        from mesh.runtime.faa_retention import validate_initial_proposal
        validate_initial_proposal(value, rows=source_rows, run=run_object)
        return
    if record == 'faa-t25-retention':
        from mesh.runtime.faa_retention import closure
        closure(value, rows=source_rows, run=run_object, control_key=control_key)
        return
    if record == 'faa-full-state':
        from mesh.runtime.fleet_proofs import FaaSnapshot
        if type(value) is not bytes or len(value) > S.BULK_BYTES or type(source_rows) is not list:
            raise _reject('original full FAA wire bytes and accepted source required')
        matches = [S.FAA_RECORD_V2.decode(row['row']) for row in source_rows
            if row['domain'] == 'services' and row['k'].startswith('faa/')
            and S.FAA_RECORD_V2.decode(row['row'])['state_cid'] == ids.cid(value)]
        identities = {(row['name'], row['version'], row['state_digest']) for row in matches}
        if len(identities) != 1:
            raise _reject('full FAA bytes lack an exact accepted version source')
        name, version, digest = identities.pop()
        snapshot = FaaSnapshot(name, value)
        if (snapshot.run_id, snapshot.lineage_id, snapshot.version, ids.sha256(value)) != (
                run_object['run_id'], run_object['lineage_id'], version, digest):
            raise _reject('full FAA codec/run/version/state differs')
        return
    if record == 'cpu-faa-admission-keys':
        from mesh.runtime.cpu_lifecycle import work_policy
        if run_object is None or type(source_rows) is not list or type(value) is not list:
            raise _reject('original CPU FAA admission keys require their accepted source')
        work_policy(run_object)
        matches=[]
        for row in source_rows:
            if row['domain'] != 'services' or row['k'] not in ('faa/indexer','faa/router'):
                continue
            current=S.FAA_RECORD_V2.decode(row['row'])
            expected=sorted(S.rest('faa-admit',current['name'],s['participant_id'],1,1)
                for s in run_object['cpu_execution']['subjects'])
            if current['version'] == 1 and current['base'] == 0 and value == expected:
                matches.append(current['name'])
        if len(set(matches)) != 1:
            raise _reject('original CPU FAA admission keys differ from the exact founding cohort')
        return
    if record == 'faa-accepted-set':
        if run_object is None or type(source_rows) is not list or type(value) is not list:
            raise _reject('FAA accepted set requires its original source')
        for entry in value:
            if type(entry) is not dict or set(entry) != {'participant_id','incarnation','seq','packet_digest'}:
                raise _reject('FAA accepted identity differs')
            S._check_scalar('participant_id',S.HEX64,entry['participant_id'])
            S._check_scalar('packet_digest',S.DIGEST,entry['packet_digest'])
            S._check_scalar('incarnation',S.UINT,entry['incarnation'])
            S._check_scalar('seq',S.UINT,entry['seq'])
            if entry['incarnation'] != 1 or entry['seq'] != 1:
                raise _reject('CPU first FAA admission identity differs')
        if value != cbor.sorted_iarray(value,('participant_id','incarnation','seq')):
            raise _reject('FAA accepted order differs')
        raw=cbor.encode(value)
        matches=[S.FAA_RECORD_V2.decode(r['row']) for r in source_rows
            if r['domain'] == 'services' and r['k'].startswith('faa/')
            and S.FAA_RECORD_V2.decode(r['row'])['accepted_set_cid'] == ids.cid(raw)]
        if not matches or any(r['accepted_count'] != len(value) or r['accepted_set_digest'] != ids.sha256(raw) for r in matches):
            raise _reject('FAA accepted set lacks its exact canonical source')
        return
    if record == 'cpu-faa-pending-keys':
        if run_object is None:
            raise _reject('CPU FAA pending keys require their original signed run/source')
        if type(value) is dict:
            from mesh.runtime.cpu_faa_pending import validate_retention
            validate_retention(value,run=run_object,combined=source_rows)
            return
        from mesh.runtime.cpu_faa_pending import validate_keys
        validate_keys(value,run=run_object,combined=source_rows)
        return
    if record == 'aggregation-list':
        if type(value) is list and all(ids.is_cid(cid) for cid in value):
            if value != sorted(set(value)):
                raise _reject('accepted packet set differs')
            return
        S.aggregation_replay_history(value)
        return
    if record == 'aggregation-dependencies':
        if type(value) is not list:
            raise _reject('aggregation source dependencies differ')
        seen = set()
        for row in value:
            if type(row) is not dict or not (row.keys() == {'key','absent'} and row['absent'] is True
                or row.keys() == {'key','value','revision','lease'} and type(row['value']) is bytes
                and type(row['revision']) is int and row['revision'] > 0 and type(row['lease']) is int and row['lease'] >= 0):
                raise _reject('aggregation source dependency row differs')
            if type(row['key']) is not str or row['key'] in seen:
                raise _reject('aggregation source dependency key differs')
            seen.add(row['key'])
        return
    if record == 'cpu-issued-range':
        from mesh.data.grants import RANGE, validate_range_record, validate_range_binding
        if run_object is None or 'cpu_ownership' not in run_object:
            raise _reject('CPU issued range requires explicit signed CPU policy')
        RANGE.validate(value)
        validate_range_record(value)
        validate_range_binding(value,run_object)
        return
    if record in ('head-record', 'evl-frame', 'consumed-vector'):
        from mesh.runtime.backbone.dyn_handlers import publication as E
        if run_object is None or type(source_rows) is not list:
            raise _reject('expert dependency requires its authenticated source cut')
        S.snapshot_bytes(source_rows)
        heads = [E.HEAD.decode(r['row']) for r in source_rows
                 if r['domain'] == 'ownership' and r['k'].startswith('head/')]
        if 'cpu_lifecycle' in run_object:
            from mesh.runtime.cpu_trunk_seed import validate_seed_rows
            for row in source_rows:
                if row['domain'] == 'placement' and row['k'] == 'cpu-trunk-seed/0':
                    seed, _ = validate_seed_rows(row['row'], source_rows,
                        run_object=run_object, partition=row['partition'])
                    original = E.HEAD.decode(seed['e_head'])
                    if (original['block'], original['term'], original['fold_seq']) != (0, 1, 1):
                        raise _reject('retained CPU F initializer is not its original E head')
                    if original not in heads:
                        heads.append(original)
        if record == 'head-record':
            E.HEAD.validate(value)
            if value not in heads:
                raise _reject('expert head is absent from current source cut')
        elif record == 'consumed-vector':
            E.vector(value)
            if not any(value == h['consumed_vector'] for h in heads):
                raise _reject('consumed vector is absent from current source cut')
        else:
            import struct
            if type(value) is not bytes or not 4 < len(value) <= S.BULK_BYTES:
                raise _reject('original binary EVL frame required')
            size = struct.unpack('>I', value[:4])[0]
            if not 0 < size <= len(value)-4:
                raise _reject('EVL header extent differs')
            env = envelope.open_envelope(value[4:4+size])
            # A kid is a public-key HASH, never the public key. Resolve the
            # original publisher from the exact authenticated member source.
            # Its historical frame confers no current permission on that member.
            from mesh.control import members as M
            pid = env['signer_key_id'][2:].hex()
            publishers = [M.PARTICIPANT_RECORD.decode(r['row']) for r in source_rows
                if r['domain'] == 'members' and r['k'] == 'part/'+pid]
            if len(publishers) != 1:
                raise _reject('original EVL publisher source unavailable')
            pub = publishers[0]['node_pubkey']
            if ids.participant_id(pub) != pid or envelope.kid(pub) != env['signer_key_id']:
                raise _reject('EVL publisher key differs')
            header, payload = E.decode_frame(value, pub)
            if S.binding_of(header) != S.binding_of(run_object):
                raise _reject('EVL frame run differs')
            matches = [h for h in heads if h['frame_cids'] == [ids.cid(value)]]
            if len(matches) != 1:
                raise _reject('EVL frame is absent from exact committed head')
            head = matches[0]
            body = E._payload(payload)
            if (any(header[k] != head[k] for k in ('block', 'term', 'fold_seq', 'chain_hash'))
                    or head['frame_bindings'] != [E.frame_binding(header)]
                    or body['new_consumed_vector'] != head['consumed_vector']):
                raise _reject('EVL frame differs from committed head')
            from mesh.runtime.fleet_state_pages import describe
            describe(body['model'], run_object=run_object, block=header['block'],
                     term=header['term'], fold_seq=header['fold_seq'])
        return
    if record == 'canon-manifest':
        if not isinstance(value, dict) or 'sig' not in value:
            raise DynError(DynStatus.CERT_INVALID, 'signed canon manifest required')
        from mesh.data.canon_authority_state import CanonManifestStore
        raw = cbor.encode(value, max_size=2 * 1024 * 1024)
        pub = control_key
        if callable(pub):
            kid = value.get('signer_key_id')
            pub = pub(kid) if isinstance(kid, bytes) else None
        if pub is None and isinstance(keys, dict) and isinstance(value.get('signer_key_id'), bytes):
            pub = keys.get(value['signer_key_id'])
        if not isinstance(pub, (bytes, bytearray)) or len(pub) != 32:
            raise DynError(DynStatus.CERT_INVALID, 'canon manifest control pubkey unavailable')
        if run_object is None or 'canon_corpus' not in run_object:
            raise _reject('canon manifest requires canon_corpus in RunObject')
        CanonManifestStore(raw, bytes(pub), run_object, require_initial_pin=True)
        return
    if record == 'corpus-manifest':
        # Heads carry the signed corpus dependency. Use its owner's complete
        # validator (signature, Merkle root and tile layout), not a shallow map.
        if not isinstance(value, dict) or 'sig' not in value:
            raise DynError(DynStatus.CERT_INVALID, 'signed corpus manifest required')
        from mesh.data.tiles import CorpusManifest
        manifest = CorpusManifest(cbor.encode(value), control_key or (keys or {}).get)
        if run_object is not None and (S.binding_of(manifest.body) != S.binding_of(run_object)
                or manifest.cid != run_object.get('corpus_manifest_cid')):
            raise _reject('corpus manifest/run binding')
        return
    if record == 'readiness-proof':
        if control_key is None or not isinstance(value, dict) or 'sig' not in value:
            raise _reject('readiness proof requires its certified control signature')
        proof = S.READINESS_PROOF.decode(envelope.verify(record, cbor.encode(value), control_key).body_bytes)
        if run_object is None or S.binding_of(proof) != S.binding_of(run_object):
            raise _reject('readiness proof run differs')
        return
    if record in ('cpu-faa-work-cert','cpu-faa-signed-work','faa-packet','productive-mask','faa-packet-data'):
        from mesh.runtime.cpu_faa_closure import _verify_record
        _verify_record(record, value, run_object, source_rows, None, batch_services=batch_services)
        return
    if record == 'handoff-manifest' and run_object is not None and run_object.get('state_paging',{}).get('v') == 4:
        from mesh.control.members import PARTICIPANT_RECORD
        from mesh.runtime.owner_assignment import OWN_ROW
        if type(source_rows) is not list:
            raise _reject('native handoff requires its accepted member/retained source rows')
        signed = cbor.encode(value)
        opened = envelope.open_envelope(signed)
        pubs = []
        for entry in source_rows:
            if entry['domain'] != 'members' or not entry['k'].startswith('part/'):continue
            part = PARTICIPANT_RECORD.decode(entry['row'])
            if envelope.kid(part['node_pubkey']) == opened['signer_key_id']:
                if ids.participant_id(part['node_pubkey']) != part['participant_id']:
                    raise _reject('native donor key differs from accepted participant')
                pubs.append(part['node_pubkey'])
        if len(pubs) != 1:raise _reject('native handoff donor key source unavailable')
        body = S.ownership_schema(record,run_object).decode(envelope.verify(record,signed,pubs[0]).body_bytes)
        retained = [OWN_ROW.decode(e['row']) for e in source_rows if e['domain'] == 'ownership' and
                    e['k'] == 'own/'+str(body['block'])]
        if (S.binding_of(body) != S.binding_of(run_object) or len(retained) != 1 or
                retained[0].get('retained_manifest_cid') != ids.cid(signed)):
            raise _reject('native handoff source is not the exact retained manifest')
        return
    if record in ('cpu-handoff-safe-point','handoff-manifest') and run_object is not None and 'cpu_ownership' in run_object:
        # Exact signed bytes, stable node key from the signed CPU subject set.
        from mesh.runtime import cpu_handoff as I
        signed=cbor.encode(value)
        opened=envelope.open_envelope(signed)
        if record == 'cpu-handoff-safe-point':
            point=S.CPU_HANDOFF_SAFE_POINT.decode(opened['body'])
            key=I.subject(run_object,point['participant_id'])['node_pubkey']
            body=S.CPU_HANDOFF_SAFE_POINT.decode(envelope.verify(record,signed,key).body_bytes)
            I.require_recipe_boundary(run_object, body['optimizer_steps'])
        else:
            pubs=[s['node_pubkey'] for s in run_object['cpu_execution']['subjects']
                if envelope.kid(s['node_pubkey']) == opened['signer_key_id']]
            if len(pubs) != 1:raise _reject('handoff donor key differs')
            body=S.ownership_schema(record,run_object).decode(envelope.verify(record,signed,pubs[0]).body_bytes)
        if S.binding_of(body) != S.binding_of(run_object):raise _reject('handoff source run differs')
        return
    if record == 'handoff-capacity':
        if type(value) is not list:raise _reject('handoff capacity array required')
        cbor.check_iarray(value,('participant_id',))
        fields={'participant_id','active_donor_count','active_target_count','byte_limit','block_limit','recovery_generation'}
        for item in value:
            if set(item) != fields or not ids.is_hex64(item['participant_id']) or any(type(item[k]) is not int or item[k]<0 for k in fields-{'participant_id'}):
                raise _reject('handoff capacity fields differ')
        return
    if record == 'bootstrap-contributors':
        # X1's schema bridge also authenticates the designated signer. A
        # certified control key in the closure cannot replace this separate
        # root signature, even when all ordinary envelope keys are available.
        if run_object is None or root_key is None:
            raise _reject('bootstrap authorization requires authenticated run/root')
        raw = cbor.encode(value)
        body = S.BOOTSTRAP_CONTRIBUTORS.decode(envelope.verify(record,raw,root_key).body_bytes)
        if (run_object.get('v') != 2 or ids.cid(raw) != run_object.get('bootstrap_contributors_cid')
                or S.binding_of(body) != S.binding_of(run_object)):
            raise _reject('bootstrap authorization CID/context differs')
        return
    if isinstance(value, dict) and 'sig' in value:
        raw = cbor.encode(value)
        value = envelope.verify(record, raw, (keys or {}).get).body
    if record in _FIELDS or record == 'snapshot-row':
        S.snapshot_bytes([value])
        if record == 'snapshot-row':
            from .source_schemas import validate_source_row
            validate_source_row(value, run_object=run_object, keys=keys, control_key=control_key, route_spec=route_spec, source_rows=source_rows, read_checkpoint=read_checkpoint)
            return
        if '/' not in value['k'] or not value['k'].split('/', 1)[1]:
            raise _reject('snapshot key')
        prefix = value['k'].split('/', 1)[0]
        if record in _FIELDS and _FIELDS[record] != prefix:
            raise _reject('snapshot field/prefix mismatch')
        match = _SNAPSHOT.get(prefix)
        if match is None or (match[0] is not None and value['domain'] != match[0]):
            raise _reject('snapshot row domain/key')
        from .source_schemas import validate_source_row
        validate_source_row(value, run_object=run_object, keys=keys, control_key=control_key, route_spec=route_spec, source_rows=source_rows, read_checkpoint=read_checkpoint)
        return
    if record == 'block-state-page':
        from mesh.runtime.fleet_state_pages import policy,page_schema
        policy(run_object)
        page_schema(run_object).validate(value)
        if S.binding_of(value) != S.binding_of(run_object) or value['block'] >= run_object['geometry']['B']:
            raise _reject('state page context differs')
        return
    if record == 'block-state-descriptor':
        from mesh.runtime.fleet_state_pages import describe
        from mesh.runtime.cpu_lifecycle import check
        check(run_object)
        if describe(cbor.encode(value), run_object=run_object, block=0, term=1, fold_seq=1) is None:
            raise _reject('CPU initial F state descriptor missing')
        return
    if record == 'fold-receipt-set':
        from mesh.runtime.backbone.dyn_handlers.publication import RECEIPT_SET
        RECEIPT_SET.validate(value)
        if S.binding_of(value) != S.binding_of(run_object) or value['object_kind'] != 'fold':
            raise _reject('original E receipt set context differs')
        return
    if record == 'orders':
        cbor.check_iarray(value, ('participant_id',))
        for r in value:
            if run_object is not None and run_object['v'] == 2:
                from mesh.control.controls import ORDER_V2
                ORDER_V2.validate(r)
            else:
                ORDER.validate(r)
        return
    if record in ('snapshot', 'source-vector', 'dependency-vector', 'source-dependency-vector'):
        if record == 'snapshot':
            if not isinstance(value, list):
                raise _reject('snapshot array required')
            S.snapshot_bytes(value)
            if run_object is not None and run_object['v'] == 2 and 'cluster_geneses_cid' in run_object:
                if route_spec is None:
                    raise _reject('sharded source needs authenticated route spec')
                from mesh.control.genesis import verify_route_spec
                verify_route_spec(run_object, route_spec)
            from .source_schemas import _validate_snapshot_rows
            _validate_snapshot_rows(value, run_object=run_object, keys=keys,
                control_key=control_key, route_spec=route_spec, read_checkpoint=read_checkpoint)
            return
        {'source-vector': S.source_vector_bytes,
         'dependency-vector': S.dependency_vector_bytes,
         'source-dependency-vector': S.dependency_vector_bytes}[record](value)
        return
    if record in ('hardware', 'benchmark'):
        from mesh.node_supervisor.benchmark import validate_benchmark_record, validate_hardware_record
        if run_object is None or run_object.get('v') != 2:
            raise _reject('hardware/benchmark dependency requires authenticated v2 RunObject')
        raw = cbor.encode(value)
        if record == 'hardware':
            validate_hardware_record(raw, run_object=run_object)
        else:
            validate_benchmark_record(raw, run_object=run_object)
        return
    if record in ('capability-limits', 'route-spec', 't1-cluster-map'):
        if run_object is None or run_object['v'] != 2:
            raise _reject('v2 dependency needs authenticated RunObject')
        from mesh.control import genesis as G
        if record == 'capability-limits':
            S.validate_capability_limits(cbor.encode(value), run_object)
        elif record == 'route-spec':
            G.verify_route_spec(run_object, value)
        else:
            if route_spec is None:
                raise _reject('cluster map needs authenticated route spec')
            G.verify_cluster_map(value, run_object, route_spec)
        return
    schema = {'run-object': S.RUN_OBJECTS, 'policy-copy': S.POLICY_COPIES if historical_root else S.POLICY_COPY_V2
        if run_object is not None and run_object['v'] == 2 else S.POLICY_COPY}.get(record, _CLOSURE.get(record))
    if record == 'productive-work-evidence' and run_object is not None and 'cpu_lifecycle' in run_object:
        from mesh.runtime.cpu_faa_closure import _verify_work
        _verify_work(cbor.encode(value), run_object, source_rows, None, batch_services=batch_services)
    if record in _SOURCE_DOCUMENTS or record == 'productive-work-evidence':
        if run_object is None:
            raise _reject('source dependency needs authenticated RunObject')
        if record == 'native-initial-parent' and run_object.get('native_initialization', {}).get('v') not in (2, 3):
            raise _reject('native initial parent outside its signed initialization policy')
        schema = _SOURCE_DOCUMENTS.get(record)
        if record == 'productive-work-evidence':
            schema = S.PRODUCTIVE_WORK_EVIDENCES if run_object['v'] == 2 else S.PRODUCTIVE_WORK_EVIDENCE
        if getattr(schema, 'version', 1) == 2 and run_object['v'] != 2:
            raise _reject('v2 dependency in v1 run')
    if run_object is not None:
        S.RUN_OBJECTS.validate(run_object)
        if run_object['v'] == 2 and record == 'xfer':
            schema = XFER_V2
    if schema is None:
        raise _reject(f'unknown closure record {record}')
    schema.validate(value)
    if record == 'lineage-succession':
        if run_object is None or any(value[k] != run_object[k] for k in ('run_genesis_id', 'run_id')):
            raise _reject('closure succession needs authenticated same-run RunObject')
        return
    if record == 'issued-range-source':
        from mesh.data.grants import validate_issued_source
        validate_issued_source(value, run_object)
    if record == 'cluster-genesis' and run_object is not None:
        # Genesis anchors the ORIGINAL lineage. A root-authorized succession
        # changes the current lineage, not this immutable root document.
        if any(value[k] != run_object[k] for k in ('run_genesis_id', 'run_id')):
            raise _reject('closure genesis run differs')
        if 'bootstrap_contributors_cid' in value or 'bootstrap_contributors_cid' in run_object:
            from mesh.identity.bootstrap_contributors import check_commitment
            check_commitment(run_object, value)
        return
    if historical_root:
        if any(value[k] != historical_binding[k] for k in historical_binding if k in value):
            raise _reject('closure predecessor context differs')
    if run_object is not None and not historical_root:
        if record == 'run-object' and value != run_object:
            raise _reject('closure RunObject differs')
        if all(k in value for k in S.binding_of(run_object)) and S.binding_of(value) != S.binding_of(run_object):
            raise _reject('closure run context differs')
        if 'binding' in value and S.binding_of(value['binding']) != S.binding_of(run_object):
            raise _reject('closure run context differs')


def probe_endpoint(endpoint: dict, auth: bytes, *, timeout: float = 5.0) -> DynStatus:
    """B4.7/B6.5: real DynProbe.Probe with zero payload and Signed<RpcAuth>."""
    import grpc
    from mesh.runtime.backbone import dyn_pb2, dyn_pb2_grpc
    S._endpoint_check(endpoint)
    if endpoint['service'] != 'bulk':
        raise _reject('bulk endpoint required')
    # Parse the exact signed multiaddr; do not discover, redirect, or resolve
    # a different endpoint. Stage 1 DNS has no pinned-resolution authority.
    ma = endpoint['multiaddr']
    i = 0
    host = None
    port = None
    tls = endpoint['transport'] == 'tls'
    while i < len(ma):
        code, i = _uvar(ma, i)
        if code == 4:
            import ipaddress
            host = str(ipaddress.IPv4Address(ma[i:i+4])); i += 4
        elif code == 41:
            import ipaddress
            host = '[' + str(ipaddress.IPv6Address(ma[i:i+16])) + ']'; i += 16
        elif code == 6:
            port = int.from_bytes(ma[i:i+2], 'big'); i += 2
        elif code == _P2P:
            n, i = _uvar(ma, i); i += n
        elif code in (448, 480, 443):
            tls = tls or code in (448, 443)
        else:
            raise _reject('unsupported bulk probe multiaddr')
    if not host or not port or i != len(ma):
        raise _reject('bulk probe endpoint')
    target = f'{host}:{port}'
    channel = grpc.secure_channel(target, grpc.ssl_channel_credentials()) if tls else grpc.insecure_channel(target)
    try:
        reply = dyn_pb2_grpc.DynProbeStub(channel).Probe(
            dyn_pb2.Rpc(signed_rpc_auth=auth, protocol_version=1, body=b''), timeout=timeout)
        try:
            return DynStatus(reply.status)
        except ValueError:
            raise DynError(DynStatus.REFUSED_STATE, 'unknown probe status') from None
    except grpc.RpcError as exc:
        raise DynError(DynStatus.RETRY_UNAVAILABLE, str(exc.code())) from None
    finally:
        channel.close()


def _schema_main():
    """Bounded one-request bridge for Rust ClosureSchemas (canonical shared codec)."""
    with cbor.decoding_scope():
        print(_schema_request())


def _schema_request(request_bytes=None, *, decoded_request=None):
    import json
    import sys
    import os
    import time
    timing = os.environ.get('PARALLAX_SCHEMA_TIMING') == '1'
    try:
        # Hex framing can carry the original 4 MiB v1 snapshot plus its run
        # and route context. Keep the bridge bounded independently of CBOR caps.
        if request_bytes is None:
            request_bytes = sys.stdin.buffer.read((12 << 20) + 1)
        if len(request_bytes) > 12 << 20:
            raise _reject('schema request exceeds framing cap')
        binary = not request_bytes.lstrip().startswith(b'{')
        if decoded_request is None:
            request = cbor.decode(request_bytes, max_size=12 << 20) if binary else json.loads(request_bytes)
        else:
            # The worker has already parsed this SAME bounded binary frame.
            # Repeat the original complete canonical equality check, without
            # reparsing all pages/source rows or copying a cached decode tree.
            # A mismatched parsed value cannot supply owning schema input.
            if not binary or not cbor._profile_equal(decoded_request,request_bytes):
                raise _reject('schema worker frame differs from its parsed request')
            request=decoded_request
        if type(request) is not dict or binary and request.get('operation') != 'validate-batch':
            raise _reject('bounded schema batch required for binary framing')
        def raw(value):
            return value if type(value) is bytes else bytes.fromhex(value)
        if request.get('operation') == 'self-check':
            # Import owners at startup, before opening networking sockets.
            from mesh.control import heads, schema
            from mesh.runtime.backbone import dyn_pb2, dyn_pb2_grpc
            return 0
        if request.get('operation') == 'probe':
            endpoint = cbor.decode(bytes.fromhex(request['endpoint']))
            return int(probe_endpoint(endpoint, bytes.fromhex(request['auth'])))
        keys = {bytes.fromhex(k): raw(v) for k, v in request.get('keys', {}).items()}
        control_keys = {bytes.fromhex(k): raw(v) for k, v in request.get('control_keys', {}).items()}
        run_object = cbor.decode(raw(request['run_object'])) if request.get('run_object') else None
        context = dict(keys=keys, run_object=run_object,
                                control_key=control_keys.get if control_keys else
                                    raw(request['control_key']) if request.get('control_key') else None,
                                route_spec=cbor.decode(raw(request['route_spec'])) if request.get('route_spec') else None,
                                source_rows=cbor.decode(raw(request['source_rows'])) if request.get('source_rows') else None,
                                historical_context=cbor.decode(raw(request['historical_context']))
                                    if request.get('historical_context') else (),
                                root_key=raw(request['root_key']) if request.get('root_key') else None)
        if request.get('checkpoint_parts') is not None:
            from mesh.control.native_checkpoint_metadata import reader
            parts = cbor.decode(raw(request['checkpoint_parts']), max_size=12 << 20)
            context['read_checkpoint'] = reader(parts, run_object)
        if request.get('operation') == 'validate-batch':
            entries = request.get('entries')
            if type(entries) is not list or not 1 <= len(entries) <= 128:
                raise _reject('bounded nonempty schema batch required')
            # The request owns its freshly decoded combined snapshot. Build the
            # service-row index on first use and drop it with this batch. Each
            # dependency still verifies its own source, signatures and bytes.
            services = None
            def batch_services():
                nonlocal services
                if services is None:
                    from mesh.runtime.cpu_faa_closure import source_rows
                    services = source_rows(context['source_rows'])
                return services

            checkpoint_parts = None
            def batch_checkpoint_parts():
                nonlocal checkpoint_parts
                if checkpoint_parts is None:
                    from mesh.control.native_checkpoint_metadata import required_parts
                    checkpoint_parts = required_parts(context['source_rows'], run_object, context['read_checkpoint'])
                return checkpoint_parts

            timings = []
            current = None
            try:
                for entry in entries:
                    current = entry
                    if (type(entry) is not dict or set(entry) != {'record', 'value', 'historical_root'}
                            or type(entry['historical_root']) is not bool):
                        raise _reject('closed schema batch entry required')
                    started = time.perf_counter() if timing else None
                    try:
                        _validate_closure_schema(entry['record'], cbor.decode(raw(entry['value'])), batch_services=batch_services,
                            historical_root=entry['historical_root'], batch_checkpoint_parts=batch_checkpoint_parts, **context)
                    finally:
                        if timing:
                            timings.append(json.dumps(dict(event='schema_entry_time',record=str(entry['record'])[:80],
                                elapsed_ms=(time.perf_counter()-started)*1000)))
            finally:
                # Emit all attempted validators, including the refusing one.
                # Per-entry terminal flushes spend the native adoption budget.
                if timings:
                    sys.stderr.write('\n'.join(timings) + '\n')
                    sys.stderr.flush()
        else:
            validate_closure_schema(request['record'], cbor.decode(bytes.fromhex(request['value'])),
                historical_root=request.get('historical_root') is True, **context)
        return 0
    except DynError as e:
        if timing:
            _trace_refusal(locals().get('current'), e, locals().get('context'))
        return int(e.status)
    except (ValueError, KeyError, TypeError, UnicodeError) as e:
        if timing:
            _trace_refusal(locals().get('current'), e, None)
        return int(DynStatus.RECORD_REJECTED)


def _trace_refusal(entry, error, context):
    """Diagnostics only (PARALLAX_SCHEMA_TIMING=1, as the timing lines): name the closure member the
    schema bridge refused, the rule's own text and, for a snapshot, the first row that is refused alone.
    The status returned to the native caller is unchanged."""
    import json
    import sys
    line = dict(event='schema_refusal', status=str(getattr(error, 'status', 'RECORD_REJECTED')),
                detail=str(getattr(error, 'detail', '') or error)[:400])
    try:
        if type(entry) is dict:
            line['record'] = str(entry.get('record'))[:80]
            raw = entry.get('value')
            value = cbor.decode(raw if type(raw) is bytes else bytes.fromhex(raw))
            if type(value) is dict and 'sig' in value and 'signer_key_id' in value:
                line['signer_key_id'] = bytes(value['signer_key_id']).hex()
                line['signer_key_known'] = bytes(value['signer_key_id']) in (context or {}).get('keys', {})
            if line['record'] == 'snapshot' and type(value) is list and context is not None:
                from .source_schemas import validate_source_row
                for row in value:
                    try:
                        validate_source_row(row, run_object=context.get('run_object'), keys=context.get('keys'),
                            control_key=context.get('control_key'), route_spec=context.get('route_spec'),
                            source_rows=value, read_checkpoint=context.get('read_checkpoint'))
                    except Exception as row_error:  # noqa: BLE001 - diagnostics
                        line['row'] = dict(domain=str(row.get('domain')), partition=str(row.get('partition')),
                            k=str(row.get('k'))[:200], status=str(getattr(row_error, 'status', type(row_error).__name__)),
                            detail=str(getattr(row_error, 'detail', '') or row_error)[:300])
                        break
    except Exception as trace_error:  # noqa: BLE001 - diagnostics never change the verdict
        line['trace_error'] = f'{type(trace_error).__name__}: {trace_error}'[:200]
    sys.stderr.write(json.dumps(line) + '\n')
    sys.stderr.flush()


def _schema_worker():
    """Bounded local framing; every batch owns a fresh decoding scope/context.

    Only imported code survives a request. No source, key, run, verdict or
    decoded object is carried into the next batch. EOF closes the worker when
    its native parent exits, including an uncatchable parent termination.
    """
    import json, os, sys, time
    timing = os.environ.get("PARALLAX_SCHEMA_TIMING") == "1"
    stream = sys.stdin.buffer
    def exact(size):
        part = stream.read(size)
        if len(part) == size:
            return part
        if not part:
            raise EOFError('truncated schema frame')
        chunks = bytearray(part)
        while len(chunks) < size:
            part = stream.read(size-len(chunks))
            if not part:
                raise EOFError('truncated schema frame')
            chunks.extend(part)
        return bytes(chunks)
    while True:
        first = stream.read(1)
        if not first:
            return
        size = int.from_bytes(first+exact(3), 'big')
        if not 0 < size <= 12 << 20:
            raise ValueError('schema frame exceeds original cap')
        started = time.perf_counter() if timing else None
        request_bytes = exact(size)
        received = time.perf_counter() if timing else None
        with cbor.decoding_scope():
            # Worker callers use only the original binary validate-batch
            # request. Probe/self-check retain their one-shot process path.
            request = cbor.decode(request_bytes, max_size=12 << 20)
            if type(request) is not dict or request.get('operation') != 'validate-batch':
                raise ValueError('schema worker requires a bounded binary batch')
            decoded = time.perf_counter() if timing else None
            status = _schema_request(request_bytes,decoded_request=request)
            del request
        if timing:
            print(json.dumps(dict(event="schema_frame_time", frame_bytes=size,
                receive_ms=(received-started)*1000, decode_ms=(decoded-received)*1000,
                validate_ms=(time.perf_counter()-decoded)*1000)), file=sys.stderr, flush=True)
        del request_bytes
        sys.stdout.buffer.write(int(status).to_bytes(4, 'big'))
        sys.stdout.buffer.flush()


if __name__ == '__main__':
    import sys
    if sys.argv[1:] == ['--schema-worker']:
        _schema_worker()
    elif sys.argv[1:]:
        raise SystemExit('unknown schema bridge argument')
    else:
        _schema_main()
