"""Independent validator signing & automatic failover adoption service (items 5 & 6).

Each trusted validator process holds ONLY its own Ed25519 private key.
Proposals are unsigned records written to etcd by an operator CLI (for planned
handoffs / epoch 0) or by any validator detecting a dead owner's expired lease.
Each validator independently verifies:
  - strict epoch chain continuity (0..E-1)
  - no equivocation (never signs two different bodies for the same epoch number)
  - every ACTIVE writer is alive (active session lease) and admitted (not revoked/expired)
  - planned handoff digests match ``handoff-ready/<E>/<block>`` (and optional relay bundle)
  - failover dead-owner liveness failure + non-zero EVL snapshot digest
  - old-writer block fence quorum published BEFORE the failover epoch commits
  - frozen-block alarm emitted when no eligible adopter has remaining capacity
"""
from __future__ import annotations

import hashlib
import json
import logging
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from nacl.exceptions import BadSignatureError
from nacl.signing import SigningKey

from mesh.control import open_admission as OA
from mesh.control import schema as S
from mesh.control.ownership_epoch import (
    DOMAIN_BLOCK_FENCE,
    EPOCH_MAX_BYTES,
    EPOCH_RECORD_NAME,
    GENESIS_PREV_EPOCH_DIGEST,
    ZERO_STATE_DIGEST,
    VerifiedOwnershipEpoch,
    delete_handoff_request,
    dynamic_ownership_epochs_enabled,
    current_validator_quorum,
    extract_validator_quorum,
    publish_block_writer_fence,
    publish_ownership_epoch,
    read_handoff_ready,
    read_verified_epoch_chain,
    verify_block_writer_fence,
    verify_ownership_epoch,
)
from mesh.control.ownership_planner import (
    DEFAULT_PROMOTION_POLICY,
    CandidateNode,
    PromotionPolicy,
    candidates_from_control_store,
    effective_max_blocks,
    is_promotion_eligible,
    plan_ownership_epoch,
)
from mesh.runtime.owner_assignment import BlockGeometry
from mesh.runtime.ownership_handoff import evl_block_snapshot_digest
from mesh.wire import cbor, ed25519, envelope, ids
from mesh.wire.status import DynError, DynStatus as D

logger = logging.getLogger(__name__)

PROPOSAL_PREFIX = "proposal/"
VOTE_PREFIX = "vote/"
FENCE_VOTE_PREFIX = "fence-vote/"
ALARM_FROZEN_KEY = "alarm/frozen-blocks"


def geometry_from_run_object(run_object: Mapping[str, Any]) -> BlockGeometry:
    """Build ``BlockGeometry`` directly from an authenticated ``RunObject`` dict."""
    geom = run_object["geometry"]
    layers = int(geom["layers"])
    experts = int(geom["experts"])
    n_blocks = int(geom["B"])
    slots = tuple(
        ((l * experts + e) % n_blocks, l, e)
        for l in range(layers)
        for e in range(experts)
    )
    return BlockGeometry(
        slots,
        rank_count=int(run_object.get("rank_count", 1)),
        record_version=int(run_object.get("v", 2)),
    )


def _require(cond: bool, status: D, msg: str) -> None:
    if not cond:
        raise DynError(status, msg)


def _store_put(store: Any, key: str, value: bytes) -> int:
    if hasattr(store, "put"):
        return int(store.put(key, bytes(value)))
    from mesh.control.client import Put

    res = store.txn([], [Put(key, bytes(value))])
    _require(bool(res.succeeded), D.RETRY_UNAVAILABLE, f"etcd put failed for {key}")
    return int(res.revision)


def _store_delete(store: Any, key: str) -> None:
    if hasattr(store, "delete"):
        try:
            store.delete(key)
            return
        except Exception:
            pass
    try:
        from mesh.control.client import Delete

        if hasattr(store, "txn"):
            store.txn([], [Delete(key)])
    except Exception:
        pass


def query_relay_evl_block_digest(
    relay_endpoint: str,
    run_id: str,
    geometry: BlockGeometry,
    block: int,
    *,
    timeout_s: float = 10.0,
    page_limit: int = 512,
    max_pages: int = 64,
) -> bytes:
    """Query a relay's EVL ``SyncExperts`` in paged metadata-only mode to compute the
    exact non-zero snapshot digest for ``block``.

    Zero payload bytes are transferred (avoids the 64 MiB payload cap at launch shape).
    Refuses closed (raises ``DynError``) if any page is truncated without advancing the
    cursor or if the stream ends without a ``done`` trailer.
    """
    import re
    import grpc
    from mesh.runtime.backbone import backbone_pb2 as pb
    from mesh.runtime.backbone import backbone_pb2_grpc as pb_grpc

    channel = grpc.insecure_channel(
        relay_endpoint,
        options=[
            ("grpc.max_receive_message_length", 16 * 1024 * 1024),
            ("grpc.max_send_message_length", 16 * 1024 * 1024),
        ],
    )
    entries: dict[tuple[int, int], tuple[int, str]] = {}
    try:
        stub = pb_grpc.BackboneStub(channel)
        cursor = ""
        eff_limit = max(1, min(4096, int(page_limit)))
        for _page in range(max(1, int(max_pages))):
            req = pb.SyncExpertsRequest(
                run_id=str(run_id),
                composer_id=0,
                want_all=True,
                max_bytes=0,
            )
            md = [
                ("x-mesh-evl-metadata-only", "1"),
                ("x-mesh-evl-cursor", cursor),
                ("x-mesh-evl-page-limit", str(eff_limit)),
            ]
            saw_done = False
            truncated = False
            last_key = ""
            for msg in stub.SyncExperts(req, timeout=timeout_s, metadata=md):
                for item in msg.items:
                    wk = str(item.wire_key)
                    if wk > last_key:
                        last_key = wk
                    m = re.fullmatch(r"moe(\d+)\.expert(\d+)", wk)
                    if m is not None:
                        entries[(int(m.group(1)), int(m.group(2)))] = (
                            int(item.new_version),
                            str(item.new_checksum),
                        )
                if getattr(msg, "done", False):
                    saw_done = True
                    truncated = bool(getattr(msg, "truncated", False))
            if not saw_done:
                raise DynError(
                    D.REFUSED_STATE,
                    f"relay {relay_endpoint} EVL metadata stream ended without done trailer",
                )
            if not truncated:
                return evl_block_snapshot_digest(entries, geometry, int(block))
            if not last_key or last_key <= cursor:
                raise DynError(
                    D.REFUSED_STATE,
                    f"relay {relay_endpoint} EVL metadata truncated without cursor progress",
                )
            cursor = last_key
        raise DynError(
            D.REFUSED_STATE,
            f"relay {relay_endpoint} EVL metadata exceeded max_pages={max_pages}",
        )
    finally:
        channel.close()


def query_relay_handoff_bundle_digest(
    relay_endpoint: str,
    run_id: str,
    target_epoch: int,
    block: int,
    *,
    timeout_s: float = 15.0,
) -> bytes | None:
    """Fetch a planned handoff bundle from ``relay_endpoint`` and return its SHA-256 digest."""
    import grpc
    from mesh.runtime.backbone import backbone_pb2 as pb
    from mesh.runtime.backbone import backbone_pb2_grpc as pb_grpc

    channel = grpc.insecure_channel(
        relay_endpoint,
        options=[("grpc.max_receive_message_length", 128 * 1024 * 1024)],
    )
    try:
        stub = pb_grpc.BackboneStub(channel)
        pulled: list[bytes] = []
        for chunk in stub.FetchBundle(
            pb.BundleRequest(
                run_id=str(run_id),
                channel=f"ownership-handoff/{int(target_epoch)}/{int(block)}",
                have_version=-1,
                composer_id=0,
            ),
            timeout=timeout_s,
        ):
            if chunk.payload:
                pulled.append(bytes(chunk.payload))
        if not pulled:
            return None
        return hashlib.sha256(b"".join(pulled)).digest()
    finally:
        channel.close()


def read_current_head_seq(store: Any, run_object: Mapping[str, Any]) -> int:
    """Read the latest control head sequence from etcd (0 if not yet published)."""
    try:
        part = S.Partition(str(run_object["run_id"]), "heads")
        row, _ = store.get(part.key("latest"))
        if row is not None:
            env = envelope.open_envelope(row.value)
            head = cbor.decode(env["body"])
            if isinstance(head, dict) and "seq" in head:
                return int(head["seq"])
    except Exception:
        pass
    return 0


def propose_ownership_epoch(
    store: Any,
    run_object: Mapping[str, Any],
    *,
    body: Mapping[str, Any],
    mode: str = "planned",
    fences: Sequence[Mapping[str, Any]] = (),
    proposer: str = "operator",
) -> tuple[str, bytes]:
    """Write an UNSIGNED ownership epoch proposal to etcd for independent validators to verify & sign.

    The proposer holds ZERO validator keys.
    Returns ``(body_digest_hex, body_bytes)``.
    """
    _require(dynamic_ownership_epochs_enabled(run_object), D.REFUSED_POLICY, "dynamic ownership epochs not sealed")
    body_bytes = cbor.encode(dict(body))
    _require(len(body_bytes) <= EPOCH_MAX_BYTES, D.REFUSED_LIMIT, "proposed epoch exceeds max bytes")
    epoch = int(body["epoch"])
    body_digest = hashlib.sha256(body_bytes).digest()
    digest_hex = body_digest.hex()
    doc = {
        "v": 1,
        "run_id": str(run_object["run_id"]),
        "epoch": epoch,
        "mode": str(mode),
        "proposer": str(proposer),
        "body": body_bytes,
        "body_digest": body_digest,
        "fences": [dict(f) for f in fences],
    }
    part = S.Partition(str(run_object["run_id"]), "ownership")
    key = part.key(f"{PROPOSAL_PREFIX}{epoch}/{digest_hex}")
    _store_put(store, key, cbor.encode(doc))
    return digest_hex, body_bytes


def _fence_body_bytes(run_object: Mapping[str, Any], f: Mapping[str, Any]) -> bytes:
    body = {
        "v": 1,
        "run_genesis_id": str(run_object["run_genesis_id"]),
        "run_id": str(run_object["run_id"]),
        "lineage_id": str(run_object["lineage_id"]),
        "block": int(f["block"]),
        "fenced_term": int(f["fenced_term"]),
        "fenced_pid": str(f["fenced_pid"]),
        "fenced_inc": int(f["fenced_inc"]),
        "fence_mode": str(f["fence_mode"]),
        "reason": str(f["reason"]),
        "epoch": int(f["epoch"]),
        "lease_expired_at_ms": int(f["lease_expired_at_ms"]),
    }
    return cbor.encode(body)


def read_frozen_blocks_alarm(store: Any, run_id: str) -> dict[str, Any] | None:
    """Read the frozen-blocks alarm record from etcd if present."""
    part = S.Partition(str(run_id), "ownership")
    row, _ = store.get(part.key(ALARM_FROZEN_KEY))
    if row is None:
        return None
    try:
        dec = cbor.decode(row.value)
        return dec if isinstance(dec, dict) else None
    except Exception:
        return None


class OwnershipValidatorNode:
    """One independent trusted validator process holding ONLY its own Ed25519 private key."""

    def __init__(
        self,
        *,
        validator_id: str,
        seed: bytes,
        store: Any,
        run_object: Mapping[str, Any],
        relay_endpoints: Sequence[str] = (),
        evl_digest_provider: Callable[[int], bytes] | None = None,
        bundle_digest_provider: Callable[[int, int], bytes | None] | None = None,
        head_seq_provider: Callable[[], int] | None = None,
        clock_ms: Callable[[], int] | None = None,
        auto_adopt: bool = True,
        admit_requests: bool = True,
        lease_grace_ms: int = 0,
        heartbeat_timeout_ms: int | None = None,
        state_path: Path | None = None,
        promotion_policy: PromotionPolicy | None = None,
    ) -> None:
        extract_validator_quorum(run_object)             # a sealed quorum must exist (fail closed)
        # sealed validator rotation: this process follows the signed validator chain in the store from
        # here on (nothing is started for a run that does not seal it), so a validator that was rotated
        # in is a validator here and one that was rotated out is not
        from mesh.control import validator_set as _validator_set

        _validator_set.follow_if_sealed(store, dict(run_object))
        threshold, validators = current_validator_quorum(run_object)
        _require(validator_id in validators, D.REFUSED_AUTH,
                 f"validator_id {validator_id!r} not in the validator quorum (sealed, or current under sealed rotation)")
        _require(isinstance(seed, (bytes, bytearray)) and len(seed) == 32, D.REFUSED_AUTH, "validator seed must be 32 bytes")
        sk = SigningKey(bytes(seed))
        pub = bytes(sk.verify_key)
        _require(pub == validators[validator_id], D.REFUSED_AUTH, f"validator seed pubkey mismatch for {validator_id!r}")

        self.validator_id = str(validator_id)
        self._sk = sk
        self._pub = pub
        self._kid = ids.kid(pub)
        self.store = store
        self.run_object = dict(run_object)
        self.run_id = str(run_object["run_id"])
        self.threshold = int(threshold)                  # a validator set link never changes the threshold
        self.relay_endpoints = tuple(str(e) for e in relay_endpoints if e)
        self._evl_digest_provider = evl_digest_provider
        self._bundle_digest_provider = bundle_digest_provider
        self._head_seq_provider = head_seq_provider
        self._clock_ms = clock_ms or (lambda: int(time.time() * 1000))
        self.auto_adopt = bool(auto_adopt)
        self.admit_requests = bool(admit_requests)
        self.promotion_policy = promotion_policy if promotion_policy is not None else DEFAULT_PROMOTION_POLICY
        self.lease_grace_ms = int(lease_grace_ms)
        self.heartbeat_timeout_ms = int(heartbeat_timeout_ms) if heartbeat_timeout_ms is not None else None
        self._part = S.Partition(self.run_id, "ownership")
        self._geom = geometry_from_run_object(self.run_object)
        self._state_path = Path(state_path) if state_path is not None else None
        # Durable non-equivocation ledger: epoch_num -> body_digest (bytes)
        self._signed_epochs: dict[int, bytes] = {}
        self._signed_fences: dict[tuple[int, int], bytes] = {}
        self.alarms: list[dict[str, Any]] = []
        self._load_state()

    # -- sealed validator rotation: every validator's signature on every published record ---------

    def _my_signature_row(self, msg: bytes) -> dict[str, Any]:
        return {"validator_id": self.validator_id, "signer_key_id": self._kid, "sig": bytes(self._sk.sign(msg).signature)}

    def _top_up_signatures(self) -> int:
        """Add this validator's signature to every published epoch and block writer fence that does
        not carry it. Only for a run that seals ``validator_quorum.rotation``, and only while this
        validator is in the newest set of the chain.

        Why: under rotation only signatures of the newest validator set count for an epoch or a fence
        (``ownership_epoch._judge_validator_quorum``). A record is published as soon as a threshold
        signed it; if one of exactly those signers is later rotated out, the record would stop
        counting. With every live validator's signature on every record, taking one validator out
        leaves a quorum, and a validator that was rotated in adds its own here.

        What this validator checks before it signs a published record: a quorum of ONE set of the
        chain signed it and at least one of those signers is a current validator
        (``history=True``); and this validator has signed no OTHER body for that epoch number or
        that (block, term) (the ledger it keeps for its votes). It cannot repeat the checks the
        first signers made against the fleet of that moment; it takes their quorum's word for them.
        Returns how many records it signed."""
        if not OA._rotation_sealed(dict(self.run_object)) or self.validators.get(self.validator_id) != self._pub:
            return 0
        from mesh.control import validator_set as _validator_set
        from mesh.control.client import Cmp, Put
        from mesh.control.ownership_epoch import EPOCH_LATEST_KEY, EPOCH_PREFIX, FENCE_PREFIX

        latest_key = self._part.key(EPOCH_LATEST_KEY)
        latest_row, _ = self.store.get(latest_key)
        chain = _validator_set.chain_for(self.run_object)
        marker = (chain.seq if chain is not None else 0, None if latest_row is None else hashlib.sha256(latest_row.value).digest())
        if marker == getattr(self, "_topped_up_marker", None):
            return 0
        signed, pending = 0, False
        rows, _ = self.store.range_prefix(self._part.key(EPOCH_PREFIX))
        for row in rows:
            if row.key == latest_key:
                continue
            try:
                outer = cbor.decode(row.value, max_size=EPOCH_MAX_BYTES)
                if any(s.get("validator_id") == self.validator_id for s in outer["signatures"]):
                    continue
                verified = verify_ownership_epoch(row.value, self.run_object, history=True)
                held = self._signed_epochs.get(int(verified.epoch))
                if held is not None and held != verified.body_digest:
                    self.alarms.append({"kind": "top_up_refused_conflicting_epoch", "epoch": int(verified.epoch)})
                    continue
                outer["signatures"] = sorted(
                    [*outer["signatures"], self._my_signature_row(envelope.preimage(EPOCH_RECORD_NAME, verified.body_bytes))],
                    key=lambda s: s["validator_id"])
                new = cbor.encode(outer)
                if len(new) > EPOCH_MAX_BYTES:
                    continue
                cmps, ops = [Cmp(row.key, "VALUE", "EQUAL", row.value)], [Put(row.key, new)]
                if latest_row is not None and latest_row.value == row.value:
                    cmps.append(Cmp(latest_key, "VALUE", "EQUAL", row.value))
                    ops.append(Put(latest_key, new))
                self._signed_epochs[int(verified.epoch)] = bytes(verified.body_digest)
                self._save_state()
                if self.store.txn(cmps, ops).succeeded:
                    signed += 1
                else:
                    pending = True                     # another validator signed it first: again at the next tick
            except Exception:  # noqa: BLE001 - a record this validator cannot judge gets no signature from it
                continue
        frows, _ = self.store.range_prefix(self._part.key(FENCE_PREFIX))
        for row in frows:
            try:
                outer = cbor.decode(row.value, max_size=EPOCH_MAX_BYTES)
                if any(s.get("validator_id") == self.validator_id for s in outer["signatures"]):
                    continue
                verified = verify_block_writer_fence(row.value, self.run_object, history=True)
                f_dig = hashlib.sha256(outer["body"]).digest()
                held = self._signed_fences.get((int(verified.block), int(verified.fenced_term)))
                if held is not None and held != f_dig:
                    self.alarms.append({"kind": "top_up_refused_conflicting_fence", "block": int(verified.block)})
                    continue
                outer["signatures"] = sorted([*outer["signatures"], self._my_signature_row(DOMAIN_BLOCK_FENCE + outer["body"])],
                                             key=lambda s: s["validator_id"])
                new = cbor.encode(outer)
                if len(new) > EPOCH_MAX_BYTES:
                    continue
                self._signed_fences[(int(verified.block), int(verified.fenced_term))] = f_dig
                self._save_state()
                if self.store.txn([Cmp(row.key, "VALUE", "EQUAL", row.value)], [Put(row.key, new)]).succeeded:
                    signed += 1
                else:
                    pending = True
            except Exception:  # noqa: BLE001
                continue
        if not signed and not pending:
            self._topped_up_marker = marker
        return signed

    @property
    def validators(self) -> dict[str, bytes]:
        """The validators whose votes count now: the sealed set, or under sealed rotation the newest
        set of the chain this process follows (read at every use: a rotation takes effect in a
        running validator without a restart)."""
        return current_validator_quorum(self.run_object)[1]

    def _load_state(self) -> None:
        if self._state_path is None or not self._state_path.is_file():
            return
        try:
            doc = json.loads(self._state_path.read_text(encoding="utf-8"))
            for k, v in (doc.get("signed_epochs") or {}).items():
                self._signed_epochs[int(k)] = bytes.fromhex(str(v))
            for k, v in (doc.get("signed_fences") or {}).items():
                parts = str(k).split(":", 1)
                if len(parts) == 2:
                    self._signed_fences[(int(parts[0]), int(parts[1]))] = bytes.fromhex(str(v))
        except Exception:
            pass

    def _save_state(self) -> None:
        if self._state_path is None:
            return
        import os as _os

        self._state_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self._state_path.with_suffix(".tmp")
        payload = json.dumps(
            {
                "signed_epochs": {str(k): v.hex() for k, v in sorted(self._signed_epochs.items())},
                "signed_fences": {
                    f"{int(b)}:{int(t)}": v.hex()
                    for (b, t), v in sorted(self._signed_fences.items())
                },
            },
            sort_keys=True,
        ).encode("utf-8")
        fd = _os.open(tmp, _os.O_WRONLY | _os.O_CREAT | _os.O_TRUNC, 0o600)
        try:
            _os.write(fd, payload)
            _os.fsync(fd)
        finally:
            _os.close(fd)
        tmp.replace(self._state_path)

    def _current_head_seq(self) -> int:
        if callable(self._head_seq_provider):
            return int(self._head_seq_provider())
        return read_current_head_seq(self.store, self.run_object)

    def _get_evl_digest(self, block: int) -> bytes:
        if callable(self._evl_digest_provider):
            dig = bytes(self._evl_digest_provider(int(block)))
            _require(len(dig) == 32 and dig != ZERO_STATE_DIGEST, D.REFUSED_DIGEST, "EVL digest must be non-zero 32 bytes")
            return dig
        _require(
            bool(self.relay_endpoints),
            D.REFUSED_POLICY,
            f"validator {self.validator_id} has no relay endpoints configured; refusing empty-block failover digest",
        )
        last_exc: Exception | None = None
        for ep in self.relay_endpoints:
            try:
                dig = query_relay_evl_block_digest(ep, self.run_id, self._geom, int(block))
                if len(dig) == 32 and dig != ZERO_STATE_DIGEST:
                    return dig
            except Exception as exc:
                last_exc = exc
                logger.warning("validator %s EVL digest query to %s failed: %s", self.validator_id, ep, exc)
        raise DynError(
            D.REFUSED_STATE,
            f"validator {self.validator_id} failed to obtain complete EVL metadata digest for block {block}: {last_exc}",
        )

    def _get_bundle_digest(self, target_epoch: int, block: int) -> bytes | None:
        if callable(self._bundle_digest_provider):
            return self._bundle_digest_provider(int(target_epoch), int(block))
        for ep in self.relay_endpoints:
            try:
                dig = query_relay_handoff_bundle_digest(ep, self.run_id, int(target_epoch), int(block))
                if dig is not None:
                    return dig
            except Exception:
                continue
        return None

    def verify_proposal(
        self,
        proposal: Mapping[str, Any],
        *,
        latest_ep: VerifiedOwnershipEpoch | None,
        live_candidates: Sequence[CandidateNode],
        dead_pids: set[str],
        liveness_info: Mapping[str, dict[str, Any]],
    ) -> tuple[dict[str, Any], bytes, bytes]:
        """Independently verify every safety & liveness precondition before signing."""
        _require(isinstance(proposal, Mapping) and proposal.get("v") == 1, D.RECORD_REJECTED, "malformed proposal")
        _require(str(proposal.get("run_id")) == self.run_id, D.REFUSED_BINDING, "proposal run_id mismatch")
        body_bytes = bytes(proposal["body"])
        body_digest = hashlib.sha256(body_bytes).digest()
        _require(bytes(proposal.get("body_digest", b"")) == body_digest, D.REFUSED_DIGEST, "proposal digest mismatch")
        body = cbor.decode(body_bytes, max_size=EPOCH_MAX_BYTES)
        epoch = int(body["epoch"])
        expected_epoch = 0 if latest_ep is None else int(latest_ep.epoch) + 1
        _require(epoch == expected_epoch, D.REFUSED_PREDECESSOR, f"proposal epoch {epoch} != expected {expected_epoch}")

        # 1. Anti-equivocation: NEVER sign a conflicting body for the same epoch number.
        prev_signed = self._signed_epochs.get(epoch)
        if prev_signed is not None and prev_signed != body_digest:
            raise DynError(D.PAYLOAD_FORK, f"validator {self.validator_id} refuses conflicting epoch {epoch}")

        # 2. Structural & chain validation by verifying a self-signed trial envelope (bypassing threshold via body checks).
        from mesh.control.ownership_epoch import _validate_epoch_body

        _validate_epoch_body(body, self.run_object)
        if latest_ep is not None:
            _require(bytes(body["prev_epoch_digest"]) == latest_ep.body_digest, D.REFUSED_PREDECESSOR, "prev_epoch_digest mismatch")
            _require(int(body["effective_head_seq"]) >= latest_ep.effective_head_seq, D.REFUSED_PREDECESSOR, "effective_head_seq regressed")
        else:
            _require(bytes(body["prev_epoch_digest"]) == GENESIS_PREV_EPOCH_DIGEST, D.REFUSED_PREDECESSOR, "epoch 0 prev_epoch_digest must be zero")

        live_by_pid = {n.participant_id: n for n in live_candidates}
        oa_enabled = OA.is_enabled(self.run_object)
        _ov_hwm = (
            Path(self.state_file).parent / f"{self.validator_id}.open-admit-hwm.json"
            if getattr(self, "state_file", None) is not None
            else None
        )
        oa_reader = (
            OA.OpenAdmissionStoreReader(
                self.store,
                self.run_object,
                hwm_path=_ov_hwm,
                head_log_head_provider=OA.make_store_head_log_head_provider(self.store, self.run_object),
            )
            if oa_enabled
            else None
        )

        fences_by_block: dict[int, Mapping[str, Any]] = {}
        for f in proposal.get("fences") or ():
            if isinstance(f, Mapping):
                fences_by_block[int(f["block"])] = f

        writer_block_counts: dict[str, int] = {}
        for brow in body["blocks"]:
            b = int(brow["block"])
            state = str(brow["state"])
            mode = str(brow["handoff_mode"])
            digest = bytes(brow["handoff_state_digest"])

            if state == "ACTIVE":
                wpid = str(brow["writer_pid"])
                winc = int(brow["writer_inc"])
                # Verify writer is admitted and NOT revoked (zero pre-sealed exemptions).
                if oa_reader is not None:
                    _require(not oa_reader.is_revoked(wpid, winc), D.REVOKED, f"writer {wpid[:12]} revoked")
                    oa_reader.verify_participant(wpid, winc, now_ms=self._clock_ms())
                # Every ACTIVE writer at every epoch MUST be live in the control store.
                _require(
                    wpid in live_by_pid and int(live_by_pid[wpid].incarnation) == winc,
                    D.REFUSED_STATE,
                    f"proposed ACTIVE writer {wpid[:12]} for block {b} is not live/admitted",
                )
                cand = live_by_pid[wpid]
                # Enforce relay-observed promotion eligibility and per-identity block caps.
                _require(
                    is_promotion_eligible(cand, self.promotion_policy),
                    D.REFUSED_POLICY,
                    f"proposed ACTIVE writer {wpid[:12]} for block {b} fails relay-observed promotion eligibility",
                )
                writer_block_counts[wpid] = writer_block_counts.get(wpid, 0) + 1
                max_allowed = effective_max_blocks(self.run_object, cand, policy=self.promotion_policy)
                _require(
                    writer_block_counts[wpid] <= max_allowed,
                    D.REFUSED_POLICY,
                    f"proposed writer {wpid[:12]} exceeds evidence-backed block cap ({writer_block_counts[wpid]} > {max_allowed})",
                )

            if latest_ep is not None:
                old_b = latest_ep.block_entry(b)
                old_writer = (old_b["state"], old_b["writer_pid"], int(old_b["writer_inc"]), int(old_b["writer_composer_id"]))
                new_writer = (state, brow["writer_pid"], int(brow["writer_inc"]), int(brow["writer_composer_id"]))
                old_term = int(old_b["term"])
                new_term = int(brow["term"])
                if new_writer != old_writer:
                    _require(new_term == old_term + 1, D.REFUSED_TERM, f"block {b} term did not advance by +1")
                    _require(mode in ("planned", "failover"), D.RECORD_REJECTED, f"block {b} invalid mode {mode!r}")
                    if mode == "planned" and state == "ACTIVE":
                        _require(digest != ZERO_STATE_DIGEST, D.REFUSED_DIGEST, f"planned block {b} zero digest")
                        ready = read_handoff_ready(self.store, self.run_id, target_epoch=epoch, block=b)
                        _require(ready is not None, D.REFUSED_STATE, f"missing handoff-ready for epoch {epoch} block {b}")
                        _require(bytes(ready["state_digest"]) == digest, D.REFUSED_DIGEST, f"handoff-ready digest mismatch for block {b}")
                        _require(int(ready["donor_term"]) == old_term, D.REFUSED_TERM, f"handoff-ready donor term mismatch for block {b}")
                        if ready.get("donor_pid"):
                            _require(str(ready["donor_pid"]) == str(old_b["writer_pid"]), D.REFUSED_AUTH, "handoff-ready donor_pid mismatch")
                        if self.relay_endpoints or self._bundle_digest_provider is not None:
                            b_dig = self._get_bundle_digest(epoch, b)
                            if b_dig is not None:
                                _require(b_dig == digest, D.REFUSED_DIGEST, f"relay bundle digest disagrees with proposal for block {b}")
                    elif mode == "failover":
                        # Verify old writer is dead / revoked / fenced (if previously ACTIVE).
                        if old_b["state"] == "ACTIVE":
                            old_pid = str(old_b["writer_pid"])
                            old_inc = int(old_b["writer_inc"])
                            cur_cand = live_by_pid.get(old_pid)
                            old_inc_dead = (
                                old_pid in dead_pids
                                or cur_cand is None
                                or int(cur_cand.incarnation) != old_inc
                            )
                            _require(
                                old_inc_dead,
                                D.REFUSED_STATE,
                                f"failover refused for block {b}: old writer ({old_pid[:12]}, inc={old_inc}) is still alive",
                            )
                            f_entry = fences_by_block.get(b)
                            _require(
                                f_entry is not None
                                and int(f_entry["fenced_term"]) == old_term
                                and str(f_entry["fenced_pid"]) == old_pid
                                and int(f_entry["fenced_inc"]) == old_inc
                                and int(f_entry["epoch"]) == epoch,
                                D.REFUSED_STATE,
                                f"failover for block {b} requires matching old-writer fence record",
                            )
                        if state == "ACTIVE":
                            _require(digest != ZERO_STATE_DIGEST, D.REFUSED_DIGEST, f"failover block {b} zero digest")
                            evl_dig = self._get_evl_digest(b)
                            # Verify proposed digest matches our independent EVL snapshot digest.
                            _require(
                                digest == evl_dig,
                                D.REFUSED_DIGEST,
                                f"failover EVL digest mismatch for block {b}: proposed={digest.hex()[:12]} relay={evl_dig.hex()[:12]}",
                            )
                else:
                    _require(new_term == old_term and mode == "retain", D.REFUSED_TERM, f"unchanged block {b} term/mode invalid")

        return body, body_bytes, body_digest

    def _sign_and_store_vote(self, epoch: int, body_bytes: bytes, body_digest: bytes) -> None:
        msg = envelope.preimage(EPOCH_RECORD_NAME, body_bytes)
        sig = bytes(self._sk.sign(msg).signature)
        vote = {
            "v": 1,
            "validator_id": self.validator_id,
            "signer_key_id": self._kid,
            "sig": sig,
            "epoch": int(epoch),
            "body_digest": bytes(body_digest),
        }
        key = self._part.key(f"{VOTE_PREFIX}{int(epoch)}/{body_digest.hex()}/{self.validator_id}")
        _store_put(self.store, key, cbor.encode(vote))
        self._signed_epochs[int(epoch)] = bytes(body_digest)
        self._save_state()

    def _sign_and_store_fence_vote(self, f_entry: Mapping[str, Any]) -> bytes:
        f_body_bytes = _fence_body_bytes(self.run_object, f_entry)
        f_dig = hashlib.sha256(f_body_bytes).digest()
        block = int(f_entry["block"])
        term = int(f_entry["fenced_term"])
        prev_f = self._signed_fences.get((block, term))
        if prev_f is not None and prev_f != f_dig:
            raise DynError(D.PAYLOAD_FORK, f"validator {self.validator_id} refuses conflicting fence for ({block},{term})")
        sig = bytes(self._sk.sign(DOMAIN_BLOCK_FENCE + f_body_bytes).signature)
        vote = {
            "v": 1,
            "validator_id": self.validator_id,
            "signer_key_id": self._kid,
            "sig": sig,
            "body": f_body_bytes,
            "body_digest": f_dig,
        }
        key = self._part.key(f"{FENCE_VOTE_PREFIX}{block}/{term}/{f_dig.hex()}/{self.validator_id}")
        _store_put(self.store, key, cbor.encode(vote))
        self._signed_fences[(block, term)] = f_dig
        self._save_state()
        return f_body_bytes

    def _try_assemble_fence(self, f_entry: Mapping[str, Any]) -> bool:
        f_body_bytes = _fence_body_bytes(self.run_object, f_entry)
        f_dig = hashlib.sha256(f_body_bytes).digest()
        block = int(f_entry["block"])
        term = int(f_entry["fenced_term"])
        rows, _ = self.store.range_prefix(self._part.key(f"{FENCE_VOTE_PREFIX}{block}/{term}/{f_dig.hex()}/"))
        sigs_by_vid: dict[str, dict[str, Any]] = {}
        msg = DOMAIN_BLOCK_FENCE + f_body_bytes
        for row in rows:
            try:
                v = cbor.decode(row.value)
                vid = str(v["validator_id"])
                if vid not in self.validators:
                    continue
                pub = self.validators[vid]
                if bytes(v["signer_key_id"]) != ids.kid(pub):
                    continue
                sig = bytes(v["sig"])
                ed25519.verify(pub, msg, sig)
                sigs_by_vid[vid] = {"validator_id": vid, "signer_key_id": bytes(v["signer_key_id"]), "sig": sig}
            except Exception:
                continue
        if len(sigs_by_vid) < self.threshold:
            return False
        signed_fence = cbor.encode({
            "v": 1,
            "body": f_body_bytes,
            "signatures": [sigs_by_vid[vid] for vid in sorted(sigs_by_vid)],
        })
        verify_block_writer_fence(signed_fence, self.run_object, expected_block=block, expected_term=term)
        publish_block_writer_fence(self.store, self.run_object, signed_fence)
        return True

    def _try_assemble_and_publish(self, proposal: Mapping[str, Any], body: Mapping[str, Any], body_bytes: bytes, body_digest: bytes) -> bool:
        epoch = int(body["epoch"])
        # First ensure every required failover fence reaches quorum and is published to etcd BEFORE the epoch!
        for f_entry in proposal.get("fences") or ():
            if not self._try_assemble_fence(f_entry):
                return False

        rows, _ = self.store.range_prefix(self._part.key(f"{VOTE_PREFIX}{epoch}/{body_digest.hex()}/"))
        sigs_by_vid: dict[str, dict[str, Any]] = {}
        msg = envelope.preimage(EPOCH_RECORD_NAME, body_bytes)
        for row in rows:
            try:
                v = cbor.decode(row.value)
                vid = str(v["validator_id"])
                if vid not in self.validators:
                    continue
                pub = self.validators[vid]
                if bytes(v["signer_key_id"]) != ids.kid(pub):
                    continue
                sig = bytes(v["sig"])
                ed25519.verify(pub, msg, sig)
                sigs_by_vid[vid] = {"validator_id": vid, "signer_key_id": bytes(v["signer_key_id"]), "sig": sig}
            except Exception:
                continue
        if len(sigs_by_vid) < self.threshold:
            return False

        signed_epoch = cbor.encode({
            "v": 1,
            "body": body_bytes,
            "signatures": [sigs_by_vid[vid] for vid in sorted(sigs_by_vid)],
        })
        try:
            publish_ownership_epoch(self.store, self.run_object, signed_epoch)
        except DynError as exc:
            if exc.status == D.REFUSED_PREDECESSOR:
                return False  # Another validator already committed this epoch via CAS.
            raise

        # Clean up completed handoff requests and proposal keys.
        for brow in body["blocks"]:
            if brow.get("handoff_mode") == "planned":
                delete_handoff_request(self.store, self.run_id, target_epoch=epoch, block=int(brow["block"]))
        _store_delete(self.store, self._part.key(f"{PROPOSAL_PREFIX}{epoch}/{body_digest.hex()}"))

        # Emit alarm if any block froze due to insufficient eligible adopter capacity.
        frozen_blocks = [int(b["block"]) for b in body["blocks"] if b["state"] == "FROZEN"]
        if frozen_blocks:
            alarm = {
                "v": 1,
                "run_id": self.run_id,
                "epoch": epoch,
                "frozen_blocks": frozen_blocks,
                "reason": "no_eligible_adopter",
                "ts_ms": self._clock_ms(),
                "validator_id": self.validator_id,
            }
            self.alarms.append(alarm)
            _store_put(self.store, self._part.key(ALARM_FROZEN_KEY), cbor.encode(alarm))
            logger.error("OWNERSHIP_BLOCKS_FROZEN_ALARM %s", json.dumps(alarm, sort_keys=True))
            print(f"OWNERSHIP_BLOCKS_FROZEN_ALARM {json.dumps(alarm, sort_keys=True)}", flush=True)
        return True

    def _maybe_propose_auto_adoption(
        self,
        *,
        latest_ep: VerifiedOwnershipEpoch,
        live_candidates: Sequence[CandidateNode],
        dead_pids: set[str],
        liveness_info: Mapping[str, dict[str, Any]],
    ) -> bool:
        """Detect dead owners (or unfreezable blocks) and deterministically propose failover epoch."""
        if latest_ep.epoch == 0 and not live_candidates and not dead_pids:
            # Startup guard: no participant has registered in members/0/part/* yet.
            return False
        live_by_pid = {n.participant_id: n for n in live_candidates}
        dead_active_blocks: list[dict[str, Any]] = []
        frozen_blocks: list[int] = []
        for brow in latest_ep.blocks:
            if brow["state"] == "ACTIVE":
                wpid = str(brow["writer_pid"])
                winc = int(brow["writer_inc"])
                cand = live_by_pid.get(wpid)
                linfo = liveness_info.get(wpid) or {}
                if linfo.get("reason") == "restarting":
                    # Owner is actively rejoining into a new incarnation within its
                    # grace window; wait for its new session to become live or expire
                    # rather than prematurely failing the block away.
                    continue
                if wpid in dead_pids or cand is None or int(cand.incarnation) != winc:
                    dead_active_blocks.append(brow)
            else:
                frozen_blocks.append(int(brow["block"]))

        # Check if frozen blocks can be adopted by live candidates with spare capacity.
        can_unfreeze = False
        if frozen_blocks and live_candidates:
            active_load: dict[str, int] = {}
            for brow in latest_ep.blocks:
                if brow["state"] == "ACTIVE" and brow["writer_pid"] in live_by_pid:
                    active_load[brow["writer_pid"]] = active_load.get(brow["writer_pid"], 0) + 1
            for cand in live_candidates:
                if active_load.get(cand.participant_id, 0) < effective_max_blocks(
                    self.run_object, cand, policy=self.promotion_policy
                ):
                    can_unfreeze = True
                    break

        if not dead_active_blocks and not can_unfreeze:
            return False

        next_epoch = int(latest_ep.epoch) + 1
        # Deterministic effective_head_seq so concurrent validators produce identical
        # auto-failover bodies without split votes on a moving head sequence.
        head_seq = int(latest_ep.effective_head_seq)
        # Only exclude truly dead PIDs; a restarted adopter at a higher incarnation
        # stays eligible so it can reclaim its own block at term + 1 while its old
        # incarnation is fenced.
        dead_owner_pids = {
            str(b["writer_pid"])
            for b in dead_active_blocks
            if str(b["writer_pid"]) in dead_pids or str(b["writer_pid"]) not in live_by_pid
        } | set(dead_pids)

        # Compute non-zero EVL snapshot digests for every block that will change writer.
        digests: dict[int, bytes] = {}
        for brow in dead_active_blocks:
            b = int(brow["block"])
            digests[b] = self._get_evl_digest(b)
        for b in frozen_blocks:
            digests[b] = self._get_evl_digest(b)

        body = plan_ownership_epoch(
            self.run_object,
            live_candidates,
            previous=latest_ep,
            effective_head_seq=head_seq,
            dead_pids=dead_owner_pids,
            handoff_digests=digests,
            promotion_policy=self.promotion_policy,
        )
        # Ensure deterministic fence records for every dead/superseded active owner block.
        fences: list[dict[str, Any]] = []
        for brow in dead_active_blocks:
            b = int(brow["block"])
            old_pid = str(brow["writer_pid"])
            old_inc = int(brow["writer_inc"])
            old_term = int(brow["term"])
            info = liveness_info.get(old_pid, {})
            cand = live_by_pid.get(old_pid)
            if cand is not None and int(cand.incarnation) != old_inc:
                reason = "incarnation_superseded"
                f_mode = "lease_expired"
            else:
                reason = str(info.get("reason") or "lease_expired")
                f_mode = "revoked" if "revoked" in reason else "lease_expired"
            exp_ms = int(info.get("progress_observed_at") or info.get("fresh_until") or 0)
            fences.append({
                "block": b,
                "fenced_term": old_term,
                "fenced_pid": old_pid,
                "fenced_inc": old_inc,
                "fence_mode": f_mode,
                "reason": reason,
                "epoch": next_epoch,
                "lease_expired_at_ms": exp_ms,
            })

        propose_ownership_epoch(
            self.store,
            self.run_object,
            body=body,
            mode="failover",
            fences=fences,
            proposer=f"validator:{self.validator_id}",
        )
        return True

    def process_admission_requests(self) -> int:
        """Collaboratively vote on open-admission requests using ONLY this validator's key."""
        if not self.admit_requests or not OA.is_enabled(self.run_object):
            return 0
        now_ms = self._clock_ms()
        mpart = S.Partition(self.run_id, "members")
        req_rows, rev = self.store.range_prefix(mpart.key(f"{OA.PREFIX_REQUEST}/"))
        if not req_rows:
            return 0
        _ov_hwm = (
            Path(self.state_file).parent / f"{self.validator_id}.open-admit-hwm.json"
            if getattr(self, "state_file", None) is not None
            else None
        )
        oa_reader = OA.OpenAdmissionStoreReader(
            self.store,
            self.run_object,
            partition=mpart,
            hwm_path=_ov_hwm,
            head_log_head_provider=OA.make_store_head_log_head_provider(self.store, self.run_object),
        )
        vmap, q_threshold, policy = OA.validator_map(self.run_object)
        allowed_classes = set(self.run_object.get("allowed_capacity_classes") or ())
        max_nodes = int(self.run_object.get("max_nodes") or 4096)
        existing_admits, _ = self.store.range_prefix(mpart.key(f"{OA.PREFIX_ADMIT}/"))
        admitted_count = len(existing_admits)
        binding = S.binding_of(self.run_object)
        default_ttl = int(policy.get("default_record_ttl_ms", OA.DEFAULT_RECORD_TTL_MS))
        max_ttl = int(policy.get("max_record_ttl_ms", OA.MAX_RECORD_TTL_MS))

        assembled_count = 0
        for row in req_rows:
            try:
                raw_req = cbor.decode(row.value, max_size=OA.MAX_RECORD_BYTES)
                if not isinstance(raw_req, dict):
                    continue
                if "payload" in raw_req and "node_sig" in raw_req:
                    req = OA.verify_admission_request(row.value, run_object=self.run_object)
                else:
                    req = raw_req
                pid = str(req.get("participant_id") or "")
                pub = bytes(req.get("node_pubkey") or b"")
                cclass = str(req.get("capacity_class") or "")
                inc_min = int(req.get("incarnation_min", 1))
                inc_max = int(req.get("incarnation_max", 64))
                req_ms = int(req.get("requested_at_ms") or now_ms)
                ttl_ms = min(int(req.get("ttl_ms") or default_ttl), max_ttl)
                if len(pub) != 32 or ids.participant_id(pub) != pid:
                    continue
                if allowed_classes and cclass not in allowed_classes:
                    continue
                if not (1 <= inc_min <= inc_max):
                    continue
                if oa_reader.is_revoked(pid, inc_min, revision=rev):
                    continue
                if admitted_count >= max_nodes:
                    cur_row, _ = self.store.get(mpart.key(f"{OA.PREFIX_ADMIT}/{pid}"))
                    if cur_row is None:
                        continue
                att_dig = req.get("attestation_digest")
                att_ref = req.get("attestation_ref")
                id_salt = bytes(att_dig) if isinstance(att_dig, (bytes, bytearray)) and len(att_dig) == 32 else (
                    bytes(att_ref) if isinstance(att_ref, (bytes, bytearray)) else b""
                )
                rid = OA._default_record_id(binding, pid, inc_min, inc_max, req_ms, id_salt)
                payload: dict[str, Any] = {
                    "v": 1,
                    "binding": binding,
                    "record_id": rid,
                    "participant_id": pid,
                    "node_pubkey": pub,
                    "capacity_class": cclass,
                    "incarnation_min": inc_min,
                    "incarnation_max": inc_max,
                    "admitted_at_ms": req_ms,
                    "expires_at_ms": req_ms + ttl_ms,
                }
                if isinstance(att_dig, (bytes, bytearray)) and len(att_dig) == 32:
                    payload["attestation_digest"] = bytes(att_dig)
                if isinstance(att_ref, (bytes, bytearray)) and 0 < len(att_ref) <= OA.MAX_ATTESTATION_REF_BYTES:
                    payload["attestation_ref"] = bytes(att_ref)

                payload_bytes = cbor.encode(payload)
                p_digest = hashlib.sha256(payload_bytes).digest()
                msg = OA.DOMAIN_ADMISSION_RECORD + payload_bytes
                sig = bytes(self._sk.sign(msg).signature)
                vote_key = mpart.key(f"open-admit-vote/{pid}/{p_digest.hex()}/{self.validator_id}")
                _store_put(
                    self.store,
                    vote_key,
                    cbor.encode({"v": 1, "validator_id": self.validator_id, "sig": sig}),
                )

                vrows, _ = self.store.range_prefix(mpart.key(f"open-admit-vote/{pid}/{p_digest.hex()}/"))
                sigs_by_vid: dict[str, bytes] = {}
                for vr in vrows:
                    try:
                        vd = cbor.decode(vr.value, max_size=2048)
                        vid = str(vd["validator_id"])
                        vsig = bytes(vd["sig"])
                        if vid not in vmap or len(vsig) != 64:
                            continue
                        ed25519.verify(vmap[vid], msg, vsig)
                        sigs_by_vid[vid] = vsig
                    except Exception:
                        continue
                if len(sigs_by_vid) >= q_threshold:
                    env_bytes = cbor.encode({
                        "payload": payload,
                        "signatures": [
                            {"validator_id": vid, "sig": sigs_by_vid[vid]}
                            for vid in sorted(sigs_by_vid)
                        ],
                    })
                    oa_reader.put_admission_record(env_bytes, pid, now_ms=now_ms)
                    admitted_count += 1
                    assembled_count += 1
                    if hasattr(self.store, "delete"):
                        try:
                            self.store.delete(row.key)
                        except Exception:
                            pass
                    elif hasattr(self.store, "txn"):
                        try:
                            from mesh.control.client import Delete as _Del

                            self.store.txn([], [_Del(row.key)])
                        except Exception:
                            pass
            except Exception as exc:  # noqa: BLE001
                logger.debug("validator %s admission request skipped: %s", self.validator_id, exc)
                continue
        return assembled_count

    def tick(self) -> dict[str, Any]:
        """Run one validator verification, admission voting, auto-detection, signing, and quorum-assembly cycle."""
        now_ms = self._clock_ms()
        admitted_assembled = self.process_admission_requests()
        try:
            self._top_up_signatures()                  # nothing unless the run seals validator rotation
        except Exception as exc:  # noqa: BLE001 - the store is away: at the next tick
            self.alarms.append({"kind": "top_up_failed", "detail": repr(exc)[:200]})
        chain, _rev = read_verified_epoch_chain(self.store, self.run_object)
        latest_ep = chain[-1] if chain else None
        next_epoch = 0 if latest_ep is None else int(latest_ep.epoch) + 1

        live_candidates, dead_pids, liveness_info = candidates_from_control_store(
            self.store,
            self.run_object,
            now_ms=now_ms,
            lease_grace_ms=self.lease_grace_ms,
            heartbeat_timeout_ms=self.heartbeat_timeout_ms,
        )

        # 1. Inspect pending proposals for `next_epoch` in deterministic digest order.
        prop_rows, _ = self.store.range_prefix(self._part.key(f"{PROPOSAL_PREFIX}{next_epoch}/"))
        prop_rows = sorted(prop_rows, key=lambda r: (hashlib.sha256(r.value).digest(), str(r.key)))
        signed_any = False
        published_epoch: int | None = None
        refused_proposals: list[str] = []

        for row in prop_rows:
            try:
                proposal = cbor.decode(row.value)
                body, body_bytes, body_digest = self.verify_proposal(
                    proposal,
                    latest_ep=latest_ep,
                    live_candidates=live_candidates,
                    dead_pids=dead_pids,
                    liveness_info=liveness_info,
                )
            except DynError as exc:
                refused_proposals.append(f"{exc.status.name}:{exc}")
                continue
            except Exception as exc:
                refused_proposals.append(f"error:{exc}")
                continue

            # Sign fences + epoch vote with ONLY this validator's private key.
            for f_entry in proposal.get("fences") or ():
                self._sign_and_store_fence_vote(f_entry)
            self._sign_and_store_vote(next_epoch, body_bytes, body_digest)
            signed_any = True

            if self._try_assemble_and_publish(proposal, body, body_bytes, body_digest):
                published_epoch = next_epoch
                break

        # 2. If no valid proposal existed for `next_epoch` and auto_adopt is on:
        #    - at epoch 0 (latest_ep is None): deterministically propose empty Epoch 0 (all blocks FROZEN)
        #      so runs start with zero learners and zero owners;
        #    - at epoch >= 1: detect dead owners or newly eligible joiners for FROZEN blocks.
        auto_proposed = False
        if published_epoch is None and not signed_any and self.auto_adopt:
            if latest_ep is None:
                body0 = plan_ownership_epoch(
                    self.run_object,
                    (),
                    previous=None,
                    effective_head_seq=0,
                )
                propose_ownership_epoch(
                    self.store,
                    self.run_object,
                    body=body0,
                    mode="genesis",
                    fences=(),
                    proposer=f"validator:{self.validator_id}",
                )
                auto_proposed = True
            else:
                auto_proposed = self._maybe_propose_auto_adoption(
                    latest_ep=latest_ep,
                    live_candidates=live_candidates,
                    dead_pids=dead_pids,
                    liveness_info=liveness_info,
                )
            if auto_proposed:
                # Immediately vote & attempt quorum assembly in the same tick.
                prop_rows2, _ = self.store.range_prefix(self._part.key(f"{PROPOSAL_PREFIX}{next_epoch}/"))
                for row in prop_rows2:
                    try:
                        proposal = cbor.decode(row.value)
                        body, body_bytes, body_digest = self.verify_proposal(
                            proposal,
                            latest_ep=latest_ep,
                            live_candidates=live_candidates,
                            dead_pids=dead_pids,
                            liveness_info=liveness_info,
                        )
                        for f_entry in proposal.get("fences") or ():
                            self._sign_and_store_fence_vote(f_entry)
                        self._sign_and_store_vote(next_epoch, body_bytes, body_digest)
                        signed_any = True
                        if self._try_assemble_and_publish(proposal, body, body_bytes, body_digest):
                            published_epoch = next_epoch
                            break
                    except Exception:
                        continue

        return {
            "validator_id": self.validator_id,
            "latest_epoch": latest_ep.epoch if latest_ep is not None else -1,
            "next_epoch": next_epoch,
            "live_candidates": len(live_candidates),
            "dead_pids": sorted(dead_pids),
            "signed_any": signed_any,
            "auto_proposed": auto_proposed,
            "published_epoch": published_epoch,
            "admitted_assembled": admitted_assembled,
            "refused_proposals": refused_proposals,
        }
