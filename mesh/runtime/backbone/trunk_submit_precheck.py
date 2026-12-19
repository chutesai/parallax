"""What a relay checks about the caller of a trunk upload BEFORE it reads the body.

An offer's body can be large, and under the sealed compact coding a small
upload expands to the envelope limit.  None of that work is done for a caller
that has not been authenticated.

Where the verifier requires signatures, ``precheck_submit`` AUTHENTICATES the
caller on the stream's first frame, in every admission mode:

1. the signed header is present, well formed and fresh, and the key in it is the
   key the envelope's node id and participant id are derived from;
2. the caller HOLDS that key: the header carries the learner's signature over
   the frames as uploaded (``wire_sha256`` / ``wire_sig_hex``).  Its preimage is
   the envelope's identity and the digest the header names, so it is checked
   here without one packet byte.  An upload without it is refused: naming an
   admitted learner's public key proves nothing;
3. the key is ADMITTED: ``RelayTrunkAuthVerifier.check_submit_admission``, the one
   admission decision of an upload (a sealed node's key, the learner tier's
   session proof, a join token, the open admission log).  The last two read the
   control store through the verifier's bounded cache; the relay bounds, per
   address, how many refused keys may cost such a read (server.py).

It does not check the offer signature: the learner signs the content of the
frames as they are AFTER expansion, so that signature can only be checked once
the frames are there.  ``verify_submit`` runs right after, unchanged (it decides
admission again, with the same function), and remains the authority.

``verify_wire_statement`` then checks the statement of step 2 against the bytes
the relay RECEIVED, before it expands a compact frame.

Where the verifier requires no signatures (nothing is signed in such a run),
only what was checked before applies: a header that is present must be well
formed.

``precheck_home_rpc`` is ``verify_home_rpc`` itself (a home's signed header
covers only fields of the stream's first frame), run on that first frame.
"""
from __future__ import annotations

import base64
import hashlib
import json
from typing import Any, Mapping

from mesh.runtime.backbone.trunk_auth import (
    LEARNER_VOUCH_HEADER,
    NODE_AUTH_HEADER,
    RelayTrunkAuthVerifier,
    TrunkAuthError,
    _extract_meta,
    _packet_cids_digest,
    _submit_wire_preimage,
    _verify,
    node_id_for_pubkey,
)
from mesh.wire import ids

__all__ = ["SubmitNotAdmitted", "precheck_submit", "precheck_home_rpc", "verify_wire_statement"]


class SubmitNotAdmitted(TrunkAuthError):
    """The caller proved it holds its key; the key is not admitted.  ``pid`` is the proven key's
    participant id (the relay counts these refusals per address)."""

    def __init__(self, message: str, pid: str) -> None:
        super().__init__(message)
        self.pid = str(pid)


def verify_wire_statement(verifier: Any, context: Any, *, run_id: str, env_dict: Mapping[str, Any],
                          wire_packets) -> None:
    """Raise TrunkAuthError unless the caller's key signed exactly these uploaded frames for this
    envelope.  Called before a compact frame is expanded; a no-op when the verifier requires no
    signatures (nothing is signed there at all)."""
    if not isinstance(verifier, RelayTrunkAuthVerifier) or not verifier.require_auth:
        return
    raw = _extract_meta(context, NODE_AUTH_HEADER)
    if not raw:
        raise TrunkAuthError("missing x-mesh-trunk-node-auth header")
    try:
        payload = json.loads(raw)
        pub = bytes.fromhex(str(payload.get("pubkey_hex", "")))
        ts_ms = int(payload.get("ts_ms", 0))
    except Exception as exc:
        raise TrunkAuthError("malformed x-mesh-trunk-node-auth JSON") from exc
    wire_sig = str(payload.get("wire_sig_hex", "") or "")
    if not wire_sig:
        raise TrunkAuthError("compact offer without the author's signature over the uploaded frames")
    wire_sha = _packet_cids_digest(wire_packets)
    if str(payload.get("wire_sha256", "")) != wire_sha:
        raise TrunkAuthError("uploaded frames are not the ones the author signed")
    try:
        msg = _submit_wire_preimage(
            run_id=str(run_id), fragment_id=int(env_dict["fragment_id"]), version=int(env_dict["version"]),
            node_id=int(env_dict["node_id"]), incarnation=int(env_dict["incarnation"]),
            offer_id=str(env_dict["offer_id"]), wire_sha256=wire_sha, ts_ms=ts_ms,
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise TrunkAuthError("malformed envelope") from exc
    _verify(pub, msg, wire_sig)


def statement_replay_key(context: Any, *, run_id: str, env_dict: Mapping[str, Any]) -> bytes:
    """What identifies the signed upload statement ``precheck_submit`` has just verified: a digest
    of the signing key and of the exact message the signature covers (run, fragment, version, node,
    incarnation, offer id, digest of the uploaded frames, timestamp).  Two headers that verify as the
    same statement give the same key whatever their JSON text looks like (spaces, key order, unused
    keys, letter case of the hex) and whatever encoding of the signature they carry.  Raises
    TrunkAuthError when the header cannot be read (the caller verified it first, so it can)."""
    raw = _extract_meta(context, NODE_AUTH_HEADER)
    try:
        payload = json.loads(raw)
        pub = bytes.fromhex(str(payload.get("pubkey_hex", "")))
        msg = _submit_wire_preimage(
            run_id=str(run_id), fragment_id=int(env_dict["fragment_id"]), version=int(env_dict["version"]),
            node_id=int(env_dict["node_id"]), incarnation=int(env_dict["incarnation"]),
            offer_id=str(env_dict["offer_id"]), wire_sha256=str(payload.get("wire_sha256", "") or ""),
            ts_ms=int(payload.get("ts_ms", 0)),
        )
    except Exception as exc:  # noqa: BLE001
        raise TrunkAuthError("upload statement cannot be read") from exc
    if isinstance(msg, str):
        msg = msg.encode("utf-8")
    return hashlib.sha256(b"mesh-upload-statement-v1\x00" + pub + bytes(msg)).digest()


def precheck_submit(verifier: Any, context: Any, *, run_id: str, env_dict: Mapping[str, Any]) -> str | None:
    """Raise TrunkAuthError unless the caller may send the body of this envelope (see the module
    text).  Returns the participant id of the authenticated, admitted caller where the verifier
    requires signatures, else None."""
    if not isinstance(verifier, RelayTrunkAuthVerifier):
        return None  # another verifier's rules are its own: it decides in verify_submit
    raw = _extract_meta(context, NODE_AUTH_HEADER)
    if not raw:
        if verifier.require_auth:
            raise TrunkAuthError("missing x-mesh-trunk-node-auth header")
        return None
    try:
        payload = json.loads(raw)
    except Exception as exc:
        raise TrunkAuthError("malformed x-mesh-trunk-node-auth JSON") from exc
    if not isinstance(payload, dict) or payload.get("v") != 1:
        raise TrunkAuthError("invalid node auth schema version")
    try:
        ts_ms = int(payload.get("ts_ms", 0))
    except (TypeError, ValueError) as exc:
        raise TrunkAuthError("invalid node auth timestamp") from exc
    verifier._check_ts(ts_ms)
    try:
        pub = bytes.fromhex(str(payload.get("pubkey_hex", "")))
    except ValueError as exc:
        raise TrunkAuthError("invalid caller pubkey hex") from exc
    if len(pub) != 32:
        raise TrunkAuthError("invalid caller pubkey length")
    sig_hex = str(payload.get("sig_hex", ""))
    if len(sig_hex) != 128:
        raise TrunkAuthError("invalid caller signature length")
    try:
        claimed_nid = int(env_dict["node_id"])
        incarnation = int(env_dict["incarnation"])
        header_nid = int(payload.get("node_id", -1))
    except (KeyError, TypeError, ValueError) as exc:
        raise TrunkAuthError("invalid node id") from exc
    derived_nid = node_id_for_pubkey(pub)
    if derived_nid != claimed_nid or header_nid != claimed_nid:
        raise TrunkAuthError(f"spoofed node_id={claimed_nid} does not match caller key (derived={derived_nid})")
    pid = ids.participant_id(pub)
    if str(payload.get("participant_id", "")) != pid:
        raise TrunkAuthError("participant_id does not match caller pubkey")
    part_inc_raw = payload.get("participant_incarnation")
    if part_inc_raw is not None and (type(part_inc_raw) is not int or part_inc_raw < 1):
        raise TrunkAuthError("invalid participant_incarnation in node auth header")
    auth_incarnation = int(part_inc_raw) if part_inc_raw is not None else incarnation
    if verifier.require_bound_scalars and not bool(payload.get("scalars_bound", False)):
        raise TrunkAuthError("submit auth missing bound scalars (c_tokens/c_steps/g_norm/e_norm)")
    if verifier.require_auth:
        # THE CALLER HOLDS THE KEY: the signature over the envelope's identity and the digest of
        # the uploaded frames the header names.  No packet byte is needed.
        wire_sig = str(payload.get("wire_sig_hex", "") or "")
        wire_sha = str(payload.get("wire_sha256", "") or "")
        if len(wire_sig) != 128 or len(wire_sha) != 64:
            raise TrunkAuthError("upload without the author's signature that is checked before the body")
        try:
            msg = _submit_wire_preimage(
                run_id=str(run_id), fragment_id=int(env_dict["fragment_id"]), version=int(env_dict["version"]),
                node_id=claimed_nid, incarnation=incarnation, offer_id=str(env_dict["offer_id"]),
                wire_sha256=wire_sha, ts_ms=ts_ms,
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise TrunkAuthError("malformed envelope") from exc
        _verify(pub, msg, wire_sig)
        # THE KEY IS ADMITTED: the same function verify_submit decides with after the body.
        try:
            verifier.check_submit_admission(
                payload, pub=pub, pid=pid, claimed_nid=claimed_nid, auth_incarnation=auth_incarnation,
                vouch_b64=_extract_meta(context, LEARNER_VOUCH_HEADER), run_id=str(run_id),
            )
        except TrunkAuthError as exc:
            raise SubmitNotAdmitted(str(exc), pid) from exc
        return pid
    # No signatures required in this run: a header that is present is checked as before.
    admitted_pub = verifier.admitted_nodes.get(claimed_nid)
    if admitted_pub is not None:
        if admitted_pub != pub:
            raise TrunkAuthError(f"caller pubkey does not match admitted key for node_id={claimed_nid}")
        return None
    vouch_b64 = _extract_meta(context, LEARNER_VOUCH_HEADER)
    if verifier.learner_verifier is not None and vouch_b64:
        try:
            proof_bytes = base64.b64decode(str(vouch_b64), validate=True)
        except Exception as exc:
            raise TrunkAuthError("malformed x-mesh-learner-vouch-proof base64") from exc
        try:
            now_ms = None if verifier._clock_ms is None else int(verifier._clock_ms())
            verified = verifier.learner_verifier.verify(
                proof_bytes, participant_id=pid, incarnation=auth_incarnation, now_ms=now_ms,
            )
        except Exception as exc:
            raise TrunkAuthError(f"two-tier learner vouch verification failed: {exc}") from exc
        if bytes(verified.node_pubkey) != pub:
            raise TrunkAuthError("learner vouch pubkey mismatch")
    return None


def precheck_home_rpc(verifier: Any, context: Any, *, rpc: str, run_id: str, holder_id: int,
                      detail: Mapping[str, Any]) -> None:
    """The home's signed header, checked on the stream's first frame."""
    if not isinstance(verifier, RelayTrunkAuthVerifier):
        return
    verifier.verify_home_rpc(context, rpc=rpc, run_id=run_id, holder_id=int(holder_id), detail=detail)
