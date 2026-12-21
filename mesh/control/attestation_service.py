"""Where attestation meets the running services: the validators' signer, the admission coordinator, a relay.

Every entry point here is a no-op (returns at once, changes nothing) when the run object does not seal
``attestation``. The hooks in other modules are one line each and are listed in unpublished engineering notes.

Validators. A learner sends, through the coordinator, (1) a challenge request and (2) its signed envelope.
Each signer answers (1) from its own secret and verifies (2) on its own, remembering the verdict by envelope
digest. When the coordinator later asks it to sign the admission record, the signer signs only if ITS verdict
for the request's ``attestation_digest`` is "verified" and the record's ``attestation_ref`` (class, release,
device, key) is exactly what it derived. So the class in a quorum-signed record is the verdict of a quorum of
independent verifications, not the coordinator's word.

Relays. ``RelayAttestationGate`` keeps, per learner, the head of its continuity chain and the time of its
last verified proof. A session whose proof is overdue is refused (and ended at the next vouch) with a counted,
logged reason; a learner that then presents a valid renewal resumes. A signed revocation statement ends the
sessions of a release or a device at the next vouch.
"""
from __future__ import annotations

import base64
import collections
import hashlib
import logging
import os
import threading
import time
import zlib
from typing import Any, Mapping

from mesh.control import attestation as A
from mesh.control import attestation_backends as B
from mesh.control import attestation_tpm as T
from mesh.control.attestation import AttestationRefused
from mesh.wire import cbor
from mesh.wire.status import DynError, DynStatus as D

log = logging.getLogger("mesh.attestation")

KEY_RELEASE_PREFIX = "admission-attest-release"
KEY_REVOCATION = "admission-attest-revocation"
# The position of one learner's continuity chain (the last proof ANY relay of the run verified), by
# participant: written by the relay that verified the proof, read by a relay that holds no position of
# its own for the learner or is asked for one. A learner that goes to another relay continues its chain.
KEY_CHAIN_PREFIX = "admission-attest-chain"
# ONE PARTICIPANT PER DEVICE. The record of a hardware-class learner names its device (the digest of the
# TPM's endorsement key, or of the Mac's attested key). This row, by device, names the ONE participant the
# device backs now: {"pid", "at_ms"}. The validators' coordinator writes it IN THE SAME STORE TRANSACTION
# that commits the participant's admission record (compare the row as it was read, then put the row beside
# the record, the log entry and the log head): the row and the record appear together or not at all. A
# relay refuses a hardware-class session whose device row names another participant.
# The device is held while the holder's proofs are current: until (the later of the record's commit and
# the last proof any relay verified) + the renewal period + the grace.
KEY_DEVICE_PREFIX = "admission-attest-device"
DEVICE_CLASSES = (A.CLASS_MEASURED_TPM, A.CLASS_ENCLAVE_KEY)


def read_device_row(store: Any, partition: Any, device: bytes) -> tuple[dict[str, Any] | None, Any]:
    """(the device's row or None, the store row for a compare). A row that does not decode is no row."""
    row, _rev = store.get(partition.key(f"{KEY_DEVICE_PREFIX}/{bytes(device).hex()}"))
    if row is None:
        return None, None
    try:
        doc = cbor.decode(bytes(row.value))
        if isinstance(doc, dict) and isinstance(doc.get("pid"), str) and type(doc.get("at_ms")) is int:
            return doc, row
    except Exception:  # noqa: BLE001
        pass
    return None, row
MAX_VERDICTS = 8192
MAX_RELEASE_ROW_BYTES = 1 << 20
# A release that brings the real learner lists tens of thousands of files: its manifest alone is several
# megabytes, more than one store row may hold. Such a release is published IN PARTS: rows
# ``<prefix>/<digest>/part/<nnnn>`` of at most RELEASE_PART_BYTES each, then the head row
# ``<prefix>/<digest>`` = {"parts", "size", "sha256"} written LAST. What is assembled is judged exactly as a
# one-row release is (the manifest's digest, the threshold of sealed release keys over it): the parts carry
# no authority of their own.
RELEASE_PART_BYTES = 1 << 20
MAX_RELEASE_PARTS = 64


def pack_envelope(raw_signed: bytes) -> str:
    """The envelope as it travels in a JSON body: zlib then base64 (a TPM event log compresses well)."""
    z = zlib.compress(bytes(raw_signed), 6)
    if len(z) > A.MAX_ENVELOPE_WIRE_BYTES:
        raise AttestationRefused("attest_too_large", f"{len(z)} compressed bytes")
    return base64.b64encode(z).decode("ascii")


def unpack_envelope(z_b64: Any) -> bytes:
    try:
        z = base64.b64decode(str(z_b64), validate=True)
        if len(z) > A.MAX_ENVELOPE_WIRE_BYTES:
            raise ValueError("wire size")
        d = zlib.decompressobj()
        out = d.decompress(z, A.MAX_ENVELOPE_BYTES + 1)
        if len(out) > A.MAX_ENVELOPE_BYTES or d.unconsumed_tail or not d.eof:
            raise ValueError("decoded size")
        return out
    except Exception as exc:
        raise AttestationRefused("attest_malformed", f"envelope transport: {exc}") from None


# --------------------------------------------------------------------------- releases and revocation in the store

def encode_release_row(manifest_json: bytes, signatures: list[bytes], files: Mapping[str, bytes]) -> bytes:
    """One signed release as an operator publishes it to the control store: the manifest bytes, the detached
    release signatures, and the small files verifiers need (golden measurements, the Mac code identity).
    Nothing in the row is trusted for being in the store: see ``StoreReleases``."""
    return cbor.encode({"v": 1, "manifest": bytes(manifest_json), "sigs": sorted(bytes(s) for s in signatures),
                        "files": {str(k): bytes(v) for k, v in files.items()}})


class StoreReleases(B.ReleaseStore):
    """Signed releases read from the control store (``admission-attest-release/<digest hex>``), with an
    optional directory as well. A row counts only with a threshold of sealed release keys over the manifest
    digest, and each file only when that manifest lists its SHA-256."""

    def __init__(self, run_object: Mapping[str, Any], *, store: Any = None, partition: Any = None,
                 root: Any = None) -> None:
        super().__init__(root, run_object)
        self.store = store
        self.partition = partition
        self._miss_at: dict[bytes, float] = {}

    def get(self, release: bytes) -> dict[str, Any]:
        rel = bytes(release)
        if rel not in self._cache and self.store is not None and self.partition is not None \
                and time.monotonic() - self._miss_at.get(rel, -1e9) > 2.0:
            self._miss_at[rel] = time.monotonic()
            if len(self._miss_at) > 4096:
                self._miss_at.clear()
            try:
                row, _rev = self.store.get(self.partition.key(f"{KEY_RELEASE_PREFIX}/{rel.hex()}"))
            except Exception:
                row = None
            if row is not None and len(row.value) <= MAX_RELEASE_ROW_BYTES:
                raw = self._assemble(rel, bytes(row.value))
                if raw is not None:
                    self._take_row(rel, raw)
        return super().get(rel)

    def _assemble(self, rel: bytes, head: bytes) -> bytes | None:
        """The release row: the head row itself, or, for a release published in parts, the parts in order
        (None when a part is missing or the whole is not what the head names)."""
        try:
            obj = cbor.decode(head)
        except Exception:
            return None
        if not (isinstance(obj, dict) and set(obj) == {"parts", "size", "sha256"}):
            return head
        try:
            n, size, want = int(obj["parts"]), int(obj["size"]), bytes(obj["sha256"])
            if not (1 <= n <= MAX_RELEASE_PARTS and 0 < size <= n * RELEASE_PART_BYTES):
                return None
            out = bytearray()
            for i in range(n):
                part, _rev = self.store.get(self.partition.key(f"{KEY_RELEASE_PREFIX}/{rel.hex()}/part/{i:04d}"))
                if part is None or len(part.value) > RELEASE_PART_BYTES:
                    return None
                out += bytes(part.value)
            if len(out) != size or hashlib.sha256(out).digest() != want:
                return None
            return bytes(out)
        except Exception:
            return None

    def _take_row(self, rel: bytes, raw: bytes) -> None:
        import json
        policy = A.optional(self.ro)
        try:
            obj = cbor.decode(raw)
            manifest = json.loads(obj["manifest"])
            digest = A.release_manifest_digest(manifest)
            if digest != rel:
                return
            A.require_release_signed(policy, A.DOMAIN_RELEASE, digest, obj["sigs"], what="release row")
            entry: dict[str, Any] = {"manifest": manifest, "dir": None, "platform": str(manifest.get("platform", ""))}
            for f in manifest.get("files", []):
                path = str(f.get("path", ""))
                blob = obj["files"].get(path)
                if blob is None or hashlib.sha256(blob).hexdigest() != str(f.get("sha256", "")).lower():
                    continue
                for suffix, key in ((B.GOLDEN_SUFFIX, "golden"), (B.MAC_IDENTITY_SUFFIX, "mac_identity")):
                    if path.endswith(suffix):
                        entry[key] = json.loads(blob)
            self._cache[rel] = entry
        except Exception:
            return


class _RevocationPoller:
    """Reads the revocation statement from the store at most every ``min_interval_s``."""

    def __init__(self, run_object: Mapping[str, Any], store: Any, partition: Any, *, min_interval_s: float) -> None:
        self.view = A.RevocationView(run_object)
        self.store, self.partition = store, partition
        self.min_interval_s = float(min_interval_s)
        self._last = -1e9
        self.read_failures = 0
        self.read_once = False          # has the statement's row ever been read (present or absent)?

    def refresh(self, *, force: bool = False) -> A.RevocationView:
        if self.store is None or self.partition is None:
            return self.view
        now = time.monotonic()
        if not force and now - self._last < self.min_interval_s:
            return self.view
        self._last = now
        try:
            row, _rev = self.store.get(self.partition.key(KEY_REVOCATION))
        except Exception as exc:
            self.read_failures += 1
            if not self.read_once:
                # never read: "nothing is revoked" is not known, and saying so would let a revoked release
                # or device through for as long as the store is away. After one read the last statement
                # stands through a later failure (a revocation, once seen, stays).
                self._last = -1e9
                raise A.AttestationRefused("attest_revocation_unreadable",
                                           f"the revocation statement has never been read here ({type(exc).__name__})",
                                           status=D.RETRY_UNAVAILABLE) from None
            return self.view
        self.read_once = True
        if row is not None:
            self.view.offer(bytes(row.value))
        return self.view


# --------------------------------------------------------------------------- validators' signer

class SignerAttestation:
    """One validator's attestation verifier: its challenge key, its verdicts."""

    def __init__(self, signer: Any) -> None:
        self.ro = signer.ro
        self.policy = A.optional(self.ro)
        self.validator_id = str(signer.validator_id)
        self.key = A.challenge_key(signer._seed)
        self._claim_seed = bytes(signer._seed)      # signs launch claims (sealed learner_protection only)
        self.clock = signer.clock
        self.releases = StoreReleases(self.ro, store=signer.store, partition=signer.partition,
                                      root=getattr(signer, "attestation_release_dir", None))
        _period, _grace, ttl = A.periods(self.policy)
        self.ttl_ms = ttl
        self.revocations = _RevocationPoller(self.ro, signer.store, signer.partition, min_interval_s=2.0)
        self._lock = threading.Lock()
        self._verdicts: "collections.OrderedDict[bytes, dict[str, Any]]" = collections.OrderedDict()
        self.counters: collections.Counter = collections.Counter()

    def challenge(self, req: Mapping[str, Any]) -> dict[str, Any]:
        pid = str(req.get("participant_id", ""))
        kind = str(req.get("kind", ""))
        if kind not in self.policy["classes"]:
            raise AttestationRefused("attest_class_not_admitted", f"this run does not admit class {kind!r}")
        try:
            subject = {str(k): base64.b64decode(str(v), validate=True) for k, v in dict(req.get("subject") or {}).items()}
        except Exception:
            raise AttestationRefused("attest_malformed", "challenge subject") from None
        if len(subject) > 4 or any(len(v) > 4096 for v in subject.values()) or len(pid) != 64:
            raise AttestationRefused("attest_malformed", "challenge request")
        c = A.compute_challenge(self.key, self.ro, verifier=self.validator_id, participant_id=pid,
                                subject=A.subject_digest(kind, subject), bucket=int(self.clock()) // self.ttl_ms)
        out: dict[str, Any] = {"ok": True, "validator_id": self.validator_id, "verifier": self.validator_id}
        if kind == A.CLASS_MEASURED_TPM:
            # The challenge travels INSIDE a credential only the TPM holding this endorsement key can open,
            # and only for an attestation key of exactly this name. Knowing the challenge is the proof that
            # the attestation key lives in that TPM.
            try:
                blob, secret = T.make_credential(subject["ek"], T.name_of(subject["ak"]), c)
            except (KeyError, T.TpmEvidenceError) as exc:
                raise AttestationRefused(getattr(exc, "reason", "attest_malformed"), "challenge subject") from None
            out["credential_b64"] = base64.b64encode(blob).decode("ascii")
            out["secret_b64"] = base64.b64encode(secret).decode("ascii")
        else:
            out["c_b64"] = base64.b64encode(c).decode("ascii")
        self.counters["challenges"] += 1
        return out

    def evidence(self, req: Mapping[str, Any]) -> dict[str, Any]:
        now = int(self.clock())
        try:
            raw = unpack_envelope(req.get("envelope_z_b64"))
            digest = A.envelope_digest(raw)
            res = B.verify_envelope(raw, run_object=self.ro, releases=self.releases, challenge_key=self.key,
                                    verifier=self.validator_id, now_ms=now,
                                    revocations=self.revocations.refresh())
            verdict = {"ok": True, "ref": res["ref"], "participant_id": res["payload"]["participant_id"],
                       "class": res["class"], "at_ms": now}
        except AttestationRefused as exc:
            self.counters[f"refused:{exc.reason}"] += 1
            log.warning("attestation evidence refused by %s: %s", self.validator_id, exc)
            return {"ok": False, "validator_id": self.validator_id, "reason": exc.reason, "error": str(exc)}
        with self._lock:
            self._verdicts[digest] = verdict
            self._verdicts.move_to_end(digest)
            while len(self._verdicts) > MAX_VERDICTS:
                self._verdicts.popitem(last=False)
        self.counters[f"verified:{res['class']}"] += 1
        out = {"ok": True, "validator_id": self.validator_id, "class": res["class"],
               "digest_hex": digest.hex(), "ref_b64": base64.b64encode(res["ref"]).decode("ascii")}
        out.update(self._launch_claim(res))
        return out

    def _launch_claim(self, res: Mapping[str, Any]) -> dict[str, Any]:
        """Sealed learner_protection only, for an envelope whose protection-library commitment this
        validator verified: the LAUNCH CLAIM that library binds before it arms. It names the bundle manifest
        the library must have verified, the participant, the release, and THIS validator's challenge of this
        admission (the claim's nonce: a claim made for another admission does not bind). Signed with the
        validator's sealed key over the claim's bytes."""
        ref = A.decode_ref(res["ref"])
        if bytes(ref["runtime"]) == A.ZERO32:
            return {}
        import json as _json
        from nacl.signing import SigningKey
        from mesh.control import attestation_meshguard as MG
        payload = res["payload"]
        mine = next((bytes(c["c"]) for c in payload["challenges"] if str(c["verifier"]) == self.validator_id), None)
        if mine is None:
            return {}
        manifest = self.releases.get(payload["release"])["manifest"]
        body = _json.dumps({
            "type": "mesh-launch-claim/1", "validator_id": self.validator_id,
            "participant_id": str(payload["participant_id"]), "release": bytes(payload["release"]).hex(),
            "release_commit": str(manifest.get("commit", "")),
            "manifest_digest": MG.bundle_digest_of(manifest, payload["release"]).hex(),
            "nonce": mine.hex(), "runtime": bytes(ref["runtime"]).hex(), "class": str(res["class"]),
        }, sort_keys=True, separators=(",", ":")).encode("utf-8")
        sig = bytes(SigningKey(self._claim_seed).sign(body).signature)
        self.counters["launch_claims"] += 1
        return {"launch_claim_b64": base64.b64encode(body).decode("ascii"),
                "launch_claim_sig_b64": base64.b64encode(sig).decode("ascii")}

    def gate(self, req_doc: Mapping[str, Any], rec_payload: Mapping[str, Any], now_ms: int) -> None:
        """Called before this signer signs an admission record. Raises AttestationRefused by name."""
        digest = req_doc.get("attestation_digest")
        with self._lock:
            verdict = self._verdicts.get(bytes(digest)) if isinstance(digest, bytes) else None
        try:
            if verdict is None:
                if A.CLASS_NONE not in self.policy["classes"]:
                    raise AttestationRefused(
                        "attest_evidence_missing",
                        "this validator holds no verified evidence for the request's attestation_digest "
                        "and the run does not admit class none")
                expected = A.none_ref()
            else:
                if verdict["participant_id"] != str(req_doc["participant_id"]):
                    raise AttestationRefused("attest_binding", "the evidence was verified for another participant")
                if int(now_ms) - int(verdict["at_ms"]) > 2 * self.ttl_ms:
                    raise AttestationRefused("attest_stale", "the evidence was verified too long ago; attest again")
                expected = verdict["ref"]
                self.revocations.refresh().check(A.decode_ref(expected))
            if rec_payload.get("attestation_ref") != expected:
                raise AttestationRefused("attest_ref_mismatch",
                                         "the record's attestation_ref is not this validator's verdict")
        except AttestationRefused as exc:
            self.counters[f"sign_refused:{exc.reason}"] += 1
            raise
        self.counters["sign_allowed"] += 1


def _signer_state(signer: Any) -> SignerAttestation | None:
    if A.optional(signer.ro) is None:
        return None
    st = getattr(signer, "_attestation", None)
    if st is None:
        st = signer._attestation = SignerAttestation(signer)
    return st


def signer_http(signer: Any, path: str, req: Mapping[str, Any]) -> dict[str, Any]:
    """The signer's two attestation endpoints (called by the coordinator over the authenticated signer RPC)."""
    st = _signer_state(signer)
    if st is None:
        raise DynError(D.REFUSED_POLICY, "attestation is not sealed in this run")
    if path == "/attest-challenge":
        return st.challenge(req)
    if path == "/attest-evidence":
        return st.evidence(req)
    raise DynError(D.REFUSED_POLICY, f"unknown attestation path {path!r}")


def signer_gate(signer: Any, req_doc: Mapping[str, Any], rec_payload: Mapping[str, Any], now_ms: int) -> None:
    st = _signer_state(signer)
    if st is not None:
        st.gate(req_doc, rec_payload, now_ms)


def signer_stats(signer: Any) -> dict[str, Any]:
    st = _signer_state(signer)
    return {} if st is None else {"attestation": dict(st.counters)}


# --------------------------------------------------------------------------- admission coordinator

def gave_no_verdict(body: Any) -> bool:
    """True for a validator call that did not JUDGE the evidence: no answer at all (the call failed or was
    late), or the validator's own "not processed" answer (busy, over its rate). The coordinator object is not
    asked: this class serves the production coordinator and the simulator's gateway alike (the chain test
    caught a version of this that asked the production coordinator's method on the simulator's gateway)."""
    if body is None:
        return True
    if not isinstance(body, Mapping) or body.get("ok"):
        return False
    return (str(body.get("status") or "") in ("RETRY_UNAVAILABLE", "RATE_LIMITED")
            or str(body.get("error") or "").startswith(("server busy", "too many request bytes")))


class CoordinatorAttestation:
    def __init__(self, coord: Any) -> None:
        self.coord = coord
        self.policy = A.optional(coord.ro)
        self._lock = threading.Lock()
        self._refs: "collections.OrderedDict[bytes, tuple[bytes, int, str]]" = collections.OrderedDict()
        self.counters: collections.Counter = collections.Counter()
        self.ttl_ms = A.periods(self.policy)[2]
        self.revocations = _RevocationPoller(coord.ro, coord.store, coord.partition, min_interval_s=2.0)

    def challenge(self, req: Mapping[str, Any]) -> dict[str, Any]:
        payload = {"participant_id": req.get("participant_id"), "kind": req.get("kind"), "subject": req.get("subject")}
        results = self.coord._fanout("/attest-challenge", payload, force_all=True)
        out = []
        errors: dict[str, str] = {}
        for url, body, err in results:
            if body and body.get("ok") and str(body.get("validator_id")) in self.coord.vmap:
                out.append({k: body[k] for k in ("verifier", "c_b64", "credential_b64", "secret_b64") if k in body})
            else:
                errors[str(url)] = str((body or {}).get("error") or err or "no answer")[:200]
        if len(out) < int(self.coord.threshold):
            self.counters["challenge_short"] += 1
            return {"ok": False, "status": D.RETRY_UNAVAILABLE.name,
                    "error": f"{len(out)} validators answered the challenge, {self.coord.threshold} needed", "errors": errors}
        return {"ok": True, "challenges": sorted(out, key=lambda c: c["verifier"]), "now_ms": int(self.coord.clock())}

    def evidence(self, req: Mapping[str, Any]) -> dict[str, Any]:
        raw = unpack_envelope(req.get("envelope_z_b64"))
        opened = A.open_envelope(raw, run_object=self.coord.ro)      # junk is refused here, before any fan-out
        digest = A.envelope_digest(raw)
        results = self.coord._fanout("/attest-evidence", {"envelope_z_b64": req.get("envelope_z_b64")}, force_all=True)
        by_ref: dict[bytes, set[str]] = {}
        refusals: dict[str, str] = {}
        claims: dict[str, dict[str, str]] = {}      # sealed learner_protection only: each validator's launch claim
        no_verdict = max(0, len(getattr(self.coord, "validator_urls", ()) or ()) - len(results))   # not back within the wait
        for url, body, err in results:
            vid = str((body or {}).get("validator_id") or "")
            if body and body.get("ok") and vid in self.coord.vmap and body.get("digest_hex") == digest.hex():
                by_ref.setdefault(base64.b64decode(body["ref_b64"]), set()).add(vid)
                if body.get("launch_claim_b64") and body.get("launch_claim_sig_b64"):
                    claims[vid] = {"validator_id": vid, "claim_b64": str(body["launch_claim_b64"]),
                                   "sig_b64": str(body["launch_claim_sig_b64"])}
            else:
                refusals[vid or str(url)] = str((body or {}).get("reason") or (body or {}).get("error") or err or "no answer")[:200]
                if gave_no_verdict(body):
                    no_verdict += 1
        best = max(by_ref.items(), key=lambda kv: len(kv[1]), default=(None, set()))
        if (best[0] is None or len(best[1]) < int(self.coord.threshold)) and \
                no_verdict and len(best[1]) + no_verdict >= int(self.coord.threshold):
            # Validators that could have completed the quorum gave NO verdict (a call that failed or was
            # late, a busy signer): the evidence was not judged. As for the challenge: the learner sends
            # the same envelope again (a challenge is valid for its whole period).
            self.counters["evidence_short"] += 1
            return {"ok": False, "status": D.RETRY_UNAVAILABLE.name, "verified_by": len(best[1]), "errors": refusals,
                    "error": f"{len(best[1])} validators judged the evidence, {self.coord.threshold} needed; "
                             f"{no_verdict} gave no verdict"}
        if best[0] is None or len(best[1]) < int(self.coord.threshold):
            self.counters["evidence_refused"] += 1
            return {"ok": False, "status": D.REFUSED_AUTH.name, "verified_by": len(best[1]), "refusals": refusals,
                    "error": "attestation refused: " + (", ".join(sorted(set(refusals.values()))) or "no quorum of verdicts")}
        with self._lock:
            self._refs[digest] = (best[0], int(self.coord.clock()), str(opened["participant_id"]))
            self._refs.move_to_end(digest)
            while len(self._refs) > MAX_VERDICTS:
                self._refs.popitem(last=False)
        ref = A.decode_ref(best[0])
        self.counters[f"verified:{ref['class']}"] += 1
        return {"ok": True, "attestation_digest_hex": digest.hex(), "class": ref["class"],
                "verified_by": len(best[1]), "refusals": refusals,
                "launch_claims": [claims[v] for v in sorted(best[1]) if v in claims]}

    def record_ref(self, req_doc: Mapping[str, Any], plan: dict[str, Any] | None = None) -> bytes:
        digest = req_doc.get("attestation_digest")
        with self._lock:
            held = self._refs.get(bytes(digest)) if isinstance(digest, bytes) else None
        if held is not None:
            # Refuse here, for this one request, what every signer would refuse for the whole batch it is
            # in: another participant's evidence, a verdict older than one challenge period (the signers
            # allow two), a revoked release.
            if held[2] != str(req_doc["participant_id"]):
                raise AttestationRefused("attest_binding", "the evidence was verified for another participant")
            if int(self.coord.clock()) - held[1] > self.ttl_ms:
                raise AttestationRefused("attest_stale", "the evidence was verified too long ago; attest again")
            ref = A.decode_ref(held[0])
            self.revocations.refresh().check(ref)
            if plan is None:
                # a caller with no commit transaction of its own (the simulator's one-step service)
                self._claim_device(ref, str(req_doc["participant_id"]))
            else:
                self._plan_device(ref, str(req_doc["participant_id"]), plan)
            return held[0]
        if A.CLASS_NONE in self.policy["classes"]:
            return A.none_ref()
        raise AttestationRefused("attest_evidence_missing",
                                 "no verified evidence for the request's attestation_digest: send the "
                                 "envelope to /attest-evidence first; this run does not admit class none")


def _device_key(device: bytes) -> str:
    """The device row's name inside the run's partition."""
    return f"{KEY_DEVICE_PREFIX}/{bytes(device).hex()}"


def _coordinator_read_device(self: CoordinatorAttestation, device: bytes, pid: str, now: int) -> Any:
    """The device's store row (None: no row) once it is known that ``pid`` may take the device now. Refuses
    by name: ``attest_device_in_use`` while the device backs another participant whose proofs are current."""
    store, part = self.coord.store, self.coord.partition
    period_ms, grace_ms, _ttl = A.periods(self.policy)
    held, row = read_device_row(store, part, device)
    if held is not None and held["pid"] != pid:
        last = int(held["at_ms"])
        try:
            prow, _rev = store.get(part.key(f"{KEY_CHAIN_PREFIX}/{held['pid']}"))
            if prow is not None:
                last = max(last, int(cbor.decode(bytes(prow.value)).get("verified_ms", 0)))
        except Exception:  # noqa: BLE001
            # the holder's last proof cannot be read: the device is not given away on a guess
            raise AttestationRefused("attest_device_in_use", "the device's holder cannot be checked now",
                                     status=D.RETRY_UNAVAILABLE) from None
        if now <= last + period_ms + grace_ms:
            self.counters["device_in_use"] += 1
            raise AttestationRefused(
                "attest_device_in_use",
                f"device {device.hex()[:16]} backs participant {held['pid'][:16]} (last proof {now - last} ms ago): "
                "one device, one participant")
    return row


def _coordinator_device_of(self: CoordinatorAttestation, ref: Mapping[str, Any]) -> bytes | None:
    """The device a hardware-class record must hold, or None for a class that names no device."""
    if ref["class"] not in DEVICE_CLASSES:
        return None
    device = bytes(ref["device"])
    if device == A.ZERO32 or self.coord.store is None or self.coord.partition is None:
        raise AttestationRefused("attest_device_unclaimable",
                                 "a hardware-class record needs a device identity and the run's store to claim it in")
    return device


def _coordinator_claim_device(self: CoordinatorAttestation, ref: Mapping[str, Any], pid: str) -> None:
    """Claim the device of a hardware-class record for ``pid`` by a transaction on the row alone, BEFORE
    the record is committed. Only for a caller that has no commit transaction to put the row in (the
    simulator's one-step service); the validators' coordinator uses ``_plan_device`` and ``commit_guard``.
    A claim taken this way whose record is never committed lapses after renewal_period_ms +
    renewal_grace_ms. Refuses by name: ``attest_device_in_use``."""
    device = self._device_of(ref)
    if device is None:
        return
    from mesh.control.client import Cmp, Put
    key = self.coord.partition.key(_device_key(device))
    for _ in range(4):
        now = int(self.coord.clock())
        row = self._read_device(device, pid, now)
        cmp = Cmp(key, "VERSION", "EQUAL", 0) if row is None else Cmp(key, "MOD", "EQUAL", int(row.mod_revision))
        res = self.coord.store.txn([cmp], [Put(key, cbor.encode({"v": 1, "pid": pid, "at_ms": now}))])
        if getattr(res, "succeeded", False):
            self.counters["device_claimed"] += 1
            return
    raise AttestationRefused("attest_device_in_use", "the device's row kept changing: try again", status=D.RETRY_UNAVAILABLE)


def _coordinator_plan_device(self: CoordinatorAttestation, ref: Mapping[str, Any], pid: str, plan: dict[str, Any]) -> None:
    """Check that ``pid`` may take its record's device now and note, in the commit's ``plan``, the row as it
    was read. NOTHING is written here: ``commit_guard`` turns the note into a compare and a put inside the
    record's own commit transaction. Two participants of one device in one commit: the second is refused.

    What stays between this check and the commit: whether the row's holder is still proving is judged
    HERE (its last proof is another row, written by the relays, and is not compared in the commit). A
    holder found lapsed here that proves again before the commit loses the device at the commit and is
    refused ``attest_device_moved`` at its next check at a relay, at most a quarter of the sealed
    ``renewal_period_ms`` later. A row written by anything other than a commit of the admission log after
    this check makes the commit's compare fail: ``attest_device_in_use``, nothing written."""
    device = self._device_of(ref)
    if device is None:
        return
    devices = plan.setdefault("devices", {})
    other = devices.get(device)
    if other is not None and other["pid"] != pid:
        self.counters["device_in_use"] += 1
        raise AttestationRefused(
            "attest_device_in_use",
            f"device {device.hex()[:16]} backs participant {other['pid'][:16]} in this same commit: one device, one participant")
    row = self._read_device(device, pid, int(self.coord.clock()))
    devices[device] = {"pid": pid, "mod": None if row is None else int(row.mod_revision)}


def _coordinator_recheck_plan(self: CoordinatorAttestation, plan: Mapping[str, Any], pids: Any) -> dict[str, AttestationRefused]:
    """After the coordinator has read the log again (another writer's commit was rolled forward under this
    one): read the planned devices again. {participant: refusal} for those whose device was taken."""
    want = {str(p) for p in pids}
    refused: dict[str, AttestationRefused] = {}
    for device, note in (plan.get("devices") or {}).items():
        if note["pid"] not in want:
            continue
        try:
            row = self._read_device(device, note["pid"], int(self.coord.clock()))
            note["mod"] = None if row is None else int(row.mod_revision)
        except AttestationRefused as exc:
            refused[note["pid"]] = exc
    return refused


def _guard_kwargs(self: CoordinatorAttestation, notes: list[tuple[bytes, str, int | None]]) -> dict[str, Any]:
    """Keyword arguments for the reader's atomic commit: per device, the row unchanged since it was read
    (or still absent) and the row's new content. The holder's time starts here, at the commit."""
    if not notes:
        return {}
    now = int(self.coord.clock())
    expect = [(_device_key(dev), "VERSION", 0) if mod is None else (_device_key(dev), "MOD", int(mod))
              for dev, _pid, mod in notes]
    puts = [(_device_key(dev), cbor.encode({"v": 1, "pid": pid, "at_ms": now})) for dev, pid, _mod in notes]

    def refused() -> AttestationRefused:
        self.counters["device_moved_under_commit"] += 1
        return AttestationRefused("attest_device_in_use", "the device's row changed under this commit: try again",
                                  status=D.RETRY_UNAVAILABLE)

    self.counters["device_commit_guards"] += len(notes)
    return {"also_expect": expect, "also_put": puts, "also_refused": refused}


def _coordinator_commit_guard(self: CoordinatorAttestation, plan: Mapping[str, Any], pids: Any) -> dict[str, Any]:
    want = {str(p) for p in pids}
    return self._guard_kwargs([(dev, note["pid"], note["mod"]) for dev, note in (plan.get("devices") or {}).items()
                               if note["pid"] in want])


def _coordinator_recovery_guard(self: CoordinatorAttestation, puts: Any) -> dict[str, Any]:
    """For a commit that a quorum signed and that is being rolled forward (its coordinator stopped before
    the store took it): the device rows of the hardware-class records among ``puts`` (suffix, bytes), so
    that they are written with the records. The quorum decided this commit when the device was free for
    the participant, and no other commit of the log has been made since: the row is taken as it is now."""
    notes: list[tuple[bytes, str, int | None]] = []
    seen: set[bytes] = set()
    from mesh.control import open_admission as OA
    prefix = OA.PREFIX_ADMIT + "/"
    for suffix, raw in puts:
        if not str(suffix).startswith(prefix):
            continue
        try:
            rec = cbor.decode(bytes(raw))["payload"]
            ref = A.decode_ref(bytes(rec["attestation_ref"]))
            pid = str(rec["participant_id"])
        except Exception:  # noqa: BLE001
            continue                      # not a record with a verdict in it: it names no device
        if ref["class"] not in DEVICE_CLASSES or bytes(ref["device"]) == A.ZERO32 or bytes(ref["device"]) in seen:
            continue
        device = bytes(ref["device"])
        seen.add(device)
        _held, row = read_device_row(self.coord.store, self.coord.partition, device)
        notes.append((device, pid, None if row is None else int(row.mod_revision)))
    return self._guard_kwargs(notes)


CoordinatorAttestation._device_of = _coordinator_device_of
CoordinatorAttestation._read_device = _coordinator_read_device
CoordinatorAttestation._claim_device = _coordinator_claim_device
CoordinatorAttestation._plan_device = _coordinator_plan_device
CoordinatorAttestation._recheck_plan = _coordinator_recheck_plan
CoordinatorAttestation._guard_kwargs = _guard_kwargs
CoordinatorAttestation._commit_guard = _coordinator_commit_guard
CoordinatorAttestation._recovery_guard = _coordinator_recovery_guard


def _coord_state(coord: Any) -> CoordinatorAttestation | None:
    if A.optional(coord.ro) is None:
        return None
    st = getattr(coord, "_attestation", None)
    if st is None:
        st = coord._attestation = CoordinatorAttestation(coord)
    return st


def coordinator_http(coord: Any, path: str, req: Mapping[str, Any]) -> dict[str, Any]:
    st = _coord_state(coord)
    if st is None:
        raise DynError(D.REFUSED_POLICY, "attestation is not sealed in this run")
    if path == "/attest-challenge":
        return st.challenge(req)
    if path == "/attest-evidence":
        return st.evidence(req)
    raise DynError(D.REFUSED_POLICY, f"unknown attestation path {path!r}")


def record_ref(coord: Any, req_doc: Mapping[str, Any], plan: dict[str, Any] | None = None) -> bytes | None:
    """The ``attestation_ref`` of the record the coordinator proposes. Not sealed: what it was before.
    ``plan`` is the caller's note for ONE commit (an empty dict it keeps until that commit): the device of
    a hardware-class record is then checked here and written by ``commit_guard`` inside the commit."""
    st = _coord_state(coord)
    if st is None:
        return req_doc.get("attestation_ref")
    return st.record_ref(req_doc, plan)


def recheck_plan(coord: Any, plan: Mapping[str, Any], pids: Any) -> dict[str, AttestationRefused]:
    """{participant: refusal} for the planned records whose device was taken since ``record_ref`` read it.
    Not sealed: empty, nothing is read."""
    st = _coord_state(coord)
    return {} if st is None else st._recheck_plan(plan, pids)


def commit_guard(coord: Any, plan: Mapping[str, Any], pids: Any) -> dict[str, Any]:
    """Keyword arguments that put the device rows of the records of ``pids`` into the commit transaction
    (``OpenAdmissionStoreReader.put_many_atomic``). Not sealed, or no hardware-class record: empty."""
    st = _coord_state(coord)
    return {} if st is None else st._commit_guard(plan, pids)


def recovery_guard(coord: Any, puts: Any) -> dict[str, Any]:
    """The same for a quorum-signed commit that is rolled forward. Not sealed: empty, nothing is read."""
    st = _coord_state(coord)
    return {} if st is None else st._recovery_guard(puts)


# --------------------------------------------------------------------------- relay

class _Chain:
    __slots__ = ("head", "counter", "verified_ms", "open_mark_ms", "ref", "ref_raw", "tpm_clock",
                 "seen_ms", "ended", "runtime_epoch", "device_checked_ms")

    def __init__(self, ref_raw: bytes, ref: dict[str, Any], head: bytes, verified_ms: int) -> None:
        self.ref_raw, self.ref = ref_raw, ref
        self.head, self.counter = head, 0
        self.verified_ms = verified_ms
        self.open_mark_ms = 0
        self.tpm_clock = None
        self.seen_ms = 0
        self.ended = False
        self.runtime_epoch = -1
        self.device_checked_ms = 0


class RelayAttestationGate:
    """A relay's view of its learners' attestation: who is due, who is overdue, who is revoked.

    ``deadline(pid)`` = (the first session open not yet followed by a proof, if there is one, else the last
    verified proof + the renewal period) + grace. Past it the session is refused (``attestation_overdue``)
    and ended at the next vouch; a valid renewal presented with any later heartbeat resumes it. The
    admission itself is the first proof: its time is the record's ``admitted_at_ms``.
    """

    def __init__(self, *, run_object: Mapping[str, Any], relay_peer_id: bytes, store: Any, partition: Any,
                 clock: Any, release_dir: Any = None) -> None:
        self.ro = run_object
        self.policy = A.optional(run_object)
        self.verifier = "relay:" + bytes(relay_peer_id).hex()[:32]
        self.key = A.challenge_key(os.urandom(32))
        self.clock = clock
        self.period_ms, self.grace_ms, self.ttl_ms = A.periods(self.policy)
        self.releases = StoreReleases(run_object, store=store, partition=partition, root=release_dir)
        self.revocations = _RevocationPoller(run_object, store, partition,
                                             min_interval_s=max(0.5, min(5.0, self.period_ms / 4000.0)))
        self._lock = threading.Lock()
        self._chains: "collections.OrderedDict[str, _Chain]" = collections.OrderedDict()
        self._offers: dict[str, bytes] = {}
        self.counters: collections.Counter = collections.Counter()
        self._stats_logged = 0.0
        self.stats_interval_s = max(2.0, min(30.0, self.period_ms / 2000.0))
        self.store, self.partition = store, partition

    # ---- helpers
    def _count(self, name: str, pid: str, detail: str = "") -> None:
        self.counters[name] += 1
        log.warning("attestation relay %s participant=%s %s", name, pid[:16], detail)

    def _chain_for(self, pid: str, admit: Mapping[str, Any]) -> _Chain:
        ref_raw = admit.get("attestation_ref") or b""
        ch = self._chains.get(pid)
        if ch is None or ch.ref_raw != ref_raw:
            head = bytes(admit.get("attestation_digest") or A.ZERO32)
            ch = _Chain(ref_raw, A.decode_ref(ref_raw), head, int(admit["admitted_at_ms"]))
            self._chains[pid] = ch
            while len(self._chains) > 65536:
                self._chains.popitem(last=False)
            self._adopt_position(pid, ch)       # a relay new to this learner starts where the run's chain is
        return ch

    # ---- the chain's position is the run's, not one relay's
    def _position_key(self, pid: str) -> str:
        return self.partition.key(f"{KEY_CHAIN_PREFIX}/{pid}")

    def _read_position(self, pid: str) -> dict[str, Any] | None:
        if self.store is None or self.partition is None:
            return None
        try:
            row, _rev = self.store.get(self._position_key(pid))
            if row is None:
                return None
            pos = cbor.decode(bytes(row.value))
            if not (isinstance(pos, dict) and type(pos.get("counter")) is int and isinstance(pos.get("head"), bytes)
                    and isinstance(pos.get("ref"), bytes) and type(pos.get("verified_ms")) is int
                    and type(pos.get("runtime_epoch")) is int):
                return None
            return pos
        except Exception:  # noqa: BLE001
            self.counters["chain_position_read_failed"] += 1
            return None

    def _adopt_position(self, pid: str, ch: _Chain) -> None:
        """Move this relay's chain to the position the run holds when that is further on (the learner proved
        to another relay, or this relay lost its memory). Only a position of the SAME admission record."""
        if ch.ref["class"] == A.CLASS_NONE:
            return
        pos = self._read_position(pid)
        if pos is None or pos["ref"] != hashlib.sha256(ch.ref_raw).digest() or pos["counter"] <= ch.counter:
            return
        ch.head, ch.counter = bytes(pos["head"]), int(pos["counter"])
        ch.verified_ms = max(ch.verified_ms, int(pos["verified_ms"]))
        ch.runtime_epoch = max(ch.runtime_epoch, int(pos["runtime_epoch"]))
        ch.open_mark_ms = 0

    def _check_device(self, pid: str, ch: _Chain, now: int, *, force: bool = False) -> None:
        """A hardware-class session is its device's ONE participant (KEY_DEVICE_PREFIX): refused by name when
        the device's row names another (``attest_device_moved``) or nobody (``attest_device_unclaimed``).
        Read at a session's open here, with every proof, and otherwise at most every quarter period."""
        if ch.ref["class"] not in DEVICE_CLASSES or self.store is None or self.partition is None:
            return
        if not force and now - ch.device_checked_ms < max(1000, self.period_ms // 4):
            return
        try:
            held, _row = read_device_row(self.store, self.partition, bytes(ch.ref["device"]))
        except Exception:  # noqa: BLE001
            self.counters["device_row_read_failed"] += 1
            if ch.device_checked_ms:
                return                  # checked before: the last answer stands through a store failure
            raise AttestationRefused("attest_device_unclaimed", "the device's row cannot be read",
                                     status=D.RETRY_UNAVAILABLE) from None
        if held is None:
            raise AttestationRefused("attest_device_unclaimed", "no participant holds this record's device")
        if held["pid"] != pid:
            raise AttestationRefused("attest_device_moved",
                                     f"the device now backs participant {held['pid'][:16]}: one device, one participant")
        ch.device_checked_ms = now

    def _write_position(self, pid: str, ch: _Chain) -> None:
        if self.store is None or self.partition is None:
            return
        try:
            from mesh.control.client import Put
            self.store.txn([], [Put(self._position_key(pid), cbor.encode({
                "v": 1, "ref": hashlib.sha256(ch.ref_raw).digest(), "counter": int(ch.counter), "head": bytes(ch.head),
                "verified_ms": int(ch.verified_ms), "runtime_epoch": int(ch.runtime_epoch), "relay": self.verifier}))])
        except Exception as exc:  # noqa: BLE001
            # the proof stands at this relay; another relay will ask the learner for a link it cannot take
            # until this is written (it refuses, it does not let anything through)
            self._count("chain_position_write_failed", pid, str(exc))

    def challenge(self, pid: str, subject: bytes, guard_commitment: Any = None) -> dict[str, Any]:
        """What a learner needs for its next proof to this relay: the challenge, and the position of the
        chain between the two (absent while this relay has verified nothing of the learner: the position is
        then the admission, counter 0). ``guard_commitment`` (sealed learner_protection only): the request
        of a protection library for its release's secret; the answer carries ``guard_secret`` (wrapped to
        the commitment's key) or ``guard_secret_refused`` (the name of the reason)."""
        out: dict[str, Any] = {"v": 1, "verifier": self.verifier, "c": self.challenge_for(pid, subject),
                               "now_ms": int(self.clock())}
        with self._lock:
            ch = self._chains.get(pid)
            ref = None if ch is None else dict(ch.ref)
            if ch is not None:
                self._adopt_position(pid, ch)
                out.update(counter=int(ch.counter), head=bytes(ch.head))
            else:
                pos = self._read_position(pid)      # no session here yet: the run's position, if it holds one
                if pos is not None:
                    out.update(counter=int(pos["counter"]), head=bytes(pos["head"]))
        if guard_commitment is not None:
            # outside the gate's lock: this reads the revocation row and a file and does a key agreement
            try:
                out["guard_secret"] = self._release_guard_secret(pid, ref, guard_commitment)
                with self._lock:
                    self.counters[f"guard_secret_released:{ref['class']}"] += 1
            except AttestationRefused as exc:
                out["guard_secret_refused"] = exc.reason
                with self._lock:
                    self._count(f"guard_secret_refused:{exc.reason}", pid, str(exc))
        return out

    def _release_guard_secret(self, pid: str, ref: "Mapping[str, Any] | None", commitment: Any) -> bytes:
        """The release's library secret, wrapped to the key inside ``commitment``, for a session this relay
        holds: its committed admission record names this very commitment, its attestation class is one the
        sealed ``learner_protection.secret_classes`` allows, and neither its release nor its device is
        revoked. Everything else is refused by name; the secret is never sent in the clear."""
        from mesh.control import attestation_meshguard as MG
        from mesh.control import learner_protection as LP
        if LP.optional(self.ro) is None:
            raise AttestationRefused("guard_not_sealed", "this run does not seal learner_protection")
        if ref is None:
            raise AttestationRefused("guard_no_session", "this relay holds no admitted session of the participant yet")
        if not (isinstance(commitment, bytes) and len(commitment) == 194):
            raise AttestationRefused("guard_commitment_format")
        if bytes(ref["runtime"]) == A.ZERO32 or MG.session_digest(commitment) != bytes(ref["runtime"]):
            raise AttestationRefused("guard_session_changed",
                                     "the commitment is not the one the validators recorded at this admission")
        if not LP.secret_may_be_released(self.ro, ref["class"]):
            raise AttestationRefused("guard_secret_class_not_allowed",
                                     f"attestation class {ref['class']!r} is not in the sealed secret_classes")
        self.revocations.refresh().check(ref)
        return MG.wrap_release_secret(self.releases, bytes(ref["release"]), commitment)

    def challenge_for(self, pid: str, subject: bytes) -> bytes:
        return A.compute_challenge(self.key, self.ro, verifier=self.verifier, participant_id=pid, subject=subject,
                                   bucket=int(self.clock()) // self.ttl_ms)

    def offer(self, pid: str, raw: Any) -> None:
        """A renewal envelope that came with a heartbeat; verified when the heartbeat is."""
        if isinstance(raw, (bytes, bytearray)) and 0 < len(raw) <= A.MAX_ENVELOPE_BYTES:
            with self._lock:
                if len(self._offers) < 4096:
                    self._offers[pid] = bytes(raw)

    def _deadline(self, ch: _Chain) -> int:
        # A proof is due one period after the last verified one (verified by ANY relay of the run: the
        # position is shared). A session opened at a relay that holds no proof of its own must be followed
        # by a proof within the grace, when that is SOONER: an open never moves the deadline later. (It
        # once did: a learner already overdue got a fresh grace from every relay it had not used yet,
        # without one proof.) An overdue learner is refused until its heartbeat carries a proof.
        deadline = ch.verified_ms + self.period_ms + self.grace_ms
        return min(deadline, ch.open_mark_ms + self.grace_ms) if ch.open_mark_ms else deadline

    def _renew(self, pid: str, ch: _Chain, raw: bytes, now: int) -> None:
        res = B.verify_envelope(raw, run_object=self.ro, releases=self.releases, challenge_key=self.key,
                                verifier=self.verifier, now_ms=now, revocations=self.revocations.view, ref=ch.ref,
                                runtime_epoch=ch.runtime_epoch)
        p = res["payload"]
        if p["participant_id"] != pid:
            raise AttestationRefused("attest_binding", "the renewal is another participant's")
        # The chain is between the learner and THIS relay: a renewal extends the last proof this relay
        # verified (the admission, for a relay that has verified none), nothing else. The relay states that
        # position with every challenge, so a learner that renewed elsewhere in between, or returns to a
        # relay that restarted, builds the right link; nothing is taken on the learner's word.
        if p["counter"] <= ch.counter:
            raise AttestationRefused("attest_replay", f"counter {p['counter']} is not after {ch.counter} (a replayed proof)")
        if p["counter"] != ch.counter + 1 or p["prev"] != ch.head:
            raise AttestationRefused("attest_chain",
                                     f"the renewal (counter {p['counter']}) does not extend the last proof this relay "
                                     f"verified (counter {ch.counter})")
        ch.head, ch.counter = res["digest"], int(p["counter"])
        ch.verified_ms, ch.open_mark_ms = now, 0
        ch.runtime_epoch = int(res["runtime_epoch"])
        self._write_position(pid, ch)

    # ---- the three calls the relay makes
    def on_heartbeat(self, pid: str, incarnation: int, admit: Mapping[str, Any], now: int, *, opening: bool) -> None:
        """Called once the heartbeat and the admission record are verified, before a session is opened or
        renewed. Raises to refuse; returns to allow."""
        with self._lock:
            raw = self._offers.pop(pid, None)
            try:
                known = self._chains.get(pid)
                ch = self._chain_for(pid, admit)
                # this relay holds no proof of its own for the learner yet (a new session, or the relay lost
                # its state): whatever the heartbeat is called, the grace to prove starts here
                opening = opening or ch is not known
                if ch.ref["class"] not in self.policy["classes"]:
                    raise AttestationRefused("attest_class_not_admitted",
                                             f"the record's class {ch.ref['class']!r} is not admitted by this run")
                self.revocations.refresh().check(ch.ref)
                if ch.ref["class"] == A.CLASS_NONE:
                    ch.seen_ms, ch.ended = now, False      # nothing to renew; still a live session of its class
                    return
                self._check_device(pid, ch, now, force=opening or raw is not None)
                if raw is not None or now > ch.verified_ms + self.period_ms:
                    # a proof is offered or due here: first see whether the learner proved to another relay
                    # since (one store read, only at these moments)
                    self._adopt_position(pid, ch)
                if raw is not None:
                    try:
                        self._renew(pid, ch, raw, now)
                        self.counters[f"renewed:{ch.ref['class']}"] += 1
                    except AttestationRefused as exc:
                        # a bad renewal does not end a session that is not yet overdue: it is counted and
                        # the learner has until its deadline to present a good one
                        self._count(f"renewal_refused:{exc.reason}", pid, str(exc))
                if opening and not ch.open_mark_ms and now - ch.verified_ms > self.grace_ms:
                    ch.open_mark_ms = now
                if now > self._deadline(ch):
                    raise AttestationRefused("attestation_overdue",
                                             f"last proof {now - ch.verified_ms} ms ago, renewal period {self.period_ms} ms",
                                             status=D.REFUSED_DEADLINE)
                ch.seen_ms, ch.ended = now, False
            except AttestationRefused as exc:
                self._count(f"session_refused:{exc.reason}", pid, str(exc))
                raise
            finally:
                self._maybe_log_stats()

    def evicts(self, leaf: Mapping[str, Any], admit_raw: bytes | None) -> bool:
        """At each vouch: must this live session end now (revoked release or device; proof overdue)?"""
        pid = str(leaf["participant_id"])
        with self._lock:
            ch = self._chains.get(pid)
            if ch is None:
                # A live session this relay holds no attestation state for (every session passes
                # ``on_heartbeat`` first, so the state was lost). Not checking it for ever would be the
                # silent failure: the session ends by name; the learner's next heartbeat opens it again and
                # its proof is due within the grace.
                self._count("session_ended:attest_state_missing", pid)
                self._maybe_log_stats(force=True)
                return True
            reason = None
            try:
                self.revocations.refresh().check(ch.ref)
                self._check_device(pid, ch, int(self.clock()))
            except AttestationRefused as exc:
                reason = exc.reason
            if reason is None and ch.ref["class"] != A.CLASS_NONE and int(self.clock()) > self._deadline(ch):
                self._adopt_position(pid, ch)       # proved to another relay since? then it is not overdue
                if int(self.clock()) > self._deadline(ch):
                    reason = "attestation_overdue"
            if reason is None:
                self._maybe_log_stats()
                return False
            ch.ended = True
            self._count(f"session_ended:{reason}", pid)
            self._maybe_log_stats(force=True)
            return True

    def reply_fields(self, pid: str) -> dict[str, Any]:
        with self._lock:
            ch = self._chains.get(pid)
            if ch is None or ch.ref["class"] == A.CLASS_NONE:
                return {}
            deadline = self._deadline(ch)
            return {"attest": {"verifier": self.verifier, "due_ms": deadline - self.grace_ms,
                               "deadline_ms": deadline, "counter": ch.counter, "head": ch.head,
                               "period_ms": self.period_ms}}

    def _stats_locked(self) -> dict[str, Any]:
        now = int(self.clock())
        comp: collections.Counter = collections.Counter()
        for ch in self._chains.values():
            # a session is counted while its last accepted heartbeat is under a minute old (the longest
            # session lease a run can seal) and the gate has not ended it
            if not ch.ended and now - ch.seen_ms <= 60_000:
                comp[f"{ch.ref['class']}|{bytes(ch.ref['release']).hex()[:16]}"] += 1
        return {"relay": self.verifier, "t_ms": now, "counters": dict(self.counters), "sessions": dict(comp),
                "revocation_epoch": self.revocations.view.epoch,
                "revocation_read_failures": self.revocations.read_failures}

    def _maybe_log_stats(self, *, force: bool = False) -> None:
        """One ``ATTEST_RELAY_STATS {json}`` line in the relay's log at most every ``stats_interval_s`` (and at
        once when a session is ended): what the status tooling and the health watcher read."""
        now = time.monotonic()
        if not force and now - self._stats_logged < self.stats_interval_s:
            return
        self._stats_logged = now
        import json as _json
        log.warning("ATTEST_RELAY_STATS %s", _json.dumps(self._stats_locked(), sort_keys=True))

    def stats(self) -> dict[str, Any]:
        """Counters by reason, and the live sessions by class and release."""
        with self._lock:
            return self._stats_locked()


def relay_gate_of(pub: Any) -> RelayAttestationGate | None:
    """The gate of a relay's vouch publisher (``mesh.control.learner_tier.RelayVouchPublisher``)."""
    if A.optional(pub.ro) is None:
        return None
    gate = getattr(pub, "_attestation_gate", None)
    if gate is None:
        gate = pub._attestation_gate = RelayAttestationGate(
            run_object=pub.ro, relay_peer_id=pub.relay_peer_id, store=pub.store,
            partition=pub.admission_store.partition, clock=pub.clock,
            release_dir=getattr(pub, "attestation_release_dir", None))
    return gate


def relay_on_heartbeat(pub: Any, pid: str, incarnation: int, admit: Mapping[str, Any], now: int, nonce: bytes) -> None:
    gate = relay_gate_of(pub)
    if gate is None:
        return
    held = pub.table.get(pid)
    opening = not (held is not None and int(held.leaf["incarnation"]) == int(incarnation)
                   and bytes(held.leaf["session_nonce"]) == bytes(nonce))
    gate.on_heartbeat(pid, incarnation, admit, now, opening=opening)


def relay_evicts(pub: Any, entry: Any) -> bool:
    gate = relay_gate_of(pub)
    return gate is not None and gate.evicts(entry.leaf, None)


def relay_offer(pub: Any, pid: str, body: Mapping[str, Any]) -> None:
    gate = relay_gate_of(pub) if pub is not None else None
    if gate is not None:
        gate.offer(pid, body.get("attestation"))


def relay_reply(pub: Any, pid: str) -> dict[str, Any]:
    gate = relay_gate_of(pub) if pub is not None else None
    return {} if gate is None else gate.reply_fields(pid)


def relay_challenge(pub: Any, pid: str, body: Mapping[str, Any]) -> dict[str, Any]:
    """Answer to a learner's ``{"kind": "attest_challenge", "subject": bytes}``: this relay's challenge."""
    gate = relay_gate_of(pub) if pub is not None else None
    if gate is None:
        raise DynError(D.REFUSED_POLICY, "attestation is not sealed in this run")
    subject = body.get("subject")
    if not (isinstance(subject, bytes) and len(subject) == 32):
        raise DynError(D.RECORD_REJECTED, "attest_challenge subject must be a 32-byte subject digest")
    gate.counters["challenges"] += 1
    return gate.challenge(pid, subject, body.get("guard_commitment"))
