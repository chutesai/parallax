"""Per-class verification backends of the attestation verifier, and the store of signed releases.

A backend answers three questions about a platform evidence blob:
  subject(evidence)                -> the keys the evidence is made with (what a challenge is issued for)
  verify_admission(evidence, ctx)  -> (device digest, key digest), or AttestationRefused BY NAME
  verify_renewal(evidence, ctx)    -> None, or AttestationRefused BY NAME (the key is pinned by the record)

Backends are looked up by class name in ``BACKENDS``; a platform lane replaces or adds one by assigning to
that table (the Mac package lane ships its own verifier for ``enclave-key``).
"""
from __future__ import annotations

import base64
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

from mesh.control import attestation as A
from mesh.control import attestation_tpm as T
from mesh.control.attestation import AttestationRefused
from mesh.wire import cbor, ed25519

SPARK_EVIDENCE_FORMAT = "mesh-spark-evidence-v1"
SPARK_GOLDEN_FORMAT = "mesh-spark-golden-v1"
# The Spark image's data latch (ops/release/spark-image/rootfs/usr/lib/mesh/mesh_tpm.py: LATCH_PCR, LATCH_EVENT)
DATA_LATCH_PCR = 15
DATA_LATCH_EVENT = b"mesh-data-latch"
MAC_EVIDENCE_FORMAT = "mesh-mac-evidence-v1"
GOLDEN_SUFFIX = "GOLDEN_MEASUREMENTS.json"
MAC_IDENTITY_SUFFIX = "CODE_IDENTITY.json"


# --------------------------------------------------------------------------- signed releases on disk

def _read_sig(path: Path) -> bytes | None:
    raw = path.read_bytes()
    if len(raw) == 64:
        return raw
    txt = raw.strip()
    try:
        if len(txt) == 128:
            return bytes.fromhex(txt.decode("ascii"))
        out = base64.b64decode(txt, validate=True)
        return out if len(out) == 64 else None
    except Exception:
        return None


class ReleaseStore:
    """Releases a verifier knows, read from a directory an operator fills from the release pipeline:

        <root>/<any name>/RELEASE_MANIFEST.json
        <root>/<any name>/RELEASE_MANIFEST.sig.d/*.sig        detached Ed25519, k of the sealed release keys
        <root>/<any name>/<path listed in the manifest>       e.g. spark/GOLDEN_MEASUREMENTS.json

    The directory is NOT trusted: a manifest counts only with a threshold of sealed release keys over its
    digest, and a golden-measurements or code-identity file counts only when the signed manifest lists its
    SHA-256. So "the golden measurements are signed with the release keys" through the manifest.
    """

    def __init__(self, root: str | Path | None, run_object: Mapping[str, Any]) -> None:
        self.root = Path(root) if root else None
        self.ro = run_object
        self._cache: dict[bytes, dict[str, Any]] = {}
        self._seen: dict[str, float] = {}

    def _scan(self) -> None:
        policy = A.optional(self.ro)
        if self.root is None or policy is None or not self.root.is_dir():
            return
        for d in sorted(self.root.iterdir()):
            mf = d / "RELEASE_MANIFEST.json"
            try:
                mtime = mf.stat().st_mtime
            except OSError:
                continue
            if self._seen.get(str(d)) == mtime:
                continue
            self._seen[str(d)] = mtime
            try:
                manifest = json.loads(mf.read_bytes())
                digest = A.release_manifest_digest(manifest)
                sig_dir = d / "RELEASE_MANIFEST.sig.d"
                sigs = [s for s in (_read_sig(p) for p in sorted(sig_dir.glob("*.sig"))) if s is not None]
                A.require_release_signed(policy, A.DOMAIN_RELEASE, digest, sigs, what=f"release {d.name}")
            except Exception:
                continue
            entry: dict[str, Any] = {"manifest": manifest, "dir": d, "platform": str(manifest.get("platform", ""))}
            for f in manifest.get("files", []):
                path = str(f.get("path", ""))
                for suffix, key in ((GOLDEN_SUFFIX, "golden"), (MAC_IDENTITY_SUFFIX, "mac_identity")):
                    if path.endswith(suffix) and ".." not in path:
                        try:
                            raw = (d / path).read_bytes()
                            if hashlib.sha256(raw).hexdigest() == str(f.get("sha256", "")).lower():
                                entry[key] = json.loads(raw)
                        except Exception:
                            pass
            self._cache[digest] = entry

    def get(self, release: bytes) -> dict[str, Any]:
        rel = bytes(release)
        if rel not in self._cache:
            self._scan()
        entry = self._cache.get(rel)
        if entry is None:
            raise AttestationRefused("attest_release_unknown",
                                     f"no release {rel.hex()[:16]}... signed by a threshold of release keys is known here")
        return entry

    def known(self) -> list[bytes]:
        self._scan()
        return sorted(self._cache)


class Context:
    """What a backend needs beside the evidence."""

    def __init__(self, *, run_object: Mapping[str, Any], policy: Mapping[str, Any], qualifying: bytes,
                 release: bytes, releases: ReleaseStore, now_ms: int, ref: Mapping[str, Any] | None = None) -> None:
        self.ro = run_object
        self.policy = policy
        self.qualifying = bytes(qualifying)
        self.release = bytes(release)
        self.releases = releases
        self.now_ms = int(now_ms)
        self.ref = ref


# --------------------------------------------------------------------------- none

class NoneBackend:
    def subject(self, evidence: bytes) -> dict[str, bytes]:
        return {}

    def verify_admission(self, evidence: bytes, ctx: Context) -> tuple[bytes, bytes, bytes]:
        if evidence:
            raise AttestationRefused("attest_malformed", "class none carries no evidence")
        return A.ZERO32, A.ZERO32, A.ZERO32

    def verify_renewal(self, evidence: bytes, ctx: Context) -> None:
        self.verify_admission(evidence, ctx)


# --------------------------------------------------------------------------- software

def software_evidence(device_seed: bytes, qualifying: bytes) -> bytes:
    """Learner side of the ``software`` class: an Ed25519 key on disk signs the qualifying data."""
    from nacl.signing import SigningKey
    sk = SigningKey(bytes(device_seed))
    return cbor.encode({"device_pubkey": bytes(sk.verify_key.encode()),
                        "sig": bytes(sk.sign(A.DOMAIN_SOFTWARE + bytes(qualifying)).signature)})


class SoftwareBackend:
    """A key on disk. Proves the same key signed again; nothing about the machine or the code."""

    def _open(self, evidence: bytes) -> dict[str, Any]:
        try:
            obj = cbor.decode(bytes(evidence))
        except Exception:
            raise AttestationRefused("attest_malformed", "software evidence") from None
        if not (type(obj) is dict and set(obj) == {"device_pubkey", "sig"} and type(obj["device_pubkey"]) is bytes
                and len(obj["device_pubkey"]) == 32 and type(obj["sig"]) is bytes and len(obj["sig"]) == 64):
            raise AttestationRefused("attest_malformed", "software evidence fields")
        return obj

    def subject(self, evidence: bytes) -> dict[str, bytes]:
        return {"device": self._open(evidence)["device_pubkey"]}

    def _verify(self, evidence: bytes, ctx: Context) -> bytes:
        obj = self._open(evidence)
        try:
            ed25519.verify(obj["device_pubkey"], A.DOMAIN_SOFTWARE + ctx.qualifying, obj["sig"])
        except Exception:
            raise AttestationRefused("software_signature", "the device key did not sign this envelope "
                                     "(forged evidence, or evidence made for another envelope)") from None
        ctx.releases.get(ctx.release)   # the release CLAIMED must at least be a signed, known one
        return hashlib.sha256(obj["device_pubkey"]).digest()

    def verify_admission(self, evidence: bytes, ctx: Context) -> tuple[bytes, bytes, bytes]:
        dev = self._verify(evidence, ctx)
        return dev, dev, A.ZERO32

    def verify_renewal(self, evidence: bytes, ctx: Context) -> None:
        dev = self._verify(evidence, ctx)
        if ctx.ref is not None and dev != bytes(ctx.ref["key"]):
            raise AttestationRefused("attest_key_changed", "the renewal is made with another device key than the admission")


# --------------------------------------------------------------------------- measured-tpm

def _b64(obj: Any, what: str) -> bytes:
    try:
        return base64.b64decode(str(obj), validate=True)
    except Exception:
        raise AttestationRefused("attest_malformed", what) from None


def _tpmt_public(tpm2b_b64: Any, what: str) -> bytes:
    raw = _b64(tpm2b_b64, what)
    if len(raw) < 2 or int.from_bytes(raw[:2], "big") != len(raw) - 2:
        raise AttestationRefused("attest_malformed", f"{what} is not a TPM2B_PUBLIC")
    return raw[2:]


def measured_state(info: Mapping[str, Any]) -> bytes:
    """Digest of what a quote says about the PCRs: which were selected and their combined digest."""
    return hashlib.sha256(cbor.encode({
        "selection": [{"alg": int(a), "pcrs": [int(i) for i in idx]} for a, idx in info["selection"]],
        "pcr_digest": bytes(info["pcr_digest"])})).digest()


class TpmBackend:
    """The sealed-image lane's evidence (``mesh-spark-evidence-v1``, JSON) verified against this run's pins
    and the release's golden measurements."""

    def _open(self, evidence: bytes) -> dict[str, Any]:
        try:
            doc = json.loads(bytes(evidence))
        except Exception:
            raise AttestationRefused("attest_malformed", "TPM evidence is not JSON") from None
        if not (isinstance(doc, dict) and doc.get("format") == SPARK_EVIDENCE_FORMAT
                and all(isinstance(doc.get(k), dict) for k in ("ek", "ak", "quote"))):
            raise AttestationRefused("attest_malformed", f"TPM evidence is not {SPARK_EVIDENCE_FORMAT}")
        return {
            "doc": doc,
            "ek_public": _tpmt_public(doc["ek"].get("public_tpm2b"), "ek.public_tpm2b"),
            "ak_public": _tpmt_public(doc["ak"].get("public_tpm2b"), "ak.public_tpm2b"),
        }

    def subject(self, evidence: bytes) -> dict[str, bytes]:
        ev = self._open(evidence)
        return {"ek": ev["ek_public"], "ak": ev["ak_public"]}

    def _quote(self, ev: Mapping[str, Any], ctx: Context) -> None:
        doc = ev["doc"]
        tpm_pol = ctx.policy["tpm"]
        try:
            log = _b64(doc.get("event_log"), "event_log")
            events = T.parse_event_log(log)
            latches = 0
            for row in doc.get("runtime_log") or []:
                text = str(row["event"]).encode("utf-8")
                dig = bytes.fromhex(str(row["digest"]))
                # a runtime entry's digest is the SHA-256 of its text: the text is then as good as measured
                T._need(hashlib.sha256(text).digest() == dig, "tpm_eventlog_mismatch",
                        "a runtime log entry does not hash to its digest")
                # After start the image extends PCR 11 (its own phases, in images that have them) and its
                # DATA LATCH: one event of one fixed text into PCR 15, right after it opened its data volume
                # (from then on the TPM releases the volume key to nobody in that boot). Nothing else: the
                # firmware's PCRs are judged from the firmware's own log.
                rpcr = int(row["pcr"])
                T._need(rpcr in (11, DATA_LATCH_PCR), "tpm_eventlog_grammar",
                        "a runtime log entry names a PCR other than 11 or the data latch")
                if rpcr == DATA_LATCH_PCR:
                    latches += 1
                    T._need(text == DATA_LATCH_EVENT and latches == 1, "tpm_eventlog_grammar",
                            "the data latch is one event of one fixed text")
                events.append({"pcr": int(row["pcr"]), "type": T.EV_EVENT_TAG,
                               "digests": {T.TPM_ALG_SHA256: dig}, "data": text})
            full_log = T.build_event_log(events)
            info = T.verify_quote(
                ak_public=ev["ak_public"], attest=_b64(doc["quote"].get("message"), "quote.message"),
                signature=_b64(doc["quote"].get("signature"), "quote.signature"),
                expected_nonce=ctx.qualifying, event_log=full_log, required_pcrs=tpm_pol["pcrs"])
            entry = ctx.releases.get(ctx.release)
            golden = entry.get("golden")
            T._need(isinstance(golden, dict) and golden.get("format") == SPARK_GOLDEN_FORMAT,
                    "tpm_golden_missing", "the release carries no signed golden measurements")
            # "" = "the manifest that lists me": the file cannot name the digest of a manifest that
            # contains the file's own hash
            T._need(str(golden.get("release_manifest_digest", "")).lower() in ("", ctx.release.hex()),
                    "tpm_golden_malformed", "the golden measurements name another release")
            # The bundle the image holds inside (what its protection library verifies) must be the bundle
            # this release names: the golden file and the signed manifest state it independently.
            g_bundle = str(golden.get("bundle_manifest_digest", "")).lower()
            m_bundle = str(entry["manifest"].get("bundle_manifest_digest", "")).lower()
            T._need(not g_bundle or not m_bundle or g_bundle == m_bundle, "tpm_golden_bundle_mismatch",
                    "the golden measurements are of an image built around another bundle than the release names")
            T.check_golden(golden, pcrs=info["pcrs"], events=info["events"])
            if tpm_pol.get("firmware_pcrs"):
                T.check_firmware(tpm_pol["firmware_pcrs"], pcrs=info["pcrs"])
            # The release's image latches its data volume: the quote must cover the latch PCR and show it
            # latched. At zero the volume key can still be unsealed on that machine.
            latch = golden.get("pcr15")
            if isinstance(latch, dict) and latch.get("latched"):
                got = info["pcrs"].get(DATA_LATCH_PCR)
                T._need(got is not None, "tpm_data_latch",
                        "the release's image latches PCR 15 and the quote does not cover it (seal PCR 15 in attestation.tpm.pcrs)")
                T._need(bytes(got).hex() == str(latch["latched"]).lower(), "tpm_data_latch",
                        "the data latch PCR is not at the image's latched value: the volume key is still unsealable there")
            # What the evidence SAYS the image mounted is not evidence (PCR 11 is, through the measured
            # command line). A statement that contradicts the release's golden file is refused all the same.
            # ``image.release_manifest_digest`` is not compared: an image is built before the manifest that
            # lists it exists, so it cannot hold that manifest's digest; the release is bound by the
            # envelope's ``release``, the signed manifest that lists the golden file, and PCR 11.
            stated = str((doc.get("image") or {}).get("verity_root_hash") or "").lower()
            T._need(not stated or not golden.get("verity_root_hash")
                    or stated == str(golden["verity_root_hash"]).lower(), "tpm_image_mismatch",
                    "the evidence names another verity root hash than the release's golden measurements")
        except T.TpmEvidenceError as exc:
            raise AttestationRefused(exc.reason, exc.detail) from None
        except (KeyError, ValueError, TypeError) as exc:
            raise AttestationRefused("attest_malformed", f"TPM evidence: {type(exc).__name__}") from None
        ev["state"] = measured_state(info)

    def verify_admission(self, evidence: bytes, ctx: Context) -> tuple[bytes, bytes, bytes]:
        ev = self._open(evidence)
        doc = ev["doc"]
        cert_b64 = doc["ek"].get("certificate_der")
        if not cert_b64:
            raise AttestationRefused("tpm_ek_cert_missing",
                                     "the TPM carries no endorsement certificate: nothing ties it to a vendor")
        chain = [_b64(c, "ek.chain_der") for c in (doc["ek"].get("chain_der") or [])]
        pinned = set(ctx.policy["tpm"]["vendor_root_sha256"])
        # the run object pins roots by digest; the certificates themselves travel with the evidence
        roots = [c for c in chain if hashlib.sha256(c).digest() in pinned]
        inters = [c for c in chain if hashlib.sha256(c).digest() not in pinned]
        try:
            if not roots:
                raise T.TpmEvidenceError("tpm_ek_untrusted", "the evidence carries no certificate that is a pinned vendor root")
            T.verify_ek_certificate(_b64(cert_b64, "ek.certificate_der"), inters, roots,
                                    ek_public=ev["ek_public"], now_s=ctx.now_ms // 1000)
        except T.TpmEvidenceError as exc:
            raise AttestationRefused(exc.reason, exc.detail) from None
        self._quote(ev, ctx)
        return hashlib.sha256(ev["ek_public"]).digest(), hashlib.sha256(ev["ak_public"]).digest(), ev["state"]

    def verify_renewal(self, evidence: bytes, ctx: Context) -> None:
        """A renewal is a fresh quote by the ADMITTED attestation key over the SAME PCR selection and digest
        the validators verified at admission (the record's ``state``). It carries no event log: the log was
        replayed and judged against the golden measurements once, and a quote of the same digest says the
        PCRs still hold exactly those values. A quote of anything else is refused by name."""
        ev = self._open(evidence)
        if ctx.ref is None or hashlib.sha256(ev["ak_public"]).digest() != bytes(ctx.ref["key"]):
            raise AttestationRefused("attest_key_changed",
                                     "the renewal quote is signed by another attestation key than the one admitted")
        doc = ev["doc"]
        try:
            attest = _b64(doc["quote"].get("message"), "quote.message")
            T.verify_quote_signature(ev["ak_public"], attest, _b64(doc["quote"].get("signature"), "quote.signature"))
            info = T.parse_attest(attest)
            T._need(info["extra_data"] == ctx.qualifying, "tpm_quote_nonce",
                    "the quote was made over a different nonce than the one this verifier issued (a replayed quote)")
        except T.TpmEvidenceError as exc:
            raise AttestationRefused(exc.reason, exc.detail) from None
        if measured_state(info) != bytes(ctx.ref["state"]):
            raise AttestationRefused("tpm_measurement_changed",
                                     "the PCRs quoted now are not the ones verified at admission")


# --------------------------------------------------------------------------- enclave-key (Mac)

def _installed_mac_verifier():
    """The Mac package lane's verifier of the platform attestation (``mesh/control/attestation_mac.py``,
    written by that lane), when it is in this tree. None before the two branches are merged."""
    try:
        from mesh.control import attestation_mac
    except ImportError:
        return None
    return getattr(attestation_mac, "platform_attestation_verifier", None)


class MacBackend:
    """A Secure Enclave key assertion plus the application's code-signing identity.

    Verified here: the P-256 signature over the qualifying data, the Team ID against the sealed one, the
    code directory hash against the release's signed identity file. NOT verifiable by this backend: that
    the key really lives in a Secure Enclave and that the identity is what the kernel validated; only a
    platform attestation (Apple's servers) says that. With ``require_platform_attestation`` sealed, evidence
    without one that ``PLATFORM_ATTESTATION_VERIFIER`` accepts is refused. The Mac package lane supplies
    that verifier.
    """

    # callable(doc, qualifying, ctx) -> None or 32 bytes of state, or raises AttestationRefused. The state
    # (the Mac package lane: a digest of the platform's key id and attestation nonce) is written into the
    # admission record; at a renewal the verifier is given the record's (ctx.ref["state"], ctx.ref["key"])
    # and what it returns must equal it.
    PLATFORM_ATTESTATION_VERIFIER = None

    def _open(self, evidence: bytes) -> dict[str, Any]:
        try:
            doc = json.loads(bytes(evidence))
            ok = doc.get("format") == MAC_EVIDENCE_FORMAT and isinstance(doc.get("se_key"), dict) \
                and isinstance(doc.get("code"), dict)
        except Exception:
            ok = False
        if not ok:
            raise AttestationRefused("attest_malformed", f"Mac evidence is not {MAC_EVIDENCE_FORMAT}")
        doc["_pub"] = _b64(doc["se_key"].get("public_x963"), "se_key.public_x963")
        if len(doc["_pub"]) != 65 or doc["_pub"][0] != 4:
            raise AttestationRefused("attest_malformed", "se_key.public_x963 is not an uncompressed P-256 point")
        return doc

    def subject(self, evidence: bytes) -> dict[str, bytes]:
        return {"se": self._open(evidence)["_pub"]}

    def _verify(self, evidence: bytes, ctx: Context) -> tuple[bytes, bytes]:
        from cryptography.exceptions import InvalidSignature
        from cryptography.hazmat.primitives import hashes
        from cryptography.hazmat.primitives.asymmetric import ec
        doc = self._open(evidence)
        try:
            key = ec.EllipticCurvePublicKey.from_encoded_point(ec.SECP256R1(), doc["_pub"])
            key.verify(_b64(doc.get("signature"), "signature"), A.DOMAIN_MAC + ctx.qualifying, ec.ECDSA(hashes.SHA256()))
        except InvalidSignature:
            raise AttestationRefused("mac_signature", "the enclave key did not sign this envelope") from None
        except ValueError:
            raise AttestationRefused("attest_malformed", "enclave key") from None
        mac_pol = ctx.policy["mac"]
        proof_adhoc = mac_pol.get(A.MAC_PROOF_ADHOC)
        if proof_adhoc is not None:
            # the sealed PROOF policy for one ad hoc signed build: no Team exists; the evidence must name none
            # and its code directory hash must be the sealed one (and, below, one of the signed release's)
            if str(doc["code"].get("team_id", "")) != "":
                raise AttestationRefused("mac_team_id", "the proof policy accepts one build without a Team; this one names a Team")
            if str(doc["code"].get("cdhash", "")).lower() != str(proof_adhoc).lower():
                raise AttestationRefused("mac_code_identity", "the code directory hash is not the ad hoc build this proof policy seals")
        elif str(doc["code"].get("team_id", "")) != mac_pol["team_id"]:
            raise AttestationRefused("mac_team_id", "the application is not signed by the sealed team")
        identity = ctx.releases.get(ctx.release).get("mac_identity")
        if not isinstance(identity, dict):
            raise AttestationRefused("mac_identity_missing", "the release carries no signed code identity")
        if str(doc["code"].get("cdhash", "")).lower() not in {str(h).lower() for h in identity.get("cdhashes", [])}:
            raise AttestationRefused("mac_code_identity", "the code directory hash is not one of this release")
        verifier = type(self).PLATFORM_ATTESTATION_VERIFIER or _installed_mac_verifier()
        state = A.ZERO32
        if proof_adhoc is not None:
            # the ad hoc PROOF policy: the platform's attestation of a build nobody signed says nothing and is
            # not judged (the application sends one all the same); the record's state stays empty
            pass
        elif doc.get("platform_attestation") is not None and verifier is not None:
            got = verifier(doc, ctx.qualifying, ctx)
            if isinstance(got, (bytes, bytearray)) and len(got) == 32:
                state = bytes(got)
        elif mac_pol["require_platform_attestation"]:
            raise AttestationRefused("mac_platform_attestation_missing",
                                     "this run seals that a Mac must carry the platform's own attestation of the key")
        return hashlib.sha256(doc["_pub"]).digest(), state

    def verify_admission(self, evidence: bytes, ctx: Context) -> tuple[bytes, bytes, bytes]:
        dev, state = self._verify(evidence, ctx)
        return dev, dev, state

    def verify_renewal(self, evidence: bytes, ctx: Context) -> None:
        dev, state = self._verify(evidence, ctx)
        if ctx.ref is not None and dev != bytes(ctx.ref["key"]):
            raise AttestationRefused("attest_key_changed", "the renewal is made with another enclave key than the admission")
        if ctx.ref is not None and state != bytes(ctx.ref["state"]):
            raise AttestationRefused("mac_renewal_state",
                                     "the platform attestation of this renewal is not the admitted one's")


BACKENDS: dict[str, Any] = {
    A.CLASS_NONE: NoneBackend(),
    A.CLASS_SOFTWARE: SoftwareBackend(),
    A.CLASS_MEASURED_TPM: TpmBackend(),
    A.CLASS_ENCLAVE_KEY: MacBackend(),
}
# Class enclave-key has two verifiers, chosen by the SEALED ``attestation.mac.require_platform_attestation``:
# sealed true, the Mac package lane's backend (mesh/control/attestation_mac.py: Apple's App Attest evidence
# is required, its key and attestation are pinned in the admission record's ``state`` and every renewal is
# held to them); otherwise MacBackend above (the enclave key's signature and the code identity only: no
# stronger than class software, as TRUST_ATTEST.md says).
class _EnclaveKeyBackend:
    def __init__(self) -> None:
        self.plain = MacBackend()
        try:
            from mesh.control import attestation_mac as _attestation_mac
            self.attested: Any = _attestation_mac.MacAttestBackend()
        except (ImportError, AttributeError):
            self.attested = None

    def _pick(self, ctx: Any) -> Any:
        if bool(dict(ctx.policy.get("mac") or {}).get("require_platform_attestation")):
            if getattr(MacBackend, "PLATFORM_ATTESTATION_VERIFIER", None) is not None:
                return self.plain       # a verifier assigned in this process (the attestation lane's hook) is used as assigned
            if self.attested is None:
                raise AttestationRefused("mac_platform_verifier_missing",
                                         "the run requires the Mac platform attestation and this verifier cannot check it")
            return self.attested
        return self.plain

    def subject(self, evidence: bytes) -> dict[str, bytes]:
        return self.plain.subject(evidence)

    def _checked(self, evidence: bytes, ctx: Any) -> Any:
        backend = self._pick(ctx)
        if backend is self.attested:
            # one name, whichever verifier is behind it, for evidence that carries no App Attest part at all
            try:
                pa = json.loads(bytes(evidence)).get("platform_attestation")
            except Exception:
                pa = None
            if not (isinstance(pa, dict) and isinstance(pa.get("app_attest"), dict)):
                raise AttestationRefused("mac_platform_attestation_missing",
                                         "the run requires the Mac platform attestation and the evidence carries none")
        return backend

    def verify_admission(self, evidence: bytes, ctx: Any) -> tuple[bytes, bytes, bytes]:
        return self._checked(evidence, ctx).verify_admission(evidence, ctx)

    def verify_renewal(self, evidence: bytes, ctx: Any) -> None:
        return self._checked(evidence, ctx).verify_renewal(evidence, ctx)


BACKENDS[A.CLASS_ENCLAVE_KEY] = _EnclaveKeyBackend()


# --------------------------------------------------------------------------- runtime components

# kind -> verifier. A verifier has
#   verify_admission(raw, *, ctx, envelope_nonce) -> 32 bytes: the digest of the library session's proof key
#                                                    (written into the admission record as ``runtime``)
#   verify_renewal(raw, *, ctx, session_key_digest, last_epoch) -> int: the proof's epoch, strictly above last_epoch
# and raises AttestationRefused BY NAME. ``ctx`` (Context) carries the qualifying data (the 32 bytes the
# library's proof must cover: it is the verifier nonce of that library), the release claimed, the store of
# signed releases (where a verify library and a manifest digest come from) and the sealed policy.
# ONE kind exists: the mesh protection library's (mesh.control.attestation_meshguard), found by its kind below.
RUNTIME_VERIFIERS: dict[str, Any] = {}
# the mesh protection library's kind as its lane writes it, and the name first agreed for it
MESH_GUARD_KINDS = ("mesh-guard/1", "mesh-guard-v1")
MESH_GUARD_KIND = MESH_GUARD_KINDS[0]


def runtime_verifier(raw: bytes) -> Any:
    """The verifier for a runtime component, by its ``kind``. The mesh protection library's verifier
    (kind ``mesh-guard/1``; ``mesh-guard-v1`` is taken as the same) is written by that library's lane as ``mesh.control.attestation_meshguard``
    with a module attribute ``RUNTIME_VERIFIER``; it is used when that module is in the tree."""
    try:
        kind = str(cbor.decode(bytes(raw))["kind"])
    except Exception:
        raise AttestationRefused("runtime_malformed", "runtime component is not a CBOR map with a kind") from None
    rv = RUNTIME_VERIFIERS.get(kind)
    if rv is None and kind in MESH_GUARD_KINDS:
        rv = next((RUNTIME_VERIFIERS[k] for k in MESH_GUARD_KINDS if k in RUNTIME_VERIFIERS), None)
        if rv is None:
            try:
                from mesh.control import attestation_meshguard
                rv = RUNTIME_VERIFIERS[kind] = attestation_meshguard.RUNTIME_VERIFIER
            except (ImportError, AttributeError):
                rv = None
    if rv is None:
        raise AttestationRefused("runtime_kind_unknown", f"no verifier for runtime component kind {kind!r} on this verifier")
    return rv


def verify_envelope(raw_signed: bytes, *, run_object: Mapping[str, Any], releases: ReleaseStore,
                    challenge_key: bytes, verifier: str, now_ms: int, revocations: A.RevocationView | None = None,
                    ref: Mapping[str, Any] | None = None, runtime_epoch: int = -1) -> dict[str, Any]:
    """Verify one signed envelope for one verifier. ``ref`` None: an ADMISSION envelope (counter 0), the
    result carries the ref to sign into the record. ``ref`` given: a RENEWAL, checked against the admitted
    class, release and key. Returns {"payload", "digest", "class", "ref" (bytes), "device", "key"}.
    Raises AttestationRefused with the name of the first check that failed."""
    policy = A.optional(run_object)
    if policy is None:
        raise AttestationRefused("attest_not_sealed", status=A.D.REFUSED_POLICY)
    payload = A.open_envelope(raw_signed, run_object=run_object)
    kind = payload["kind"]
    if kind not in policy["classes"]:
        raise AttestationRefused("attest_class_not_admitted", f"this run does not admit class {kind!r}")
    backend = BACKENDS[kind]
    subject = A.subject_digest(kind, backend.subject(payload["evidence"]))
    _period, _grace, ttl = A.periods(policy)
    A.check_freshness(payload, key=challenge_key, run_object=run_object, verifier=verifier, subject=subject,
                      now_ms=now_ms, ttl_ms=ttl)
    if ref is None:
        if payload["counter"] != 0:
            raise AttestationRefused("attest_chain", "an admission envelope has counter 0")
    else:
        if payload["counter"] < 1:
            raise AttestationRefused("attest_chain", "a renewal has a counter of 1 or more")
        if kind != ref["class"]:
            raise AttestationRefused("attest_class_changed", "the renewal claims another class than the admission")
        if payload["release"] != bytes(ref["release"]):
            raise AttestationRefused("attest_release_changed", "the renewal claims another release than the admission")
    ctx = Context(run_object=run_object, policy=policy, qualifying=A.qualifying_data(payload),
                  release=payload["release"], releases=releases, now_ms=now_ms, ref=ref)
    ctx.kind = kind        # the attestation class claimed (a runtime verifier may hold classes to different rules)
    if ref is None:
        device, key, state = backend.verify_admission(payload["evidence"], ctx)
    else:
        backend.verify_renewal(payload["evidence"], ctx)
        device, key, state = bytes(ref["device"]), bytes(ref["key"]), bytes(ref["state"])
    # the runtime component (present only where a protection library runs in the learner's process): verified
    # by the verifier registered for its kind
    runtime_raw = payload.get("runtime")
    runtime, epoch = (A.ZERO32 if ref is None else bytes(ref["runtime"])), int(runtime_epoch)
    if runtime_raw:
        rv = runtime_verifier(runtime_raw)
        if ref is None:
            runtime = rv.verify_admission(runtime_raw, ctx=ctx, envelope_nonce=payload["nonce"])
        elif runtime != A.ZERO32:
            epoch = rv.verify_renewal(runtime_raw, ctx=ctx, session_key_digest=runtime, last_epoch=int(runtime_epoch))
        else:
            raise AttestationRefused("runtime_session_changed", "a renewal carries a runtime component the admission did not")
    elif (ref is None and kind in policy.get("runtime_required", ())) or (ref is not None and runtime != A.ZERO32):
        raise AttestationRefused("runtime_missing",
                                 "this envelope must carry the runtime component of a protection library and does not")
    kem = bytes(payload.get("kem", A.ZERO32)) if ref is None else bytes(ref["kem"])
    if ref is not None and "kem" in payload and bytes(payload["kem"]) != kem:
        raise AttestationRefused("attest_kem_changed", "the renewal binds another key-agreement key than the admission")
    out_ref = {"v": 1, "class": kind, "release": payload["release"], "device": device, "key": key, "state": state,
               "runtime": runtime, "kem": kem}
    if revocations is not None:
        revocations.check(out_ref)
    return {"payload": payload, "digest": A.envelope_digest(raw_signed), "class": kind, "device": device, "key": key,
            "runtime_epoch": epoch,
            "ref": A.encode_ref(cls=kind, release=payload["release"], device=device, key=key, state=state,
                                runtime=runtime, kem=kem)}
