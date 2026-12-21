"""The learner's side of attestation: make evidence, get admitted with it, renew it.

An ATTESTOR makes the platform evidence of one class:
  SoftwareAttestor       a key on disk (class ``software``)
  TpmAttestor            a TPM reached directly (``device:/dev/tpmrm0`` or the reference simulator)
  CommandAttestor        the platform package's own tool (the sealed image's ``spark-evidence``, the Mac
                         application's helper): this module only wraps and transports what it prints
  NoneAttestor           class ``none``

``attest_for_admission`` runs the admission exchange with the validators (challenge, envelope, evidence) and
returns the envelope whose digest goes into the admission request. ``Continuity`` keeps the chain after
that: each renewal has the next counter and the digest of the last envelope.

Nothing here is on a trusted path: a learner that lies here only produces evidence that fails to verify.
"""
from __future__ import annotations

import base64
import hashlib
import json
import os
import subprocess
import time
import urllib.request
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from nacl.signing import SigningKey

from mesh.control import attestation as A
from mesh.control import attestation_backends as B
from mesh.control import attestation_service as SVC
from mesh.control import attestation_tpm as T
from mesh.wire import cbor


def _b64(b: bytes) -> str:
    return base64.b64encode(bytes(b)).decode("ascii")


class NoneAttestor:
    kind = A.CLASS_NONE

    def subject(self) -> dict[str, bytes]:
        return {}

    def open_challenge(self, ch: Mapping[str, Any]) -> bytes:
        return base64.b64decode(ch["c_b64"])

    def evidence(self, qualifying: bytes, *, renewal: bool) -> bytes:
        return b""


class SoftwareAttestor(NoneAttestor):
    """A device key in a file. Says who signed, nothing about the machine or the code."""
    kind = A.CLASS_SOFTWARE

    def __init__(self, device_seed: bytes) -> None:
        self._seed = bytes(device_seed)
        self.device_pubkey = bytes(SigningKey(self._seed).verify_key.encode())

    @classmethod
    def from_file(cls, path: str | Path) -> "SoftwareAttestor":
        p = Path(path)
        if not p.is_file():
            p.parent.mkdir(parents=True, exist_ok=True)
            fd = os.open(str(p), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with os.fdopen(fd, "wb") as fh:
                fh.write(os.urandom(32))
        return cls(p.read_bytes())

    def subject(self) -> dict[str, bytes]:
        return {"device": self.device_pubkey}

    def evidence(self, qualifying: bytes, *, renewal: bool) -> bytes:
        return B.software_evidence(self._seed, qualifying)


class TpmAttestor:
    """Evidence from a TPM this process talks to itself, in the sealed-image lane's format.

    ``event_log`` is the firmware's crypto-agile log (bytes, or a callable returning them);
    ``runtime_log`` the extends the image made after boot ({"pcr", "event", "digest" hex}, in order).
    """
    kind = A.CLASS_MEASURED_TPM

    def __init__(self, target: str, *, pcrs: Sequence[int], ek_certificate_der: bytes | None,
                 chain_der: Sequence[bytes] = (), event_log: bytes | Callable[[], bytes] = b"",
                 runtime_log: Sequence[Mapping[str, Any]] = (), image: Mapping[str, Any] | None = None) -> None:
        self.target = target
        self.pcrs = sorted(int(i) for i in pcrs)
        self.ek_cert = ek_certificate_der
        self.chain = [bytes(c) for c in chain_der]
        self._event_log = event_log
        self.runtime_log = [dict(r) for r in runtime_log]
        self.image = dict(image or {})
        self._keys: tuple[bytes, bytes] | None = None

    def _open(self):
        from mesh.participant.attest.tpm_device import Tpm
        return Tpm.open(self.target)

    def subject(self) -> dict[str, bytes]:
        if self._keys is None:
            tpm = self._open()
            try:
                ekh, ek_pub, _n = tpm.create_ek()
                akh, ak_pub, _n = tpm.create_ak()
                tpm.flush(ekh)
                tpm.flush(akh)
            finally:
                tpm.close()
            self._keys = (ek_pub, ak_pub)
        return {"ek": self._keys[0], "ak": self._keys[1]}

    def open_challenge(self, ch: Mapping[str, Any]) -> bytes:
        if "credential_b64" not in ch:
            return base64.b64decode(ch["c_b64"])
        tpm = self._open()
        try:
            ekh, _p, _n = tpm.create_ek()
            akh, _p, _n = tpm.create_ak()
            try:
                return tpm.activate_credential(akh, ekh, base64.b64decode(ch["credential_b64"]),
                                               base64.b64decode(ch["secret_b64"]))
            finally:
                tpm.flush(ekh)
                tpm.flush(akh)
        finally:
            tpm.close()

    def evidence(self, qualifying: bytes, *, renewal: bool) -> bytes:
        keys = self.subject()
        tpm = self._open()
        try:
            akh, _p, _n = tpm.create_ak()
            try:
                attest, signature = tpm.quote(akh, qualifying, self.pcrs)
            finally:
                tpm.flush(akh)
        finally:
            tpm.close()
        doc: dict[str, Any] = {
            "format": B.SPARK_EVIDENCE_FORMAT, "nonce": bytes(qualifying).hex(),
            "ak": {"public_tpm2b": _b64(T.tpm2b(keys["ak"]))},
            "ek": {"public_tpm2b": _b64(T.tpm2b(keys["ek"]))},
            "quote": {"message": _b64(attest), "signature": _b64(signature),
                      "pcr_selection": "sha256:" + ",".join(str(i) for i in self.pcrs)},
        }
        if not renewal:
            log = self._event_log() if callable(self._event_log) else self._event_log
            doc["ek"]["certificate_der"] = _b64(self.ek_cert) if self.ek_cert else None
            doc["ek"]["chain_der"] = [_b64(c) for c in self.chain]
            doc["event_log"] = _b64(log)
            doc["runtime_log"] = self.runtime_log
            doc["image"] = self.image
        return json.dumps(doc, sort_keys=True, separators=(",", ":")).encode("utf-8")


class CommandAttestor:
    """The platform package's evidence tool. Contract (agreed in the lanes' logs):
         <cmd> --keys                         -> JSON {"subject": {name: base64}}
         <cmd> --nonce <hex>                  -> the full evidence blob for an admission (stdout, bytes)
         <cmd> --nonce <hex> --renew          -> the compact evidence blob for a renewal
         <cmd> --activate <b64 credential> --secret <b64 encrypted secret>  -> the recovered secret (base64)
    """

    def __init__(self, kind: str, argv: Sequence[str], *, timeout_s: float = 120.0, bind_session: bool = False) -> None:
        self.kind = kind
        self.argv = [str(a) for a in argv]
        self.timeout_s = float(timeout_s)
        # the package's tool takes the envelope's qualifying BODY and is bound to one session key per boot
        #     <cmd> --session-body <b64 body> [--renew]
        # (attestation.json: "bind_session": true; the Spark image writes it)
        self.bind_session = bool(bind_session)

    def evidence_for_session(self, body: bytes, *, renewal: bool) -> bytes:
        return self._run("--session-body", base64.b64encode(bytes(body)).decode("ascii"), *(["--renew"] if renewal else []))

    def _run(self, *args: str) -> bytes:
        res = subprocess.run(self.argv + list(args), capture_output=True, timeout=self.timeout_s, check=False)
        if res.returncode != 0:
            raise RuntimeError(f"evidence command failed ({res.returncode}): {res.stderr.decode(errors='replace')[-300:]}")
        return res.stdout

    def subject(self) -> dict[str, bytes]:
        doc = json.loads(self._run("--keys"))
        return {str(k): base64.b64decode(v) for k, v in doc["subject"].items()}

    def open_challenge(self, ch: Mapping[str, Any]) -> bytes:
        if "credential_b64" not in ch:
            return base64.b64decode(ch["c_b64"])
        return base64.b64decode(self._run("--activate", ch["credential_b64"], "--secret", ch["secret_b64"]).strip())

    def evidence(self, qualifying: bytes, *, renewal: bool) -> bytes:
        return self._run("--nonce", bytes(qualifying).hex(), *(["--renew"] if renewal else []))


def attestor_from_config(cfg: Mapping[str, Any], *, base_dir: Path) -> Any:
    """Build the attestor a learner's local ``attestation.json`` names."""
    kind = str(cfg.get("kind", A.CLASS_NONE))
    if cfg.get("evidence_command"):
        return CommandAttestor(kind, cfg["evidence_command"], bind_session=bool(cfg.get("bind_session", False)))
    if cfg.get("attestor") == "mac-guard":
        # inside the Mac application: the learner asks the guard that started it, over the inherited socket
        # (the application's entry point already holds the one attestor on that descriptor: use it)
        import sys as _sys
        for name in ("__main__", "mesh.participant.macapp"):
            held = getattr(_sys.modules.get(name), "ATTESTOR", None)
            if held is not None:
                return held
        from mesh.participant.attest.mac_guard import GuardAttestor
        return GuardAttestor()
    if kind == A.CLASS_SOFTWARE:
        return SoftwareAttestor.from_file(base_dir / str(cfg.get("device_key_file", "attest-device.key")))
    if kind == A.CLASS_MEASURED_TPM:
        files = cfg.get("tpm_files") or {}

        def rd(name: str) -> bytes | None:
            return (base_dir / files[name]).read_bytes() if files.get(name) else None

        return TpmAttestor(
            str(cfg["tpm"]), pcrs=cfg["pcrs"], ek_certificate_der=rd("ek_certificate"),
            chain_der=[(base_dir / f).read_bytes() for f in files.get("chain", [])],
            event_log=(lambda: (base_dir / files["event_log"]).read_bytes()) if files.get("event_log") else b"",
            runtime_log=cfg.get("runtime_log") or (), image=cfg.get("image") or {})
    if kind == A.CLASS_NONE:
        return NoneAttestor()
    raise ValueError(f"no attestor for class {kind!r} without an evidence_command")


def build_envelope(*, run_object: Mapping[str, Any], attestor: Any, release: bytes, node_seed: bytes,
                   challenges: Sequence[Mapping[str, Any]], counter: int, prev: bytes, now_ms: int,
                   runtime: Any = None, kem: bytes | None = None) -> bytes:
    """``runtime``: the protection library's session in THIS process (the protected start of
    mesh.participant.protect.start, or any object with ``envelope_component(qualifying, admission)``) or None.
    At admission it gives the library's commitment; at a renewal one continuity proof over the 32 qualifying
    bytes. The library's session lives in the process: admission and renewals must come from the same one."""
    sk = SigningKey(bytes(node_seed))
    payload = A.envelope_payload(run_object=run_object, kind=attestor.kind, release=release,
                                 session_pubkey=bytes(sk.verify_key.encode()), challenges=challenges,
                                 counter=counter, prev=prev, issued_at_ms=now_ms, kem=kem)
    qualifying = A.qualifying_data(payload)
    if getattr(attestor, "bind_session", False):
        # a tool bound to one session key per boot computes the qualifying bytes itself from the body
        evidence = attestor.evidence_for_session(A.qualifying_body(payload), renewal=counter > 0)
    else:
        evidence = attestor.evidence(qualifying, renewal=counter > 0)
    runtime_raw = None
    if runtime is not None:
        runtime_raw = runtime.envelope_component(qualifying=qualifying, admission=(counter == 0))
        if isinstance(runtime_raw, dict):
            runtime_raw = cbor.encode(runtime_raw)
    return A.seal_envelope(payload, evidence, sign=lambda m: bytes(sk.sign(m).signature), runtime=runtime_raw)


def _post_json(url: str, obj: Mapping[str, Any], ssl_ctx: Any, timeout_s: float) -> dict[str, Any]:
    import urllib.error
    req = urllib.request.Request(url, data=json.dumps(obj).encode("utf-8"),
                                 headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout_s, context=ssl_ctx) as resp:
            return json.loads(resp.read())
    except urllib.error.HTTPError as exc:
        try:
            return json.loads(exc.read())
        except Exception:
            return {"ok": False, "error": f"http {exc.code}"}


CHALLENGE_ATTEMPTS = 6
CHALLENGE_RETRY_WAIT_S = 3.0


def attest_for_admission(*, run_object: Mapping[str, Any], attestor: Any, release: bytes, node_seed: bytes,
                         admission_url: str = "", ssl_ctx: Any = None, timeout_s: float = 30.0,
                         clock_ms: Callable[[], int] | None = None,
                         post: Callable[[str, Mapping[str, Any]], Mapping[str, Any]] | None = None,
                         runtime: Any = None, kem: bytes | None = None) -> dict[str, Any]:
    """The admission exchange. Returns {"envelope": signed bytes, "digest": the request's attestation_digest,
    "class": the class the validators verified}. Raises RuntimeError naming the validators' refusal.
    ``post(path, body) -> reply`` replaces the plain HTTPS client (a caller with its own pinned transport)."""
    clock = clock_ms or (lambda: int(time.time() * 1000))
    sk = SigningKey(bytes(node_seed))
    from mesh.wire import ids
    pid = ids.participant_id(bytes(sk.verify_key.encode()))
    base = admission_url.rstrip("/")
    if post is None:
        _post = lambda path, body: _post_json(base + path, body, ssl_ctx, timeout_s)
    else:
        _post = post
    subject = attestor.subject()
    # The coordinator answers RETRY_UNAVAILABLE when fewer validators than the threshold answered in its
    # own short wait (busy validators): that is not a refusal of this learner. Asked again a few times; any
    # other answer, and the last unavailable one, ends the join and names what each validator said.
    res: Mapping[str, Any] = {}
    for attempt in range(CHALLENGE_ATTEMPTS):
        res = _post("/attest-challenge", {
            "participant_id": pid, "kind": attestor.kind, "subject": {k: _b64(v) for k, v in subject.items()}})
        if res.get("ok") or str(res.get("status", "")) != "RETRY_UNAVAILABLE":
            break
        time.sleep(min(CHALLENGE_RETRY_WAIT_S * (attempt + 1), 20.0))
    if not res.get("ok"):
        said = res.get("errors")
        raise RuntimeError(f"REFUSED_ATTESTATION: challenge: {res.get('error') or res}"
                           + (f" validators: {json.dumps(said, sort_keys=True)[:600]}" if said else ""))
    challenges = [{"verifier": str(ch["verifier"]), "c": attestor.open_challenge(ch)} for ch in res["challenges"]]
    raw = build_envelope(run_object=run_object, attestor=attestor, release=release, node_seed=node_seed,
                         challenges=challenges, counter=0, prev=A.ZERO32, now_ms=clock(), runtime=runtime, kem=kem)
    # The same rule for the evidence: RETRY_UNAVAILABLE means validators that could have completed the
    # quorum gave no verdict (they were not reached, or late). The SAME envelope is sent again: its
    # challenges are valid for the sealed challenge period and making evidence is the expensive part.
    packed = SVC.pack_envelope(raw)
    for attempt in range(CHALLENGE_ATTEMPTS):
        res = _post("/attest-evidence", {"envelope_z_b64": packed})
        if res.get("ok") or str(res.get("status", "")) != "RETRY_UNAVAILABLE":
            break
        time.sleep(min(CHALLENGE_RETRY_WAIT_S * (attempt + 1), 20.0))
    if not res.get("ok"):
        raise RuntimeError(f"REFUSED_ATTESTATION: {res.get('error') or res} "
                           f"refusals={res.get('refusals') or res.get('errors')}")
    return {"envelope": raw, "digest": A.envelope_digest(raw), "class": res.get("class"),
            "verified_by": res.get("verified_by"),
            # sealed learner_protection only: the validators' launch claims for this admission, and the
            # challenge each validator gave (a claim's nonce): what the protection library binds
            "launch_claims": res.get("launch_claims") or [],
            "challenges": {c["verifier"]: bytes(c["c"]) for c in challenges}}


class Continuity:
    """The learner's continuity chain: the digest and counter of its last envelope, kept on its volume so a
    restarted learner continues the chain instead of starting another."""

    def __init__(self, *, run_object: Mapping[str, Any], attestor: Any, release: bytes, node_seed: bytes,
                 state_file: str | Path | None = None, head: bytes = A.ZERO32, counter: int = 0,
                 clock_ms: Callable[[], int] | None = None, runtime: Any = None) -> None:
        self.ro = run_object
        self.runtime = runtime
        self.attestor = attestor
        self.release = bytes(release)
        self._seed = bytes(node_seed)
        self.state_file = Path(state_file) if state_file else None
        self.head, self.counter = bytes(head), int(counter)
        self.admission_head = bytes(head)       # the digest of the admission envelope: where every relay's chain starts
        self.clock = clock_ms or (lambda: int(time.time() * 1000))
        self._subject_digest: bytes | None = None
        self.due_ms = 0
        self.renewals = 0
        self.refused = 0
        self._pending: tuple[bytes, int] | None = None
        self.period_ms = 0
        if self.state_file is not None and self.state_file.is_file():
            try:
                st = cbor.decode(self.state_file.read_bytes())
                if st["counter"] >= self.counter:
                    self.head, self.counter = bytes(st["head"]), int(st["counter"])
            except Exception:
                pass

    @classmethod
    def from_volume(cls, volume_dir: str | Path, *, run_object: Mapping[str, Any], node_seed: bytes) -> "Continuity | None":
        """The chain a join left on the volume (``attestation.json``), or None (class none, or not sealed)."""
        vol = Path(volume_dir)
        cfg_path = vol / "attestation.json"
        if A.optional(run_object) is None or not cfg_path.is_file():
            return None
        cfg = json.loads(cfg_path.read_bytes())
        if cfg.get("kind", A.CLASS_NONE) == A.CLASS_NONE:
            return None
        return cls(run_object=run_object, attestor=attestor_from_config(cfg, base_dir=vol),
                   release=bytes.fromhex(cfg["release"]), node_seed=node_seed, state_file=vol / "attest-chain.cbor",
                   head=bytes.fromhex(cfg["admission_digest"]), counter=0)

    def subject_digest(self) -> bytes:
        if self._subject_digest is None:
            self._subject_digest = A.subject_digest(self.attestor.kind, self.attestor.subject())
        return self._subject_digest

    def note_reply(self, attest: Mapping[str, Any] | None) -> None:
        """What the relay's heartbeat reply says about this learner's attestation: when the next proof is
        due, and (its counter and head) whether the proof just sent was taken."""
        if not isinstance(attest, Mapping):
            return
        self.due_ms = int(attest.get("due_ms", 0) or 0)
        self.period_ms = int(attest.get("period_ms", 0) or 0)
        pend = getattr(self, "_pending", None)
        if pend is not None:
            if int(attest.get("counter", -1)) == pend[1] and bytes(attest.get("head", b"")) == pend[0]:
                self.accepted()
            else:
                self._pending = None
                self.refused += 1

    def heartbeat_extra(self, send: Callable[[dict[str, Any]], Mapping[str, Any]], *, force: bool = False) -> dict[str, Any]:
        """What to add to the next session heartbeat: a renewal, when one is due (or ``force``d after the
        relay refused the session as overdue). ``send(payload)`` performs one Heartbeat RPC to the relay
        the heartbeat is going to and returns its decoded reply; it is used for the challenge."""
        # sealed learner_protection only: until the relay has released the release secret to this session's
        # protection library, each heartbeat asks for it (the request names the library's commitment)
        want_secret = self.runtime.secret_request() if hasattr(self.runtime, "secret_request") else {}
        due = force or self.is_due(margin_ms=self.period_ms // 3)
        if not (due or want_secret):
            return {}
        ch = send({"v": 1, "kind": "attest_challenge", "subject": self.subject_digest(), **want_secret})
        if want_secret and not self.runtime.take_secret(ch) and not due:
            return {}                    # no secret yet (the relay holds no session for us yet): nothing to prove with
        return {"attestation": self.renew(ch)}

    def is_due(self, *, margin_ms: int = 0) -> bool:
        return self.due_ms > 0 and self.clock() + int(margin_ms) >= self.due_ms

    def renew(self, challenge: Mapping[str, Any]) -> bytes:
        """Build the next link for the relay's ``challenge`` = {"verifier", "c", and the position of the chain
        between this learner and that relay: "counter", "head"}. The chain is per relay: the link extends
        the last proof THAT relay verified; a relay that states no position has verified none and the link
        extends the admission (counter 0). ``self.counter`` / ``self.head`` are the last link a relay took."""
        if challenge.get("counter") is not None and challenge.get("head") is not None:
            counter, head = int(challenge["counter"]), bytes(challenge["head"])
        else:
            counter, head = 0, self.admission_head
        raw = build_envelope(run_object=self.ro, attestor=self.attestor, release=self.release, node_seed=self._seed,
                             challenges=[{"verifier": str(challenge["verifier"]), "c": bytes(challenge["c"])}],
                             counter=counter + 1, prev=head, now_ms=self.clock(), runtime=self.runtime)
        self._pending = (A.envelope_digest(raw), counter + 1)
        return raw

    def accepted(self) -> None:
        pend = getattr(self, "_pending", None)
        if pend is None:
            return
        self.head, self.counter = pend
        self._pending = None
        self.renewals += 1
        if self.state_file is not None:
            tmp = self.state_file.with_suffix(".tmp")
            tmp.write_bytes(cbor.encode({"head": self.head, "counter": self.counter}))
            os.replace(tmp, self.state_file)


# --------------------------------------------------------------------------- a learner's volume

CONFIG_FILE = "attestation.json"


def volume_config(volume_dir: str | Path, run_object: Mapping[str, Any]) -> dict[str, Any] | None:
    """The attestation config of a learner's volume (written by its package's installer, or by an operator
    for a development learner), or None: the run does not seal attestation, or the volume has none (the
    learner then asks for admission as class ``none``)."""
    path = Path(volume_dir) / CONFIG_FILE
    if A.optional(run_object) is None or not path.is_file():
        return None
    return json.loads(path.read_bytes())


def protected_for_class(run_object: Mapping[str, Any], protected: Any, kind: str) -> Any:
    """Sealed learner_protection only: the process's protected start as the envelope's runtime, for a learner
    whose attestation class may be handed the release secret. A learner of another class has still verified
    its bundle at start; it presents no commitment (it could never prove with it) and its record says so."""
    if protected is None:
        return None
    from mesh.control import learner_protection as _LP
    return protected if _LP.secret_may_be_released(run_object, kind) else None


def admission_digest_for(volume_dir: str | Path, *, run_object: Mapping[str, Any], node_seed: bytes,
                         admission_url: str = "", ssl_ctx: Any = None,
                         post: Callable[[str, Mapping[str, Any]], Mapping[str, Any]] | None = None,
                         attestor_hook: Callable[[Any], Any] | None = None, runtime: Any = None) -> bytes | None:
    """What a learner's join puts in its admission request as ``attestation_digest``: it attests with the
    volume's configured class and records the envelope digest in the config (the head of its chain). None:
    nothing to attest (see ``volume_config``)."""
    vol = Path(volume_dir)
    cfg = volume_config(vol, run_object)
    if cfg is None or cfg.get("kind", A.CLASS_NONE) == A.CLASS_NONE:
        return None
    base = Path(cfg["base_dir"]) if cfg.get("base_dir") else vol
    # sealed learner_protection only: the protected start of THIS process (mesh.participant.protect.start);
    # its commitment travels in the envelope and the validators' launch claim is bound by the library
    from mesh.participant.protect import start as _protect
    protected = _protect.current()
    attestor = attestor_from_config(cfg, base_dir=base)
    protected = protected_for_class(run_object, protected, attestor.kind)
    if attestor_hook is not None:           # an adversary client of the CPU kit wraps its attestor; nothing else does
        attestor = attestor_hook(attestor)
    res = attest_for_admission(run_object=run_object, attestor=attestor,
                               release=bytes.fromhex(cfg["release"]), node_seed=node_seed,
                               admission_url=admission_url, ssl_ctx=ssl_ctx, post=post,
                               runtime=runtime if runtime is not None else protected,
                               # the transport lane writes the digest of the learner's KEM public key here
                               kem=(bytes.fromhex(cfg["kem_public_sha256"]) if cfg.get("kem_public_sha256") else None))
    if protected is not None and protected.native:
        import base64 as _b64m
        from mesh.control import open_admission as _OA
        vmap, _threshold, _pol = _OA.validator_map(run_object)
        protected.bind_claim([{"validator_id": c.get("validator_id"), "claim": _b64m.b64decode(c.get("claim_b64", "")),
                               "sig": _b64m.b64decode(c.get("sig_b64", ""))} for c in res["launch_claims"]],
                             validator_keys={str(k): bytes(v) for k, v in vmap.items()}, challenges=res["challenges"])
    cfg["admission_digest"] = res["digest"].hex()
    cfg["verified_class"] = res["class"]
    tmp = vol / (CONFIG_FILE + ".tmp")
    tmp.write_text(json.dumps(cfg, indent=1), encoding="utf-8")
    os.replace(tmp, vol / CONFIG_FILE)
    chain = vol / "attest-chain.cbor"
    if chain.is_file():
        chain.unlink()          # a new admission starts a new chain
    return res["digest"]


def attach_continuity(session_client: Any, volume_dir: str | Path, *, run_object: Mapping[str, Any],
                      node_seed: bytes) -> "Continuity | None":
    """Give a learner's session client the chain its admission started (``session_client.attestation``),
    so its heartbeats carry renewals. Nothing is attached when there is nothing to renew."""
    vol = Path(volume_dir)
    cfg = volume_config(vol, run_object)
    if cfg is None or cfg.get("kind", A.CLASS_NONE) == A.CLASS_NONE or not cfg.get("admission_digest"):
        return None
    base = Path(cfg["base_dir"]) if cfg.get("base_dir") else vol
    chain = Continuity(run_object=run_object, attestor=attestor_from_config(cfg, base_dir=base),
                       release=bytes.fromhex(cfg["release"]), node_seed=node_seed, state_file=vol / "attest-chain.cbor",
                       head=bytes.fromhex(cfg["admission_digest"]), counter=0,
                       clock_ms=getattr(session_client, "_clock_ms", None),
                       runtime=protected_for_class(
                           run_object, __import__("mesh.participant.protect.start", fromlist=["current"]).current(),
                           str(cfg.get("kind", A.CLASS_NONE))))
    session_client.attestation = chain
    return chain


def join_digest(run_object: Mapping[str, Any], volume_dir: str | Path, admission_url: str,
                tls_ca_file: str | Path | None = None) -> bytes | None:
    """For the join command (ops/launch/fine3/learner_join.py): attest with the volume's node key and
    configured class against the admission service at ``admission_url``. None: nothing to attest."""
    vol = Path(volume_dir)
    if volume_config(vol, run_object) is None or not admission_url:
        return None
    raw_key = (vol / "node.key").read_bytes()
    if len(raw_key) == 32:
        seed = raw_key
    else:
        from mesh.identity.keys import _decode_node_key
        seed = _decode_node_key(raw_key)
    # Sealed learner_protection only: the join command runs THE protected start too (its commitment is what
    # the validators require of a class held to the library). The training process that follows holds a
    # NEW library session and is admitted again from inside itself (admission_in_this_process below); what
    # it needs for that (where the admission service is, which CA) is left in the volume here.
    from mesh.participant.protect import start as _protect
    try:
        _protect.begin(run_object)
    except _protect.ProtectionRefused as exc:
        raise RuntimeError(f"REFUSED_PROTECTION: {exc}") from None
    ssl_ctx = _admission_ssl_context(run_object, admission_url, tls_ca_file)
    digest = admission_digest_for(vol, run_object=run_object, node_seed=seed, admission_url=admission_url, ssl_ctx=ssl_ctx)
    _remember_admission_service(vol, admission_url, tls_ca_file)
    return digest


def _admission_ssl_context(run_object: Mapping[str, Any], admission_url: str, tls_ca_file: str | Path | None) -> Any:
    """The context for a caller of the admission service: the join command's own rule when the run seals TLS
    (only the pinned run CA, https only), else the given CA file, else none."""
    try:
        from mesh.control import open_admission_cli as _oac
        pinned = _oac.admission_tls_context(admission_url, run_object, ca_file=tls_ca_file)
    except ImportError:
        pinned = None
    if pinned is not None:
        return pinned
    if tls_ca_file and Path(tls_ca_file).is_file():
        import ssl
        from mesh.runtime.backbone import pq_kex
        ctx = ssl.create_default_context(cafile=str(tls_ca_file))
        pq_kex.apply_to_context(ctx, what="attestation admission client")     # sealed pq_kex only
        return ctx
    return None


def _remember_admission_service(vol: Path, admission_url: str, tls_ca_file: str | Path | None) -> None:
    path = vol / CONFIG_FILE
    if not path.is_file():
        return
    cfg = json.loads(path.read_bytes())
    cfg["admission_url"] = str(admission_url)
    cfg["tls_ca_file"] = str(tls_ca_file) if tls_ca_file else ""
    tmp = vol / (CONFIG_FILE + ".tmp")
    tmp.write_text(json.dumps(cfg, indent=1), encoding="utf-8")
    os.replace(tmp, path)


def admission_in_this_process(volume_dir: str | Path, *, run_object: Mapping[str, Any], node_seed: bytes,
                              held_record: bytes | None, capacity_class: str = "",
                              timeout_s: float = 30.0) -> bytes | None:
    """Sealed learner_protection only, for the process that TRAINS. Its protection library session (the
    protected start of this process) must be the one its admission record names: the launch claim, the
    release secret and every continuity proof are bound to that session. A record another process obtained
    (the join command's) names another session. So this process attests again, with its own commitment, to
    the admission service the join left in the volume, and is admitted again; the validators' launch claim
    is bound by the library; the new quorum-signed record is returned (and kept in the volume).

    Returns ``held_record`` unchanged when nothing is to be done: no protected start with a library in this
    process, a class that presents no commitment, or a record that already names this session. With no
    record in hand (the production join's token file holds the open-admission token) the record the join
    left in the volume stands in for it. Raises
    ``ProtectionRefused`` by name when the process cannot be admitted (no admission service recorded, the
    validators refuse, the record does not name this session)."""
    import base64
    import hashlib

    from mesh.control import open_admission as _OA
    from mesh.participant.protect import start as _protect
    vol = Path(volume_dir)
    cfg = volume_config(vol, run_object)
    protected = _protect.current()
    if cfg is None or protected is None:
        return held_record
    protected = protected_for_class(run_object, protected, str(cfg.get("kind", A.CLASS_NONE)))
    if protected is None or not protected.native or protected.commitment is None:
        return held_record
    mine = hashlib.sha256(protected.commitment).digest()
    sk = SigningKey(bytes(node_seed))
    pub = bytes(sk.verify_key.encode())
    from mesh.wire import ids
    pid = ids.participant_id(pub)

    def names_this_session(raw: bytes) -> tuple[bool, dict[str, Any]]:
        payload = _OA.verify_admission_record(bytes(raw), run_object=dict(run_object), participant_id=pid, node_pubkey=pub)
        return bytes(A.decode_ref(payload.get("attestation_ref"))["runtime"]) == mine, payload

    held_class = str(capacity_class)
    if not held_record:
        # The production join hands the supervisor a token file that holds the open-admission token, not
        # the record: the record the validators signed for the join is in the volume (learner_join.py
        # writes admit-record.cbor). It is believed only as far as it verifies for THIS node key under the
        # run's validators; what is taken from it is the capacity class to ask again with.
        left = vol / "admit-record.cbor"
        if left.is_file():
            try:
                same, payload = names_this_session(left.read_bytes())
            except Exception as exc:  # noqa: BLE001 - not this learner's record, or not a record
                raise _protect.ProtectionRefused(
                    "guard_admission_other_process",
                    "the admission record in the volume is not a record of this learner under this run "
                    f"({type(exc).__name__}: {str(exc)[:200]})") from None
            if same:
                return left.read_bytes()
            held_class = held_class or str(payload["capacity_class"])
    if held_record:
        same, payload = names_this_session(held_record)
        if same:
            return held_record
        held_class = held_class or str(payload["capacity_class"])
    url = str(cfg.get("admission_url") or "")
    if not url or not held_class:
        raise _protect.ProtectionRefused(
            "guard_admission_other_process",
            "the admission record was obtained by another process than the one that holds the protection library's "
            "session, and the volume names no admission service (or capacity class) to be admitted again from this one")
    ssl_ctx = _admission_ssl_context(run_object, url, cfg.get("tls_ca_file") or None)
    try:
        digest = admission_digest_for(vol, run_object=run_object, node_seed=node_seed, admission_url=url, ssl_ctx=ssl_ctx)
    except RuntimeError as exc:
        raise _protect.ProtectionRefused("guard_admission_refused", str(exc)[:600]) from None
    reply: dict[str, Any] = {}
    for attempt in range(6):
        # signed anew for every attempt (a new nonce): validators that saw an earlier attempt keep its
        # nonce and would refuse the same bytes as a replay
        request = _OA.build_admission_request(run_object=dict(run_object), node_seed=bytes(node_seed),
                                              capacity_class=held_class, attestation_digest=digest)
        reply = _post_json(url.rstrip("/") + "/admit", {"admission_request_b64": base64.b64encode(request).decode("ascii")},
                           ssl_ctx, timeout_s)
        # the service answers 429 or 503 (or a RETRY status) to a request it has not processed: ask again
        if reply.get("ok") or not any(t in str(reply) for t in ("429", "503", "RETRY")):
            break
        time.sleep(min(8.0, 0.5 * (2 ** attempt)))
    if not reply.get("ok") or not reply.get("record_b64"):
        raise _protect.ProtectionRefused("guard_admission_refused", str(reply.get("error") or reply)[:600])
    record = base64.b64decode(reply["record_b64"])
    same, _payload = names_this_session(record)
    if not same:
        raise _protect.ProtectionRefused("guard_admission_other_process",
                                         "the validators' record does not name this process's library session")
    _remember_admission_service(vol, url, cfg.get("tls_ca_file") or None)   # admission_digest_for rewrote the config
    tmp = vol / "admit-record.cbor.tmp"
    tmp.write_bytes(record)
    os.replace(tmp, vol / "admit-record.cbor")
    return record
