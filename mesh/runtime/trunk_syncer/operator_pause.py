"""The operator pauses and resumes the trunk of a whole run (sealed ``legacy_trunk_home.operator_pause``).

Design: ops/launch/fine3/OPERATOR_PAUSE.md. In short:

* THE STATEMENT. The holder of the operator key (``legacy_trunk_home.halt_resume_pubkey``: the same key
  role that resumes a halted fragment) signs ``{schema, run_id, action, seq, issued_at_ms}`` with the
  action ``pause`` or ``resume``. It lives in ONE control-store row of the run (:func:`store_key`).
* THE RECORD. A home that holds a verified pause statement writes, for each fragment at its next round
  boundary, a NOOP record with the reason ``halt`` that carries the halt work's stop mark
  (``halt.stop`` = 1) and ``halt.pause`` = 1, ``halt.pause.seq``, ``halt.pause.at_ms`` and the
  statement's signature as sixteen 32 bit words ``halt.pause.sig.00`` .. ``.15``. The statement is
  rebuilt from the record (run id, seq, issued-at), so anyone who holds the sealed key verifies the
  pause from the chain alone: a restarted home, a successor, a learner, a checker.
* THE RESUME. The fragment is then a halted fragment (halt_resume.py): only the operator's signed
  resume statement for exactly that record reopens it.

Without the sealed key nothing here is used and no record carries a ``halt.pause`` mark.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Mapping

from nacl.exceptions import BadSignatureError
from nacl.signing import SigningKey, VerifyKey

from mesh.runtime.trunk_syncer import halt_resume as _halt_resume

SEALED_KEY = "operator_pause"
STATEMENT_SCHEMA = "mesh-run-operator-pause-v1"
STATEMENT_DOMAIN = b"mesh-run-operator-pause-v1\0"
ACTION_PAUSE = "pause"
ACTION_RESUME = "resume"
STAT_PAUSE = "halt.pause"
STAT_SEQ = "halt.pause.seq"
STAT_AT_MS = "halt.pause.at_ms"
STAT_SIG_PREFIX = "halt.pause.sig."
SIG_WORDS = 16
HALT_DETAIL = "operator_pause"
MAX_SEQ = 2 ** 31
MAX_AT_MS = 2 ** 52
# the fragment's replicated state (checkpoint meta): the highest pause seq its chain recorded, and the
# version of that pause record
META_SEQ = "operator_pause_seq"
META_VERSION = "operator_pause_version"

REFUSED_MALFORMED = "malformed"
REFUSED_WRONG_RUN = "wrong_run"
REFUSED_BAD_SIGNATURE = "bad_signature"
REFUSED_REPLAYED = "replayed"
REFUSED_NOT_SEALED = "not_sealed"


class OperatorPauseError(ValueError):
    """A statement that cannot be used; ``reason`` is one of REFUSED_*."""

    def __init__(self, reason: str, message: str = "") -> None:
        super().__init__(message or reason)
        self.reason = reason


def enabled(policy: Any) -> bool:
    """Whether ``legacy_trunk_home`` (or a run object holding it) seals ``operator_pause: true``."""
    lth = policy.get("legacy_trunk_home", policy) if isinstance(policy, Mapping) else None
    return isinstance(lth, Mapping) and lth.get(SEALED_KEY) is True


def validate_sealed(cfg: Mapping[str, Any]) -> None:
    """The sealed value: exactly ``True``, and only beside the operator key. ValueError otherwise."""
    if cfg.get(SEALED_KEY) is not True:
        raise ValueError(f"legacy_trunk_home.{SEALED_KEY} must be true when present (leave it out for no operator pause)")
    if _halt_resume.SEALED_KEY not in cfg:
        raise ValueError(f"legacy_trunk_home.{SEALED_KEY} needs legacy_trunk_home.{_halt_resume.SEALED_KEY}: the operator "
                         "key that resumes a halted fragment is the key that pauses and resumes the run")


def statement_body(*, run_id: str, action: str, seq: int, issued_at_ms: int) -> dict:
    return {"schema": STATEMENT_SCHEMA, "run_id": str(run_id), "action": str(action), "seq": int(seq),
            "issued_at_ms": int(issued_at_ms)}


def statement_bytes(body: Mapping[str, Any]) -> bytes:
    """The signed bytes: a domain tag, then the five fields as sorted compact JSON."""
    clean = statement_body(run_id=body["run_id"], action=body["action"], seq=body["seq"], issued_at_ms=body["issued_at_ms"])
    return STATEMENT_DOMAIN + json.dumps(clean, sort_keys=True, separators=(",", ":")).encode("utf-8")


def sign_statement(seed: bytes, *, run_id: str, action: str, seq: int, issued_at_ms: int) -> dict:
    """The operator's statement as the tool writes it: the body, the signature, the signing public key."""
    if action not in (ACTION_PAUSE, ACTION_RESUME):
        raise ValueError("action is 'pause' or 'resume'")
    if not 1 <= int(seq) < MAX_SEQ or not 0 <= int(issued_at_ms) < MAX_AT_MS:
        raise ValueError("seq must be in [1, 2^31) and issued_at_ms in [0, 2^52)")
    body = statement_body(run_id=run_id, action=action, seq=seq, issued_at_ms=issued_at_ms)
    sk = SigningKey(bytes(seed))
    return dict(body, sig_hex=sk.sign(statement_bytes(body)).signature.hex(), pubkey_hex=bytes(sk.verify_key).hex())


def sig_to_stats(sig: bytes) -> dict[str, float]:
    sig = bytes(sig)
    if len(sig) != 64:
        raise OperatorPauseError(REFUSED_MALFORMED, "an Ed25519 signature is 64 bytes")
    return {f"{STAT_SIG_PREFIX}{i:02d}": float(int.from_bytes(sig[4 * i:4 * i + 4], "big")) for i in range(SIG_WORDS)}


def sig_from_stats(stats: Mapping[str, Any]) -> bytes | None:
    out = bytearray()
    for i in range(SIG_WORDS):
        raw = stats.get(f"{STAT_SIG_PREFIX}{i:02d}")
        if raw is None:
            return None
        val = float(raw)
        if not val.is_integer() or not 0 <= val < 2 ** 32:
            return None
        out += int(val).to_bytes(4, "big")
    return bytes(out)


def _whole(stats: Mapping[str, Any], name: str, limit: int) -> int | None:
    raw = stats.get(name)
    if raw is None:
        return None
    val = float(raw)
    if not val.is_integer() or not 0 <= val < limit:
        return None
    return int(val)


def is_pause_record(record: Any) -> bool:
    """A stop record (halt_resume.is_stop_record) that says it is the operator's pause."""
    stats = getattr(record, "stats", None) or {}
    return _halt_resume.is_stop_record(record) and float(stats.get(STAT_PAUSE, 0.0) or 0.0) == 1.0


def record_seq(record: Any) -> int | None:
    """The pause seq a pause record names (None when it is no pause record or the number is unusable)."""
    if not is_pause_record(record):
        return None
    return _whole(getattr(record, "stats", None) or {}, STAT_SEQ, MAX_SEQ)


@dataclass(frozen=True)
class Statement:
    action: str
    seq: int
    issued_at_ms: int
    sig: bytes


@dataclass(frozen=True)
class OperatorPauseAuthority:
    """What a home, a learner or a checker needs to judge a pause: the run and the sealed operator key."""
    run_id: str
    pubkey: bytes

    def __post_init__(self) -> None:
        if not isinstance(self.pubkey, (bytes, bytearray)) or len(self.pubkey) != 32:
            raise ValueError("the operator public key is 32 bytes")
        object.__setattr__(self, "pubkey", bytes(self.pubkey))
        object.__setattr__(self, "run_id", str(self.run_id))

    def verify_signature(self, sig: bytes, *, action: str, seq: int, issued_at_ms: int) -> bool:
        body = statement_body(run_id=self.run_id, action=action, seq=seq, issued_at_ms=issued_at_ms)
        try:
            VerifyKey(self.pubkey).verify(statement_bytes(body), bytes(sig))
            return True
        except (BadSignatureError, ValueError, TypeError):
            return False

    def check_statement(self, statement: Any) -> Statement:
        """The statement when it is the sealed operator key's for this run, else OperatorPauseError."""
        if not isinstance(statement, Mapping):
            raise OperatorPauseError(REFUSED_MALFORMED, "a pause statement is a JSON object")
        try:
            if str(statement.get("schema", "")) != STATEMENT_SCHEMA:
                raise OperatorPauseError(REFUSED_MALFORMED, f"the statement's schema is not {STATEMENT_SCHEMA!r}")
            s_run, action = str(statement["run_id"]), str(statement["action"])
            seq, at_ms = statement["seq"], statement["issued_at_ms"]
            if type(seq) is not int or type(at_ms) is not int:
                raise OperatorPauseError(REFUSED_MALFORMED, "seq and issued_at_ms are whole numbers")
            sig = bytes.fromhex(str(statement["sig_hex"]))
        except OperatorPauseError:
            raise
        except (KeyError, ValueError, TypeError) as exc:
            raise OperatorPauseError(REFUSED_MALFORMED, f"the statement cannot be read: {exc!r}") from None
        if action not in (ACTION_PAUSE, ACTION_RESUME) or not 1 <= seq < MAX_SEQ or not 0 <= at_ms < MAX_AT_MS or len(sig) != 64:
            raise OperatorPauseError(REFUSED_MALFORMED, "the statement's action, seq, time or signature is out of range")
        if s_run != self.run_id:
            raise OperatorPauseError(REFUSED_WRONG_RUN, f"the statement names run {s_run!r}; this is {self.run_id!r}")
        if not self.verify_signature(sig, action=action, seq=seq, issued_at_ms=at_ms):
            raise OperatorPauseError(REFUSED_BAD_SIGNATURE, "the statement is not signed by the sealed operator key")
        return Statement(action=action, seq=seq, issued_at_ms=at_ms, sig=sig)

    def record_stats(self, st: Statement) -> dict[str, float]:
        """The marks a pause record carries for the (verified) pause statement ``st``."""
        out = {_halt_resume.STAT_STOP: 1.0, STAT_PAUSE: 1.0, STAT_SEQ: float(st.seq), STAT_AT_MS: float(st.issued_at_ms)}
        out.update(sig_to_stats(st.sig))
        return out

    def verify_record(self, record: Any) -> bool:
        """Whether a pause record carries the operator's signature of the pause statement it names."""
        if not is_pause_record(record):
            return False
        stats = getattr(record, "stats", None) or {}
        seq, at_ms, sig = _whole(stats, STAT_SEQ, MAX_SEQ), _whole(stats, STAT_AT_MS, MAX_AT_MS), sig_from_stats(stats)
        if seq is None or seq < 1 or at_ms is None or sig is None:
            return False
        return self.verify_signature(sig, action=ACTION_PAUSE, seq=seq, issued_at_ms=at_ms)


def authority_from_policy(policy: Any, *, run_id: str) -> OperatorPauseAuthority | None:
    """The authority of a run whose ``legacy_trunk_home`` seals ``operator_pause``, else None."""
    lth = policy.get("legacy_trunk_home", policy) if isinstance(policy, Mapping) else None
    if not isinstance(lth, Mapping) or lth.get(SEALED_KEY) is not True:
        return None
    pub = _halt_resume.sealed_pubkey(lth)
    if pub is None:
        raise ValueError(f"legacy_trunk_home.{SEALED_KEY} is sealed without legacy_trunk_home.{_halt_resume.SEALED_KEY}")
    return OperatorPauseAuthority(run_id=str(run_id), pubkey=pub)


def store_key(run_id: str) -> str:
    """The ONE control-store row of a run that holds the operator's newest pause or resume statement
    (JSON). It needs no protection of its own: the statement is signed. A home that starts later finds it."""
    return f"/{run_id}/trunk/operator_pause"


def learner_fields(policy: Mapping[str, Any] | None) -> dict:
    """``LearnerConfig`` keyword arguments for the sealed policy (``legacy_trunk_home`` as validated, which
    holds the run id); ``{}`` when the run does not seal ``operator_pause``."""
    if not isinstance(policy, Mapping) or policy.get(SEALED_KEY) is not True:
        return {}
    pub = _halt_resume.sealed_pubkey(policy)
    run_id = str(policy.get("run_id", "") or "")
    if pub is None or not run_id:
        raise ValueError(f"legacy_trunk_home.{SEALED_KEY} is sealed but the operator key or the run id is missing")
    return {"operator_pause_pubkey": pub, "operator_pause_run_id": run_id}
