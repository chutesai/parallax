"""The end of a run under sparse additive publication (sealed ``publication_additive.final_exact = 1``).

Under ``publication_additive`` the published state of a fragment is behind the home's exact state by the
remainder R the home carries (``fp32(Pub) + R``; pub_additive.py). When the run ends the home seals the
fragment with a FINAL record whose digest is that of the PUBLISHED state. A model exported from what the
learners hold is the published state: it lacks R, and nothing in the run's records says so.

With ``final_exact`` sealed the lack is never silent and the exact state can be exported:

  1. The home's FINAL record states the remainder: ``final.residual_norm`` (fixed-order double precision),
     ``final.residual_max_abs``, ``final.residual_numel`` and ``final.r0`` .. ``final.r7``, the BLAKE2b-256
     of the remainder's bytes (fp32, little endian, fragment-flat) as eight 32-bit words (a record's
     statistics are numbers). The record is signed like every record, so the remainder is pinned by it.
  2. The home writes a checkpoint at the FINAL version (the published bytes and the state blob that holds
     the remainder, both content-addressed in the signed checkpoint).
  3. ``exact_state_from_checkpoint(final_record, checkpoint, payloads)`` returns ``fp32(Pub) + R`` (one
     IEEE fp32 addition per value) after checking: the checkpoint is of the FINAL record's fragment and
     digest; every payload hashes to its content id and the published bytes to the digest
     (``syncer.restore_state``); the remainder's bytes hash to the words of the FINAL record. Anything
     else is refused (``FinalExportError``): an exporter under this rule never falls back to the published
     state by itself.

Chosen over publishing the remainder as one last exact version: that needs an UPDATE record without
contributors, which the relays' record checks, a successor's replay and both independent checkers would
each have to learn; this needs one statement in the FINAL record and a function that reads a checkpoint.
What it does not do: it is not wired into the terminal export of the learners' weights
(mesh/runtime/terminal_export_driver.py): the exporter there still writes what the learners hold. A run
that seals ``final_exact`` gives the operator the statement of what that export lacks and this function
to build the exact trunk from the homes' final checkpoints.
"""
from __future__ import annotations

import hashlib
from typing import Any, Mapping

import numpy as np
import torch

__all__ = ["FinalExportError", "WORDS", "exact_state", "exact_state_from_checkpoint", "final_stats",
           "remainder_of_final_stats"]

WORDS = tuple(f"final.r{i}" for i in range(8))


class FinalExportError(ValueError):
    """The exact state cannot be exported: the remainder is missing, or is not the one the FINAL record names."""


def _bytes_of(residual: Any) -> bytes:
    t = residual.detach().reshape(-1).cpu() if isinstance(residual, torch.Tensor) else torch.as_tensor(np.asarray(residual)).reshape(-1)
    if t.dtype != torch.float32:
        raise FinalExportError(f"the remainder must be fp32, got {t.dtype}")
    return t.numpy().astype("<f4", copy=False).tobytes()


def final_stats(residual: Any) -> dict[str, float]:
    """What the FINAL record says about the remainder the published state lacks (the home's side)."""
    from mesh.runtime.trunk_syncer.merge import f64_norm
    raw = _bytes_of(residual)
    flat = np.frombuffer(raw, dtype="<f4")
    digest = hashlib.blake2b(raw, digest_size=32).digest()
    out = {"final.residual_norm": f64_norm(flat), "final.residual_max_abs": float(np.abs(flat).max()) if flat.size else 0.0,
           "final.residual_numel": float(flat.size)}
    out.update({name: float(int.from_bytes(digest[4 * i:4 * i + 4], "big")) for i, name in enumerate(WORDS)})
    return out


def remainder_of_final_stats(stats: Mapping[str, Any]) -> dict | None:
    """{"norm", "max_abs", "numel", "cid"} from a FINAL record's statistics; None when the record does not
    state a remainder (the parameter was not sealed) or a word is not a 32-bit integer."""
    if not isinstance(stats, Mapping):
        return None
    words = []
    for name in WORDS:
        raw = stats.get(name)
        if raw is None or isinstance(raw, bool) or not isinstance(raw, (int, float)):
            return None
        value = float(raw)
        if value != value or value != int(value) or not 0 <= int(value) < 2 ** 32:
            return None
        words.append(int(value).to_bytes(4, "big"))
    try:
        return {"norm": float(stats["final.residual_norm"]), "max_abs": float(stats["final.residual_max_abs"]),
                "numel": int(stats["final.residual_numel"]), "cid": b"".join(words).hex()}
    except (KeyError, TypeError, ValueError):
        return None


def exact_state(pub: torch.Tensor, residual: Any, final_record_stats: Mapping[str, Any]) -> torch.Tensor:
    """``fp32(Pub) + R`` (fragment-flat fp32) when R is the remainder the FINAL record names."""
    said = remainder_of_final_stats(final_record_stats)
    if said is None:
        raise FinalExportError("the FINAL record does not state a remainder (publication_additive.final_exact not sealed)")
    if pub.dtype != torch.bfloat16:
        raise FinalExportError(f"the published state must be bf16, got {pub.dtype}")
    raw = _bytes_of(residual)
    if len(raw) != 4 * int(pub.numel()) or said["numel"] != int(pub.numel()):
        raise FinalExportError("the remainder does not have the fragment's size")
    if hashlib.blake2b(raw, digest_size=32).hexdigest() != said["cid"]:
        raise FinalExportError("the remainder is not the one the FINAL record names")
    r = torch.frombuffer(bytearray(raw), dtype=torch.float32)
    return pub.detach().reshape(-1).cpu().float() + r                    # one IEEE addition per value


def exact_state_from_checkpoint(final_record: Any, checkpoint: Any, payloads: Mapping[str, bytes], *, views: Any = None
                                ) -> torch.Tensor:
    """The exact state of a fragment from the home's checkpoint at its FINAL version (see the module text)."""
    from mesh.runtime.trunk_syncer.syncer import ReplayError, restore_state
    rec = final_record if isinstance(final_record, Mapping) else getattr(final_record, "to_dict", lambda: vars(final_record))()
    if not bool(rec.get("final")):
        raise FinalExportError("not a FINAL record")
    try:
        st = restore_state(checkpoint, payloads, views=views)
    except ReplayError as exc:
        raise FinalExportError(f"the checkpoint does not verify: {exc}") from exc
    if int(st.fragment_id) != int(rec.get("fragment_id", -1)) or str(st.digest) != str(rec.get("digest", "")):
        raise FinalExportError("the checkpoint is not of the state the FINAL record seals")
    residual = st.publication_residual
    if residual is None:
        # a fragment that never published an UPDATE: its remainder is zero, and the FINAL record must say so
        # (exact_state checks the zeros against the record's content id like any remainder)
        if st.pub.dtype != torch.bfloat16:
            raise FinalExportError("the checkpoint holds no remainder")
        residual = torch.zeros(int(st.pub.numel()), dtype=torch.float32)
    return exact_state(st.pub, residual, rec.get("stats") or {})
