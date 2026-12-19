"""The run's first version of the experts, for owner slots.

Under trusted owner hosts the first version every learner pulls is the one an
owner slot publishes, so the slot must start from the run's real expert bank
(the one the run's genesis export made), not from a placeholder.

A genesis bank here is a directory with one file per expert
(``moe<layer>.expert<e>.genesis``: the two ternary code matrices and their
scales) and ``manifest.cbor`` naming every file with its digest.  A slot
worker loads only its own experts.  The digest of the manifest is sealed in
the run's expert profile (``MESH_EVL_OWNER_HOST_GENESIS``); a slot worker
refuses a bank whose manifest has another digest, a file that does not match
the manifest, and a bank offered when none is sealed.

``write_bank`` is what the run's operator calls on the exported genesis
state (any object that yields, per layer, the code tensors and scales).
"""
from __future__ import annotations

import hashlib
import io
import os
from pathlib import Path
from typing import Any, Iterable, Mapping

SEALED_KEY = "MESH_EVL_OWNER_HOST_GENESIS"
FORMAT = "expert-genesis-bank-v1"


class GenesisBankError(Exception):
    pass


def _file_name(layer: int, expert: int) -> str:
    return f"moe{int(layer)}.expert{int(expert)}.genesis"


ADAPTER_SCALINGS = ("classic", "rslora")


def _adapter_row(adapter: Mapping[str, Any] | None) -> dict[str, Any] | None:
    """The adapter product scale the bank's experts are trained under (rank, alpha, scaling), as the
    genesis export seals it in the learners' recipe; None when the bank names none.  In the manifest
    alpha is the exact hexadecimal form of the float (the record format has no floating point)."""
    if adapter is None:
        return None
    try:
        alpha = adapter["alpha"]
        alpha = float.fromhex(alpha) if isinstance(alpha, str) else float(alpha)
        row = {"rank": int(adapter["rank"]), "alpha": alpha, "scaling": str(adapter["scaling"])}
    except (KeyError, TypeError, ValueError):
        raise GenesisBankError("the bank's adapter record needs rank, alpha and scaling") from None
    if set(adapter) != set(row) or row["rank"] <= 0 or not 0.0 < row["alpha"] < float("inf") or row["scaling"] not in ADAPTER_SCALINGS:
        raise GenesisBankError(f"the bank's adapter record is not usable: {dict(adapter)!r}")
    return row


def _adapter_record(row: Mapping[str, Any]) -> dict[str, Any]:
    return {"rank": int(row["rank"]), "alpha": float(row["alpha"]).hex(), "scaling": str(row["scaling"])}


class BankWriter:
    """Writes a bank one expert at a time (a launch shape's bank does not fit in memory at once).
    ``add`` every expert, then ``finish`` returns the digest to seal (hex)."""

    def __init__(self, out_dir: Path, *, shape: Mapping[str, int], adapter: Mapping[str, Any] | None = None) -> None:
        self.out = Path(out_dir)
        self.out.mkdir(parents=True, exist_ok=True)
        self.shape = {k: int(shape[k]) for k in ("layers", "experts", "inter", "d_in")}
        self.adapter = _adapter_row(adapter)
        self.rows: dict[str, dict[str, Any]] = {}

    def add(self, layer: int, expert: int, up: Any, dn: Any, a_up: float, a_dn: float) -> None:
        import torch

        shape = self.shape
        up = torch.as_tensor(up).to(torch.int8).contiguous()
        dn = torch.as_tensor(dn).to(torch.int8).contiguous()
        if tuple(up.shape) != (int(shape["inter"]), int(shape["d_in"])) or tuple(dn.shape) != (int(shape["d_in"]), int(shape["inter"])):
            raise GenesisBankError(f"moe{layer}.expert{expert}: code shapes {tuple(up.shape)} / {tuple(dn.shape)} do not fit the shape")
        if int(up.abs().max()) > 1 or int(dn.abs().max()) > 1:
            raise GenesisBankError(f"moe{layer}.expert{expert}: codes are not ternary")
        buf = io.BytesIO()
        torch.save({"layer": int(layer), "expert": int(expert), "codes_up": up, "codes_dn": dn,
                    "alpha_up": float(a_up), "alpha_dn": float(a_dn)}, buf)
        raw = buf.getvalue()
        name = _file_name(layer, expert)
        tmp = self.out / (name + ".tmp")
        with open(tmp, "wb") as fh:
            fh.write(raw)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, self.out / name)
        self.rows[f"moe{int(layer)}.expert{int(expert)}"] = {"file": name, "sha256": hashlib.sha256(raw).hexdigest(), "bytes": len(raw)}

    def finish(self, *, complete: bool = True) -> str:
        from mesh.wire import cbor

        shape = self.shape
        if complete and len(self.rows) != shape["layers"] * shape["experts"]:
            raise GenesisBankError(f"the bank holds {len(self.rows)} experts, the shape has {shape['layers'] * shape['experts']}")
        body = cbor.encode({
            "format": FORMAT, "layers": shape["layers"], "experts": shape["experts"],
            "inter": shape["inter"], "d_in": shape["d_in"], "files": self.rows,
            **({"adapter": _adapter_record(self.adapter)} if self.adapter is not None else {}),
        })
        (self.out / "manifest.cbor").write_bytes(body)
        return hashlib.sha256(body).hexdigest()


def write_bank(out_dir: Path, experts: Iterable[tuple[int, int, Any, Any, float, float]], *, shape: Mapping[str, int],
               adapter: Mapping[str, Any] | None = None) -> str:
    """Write a bank from ``(layer, expert, codes_up [inter, d_in], codes_dn [d_in, inter], alpha_up, alpha_dn)``
    rows and return the digest to seal (hex).  ``adapter`` (``{"rank", "alpha", "scaling"}``) records the
    adapter product scale of the run's learners, so that a slot folds their rows under the scale they
    were trained with; the manifest's digest covers it."""
    w = BankWriter(out_dir, shape=shape, adapter=adapter)
    for layer, expert, up, dn, a_up, a_dn in experts:
        w.add(layer, expert, up, dn, a_up, a_dn)
    return w.finish(complete=False)


def sealed_digest(expert_lane_config: Mapping[str, Any] | None) -> str:
    env = (expert_lane_config or {}).get("env") or {}
    return str(env.get(SEALED_KEY, "") or "").strip().lower()


class GenesisBank:
    def __init__(self, bank_dir: Path, *, sealed: str, shape: Mapping[str, int]) -> None:
        from mesh.wire import cbor

        self.dir = Path(bank_dir)
        if not sealed:
            raise GenesisBankError("a genesis bank was given but the sealed expert profile names none")
        try:
            raw = (self.dir / "manifest.cbor").read_bytes()
        except OSError as exc:
            raise GenesisBankError(f"no genesis bank manifest in {self.dir}: {exc}") from None
        if hashlib.sha256(raw).hexdigest() != sealed:
            raise GenesisBankError("the genesis bank's manifest is not the one the run sealed")
        self.manifest = cbor.decode(raw)
        if self.manifest.get("format") != FORMAT or any(
            int(self.manifest[k]) != int(shape[k]) for k in ("layers", "experts", "inter", "d_in")
        ):
            raise GenesisBankError("the genesis bank is for another shape")
        # The adapter product scale of the run's learners, when the bank's writer recorded it (sealed
        # with the manifest's digest); None for a bank that names none.
        self.adapter = _adapter_row(self.manifest.get("adapter")) if "adapter" in self.manifest else None

    def load(self, layer: int, expert: int):
        """``(codes_up, codes_dn, alpha_up, alpha_dn)`` of one expert, checked against the manifest."""
        import torch

        row = (self.manifest.get("files") or {}).get(f"moe{int(layer)}.expert{int(expert)}")
        if row is None:
            raise GenesisBankError(f"the genesis bank has no moe{layer}.expert{expert}")
        raw = (self.dir / str(row["file"])).read_bytes()
        if hashlib.sha256(raw).hexdigest() != str(row["sha256"]):
            raise GenesisBankError(f"genesis file {row['file']} does not match the manifest")
        st = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=False)
        if int(st["layer"]) != int(layer) or int(st["expert"]) != int(expert):
            raise GenesisBankError(f"genesis file {row['file']} holds another expert")
        return st["codes_up"], st["codes_dn"], float(st["alpha_up"]), float(st["alpha_dn"])
