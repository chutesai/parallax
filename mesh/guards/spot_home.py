"""Spot validation at the trunk home: hand committed work to the spot validator, apply its verdicts.

Nothing here runs unless the sealed `update_guards.spot_validation` key is present AND the home was
started with a reference spool (`--reference-spool`): the home then

  * keeps the bytes of every offer that passed intake in a bounded store beside the spool until the
    spot validator has answered for the offer's round (`SpotOfferStore`; an operator's own
    `--capture-offers-dir` is used instead when given, and is never pruned);
  * after each committed UPDATE record writes ONE request naming the record's beacon and its accepted
    contributions (`<spool>/spot/req/`): who, which offer, the grant window the offer cites, the
    multiplier of its sampling probability from the round's own recorded ledger. It does not decide what
    is replayed and never learns it for the units that matched or were not drawn;
  * reads the answers: every verdict is verified (`spot_verdict.verify_verdict`) and kept under
    `<state dir>/spot_verdicts/`; with `spot_validation: enforce` a MISMATCH verdict becomes the sealed
    number of strikes named in the next record this home commits (`guard.spot.<node>.<verdict id>`,
    `mesh/guards/recorded_ledger.py`), which is where the reputation rule, the ramp and the quarantine
    read it, on this home, on a successor and in an independent checker alike.

A verdict "could_not_replay" decides nothing about the learner; it is counted and kept.
"""
from __future__ import annotations

import json
import logging
import os
import shutil
import threading
import time
from pathlib import Path
from typing import Any, Callable, Mapping

from mesh.guards.offer_capture import OfferCapture
from mesh.guards.spot_stats import PPM
from mesh.guards.spot_verdict import (
    SpotVerdictError, beacon_from_proof, sample_weight, verdict_bytes, verdict_id, verify_verdict,
)

logger = logging.getLogger(__name__)

SPOT_SUBDIR = "spot"
REQUEST_KIND = "spot_units"
_MAX_OPEN_ROUNDS = 4096


def sealed_spot_view(policy: Any) -> dict[str, Any]:
    """The sealed spot keys as the integer map the verdict code reads (from the typed policy)."""
    def ppm(x: float) -> int:
        return int(round(float(x) * PPM))

    out: dict[str, Any] = {
        "spot_validation": str(policy.spot_validation),
        "spot_validator_pubkeys": sorted(str(k) for k in policy.spot_validator_pubkeys),
        "spot_sample_rate_ppm": ppm(policy.spot_sample_rate),
        "spot_weight_young_ppm": ppm(policy.spot_weight_young),
        "spot_weight_unattested_ppm": ppm(policy.spot_weight_unattested),
        "spot_weight_distrusted_ppm": ppm(policy.spot_weight_distrusted),
        "spot_strikes_per_mismatch": int(policy.spot_strikes_per_mismatch),
        "young_ramp_rounds": int(policy.young_ramp_rounds),
    }
    if policy.spot_exact:
        out["spot_exact"] = True
    if getattr(policy, "spot_state_commitment", False):
        out["spot_state_commitment"] = True
    if int(getattr(policy, "spot_audit_every", 0) or 0):
        out["spot_audit_every"] = int(policy.spot_audit_every)
    if getattr(policy, "spot_data_span", False):
        out["spot_data_span"] = True          # with the cadence: the beacon rule of mesh/guards/spot_audit.py (rule B)
    if int(getattr(policy, "spot_audit_steps", 0) or 0):
        out["spot_audit_steps"] = int(policy.spot_audit_steps)
    if getattr(policy, "spot_continuation", False):
        out["spot_continuation"] = True       # the continuation of mesh/guards/spot_chain.py
    for name in ("spot_min_cosine", "spot_min_jaccard", "spot_max_norm_ratio", "spot_min_sign", "spot_min_paired_cosine", "spot_min_probe_gain"):
        if getattr(policy, name) is not None:
            out[f"{name}_ppm"] = ppm(getattr(policy, name))
    return out


_SECOND_PASS = "-b"                 # the id suffix of a round queued again with the drawn offers' bytes


def blob_file(directory: str | os.PathLike, cid: str) -> Path:
    """Where one fetched offer blob of a drawn unit lies for the validator (the name is a digest of the id)."""
    import hashlib
    return Path(directory) / hashlib.sha256(str(cid).encode("utf-8")).hexdigest()


def lane_cids(env: Any) -> dict[str, list[str]]:
    """cls -> [fresh content id, debt content id] of an envelope (object or its stored JSON)."""
    lanes = env.get("lanes") if isinstance(env, Mapping) else getattr(env, "lanes", ())
    out: dict[str, list[str]] = {}
    for ln in lanes or ():
        get = (lambda k, _ln=ln: _ln.get(k, "")) if isinstance(ln, Mapping) else (lambda k, _ln=ln: getattr(_ln, k, ""))
        out[str(get("cls"))] = [str(get("fresh_cid") or ""), str(get("debt_cid") or "")]
    return dict(sorted(out.items()))


def offer_file_name(node_id: Any, offer_id: Any, cids: Mapping[str, Any]) -> str:
    """The file an offer is stored under: a digest of (node, offer id, the lanes' content ids). The offer
    id is the LEARNER's string and a learner may send several offers under one id (other bytes, another
    base version): each distinct content has its own file, and the validator asks for exactly the content
    the home merged."""
    import hashlib

    doc = json.dumps([int(node_id), str(offer_id), {str(k): [str(x) for x in v] for k, v in sorted(cids.items())}],
                     sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(doc.encode("utf-8")).hexdigest()[:40] + ".offer"


class SpotOfferStore(OfferCapture):
    """The offer capture with what the spot validator needs: one file per (node, offer id, content) under
    the offer's base version, that nothing overwrites; at most `per_node_slots` files of one node for one
    fragment and base version (the relays' own cap on what one learner may park for a round: an identity
    cannot crowd the store, and cannot push its own merged offer out of it); rounds the validator has
    answered for are removed and their bytes given back to the bound. The store holds every offer of the
    rounds not yet answered: size `max_bytes` to learners x fragments x offer bytes x the rounds kept."""

    per_node_slots = 4

    def on_intake(self, fragment_id: int, env: Any, lanes: Mapping[str, tuple[bytes, bytes]], weight: float) -> bool:
        import struct

        from mesh.guards.offer_capture import MAGIC, _jsonable

        try:
            fid = int(fragment_id)
            blobs: list[tuple[str, bytes]] = []
            for cls_name in sorted(lanes):
                fresh, debt = lanes[cls_name]
                blobs.append((f"{cls_name}.fresh", bytes(fresh or b"")))
                if debt:
                    blobs.append((f"{cls_name}.debt", bytes(debt)))
            header = {"v": 1, "captured_unix_ms": int(time.time() * 1000), "fragment_id": fid, "weight": float(weight),
                      "envelope": _jsonable(env), "blobs": [{"name": n, "length": len(b)} for n, b in blobs]}
            head = json.dumps(header, sort_keys=True, separators=(",", ":")).encode("utf-8")
            size = len(MAGIC) + 4 + len(head) + sum(len(b) for _n, b in blobs)
            with self._lock:
                out_dir = self.directory / f"f{fid}" / f"v{int(env.version)}"
                path = out_dir / offer_file_name(env.node_id, env.offer_id, lane_cids(env))
                if path.exists():
                    return False                      # these very bytes are already held
                slot_key = (fid, int(env.version), int(env.node_id))
                counts = self.__dict__.setdefault("_slots", {})
                if counts.get(slot_key, 0) >= int(self.per_node_slots):
                    self.__dict__["slots_refused"] = int(self.__dict__.get("slots_refused", 0)) + 1
                    return False
                counts[slot_key] = counts.get(slot_key, 0) + 1
                while len(counts) > 262144:
                    counts.pop(next(iter(counts)))
                if self.offers_written >= self.max_offers or self.bytes_written + size > self.max_bytes:
                    if not self.stopped_reason:
                        self.stopped_reason = "the store is full (the spot validator has not answered)"
                        logger.warning("spot validation: offer store full; offers arriving now cannot be replayed")
                        self._save_state()
                    return False
                out_dir.mkdir(parents=True, exist_ok=True)
                tmp = path.with_suffix(".offer.tmp")
                with open(tmp, "wb") as fh:
                    fh.write(MAGIC)
                    fh.write(struct.pack(">I", len(head)))
                    fh.write(head)
                    for _n, b in blobs:
                        fh.write(b)
                os.replace(tmp, path)
                self.bytes_written += size
                self.offers_written += 1
                if self.offers_written % 64 == 0:
                    self._save_state()
            return True
        except Exception as exc:  # noqa: BLE001 - the store never disturbs the home
            self._fail("writing an offer", exc)
            return False

    def prune_below(self, fragment_id: int, base_version: int) -> int:
        """Remove the stored offers of a fragment whose base version is below `base_version`."""
        freed = n = 0
        try:
            dirs = [d for d in (self.directory / f"f{int(fragment_id)}").glob("v*") if d.name[1:].isdigit() and int(d.name[1:]) < int(base_version)]
        except OSError:
            return 0
        for d in dirs:
            for f in list(d.glob("*.offer")):
                try:
                    size = f.stat().st_size
                    f.unlink()
                    freed += size
                    n += 1
                except OSError:
                    continue
            try:
                d.rmdir()
            except OSError:
                pass
        if n:
            with self._lock:
                self.bytes_written = max(0, self.bytes_written - freed)
                self.offers_written = max(0, self.offers_written - n)
                if self.stopped_reason:
                    self.stopped_reason = ""          # there is room again
                self._save_state()
        return n

    def on_commit(self, fragment_id: int, record: Any) -> bool:   # the commit lines are the capture's, not ours
        return False


class SpotHome:
    def __init__(self, policy: Any, spool: Any, *, state_dir: str | os.PathLike | None = None) -> None:
        self.policy = policy
        self.sealed = sealed_spot_view(policy)
        self.enforce = str(policy.spot_validation) == "enforce"
        self.spool = spool
        self.run_id = ""
        self.beacon_fn: Callable[[int, Any], tuple[str, str] | None] | None = None
        self.attested_fn: Callable[[int], bool | None] | None = None
        self.offers_dir: str = ""
        self.offer_store: SpotOfferStore | None = None
        self.state_dir = Path(state_dir) if state_dir else None
        self._lock = threading.Lock()
        self._open: dict[str, dict[str, Any]] = {}     # request id -> {"fragment_id", "bases", "units": {offer_id: node}}
        self._merged: dict[tuple[int, int], dict[str, dict[str, Any]]] = {}   # (fragment, produced version) -> offer id -> what was merged
        self.class_of_node: Callable[[int], str | None] | None = None       # the admission record's attestation class (an internal lane)
        # The offers' bytes. `fetch_blob` set (the home's own read of the relays' RETAINED packets, by content
        # id): nothing is stored at intake; when the validator answers which content ids it drew, exactly
        # those are fetched into `<spool>/blobs` for the second pass and removed after the verdicts. Unset:
        # the home's own offer store (`offer_store`), as before.
        self.fetch_blob: Callable[[str], bytes] | None = None
        self._bodies: dict[str, dict[str, Any]] = {}                        # request id -> its body, until answered
        self.metrics: dict[str, int] = {}
        self.events: list[dict[str, Any]] = []

    def _inc(self, key: str, n: int = 1) -> None:
        self.metrics[key] = self.metrics.get(key, 0) + int(n)

    def note_offer(self, fragment_id: int, produced: int, env: Any) -> None:
        """The guard is about to merge this offer into the round that becomes `produced`: remember its
        base version, its lanes' content ids and its state commitment. The validator is told exactly
        these, so it can only ever replay the bytes that were merged."""
        key = (int(fragment_id), int(produced))
        with self._lock:
            per = self._merged.setdefault(key, {})
            per[str(env.offer_id)] = {"node_id": int(env.node_id), "base_version": int(env.version), "cids": lane_cids(env),
                                      "state_root": str(getattr(env, "state_root", "") or "")}
            if self.fetch_blob is not None:
                from mesh.guards.offer_capture import _jsonable
                per[str(env.offer_id)]["envelope"] = _jsonable(env)     # the signed header (no bytes), as an offer capture writes it
            while len(self._merged) > _MAX_OPEN_ROUNDS:
                self._merged.pop(next(iter(self._merged)))

    def _attested(self, node_id: int) -> bool | None:
        if self.attested_fn is not None:
            return self.attested_fn(node_id)
        if self.class_of_node is not None:
            from mesh.guards.spot_verdict import ATTESTED_CLASSES
            cls_name = self.class_of_node(node_id)
            return None if cls_name is None else (str(cls_name) in ATTESTED_CLASSES)
        return None

    # ---- after a commit ---------------------------------------------------------------------------
    def on_commit(self, engine: Any, fragment_id: int, record: Any) -> None:
        from mesh.runtime.trunk_syncer.wire import ACCEPTED, KIND_UPDATE

        if str(getattr(record, "kind", "")) != KIND_UPDATE or bool(getattr(record, "final", False)):
            return
        fid, ver = int(fragment_id), int(record.version)
        rows = [c for c in getattr(record, "contributors", ()) if str(getattr(c, "disposition", "")) == ACCEPTED]
        if not rows:
            return
        beacon = None
        if self.beacon_fn is not None:
            try:
                beacon = self.beacon_fn(fid, record)
            except Exception as exc:  # noqa: BLE001
                logger.warning("spot validation: no beacon for fragment %d version %d: %s", fid, ver, exc)
        if beacon is None:
            self._inc("rounds_without_beacon")
            return
        units = []
        for c in rows:
            nid, oid = int(c.node_id), str(c.offer_id)
            ramp, action = 1 << 30, "normal"
            if getattr(engine, "recorded", None) is not None:
                try:
                    read = engine.ledger_read(fid, ver, str(nid))
                    ramp, action = int(read.ramp_rounds), str(read.action)
                except Exception:  # noqa: BLE001
                    pass
            try:
                attested = self._attested(nid)
            except Exception:  # noqa: BLE001
                attested = None
            weight, reasons = sample_weight(self.sealed, ramp_rounds=ramp, action=action, attested=attested)
            gmeta = dict(getattr(engine, "_offer_grant_meta", {}).get(oid) or {})
            gids = tuple(str(g) for g in (gmeta.get("grant_ids") or ()))
            window = None
            try:
                window = engine._window_of(gids)  # noqa: SLF001 (the guard's own lookup of a completed grant's blocks)
            except Exception:  # noqa: BLE001
                window = None
            with self._lock:
                merged = dict((self._merged.get((fid, ver)) or {}).get(oid) or {})
            if merged and int(merged.get("node_id", nid)) != nid:
                merged = {}
            units.append({
                "base_version": (int(merged["base_version"]) if merged else None), "offer_cids": (merged.get("cids") if merged else None),
                "state_root": str(merged.get("state_root", "")) if merged else "",
                "node_id": nid, "incarnation": int(getattr(c, "incarnation", 0)), "offer_id": oid,
                "c_steps": int(getattr(c, "c_steps", 0)), "c_tokens": int(getattr(c, "c_tokens", 0)),
                "weight_ppm": int(weight), "weight_reasons": reasons, "grant_ids": list(gids),
                "interval": (dict(window[1]) if window else None),
                **({"envelope": merged["envelope"]} if merged.get("envelope") else {}),
            })
        body = {
            "run_id": str(self.run_id), "fragment_id": fid, "record_version": ver, "beacon_kind": beacon[0],
            "beacon": beacon[1], "units": units, "offers_dir": str(self.offers_dir), "sealed": dict(self.sealed),
        }
        if self.fetch_blob is not None:
            body["offer_source"] = "relay"
            body["offers_dir"] = ""
        if bool(getattr(self.policy, "loss_probe_enabled", False)):
            from mesh.guards.loss_probe_service import SYNTHETIC_OBJECTIVE_BIAS
            body["objective_bias"] = SYNTHETIC_OBJECTIVE_BIAS  # read only by the synthetic backend, as layer 4 does
        rid = f"spot-f{fid}-v{ver}"
        try:
            self.spool.submit(rid, REQUEST_KIND, body)
        except Exception as exc:  # noqa: BLE001
            self._inc("requests_not_queued")
            logger.warning("spot validation: request %s not queued: %s", rid, exc)
            return
        with self._lock:
            self._open[rid] = {"fragment_id": fid, "record_version": ver, "units": {u["offer_id"]: u["node_id"] for u in units}}
            while len(self._open) > _MAX_OPEN_ROUNDS:
                self._open.pop(next(iter(self._open)))
            if self.fetch_blob is not None:
                self._bodies[rid] = body
                while len(self._bodies) > _MAX_OPEN_ROUNDS:
                    self._bodies.pop(next(iter(self._bodies)))
            self._merged.pop((fid, ver), None)
        self._inc("rounds_submitted")
        self._inc("units_submitted", len(units))

    # ---- answers ----------------------------------------------------------------------------------
    def poll(self, engine: Any) -> int:
        n = 0
        try:
            results = list(self.spool.take_results())
        except Exception as exc:  # noqa: BLE001
            logger.warning("spot validation: results unreadable: %s", exc)
            return 0
        for doc, _payload in results:
            n += 1
            try:
                self.on_result(engine, doc)
            except Exception as exc:  # noqa: BLE001
                self._inc("results_not_applied")
                logger.warning("spot validation: result %s not applied: %s", doc.get("id"), exc)
        return n

    def on_result(self, engine: Any, doc: Mapping[str, Any]) -> None:
        rid = str(doc.get("id", ""))
        with self._lock:
            opened = self._open.pop(rid, None)
        if not doc.get("ok"):
            self._inc("rounds_failed")
            logger.warning("spot validation: request %s failed: %s", rid, doc.get("error"))
            return
        if doc.get("want") and self.fetch_blob is not None:
            self._second_pass(rid, opened, [str(c) for c in doc["want"]])
            return
        self._inc("rounds_answered")
        if rid.endswith(_SECOND_PASS):
            self._drop_blobs(rid)
        for raw in doc.get("verdicts") or ():
            self.apply_verdict(engine, raw, opened=opened)
        if self.offer_store is not None:
            # An offer of base b can still be admitted `max_version_lag` rounds later: keep that many bases
            # behind the answered record, drop what is older.
            keep = 2 + max(0, int(getattr(self.policy, "max_version_lag", 2)))
            self.offer_store.prune_below(int(doc.get("fragment_id", -1)), int(doc.get("record_version", 0)) - keep)

    def _second_pass(self, rid: str, opened: Mapping[str, Any] | None, want: list[str]) -> None:
        """The validator drew units of this round and names the content ids it needs: fetch exactly these
        from the relays' retained packets (what the home itself merged from), check each against its id, and
        queue the round again with the bytes beside it. A packet the relays no longer retain is named, and
        its unit becomes `could_not_replay`."""
        from mesh.runtime.trunk_syncer.wire import cid_of

        with self._lock:
            body = self._bodies.pop(rid, None)
        if body is None:
            self._inc("second_pass_without_the_request")       # this process was restarted in between
            return
        directory = Path(self.spool.root) / "blobs" / rid
        directory.mkdir(parents=True, exist_ok=True)
        missing: list[str] = []
        for cid in want[: 4 * 64]:
            try:
                blob = bytes(self.fetch_blob(cid))
            except Exception as exc:  # noqa: BLE001
                blob = b""
                logger.warning("spot validation: retained packet %s not fetched: %s", cid[:24], exc)
            if not blob or cid_of(blob) != cid:
                missing.append(cid)
                self._inc("retained_packets_unavailable")
                continue
            tmp = blob_file(directory, cid).with_suffix(".tmp")
            tmp.write_bytes(blob)
            os.replace(tmp, blob_file(directory, cid))
            self._inc("retained_packets_fetched")
            self._inc("retained_bytes_fetched", len(blob))
        second = dict(body, blobs_dir=str(directory), blobs_unavailable=missing)
        rid2 = rid + _SECOND_PASS
        try:
            self.spool.submit(rid2, REQUEST_KIND, second)
        except Exception as exc:  # noqa: BLE001
            self._inc("requests_not_queued")
            logger.warning("spot validation: second pass %s not queued: %s", rid2, exc)
            return
        with self._lock:
            if opened is not None:
                self._open[rid2] = dict(opened)
        self._inc("second_passes")

    def _drop_blobs(self, rid2: str) -> None:
        import shutil
        shutil.rmtree(Path(self.spool.root) / "blobs" / rid2[: -len(_SECOND_PASS)], ignore_errors=True)

    def apply_verdict(self, engine: Any, raw: Any, *, opened: Mapping[str, Any] | None = None) -> str:
        """Verify, keep and (enforce, mismatch) strike. Returns what was done."""
        try:
            v = verify_verdict(raw, pubkeys=self.sealed["spot_validator_pubkeys"], run_id=(self.run_id or None), sealed=self.sealed)
        except SpotVerdictError as exc:
            self._inc("verdicts_refused")
            self._inc(f"verdicts_refused:{exc.reason}")
            logger.error("ALARM spot validation: a verdict did not verify (%s); nothing follows from it", exc)
            return "refused"
        vid = verdict_id(v)
        if opened is not None and opened.get("units", {}).get(v["offer_id"]) != v["node_id"]:
            self._inc("verdicts_for_a_unit_not_asked")
            logger.error("ALARM spot validation: verdict %s names a unit this home did not ask about; nothing follows from it", vid)
            return "refused"
        # Whatever this process remembers (a restart forgets what it asked): the unit must be an accepted
        # contribution of that node in a record this home's ledger holds.
        recorded = getattr(engine, "recorded", None)
        if recorded is not None and not recorded.holds_acceptance(str(v["node_id"]), int(v["fragment_id"]), int(v["record_version"])):
            self._inc("verdicts_for_a_unit_no_held_record_accepts")
            logger.error("ALARM spot validation: verdict %s names fragment %s version %s node %s, which no record this home holds "
                         "accepts; nothing follows from it", vid, v["fragment_id"], v["record_version"], v["node_id"])
            return "refused"
        self._inc(f"verdicts_{v['result']}")
        self._keep(vid, v)
        event = {"t": round(time.time(), 2), "vid": vid, "result": v["result"], "reason": v["reason"], "node_id": v["node_id"],
                 "fragment_id": v["fragment_id"], "record_version": v["record_version"], "failed": v["failed"],
                 "stats": v["stats"], "replay_ms": v["replay_ms"], "p_ppm": v["p_ppm"], "weight_reasons": v["weight_reasons"]}
        struck = False
        if v["result"] == "mismatch" and self.enforce:
            struck = self.strike(engine, str(v["node_id"]), vid)
        event["struck"] = bool(struck)
        with self._lock:
            self.events.append(event)
            del self.events[:-4096]
        if self.state_dir is not None:
            try:
                with (self.state_dir / "spot_events.jsonl").open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(event, sort_keys=True) + "\n")
            except OSError as exc:
                logger.warning("spot validation: event not written: %s", exc)
        return "struck" if struck else "kept"

    def strike(self, engine: Any, identity: str, vid: str) -> bool:
        n = max(1, int(self.sealed["spot_strikes_per_mismatch"]))
        recorded = getattr(engine, "recorded", None)
        if recorded is None:
            return False        # sealed enforce requires the recorded ledger (validate_policy); never reached
        with engine._lock:  # noqa: SLF001
            fresh = recorded.note_spot_strike(identity, vid, n)
        if not fresh:
            return False
        self._inc("mismatch_strikes", n)
        try:
            engine.escrow.slash(identity)
        except Exception:  # noqa: BLE001
            pass
        if engine.policy.reputation_enabled:
            for k in range(1, n + 1):       # the home's own tracker (status pages); decisions read the recorded ledger
                engine.reputation.record_rejection(identity, round_id=-(int(vid[:12], 16) * 100 + k), reason="guard_spot_mismatch", dedup_round=False)
        logger.error("ALARM spot validation: node %s offered what a trusted replay does not reproduce (verdict %s); %d strike(s) "
                     "enter the next record", identity, vid, n)
        return True

    def _keep(self, vid: str, v: Mapping[str, Any]) -> None:
        if self.state_dir is None:
            return
        try:
            d = self.state_dir / "spot_verdicts"
            d.mkdir(parents=True, exist_ok=True)
            tmp = d / f".{vid}.tmp"
            tmp.write_bytes(verdict_bytes(v))
            os.replace(tmp, d / f"{vid}.json")
        except OSError as exc:
            logger.warning("spot validation: verdict %s not kept: %s", vid, exc)

    def reapply_kept(self, engine: Any) -> int:
        """After a restart: mismatch verdicts kept here that no record this home holds names yet."""
        if self.state_dir is None or not self.enforce:
            return 0
        n = 0
        for f in sorted((self.state_dir / "spot_verdicts").glob("*.json")) if (self.state_dir / "spot_verdicts").is_dir() else ():
            try:
                v = verify_verdict(json.loads(f.read_text(encoding="utf-8")), pubkeys=self.sealed["spot_validator_pubkeys"],
                                   run_id=(self.run_id or None), sealed=self.sealed)
            except (SpotVerdictError, ValueError, OSError):
                continue
            if v["result"] == "mismatch" and self.strike(engine, str(v["node_id"]), verdict_id(v)):
                n += 1
        return n

    def status(self) -> dict[str, Any]:
        with self._lock:
            return {"mode": self.sealed["spot_validation"], "metrics": dict(self.metrics), "open_rounds": len(self._open),
                    "offers_dir": str(self.offers_dir)}


def load_kept_verdicts(directory: str | os.PathLike) -> list[dict[str, Any]]:
    """Every verdict file under a home's `spot_verdicts` directory (for a checker)."""
    out = []
    d = Path(directory)
    for f in sorted(d.glob("*.json")) if d.is_dir() else ():
        try:
            out.append(json.loads(f.read_text(encoding="utf-8")))
        except (OSError, ValueError):
            continue
    return out


class _Both:
    """Two offer sinks behind the home's one hook (an operator's capture and the spot store)."""

    def __init__(self, *sinks: Any) -> None:
        self.sinks = sinks

    def on_intake(self, *a: Any, **kw: Any) -> bool:
        return any([bool(s.on_intake(*a, **kw)) for s in self.sinks])

    def on_commit(self, *a: Any, **kw: Any) -> bool:
        return any([bool(s.on_commit(*a, **kw)) for s in self.sinks])

    def status(self) -> dict[str, Any]:
        return self.sinks[0].status()


def attach_spot_validation(home: Any, reference_spool: str, *, capture_dir: str = "",
                           class_of_node: Callable[[int], str | None] | None = None, class_directory: Any = None,
                           offers_from: str = "relay") -> bool:
    """The home's one hook (`ops/a1/run_syncer_home.py`): wire spot validation when it is sealed and a
    reference spool was given. Returns whether anything was attached."""
    engine = getattr(home, "update_guards", None)
    if engine is None or not reference_spool or str(getattr(engine.policy, "spot_validation", "off")) == "off":
        return False
    from mesh.guards.reference_queue import ReferenceSpool

    root = Path(reference_spool) / SPOT_SUBDIR
    spot = SpotHome(engine.policy, ReferenceSpool(root), state_dir=getattr(engine, "_state_dir", None))
    ro = getattr(home, "_verified_run_object", None) or getattr(home, "_oa_run_object", None) or {}
    spot.run_id = str(ro.get("run_id", "") if isinstance(ro, Mapping) else "") or str(getattr(getattr(home, "cfg", None), "run_id", ""))
    # The validator reads its own store, never the operator's analysis capture: the capture names a file
    # after the learner's offer id with characters replaced, which a learner can make collide.
    fetch = getattr(getattr(home, "transport", None), "fetch_blob", None)
    if callable(fetch) and offers_from != "store":
        # The offers stay where they already are: the relays retain every packet a home merged from until
        # the round's checkpoint is replicated. Nothing is copied at intake; the drawn ones are read later.
        spot.fetch_blob = fetch
    else:
        store_dir = root / "offers"
        store = SpotOfferStore(store_dir, max_bytes=8 * 1024 * 1024 * 1024, views=getattr(home, "views", None))
        other = getattr(home.syncer, "offer_capture", None)
        home.syncer.offer_capture = store if other is None else _Both(other, store)
        spot.offer_store = store
        spot.offers_dir = str(store_dir)
    _ = capture_dir
    auth = getattr(home.transport, "_home_auth", None) or getattr(home.transport, "home_auth", None)
    if auth is not None:
        from mesh.runtime.backbone import trunk_auth as TA
        from mesh.runtime.backbone import trunk_home as th

        def _beacon(_fid: int, record: Any) -> tuple[str, str] | None:
            (_hdr, value), = auth.record_proof_metadata(th.check_record(record))
            return beacon_from_proof(json.loads(value))

        _ = TA  # the proof's own module: the beacon is exactly what a relay serves beside the record
        spot.beacon_fn = _beacon
    # The attestation class of a contributor (an internal lane): given by the caller, or found on the home
    # under the name the integration lane wires (`attestation_class_of_node`). Without one the multiplier
    # for classes without attestation never applies, and the log line below says so.
    # `class_directory`: the trunk lane's object of the attestation lane (`class_of(node id)` gives (class,
    # release); a revoked or expired record and an identity nobody linked come back as a class that is not
    # an attested one, so they are drawn at the higher rate).
    if class_of_node is None and class_directory is not None:
        def class_of_node(node_id: int, _d: Any = class_directory) -> str | None:
            got = _d.class_of(int(node_id))
            return str(got[0] if isinstance(got, (tuple, list)) else got)
    spot.class_of_node = class_of_node or getattr(home, "attestation_class_of_node", None)
    engine.attach_spot(spot)
    if spot.class_of_node is None and int(spot.sealed.get("spot_weight_unattested_ppm", PPM)) > PPM:
        logger.error("ALARM spot validation: spot_weight_unattested_ppm is sealed and this home has no attestation class "
                     "directory: no identity is drawn at the higher rate")
    logger.info("home spot validation=%s rate=%s offers=%s beacon=%s", spot.sealed["spot_validation"],
                spot.sealed["spot_sample_rate_ppm"], (spot.offers_dir or "the relays' retained packets"), "record signature" if auth is not None else "NONE (nothing is sampled)")
    return True


def cleanup_store(directory: str | os.PathLike) -> None:
    shutil.rmtree(directory, ignore_errors=True)
