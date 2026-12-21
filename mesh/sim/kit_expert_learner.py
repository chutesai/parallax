"""A simulated learner's part in the kit's expert lane.

The simulator's synthetic learner (mesh/participant/backends/synthetic) is the
real learner entry without a model: it is admitted by the validators, holds a
relay-vouched session and speaks the real wire protocols.  Its own expert
exercise sends an opaque payload that only the simulator's stand-in owner can
read.  This module gives it the kit's expert lane instead, so that a real kit
owner can be driven by simulated learners:

* pull expert versions from a relay (``SyncExperts``), decode every keyframe
  and patch with the kit's state codec, and check each against its checksum;
* for the experts it "routes" to, build evidence in the kit's wire format at
  the sealed codec and width (launch profile: 589,824 values per item) on the
  version and checksum it holds, sign the delivery with its own key and
  session proof, and deliver it to the owner slot of each expert;
* keep, for an independent checker, a record of every item it delivered and
  the relay's answer.

It never folds anything and never plays an owner.

Two ways in:

* ``exercise(learner, step)`` is called from the synthetic learner's expert
  exercise when its behaviour asks for kit evidence (a one-line hook there);
* ``python -m mesh.sim.kit_expert_learner --spec <file>`` runs ONE learner in
  its own process from a key and session-proof it is given (component tests).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence


def evidence_vector(*, factor_width: int, layer: int, expert: int, version: int, composer_id: int, magnitude: float):
    """A factor row that moves parameters: a direction shared by everyone who
    contributes to (expert, version) plus a per-learner part, so that the fold
    of a cohort is coherent and really changes ternary codes."""
    import torch

    g_common = torch.Generator().manual_seed(9_000_001 + layer * 100_000 + expert * 1_000 + version * 17)
    g_own = torch.Generator().manual_seed(
        (composer_id * 2654435761 + layer * 97 + expert * 13 + version * 7) & 0x7FFFFFFF
    )
    common = torch.randn(factor_width, generator=g_common, dtype=torch.float32) * float(magnitude)
    own = torch.randn(factor_width, generator=g_own, dtype=torch.float32) * (float(magnitude) * 0.18)
    return (common + own).to(torch.bfloat16)


class KitExpertLearner:
    def __init__(
        self,
        *,
        stub: Any,
        run_id: str,
        composer_id: int,
        seed: bytes,
        participant_id: str,
        incarnation: int,
        proof_fn: Callable[[], bytes],
        policy: Any,
        layers: int,
        experts: int,
        d_in: int,
        inter: int,
        rank: int,
        slots: int,
        fleet_size: int = 0,
        magnitude: float = 0.85,
        record_path: Path | None = None,
        decode: bool = True,
        session_fn: Callable[[], tuple[bytes | None, int]] | None = None,
    ) -> None:
        self.stub = stub
        self.run_id = str(run_id)
        self.cid = int(composer_id)
        self.seed = bytes(seed)
        self.pid = str(participant_id)
        self.inc = int(incarnation)
        self.proof_fn = proof_fn
        # The session's proof and composer id read together (one session, never the proof
        # of one and the id of another); None for a learner given a fixed id and proof file.
        self.session_fn = session_fn
        self.policy = policy
        self.layers, self.experts = int(layers), int(experts)
        self.d_in, self.inter, self.rank = int(d_in), int(inter), int(rank)
        self.slots = int(slots)
        self.fleet_size = int(fleet_size or getattr(policy, "sample_fleet_size", 0) or 0)
        self.magnitude = float(magnitude)
        self.factor_width = 2 * self.rank * (self.inter + self.d_in)
        self.decode = bool(decode)
        self.versions: dict[str, tuple[int, str]] = {}
        self.codes: dict[str, Any] = {}
        self.seq_by_key: dict[str, int] = {}
        self.sent_version: dict[str, int] = {}
        self.record_path = record_path
        self._record_fh = open(record_path, "a", encoding="utf-8") if record_path else None
        # For the independent checker: the hash of the parameters decoded for
        # every version installed, and a signed record of every item delivered.
        self.code_hashes: dict[str, dict[str, str]] = {}
        self.signed_path = None
        self._signed_fh = None
        if record_path is not None:
            self.signed_path = Path(str(record_path).replace(".evidence.jsonl", ".signed.jsonl"))
            self._signed_fh = open(self.signed_path, "a", encoding="utf-8")
        self.routed: set[tuple[int, int]] = set()
        # Under a sealed learner census (mesh/runtime/expert_census.py): the records the relay
        # showed, verified with the run object, and this learner's count of each version's re-draws.
        self.census_view = None
        self.census_book = None
        self._census_asked_at = 0.0
        self.peer = None                      # an ExpertDeltaClient when the profile seals the peer transport
        self.agg = None                       # an AggPeer when the profile seals group aggregation
        self._peer_install_lock = threading.Lock()
        self.first_sync: dict[str, Any] = {}
        self.composer_id_changes: list[dict] = []
        self.longest_pull_s = 0.0
        self.refused_log: list[dict] = []
        self.stats = {
            "sync_calls": 0, "sync_items": 0, "sync_bytes": 0, "sync_ms": [], "decode_errors": 0,
            "versions_installed": 0, "evidence_items": 0, "evidence_bytes": 0, "evidence_batches": 0,
            "deliver_refused": {}, "deliver_errors": 0, "not_in_cohort": 0, "deliver_ms": [],
            "lease_renewals_during_pulls": 0, "rows_made_under_a_new_id_before_send": 0,
        }

    # -- census -----------------------------------------------------------
    def use_census(self, run_object: Mapping[str, Any]) -> bool:
        """Draw the evidence cohort from the validators' signed learner census when the run
        seals it (nothing happens otherwise).  The run object is what the records are checked with."""
        from mesh.runtime import expert_census as _EC

        rule = _EC.census_policy(run_object)
        if rule is None:
            return False
        self.census_view = _EC.CensusView(None, run_object)
        self.census_book = _EC.LearnerCohortBook(rule)
        self.stats.setdefault("census_records_taken", 0)
        self.stats.setdefault("census_calls", 0)
        return True

    def _census_metadata(self) -> list:
        from mesh.runtime import expert_census as _EC

        return [(_EC.REQUEST_METADATA_KEY, str(int(self.census_view.current().epoch)))]

    def _take_census_item(self, item) -> bool:
        if str(getattr(item, "kind", "") or "") != "expert_census":
            return False
        if self.census_view is not None:
            before = self.census_view.current().epoch
            self.census_view.take(bytes(item.payload))
            if self.census_view.current().epoch > before:
                self.stats["census_records_taken"] = self.stats.get("census_records_taken", 0) + 1
        return True

    def refresh_census(self, *, min_interval_s: float | None = None) -> None:
        """Ask the relay for a newer census record and nothing else (for a learner whose versions
        do not come from the relay's own call, and between pulls)."""
        if self.census_view is None:
            return
        from mesh.runtime import expert_census as _EC
        from mesh.runtime.backbone import backbone_pb2 as pb

        every = float(self.census_book.rule.epoch_s) / 2.0 if min_interval_s is None else float(min_interval_s)
        now = time.monotonic()
        if now - self._census_asked_at < every:
            return
        self._census_asked_at = now
        self.stats["census_calls"] = self.stats.get("census_calls", 0) + 1
        req = pb.SyncExpertsRequest(run_id=self.run_id, composer_id=self.cid, want_all=False, max_bytes=1 << 16)
        try:
            for msg in self.stub.SyncExperts(req, timeout=30.0,
                                             metadata=self._census_metadata() + [(_EC.ONLY_METADATA_KEY, "1")]):
                for item in msg.items:
                    self._take_census_item(item)
        except Exception:  # noqa: BLE001 - the last verified census stands
            self.stats["census_call_errors"] = self.stats.get("census_call_errors", 0) + 1

    # -- versions ---------------------------------------------------------
    def sync(self, *, keys: Sequence[str] | None = None, max_bytes: int = 64 * 1024 * 1024, rounds: int = 64,
             budget_s: float | None = None) -> int:
        """Pull what the relay has that this learner lacks.  Returns items received.

        ``budget_s`` (default: the learner's ``pull_budget_s``, 10 s): once the learner holds a version of every key it asked for, stop asking for
        further pages after this many seconds (0 = no limit).  A relay that answers slowly returns
        short pages marked incomplete, and new versions arrive while a page is read: without a
        limit a learner that already holds everything stayed in this loop for minutes and
        contributed nothing meanwhile (256 learners at launch shape)."""
        t_sync0 = time.monotonic()
        if budget_s is None:
            budget_s = float(getattr(self, "pull_budget_s", 10.0))
        import torch

        from mesh.runtime.async_expert_state import ExpertStateArtifact
        from mesh.runtime.backbone import backbone_pb2 as pb
        from mesh.runtime.federated_relora_state import decode_federated_expert_state

        total = 0
        for _ in range(max(1, int(rounds))):
            md = self._census_metadata() if self.census_view is not None else []
            if self.census_view is not None:
                self._census_asked_at = time.monotonic()
            if keys is None:
                # Everything the relay holds.
                have = [
                    pb.StateHave(wire_key=wk, version=int(v), checksum=str(cs))
                    for wk, (v, cs) in self.versions.items()
                ]
            else:
                # Only the experts this learner needs: a key it does not hold
                # yet is named at version -1.
                have = [
                    pb.StateHave(
                        wire_key=wk,
                        version=int(self.versions.get(wk, (-1, ""))[0]),
                        checksum=str(self.versions.get(wk, (-1, ""))[1]),
                    )
                    for wk in keys
                ]
                if not have:
                    return 0
            req = pb.SyncExpertsRequest(
                run_id=self.run_id, composer_id=self.cid, want_all=(keys is None), max_bytes=int(max_bytes),
                accept_jump_patches=True, have=have,
            )
            t0 = time.monotonic()
            got = 0
            truncated = False
            missed = False
            for msg in self.stub.SyncExperts(req, timeout=120.0, metadata=md or None):
                if msg.done and msg.truncated:
                    truncated = True
                for item in msg.items:
                    if self._take_census_item(item):
                        continue
                    payload = bytes(item.payload)
                    if not payload and item.cid:
                        try:
                            payload = b"".join(
                                bytes(ch.payload)
                                for ch in self.stub.FetchBlob(pb.BlobRequest(run_id=self.run_id, cid=str(item.cid)), timeout=120.0)
                            )
                        except Exception as exc:  # noqa: BLE001
                            # The relay no longer holds this version: it was superseded (and collected)
                            # between the plan that named it and this fetch, which happens when a pull
                            # is slow and folds are frequent.  That costs this ONE expert one round (the
                            # next plan names its newer version), not the whole pull and the round's
                            # evidence with it.  Anything else is still an error of the pull.
                            if "blob_not_found" not in str(exc) and "NOT_FOUND" not in str(exc):
                                raise
                            self.stats["versions_gone_before_fetch"] = self.stats.get("versions_gone_before_fetch", 0) + 1
                            missed = True
                            continue
                    if not payload:
                        continue
                    wk = str(item.wire_key)
                    got += 1
                    self.stats["sync_items"] += 1
                    self.stats["sync_bytes"] += len(payload)
                    self._install_frame(wk, payload, new_version=int(item.new_version), new_checksum=str(item.new_checksum))
            self.stats["sync_calls"] += 1
            self.stats["sync_ms"].append(round((time.monotonic() - t0) * 1000.0, 2))
            total += got
            if (not truncated and not missed) or got == 0:
                break
            if (
                float(budget_s) > 0 and time.monotonic() - t_sync0 > float(budget_s)
                and keys is not None and all(wk in self.versions for wk in keys)
            ):
                self.stats["pulls_cut_at_budget"] = self.stats.get("pulls_cut_at_budget", 0) + 1
                break
        return total

    def _install_frame(self, wk: str, payload: bytes, *, new_version: int, new_checksum: str) -> bool:
        """Install one published frame (a full copy, or a delta onto exactly the version held).
        The kit's decoder checks the result against the checksum the frame names."""
        import torch

        from mesh.runtime.async_expert_state import ExpertStateArtifact
        from mesh.runtime.federated_relora_state import decode_federated_expert_state

        if not self.decode:
            self.versions[wk] = (int(new_version), str(new_checksum))
            self.stats["versions_installed"] += 1
            return True
        try:
            art = ExpertStateArtifact.from_bytes(payload)
            if str(art.manifest.key.wire_key) != str(wk):
                raise ValueError("the frame is another expert's")
            if art.manifest.kind == "keyframe":
                old = torch.empty(0, dtype=torch.int8)
            elif wk in self.codes and self.versions.get(wk, (-1, ""))[0] == int(art.manifest.base_version):
                old = self.codes[wk]
            else:
                return False
            dec = decode_federated_expert_state(
                art.payload, old, expected_kind=art.manifest.kind,
                expected_base_version=art.manifest.base_version,
                expected_new_version=art.manifest.new_version,
                expected_state_checksum=art.manifest.new_checksum,
            )
        except Exception:  # noqa: BLE001
            self.stats["decode_errors"] += 1
            return False
        self.codes[wk] = dec.codes
        self.versions[wk] = (int(art.manifest.new_version), str(art.manifest.new_checksum))
        self.stats["versions_installed"] += 1
        self.code_hashes.setdefault(wk, {})[str(int(art.manifest.new_version))] = hashlib.sha256(
            dec.codes.detach().cpu().numpy().astype("int8", copy=False).tobytes()
        ).hexdigest()
        return True

    # -- versions from peers ----------------------------------------------
    def pull(self, keys: Sequence[str]) -> int:
        """What this learner lacks of ``keys``: through the sealed peer transport when there is one
        (mesh/runtime/expert_delta_seed.py), the relay's own call for whatever that did not give."""
        peer = getattr(self, "peer", None)
        if peer is None:
            return self.sync(keys=keys)
        t0 = time.monotonic()
        have = {wk: int(self.versions.get(wk, (-1, ""))[0]) for wk in keys}
        st = self.stats
        if getattr(peer, "sync_batch", False):
            return self._pull_batched(peer, list(keys), have, t0)
        paths = peer.ask(have)
        st["peer_pulls"] = st.get("peer_pulls", 0) + 1
        if paths is None:
            st["peer_pulls_without_an_answer"] = st.get("peer_pulls_without_an_answer", 0) + 1
            return self.sync(keys=keys)
        got = 0
        fall_back: list[str] = []

        def _one(wk: str) -> tuple[str, int, bool]:
            n = 0
            for entry in paths[wk]:
                frame = peer.frame(entry)
                if frame is None:
                    return wk, n, False
                with self._peer_install_lock:
                    ok = self._install_frame(wk, frame, new_version=int(entry["v"]), new_checksum=str(entry["cs"]))
                if not ok:
                    return wk, n, False
                n += 1
            return wk, n, True

        todo = [wk for wk in keys if paths.get(wk)]
        if todo:
            from concurrent.futures import ThreadPoolExecutor

            with ThreadPoolExecutor(max_workers=min(4, len(todo))) as pool:
                for wk, n, ok in pool.map(_one, todo):
                    got += n
                    if not ok:
                        fall_back.append(wk)
        st["peer_items"] = st.get("peer_items", 0) + got
        st["peer_ms"] = (st.get("peer_ms") or [])[-255:] + [round((time.monotonic() - t0) * 1000.0, 2)]
        # An expert this learner does not hold at all and the seed has nothing for (it started
        # after the learner asked): the relay.
        fall_back += [wk for wk in keys if wk not in self.versions and wk not in todo]
        if fall_back:
            st["peer_keys_taken_from_the_relay_instead"] = st.get("peer_keys_taken_from_the_relay_instead", 0) + len(fall_back)
            got += self.sync(keys=fall_back)
        return got

    def _pull_batched(self, peer, keys: list, have: dict, t0: float) -> int:
        """Sealed ``sync_batch``: one question and one response for all the experts this learner is
        behind on; the experts a response left for later are asked for again (a response is bounded)."""
        st = self.stats
        st["peer_pulls"] = st.get("peer_pulls", 0) + 1
        got = 0
        fall_back: list[str] = []
        seen: set[str] = set()
        ask = dict(have)
        for _round in range(64):
            answer = peer.sync(ask)
            if answer is None:
                if _round == 0:
                    st["peer_pulls_without_an_answer"] = st.get("peer_pulls_without_an_answer", 0) + 1
                    return self.sync(keys=keys)
                fall_back += list(ask)
                break
            frames, later, bad = answer
            st["peer_sync_round_trips"] = st.get("peer_sync_round_trips", 0) + 1
            fall_back += bad
            for wk, path in frames.items():
                seen.add(wk)
                for entry, frame in path:
                    with self._peer_install_lock:
                        ok = self._install_frame(wk, frame, new_version=int(entry["v"]), new_checksum=str(entry["cs"]))
                    if not ok:
                        fall_back.append(wk)
                        break
                    got += 1
            if not later:
                break
            ask = {wk: have[wk] for wk in later if wk in have}
            if not ask:
                break
        st["peer_items"] = st.get("peer_items", 0) + got
        st["peer_ms"] = (st.get("peer_ms") or [])[-255:] + [round((time.monotonic() - t0) * 1000.0, 2)]
        fall_back += [wk for wk in keys if wk not in self.versions and wk not in seen]
        fall_back = list(dict.fromkeys(fall_back))
        if fall_back:
            st["peer_keys_taken_from_the_relay_instead"] = st.get("peer_keys_taken_from_the_relay_instead", 0) + len(fall_back)
            got += self.sync(keys=fall_back)
        return got

    # -- evidence ---------------------------------------------------------
    def in_cohort(self, layer: int, expert: int, version: int) -> bool:
        k = int(getattr(self.policy, "sample_k", 0) or 0)
        if k <= 0:
            return True
        if self.census_book is not None:
            return self.census_book.member(self.census_view.current(), layer_ordinal=layer, expert_id=expert,
                                           base_version=version, composer_id=self.cid)
        from mesh.runtime.expert_sync_scale import hash_sample_cohort_member

        return bool(hash_sample_cohort_member(
            layer_ordinal=layer, expert_id=expert, base_version=version, composer_id=self.cid,
            owner_id=expert % self.slots, sample_k=k, fleet_size=max(1, self.fleet_size),
        ))

    def contribute(self, keys: Sequence[tuple[int, int]], *, once_per_version: bool = True) -> int:
        """Build and deliver evidence for ``keys`` on the versions held.  Returns items accepted."""
        from mesh.control import learner_tier as LT
        from mesh.runtime.async_expert_state import ExpertStateKey
        from mesh.runtime.backbone import backbone_pb2 as pb
        from mesh.runtime.federated_relora_evidence import encode_federated_head_evidence
        from mesh.runtime.federated_relora_evidence_batch import pack_evidence_batch

        def _session() -> bytes:
            """The proof to sign with; the composer id follows the proof's session."""
            if getattr(self, "session_fn", None) is None:
                return bytes(self.proof_fn() or b"")
            proof, base = self.session_fn()
            if int(base or 0) > 0 and int(base) != int(self.cid):
                if len(self.composer_id_changes) < 64:
                    self.composer_id_changes.append({"ts": round(time.time(), 3), "from": int(self.cid), "to": int(base)})
                self.cid = int(base)
            return bytes(proof or b"")

        _session()
        self.refresh_census()
        chosen: dict[int, list[Any]] = {}
        for layer, expert in keys:
            wk = f"moe{int(layer)}.expert{int(expert)}"
            held = self.versions.get(wk)
            if held is None:
                continue
            version, checksum = held
            if once_per_version and self.sent_version.get(wk, -1) >= version:
                continue
            if not self.in_cohort(int(layer), int(expert), version):
                self.stats["not_in_cohort"] += 1
                continue
            seq = self.seq_by_key.get(wk, 0) + 1
            self.seq_by_key[wk] = seq
            chosen.setdefault(int(expert) % self.slots, []).append((wk, int(layer), int(expert), version, checksum, seq))

        def _rows(picked: Sequence[Any]) -> tuple[int, list[Any]]:
            cid = int(self.cid)
            count = 100 + (cid % 17) * 10
            return cid, [
                (wk, version, encode_federated_head_evidence(
                    evidence_vector(
                        factor_width=self.factor_width, layer=layer, expert=expert,
                        version=version, composer_id=cid, magnitude=self.magnitude,
                    ),
                    run_id=self.run_id, membership_epoch=0, key=ExpertStateKey(layer, expert),
                    composer_id=cid, base_version=version, base_checksum=checksum,
                    snapshot_sequence=seq, source_step=seq, assignment_count=count,
                    total_assignment_count=count, codec=str(self.policy.evidence_codec),
                    semantics=str(self.policy.evidence_semantics), adapter_scaling="rslora",
                ).artifact)
                for wk, layer, expert, version, checksum, seq in picked
            ]

        def _hand_over(job: dict[str, Any]) -> None:
            t0 = time.monotonic()
            ok, err = False, ""
            # The statement is signed here, right before the delivery leaves: it is valid for one
            # session lease, and rows for several slots can take long to make.
            job["auth"] = b""
            if job["proof"]:
                job["auth"] = LT.sign_expert_evidence_auth(
                    run_id=self.run_id, participant_id=self.pid, incarnation=self.inc,
                    dest_composer=job["slot"], idempotency_key=job["idem"],
                    payload_digest=hashlib.sha256(job["payload"]).digest(),
                    learner_seed=self.seed, learner_proof=job["proof"],
                )
            carried = None
            agg = getattr(self, "agg", None)
            if agg is not None and job["auth"]:
                # Sealed group aggregation: the delivery goes to the group's aggregator; when no
                # aggregator takes it, it is delivered to the relay as before.
                from mesh.runtime.expert_agg import Leaf

                try:
                    carried = agg.carry(Leaf(job["made_as"], job["idem"], job["slot"], job["auth"], job["payload"]))
                except Exception:  # noqa: BLE001
                    carried = None
            if carried is not None:
                ok, err = bool(carried[0]), str(carried[1])
            else:
                if agg is not None:
                    agg.stats["leaves_delivered_directly"] += 1
                try:
                    ack = self._deliver("evidence_batch", job["made_as"], job["slot"], job["idem"], job["auth"], job["payload"])
                    ok = bool(ack.accepted)
                    err = str(ack.error or "")
                except Exception as exc:  # noqa: BLE001
                    self.stats["deliver_errors"] += 1
                    err = f"rpc:{type(exc).__name__}"
            job["ok"], job["err"], job["ms"] = ok, err, round((time.monotonic() - t0) * 1000.0, 2)

        # Each slot's delivery is made (rows, statement, header), handed over, then recorded.
        t_make0 = time.monotonic()
        work: list[dict[str, Any]] = []
        for slot, picked in chosen.items():
            # Rows are made per slot, right before they are sent, and signed with the proof of
            # the session whose composer id they name.  Making the rows takes time: if the
            # session was reopened under another id meanwhile, the rows are made again.
            made_as, items = _rows(picked)
            proof = _session()
            for _again in range(2):
                if int(self.cid) == made_as:
                    break
                self.stats["rows_made_under_a_new_id_before_send"] = (
                    self.stats.get("rows_made_under_a_new_id_before_send", 0) + len(items)
                )
                made_as, items = _rows(picked)
                proof = _session()
            arts = [a for _wk, _v, a in items]
            payload = pack_evidence_batch(a.to_bytes() for a in arts)
            membership = hashlib.blake2b(
                "\n".join(a.manifest.idempotency_key for a in arts).encode("utf-8"), digest_size=8
            ).hexdigest()
            idem = arts[0].manifest.idempotency_key + f"+{len(arts)}:{membership}"
            job = {"slot": slot, "made_as": made_as, "items": items, "arts": arts, "payload": payload,
                   "idem": idem, "proof": proof}
            if getattr(self, "agg", None) is None:
                # as before: each slot's delivery is signed and sent as soon as its rows are made
                _hand_over(job)
                # ... and its signed record is written as soon as its answer is in, not after the
                # deliveries to the other slots (seconds each under load): a learner that ended in
                # between left a stored, later folded row without its record.
                if job.get("ok") or str(job.get("err") or "").startswith("rpc:"):
                    self._write_signed_records(made_as, items)
                    job["recorded"] = True
            else:
                # A leaf handed to an aggregator can reach the relay after this learner has
                # stopped waiting for it, or has ended: its record is written before it leaves.
                self._write_signed_records(made_as, items)
                job["recorded"] = True
            work.append(job)

        if getattr(self, "agg", None) is not None:
            if len(work) > 1:
                # An aggregator holds a leaf for up to its sealed hold: the slots are handed over together.
                from concurrent.futures import ThreadPoolExecutor

                with ThreadPoolExecutor(max_workers=min(16, len(work))) as pool:
                    list(pool.map(_hand_over, work))
            else:
                for job in work:
                    _hand_over(job)
        accepted = 0
        for job in work:
            slot, made_as, items, arts, payload, idem = job["slot"], job["made_as"], job["items"], job["arts"], job["payload"], job["idem"]
            ok, err = job["ok"], job["err"]
            self.stats["deliver_ms"].append(job["ms"])
            if ok:
                accepted += len(arts)
                self.stats["last_accept_ts"] = round(time.time(), 3)
                self.stats["evidence_items"] += len(arts)
                self.stats["evidence_bytes"] += len(payload)
                self.stats["evidence_batches"] += 1
                for wk, version, _a in items:
                    self.sent_version[wk] = version
            else:
                reason = err.split(":")[0] or "refused"
                self.stats["deliver_refused"][reason] = self.stats["deliver_refused"].get(reason, 0) + 1
                log = getattr(self, "refused_log", None)
                if isinstance(log, list) and len(log) < 64:
                    log.append({"ts": round(time.time(), 3), "composer_id": int(made_as), "rows": len(arts), "error": err[:120]})
            # The learner's signed record of a row, for the independent check: written when the relay
            # accepted the delivery, and also when the call failed without an answer (the relay may
            # have stored the rows all the same; a fold of such a row then has its learner's record).
            if (ok or err.startswith("rpc:")) and not job.get("recorded"):
                self._write_signed_records(made_as, items)
            if self._record_fh is not None:
                for wk, version, a in items:
                    raw = a.to_bytes()
                    self._record_fh.write(json.dumps({
                        "ts": round(time.time(), 3), "composer_id": made_as, "participant_id": self.pid,
                        "wire_key": wk, "base_version": version, "slot": slot,
                        "evidence_id": str(a.manifest.idempotency_key), "delivery": idem,
                        "sha256": hashlib.sha256(raw).hexdigest(), "bytes": len(raw),
                        "accepted": ok, "error": err[:160],
                    }) + "\n")
                self._record_fh.flush()
        return accepted

    def _write_signed_records(self, made_as: int, items: Sequence[Any]) -> None:
        """This learner's signed record of each row, for the independent check."""
        if self._signed_fh is None:
            return
        from nacl.signing import SigningKey

        from mesh.runtime.expert_fold_oracle import sign_evidence_submission

        sk = SigningKey(self.seed)
        for _wk, version, a in items:
            rec = sign_evidence_submission(
                signing_key=sk, run_id=self.run_id, round_idx=0,
                layer=int(a.manifest.key.layer_index), expert=int(a.manifest.key.expert_id),
                composer_id=made_as, base_version=int(version),
                assignment_count=int(a.manifest.assignment_count),
                codec=str(self.policy.evidence_codec), raw_wire_bytes=a.to_bytes(),
            )
            rec["participant_id"] = self.pid
            self._signed_fh.write(json.dumps(rec) + "\n")
        self._signed_fh.flush()

    def _deliver(self, kind: str, composer_id: int, dest_composer: int, idempotency_key: str, auth: bytes, payload: bytes):
        """One delivery to the relay (the learner's own evidence, or an aggregate it carries)."""
        from mesh.runtime.backbone import backbone_pb2 as pb

        head = pb.Header(
            run_id=self.run_id, membership_epoch=0, composer_id=int(composer_id), node_id=int(composer_id),
            dest_composer=int(dest_composer), idempotency_key=str(idempotency_key), kind=str(kind),
            total_bytes=len(payload), dtype="opaque", signed_rpc_auth=bytes(auth),
        )
        chunk = 4 * 1024 * 1024

        def frames():
            first = True
            for off in range(0, len(payload), chunk):
                piece = payload[off:off + chunk]
                if first:
                    yield pb.Frame(header=head, payload=piece)
                    first = False
                else:
                    yield pb.Frame(payload=piece)

        return self.stub.Deliver(frames(), timeout=120.0)

    def _agg_statement(self, dest_composer: int, idempotency_key: str, payload_digest: bytes) -> bytes:
        """This learner's signed delivery statement under its session as it is now."""
        from mesh.control import learner_tier as LT

        if getattr(self, "session_fn", None) is not None:
            proof, _base = self.session_fn()
        else:
            proof = self.proof_fn()
        return LT.sign_expert_evidence_auth(
            run_id=self.run_id, participant_id=self.pid, incarnation=self.inc, dest_composer=int(dest_composer),
            idempotency_key=str(idempotency_key), payload_digest=bytes(payload_digest),
            learner_seed=self.seed, learner_proof=bytes(proof or b""),
        )

    def summary(self) -> dict[str, Any]:
        out = dict(self.stats)
        out["ts"] = round(time.time(), 3)
        out["composer_id"] = self.cid
        out["composer_id_changes"] = list(getattr(self, "composer_id_changes", []))
        out["longest_pull_s"] = round(float(getattr(self, "longest_pull_s", 0.0)), 3)
        out["refused_deliveries"] = list(getattr(self, "refused_log", []))[:64]
        out["participant_id"] = self.pid
        out["versions"] = {wk: [v, cs] for wk, (v, cs) in self.versions.items()}
        out["first_sync"] = dict(self.first_sync)
        out["code_hashes"] = self.code_hashes
        out["pubkey_hex"] = self._pubkey_hex()
        out["routed"] = sorted([list(k) for k in self.routed])
        if self.census_view is not None:
            cur = self.census_view.current()
            out["census"] = {"epoch": int(cur.epoch), "learners": int(cur.learners),
                             "records_refused": int(self.census_view.refused),
                             "asked": int(self.census_book.asked),
                             "asked_without_a_census": int(self.census_book.without_a_census)}
        timing = getattr(self, "round_timing", None)
        if timing:
            out["round_timing"] = {k: list(v) for k, v in timing.items() if isinstance(v, list)}
        if getattr(self, "agg", None) is not None:
            out["aggregation"] = self.agg.summary()
        if getattr(self, "peer", None) is not None:
            out["peer"] = dict(self.peer.stats)
            out["peer"]["node_counters"] = {k: int(v) for k, v in sorted(self.peer.node.counters.items())}
            if getattr(self.peer, "seed_only", False):
                # sealed learner_serves 0: this learner only dialled out, to a seed
                out["peer"]["only_dials_out"] = 1
                out["peer"]["seed_link"] = dict(self.peer.link.counters)
                out["peer"]["listening_sockets_of_the_transport"] = int(self.peer.node._listener is not None)
        return out

    def _pubkey_hex(self) -> str:
        from nacl.signing import SigningKey

        return bytes(SigningKey(self.seed).verify_key).hex()

    def close(self) -> None:
        if self._signed_fh is not None:
            try:
                self._signed_fh.close()
            except OSError:
                pass
        if self._record_fh is not None:
            try:
                self._record_fh.close()
            except OSError:
                pass


# ------------------------------------------------ hook for the synthetic learner

_HOOK_LOCK = threading.Lock()


def exercise(learner: Any, step: int) -> None:
    """Called by the synthetic learner's expert exercise in kit-evidence mode.

    With ``MESH_SIM_KIT_EXPERT_OWN_PACE_S`` set (a simulator setting the proof driver gives), the
    expert rounds run on a thread of their own at that period, as the kit's publisher and sync
    loops do in a real learner, and this call from the learner's step loop only starts that
    thread: the rounds then do not wait for the trunk offers, polls and grants between two calls."""
    if os.environ.get("MESH_SIM_KIT_EXPERT_CLIENT", "") == "real":
        # this learner process runs the kit's REAL expert client (mesh/sim/real_expert_client.py)
        return __import__("mesh.sim.real_expert_client", fromlist=["exercise"]).exercise(learner, step)
    pace = os.environ.get("MESH_SIM_KIT_EXPERT_OWN_PACE_S", "").strip()
    if pace:
        if getattr(learner, "_kit_expert_thread", None) is None:
            with _HOOK_LOCK:
                if getattr(learner, "_kit_expert_thread", None) is None:
                    period = max(0.1, float(pace))

                    def _loop() -> None:
                        n = 0
                        while not getattr(learner, "stop_event", threading.Event()).is_set():
                            t0 = time.monotonic()
                            try:
                                _exercise_once(learner, n)
                            except Exception:  # noqa: BLE001 - a round's own errors are counted inside it
                                pass
                            n += 4          # a summary is written when the step number is a multiple of four
                            time.sleep(max(0.05, period - (time.monotonic() - t0)))

                    learner._kit_expert_thread = threading.Thread(target=_loop, name="kit-expert-rounds", daemon=True)
                    learner._kit_expert_thread.start()
        return
    _exercise_once(learner, step)


def _exercise_once(learner: Any, step: int) -> None:
    state = getattr(learner, "_kit_expert", None)
    if state is None:
        with _HOOK_LOCK:
            state = getattr(learner, "_kit_expert", None)
            if state is None:
                state = _build_for_synthetic(learner)
                learner._kit_expert = state
    if state is False:
        return
    kel: KitExpertLearner = state
    t_round = time.monotonic()
    # How long this learner's rounds are, and what of that is this module's (the rest is the
    # synthetic learner's own loop between two expert rounds: trunk offers and polls, grants).
    timing = getattr(kel, "round_timing", None)
    if timing is None:
        timing = kel.round_timing = {"last_start": 0.0, "gap_s": [], "pull_s": [], "contribute_s": []}
    if timing["last_start"]:
        timing["gap_s"] = timing["gap_s"][-63:] + [round(t_round - timing["last_start"], 3)]
    timing["last_start"] = t_round

    def _take_current_composer_id() -> None:
        # A session that lapsed and was reopened may have been leased another
        # composer id; evidence must be signed and sent under the current one.
        client = getattr(learner, "_learner_client", None)
        base_now = getattr(client, "composer_base", 0)
        base_now = int(base_now() if callable(base_now) else base_now or 0)
        if base_now > 0 and base_now != int(kel.cid):
            changes = getattr(kel, "composer_id_changes", None)
            if isinstance(changes, list) and len(changes) < 64:
                changes.append({"ts": round(time.time(), 3), "from": int(kel.cid), "to": base_now})
            kel.cid = base_now

    try:
        _take_current_composer_id()
        if not kel.routed:
            # The experts this learner needs: the ones its router sends tokens to.
            want = max(1, int(getattr(kel, "needed_keys", 8)))
            j = 0
            while len(kel.routed) < want and j < want * 50:
                layer, expert, global_idx = learner._sample_routed_expert(j * 7919 + 1)
                learner._routed_experts.add(global_idx)
                kel.routed.add((int(layer), int(expert)))
                j += 1
        wire_keys = [f"moe{layer}.expert{expert}" for layer, expert in sorted(kel.routed)]
        t0 = time.monotonic()
        b0 = kel.stats["sync_bytes"]
        # The session is renewed from a thread of its own while this thread pulls: a pull
        # longer than the session lease must not let the session lapse (it would be reopened
        # under another composer id).
        client = getattr(learner, "_learner_client", None)
        keep = getattr(client, "start_keepalive", None)
        if callable(keep):
            keep()
        renewed0 = int(getattr(client, "keepalive_renewals", 0) or 0)
        try:
            pull = getattr(kel, "pull", None)
            got = pull(wire_keys) if callable(pull) else kel.sync(keys=wire_keys)
        finally:
            if "lease_renewals_during_pulls" in kel.stats:
                kel.stats["lease_renewals_during_pulls"] += int(getattr(client, "keepalive_renewals", 0) or 0) - renewed0
        if not kel.first_sync and got:
            kel.first_sync = {
                "keys_needed": len(wire_keys), "items": int(got),
                "bytes": int(kel.stats["sync_bytes"] - b0) + (
                    int(kel.peer.stats["frame_bytes"]) if getattr(kel, "peer", None) is not None else 0),
                "seconds": round(time.monotonic() - t0, 3),
                "ts": round(time.time(), 3),
            }
        learner.telemetry.expert_folds_installed += int(got)
        learner.telemetry.expert_folds_verified += int(got)
        # The pull above can take longer than a session lasts (a cold join at launch shape pulls
        # hundreds of megabytes and this learner sends no session heartbeat meanwhile): the session
        # then lapses and is reopened under another composer id.  Evidence made after the pull must
        # name the id the session holds NOW; under the id read before the pull the relay refuses
        # every row of the round ("signer names another id").
        blocked = time.monotonic() - t_round
        if isinstance(getattr(kel, "longest_pull_s", None), float):
            kel.longest_pull_s = max(kel.longest_pull_s, blocked)
        if blocked > 10.0:
            # The learner learns that its session lapsed only at its next heartbeat: send it
            # now, before the evidence is made, not after the round.
            beat = getattr(learner, "_maybe_heartbeat", None)
            if callable(beat):
                try:
                    beat(force=True)
                except Exception:  # noqa: BLE001
                    pass
        _take_current_composer_id()
        timing["pull_s"] = timing["pull_s"][-63:] + [round(time.monotonic() - t_round, 3)]
        t_contribute = time.monotonic()
        n = kel.contribute(sorted(kel.routed))
        timing["contribute_s"] = timing["contribute_s"][-63:] + [round(time.monotonic() - t_contribute, 3)]
        learner.telemetry.expert_evidence_sent += int(n)
    except Exception as exc:  # noqa: BLE001
        learner.telemetry.refusals_by_status[f"kit_expert:{type(exc).__name__}"] += 1
        kel.stats["last_round_error"] = f"{type(exc).__name__}: {exc}"[:200]
    out_dir = getattr(learner, "_kit_expert_out", None)
    if out_dir is not None and (step % 4) == 0:
        try:
            tmp = out_dir / f"{kel.pid[:16]}.summary.json.tmp"
            tmp.write_text(json.dumps(kel.summary()), encoding="utf-8")
            os.replace(tmp, out_dir / f"{kel.pid[:16]}.summary.json")
        except OSError:
            pass


def _build_for_synthetic(learner: Any):
    from mesh.runtime import expert_owner_hosts as OH
    from mesh.runtime.expert_owner_host import slot_shape
    from mesh.runtime.legacy_expert_profile import extract_expert_lane_policy

    ro = getattr(learner, "_run_object", None)
    client = getattr(learner, "_learner_client", None)
    ident = getattr(learner, "_identity", None)
    if not isinstance(ro, Mapping) or client is None or ident is None or learner._evl_stub is None:
        return False
    pol = OH.owner_hosting_policy(ro) or extract_expert_lane_policy(ro)
    slots = int(getattr(pol, "owner_host_slots", 0) or 0)
    if slots <= 0:
        return False
    shape = slot_shape(dict(ro))
    base = 0
    try:
        base = int(client.composer_base() if callable(client.composer_base) else client.composer_base)
    except Exception:  # noqa: BLE001
        base = 0
    if base <= 0:
        return False
    out_dir = None
    raw_dir = os.environ.get("MESH_SIM_KIT_EXPERT_OUT", "").strip()
    if raw_dir:
        out_dir = Path(raw_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
    learner._kit_expert_out = out_dir
    pid = str(learner.telemetry.participant_id)
    kel = KitExpertLearner(
        stub=learner._evl_stub, run_id=str(learner._binding.get("run_id", "")), composer_id=base,
        seed=bytes(ident.seed), participant_id=pid, incarnation=int(learner.telemetry.incarnation),
        proof_fn=client.proof, session_fn=getattr(client, "proof_and_composer", None), policy=pol, layers=shape["layers"], experts=shape["experts"],
        d_in=shape["d_in"], inter=shape["inter"], rank=shape["rank"], slots=slots,
        record_path=(out_dir / f"{pid[:16]}.evidence.jsonl") if out_dir is not None else None,
        decode=os.environ.get("MESH_SIM_KIT_EXPERT_DECODE", "1") != "0",
    )
    kel.use_census(dict(ro))
    try:
        kel.magnitude = float(os.environ.get("MESH_SIM_KIT_EXPERT_MAGNITUDE", "0.85") or 0.85)
    except ValueError:
        pass
    try:
        kel.needed_keys = max(1, int(os.environ.get("MESH_SIM_KIT_EXPERT_KEYS", "8") or 8))
    except ValueError:
        kel.needed_keys = 8
    # The sealed peer transport for expert versions.  The seeds' addresses are the simulator's to
    # give (a real learner takes them from its relays' records); without them, or without the
    # sealed key, every version comes from the relay as before.
    seeds = [x.strip() for x in os.environ.get("MESH_SIM_KIT_EXPERT_SEEDS", "").split(",") if x.strip()]
    if seeds:
        from mesh.runtime import expert_delta_seed as _eds
        from mesh.runtime.legacy_expert_profile import extract_sealed_expert_lane_config

        sealed_env = (extract_sealed_expert_lane_config(dict(ro)) or {}).get("env") or {}
        swarm_policy = _eds.sealed_expert_swarm(sealed_env)
        if swarm_policy is not None:
            kel.peer = _eds.ExpertDeltaClient(
                swarm_policy, seeds, run_id=kel.run_id, node_id=int(base),
                numel=2 * shape["inter"] * shape["d_in"], mirrors=_eds.sealed_mirror_urls(sealed_env),
            )
            # Sealed group aggregation: this learner sends its deliveries to its group's
            # aggregator and aggregates for others.  (A test process can name another class:
            # a faulty aggregator is a separate learner process, never this code's default.)
            from mesh.runtime import expert_agg as _agg

            agg_policy = _agg.sealed_agg_policy((extract_sealed_expert_lane_config(dict(ro)) or {}).get("env") or {})
            if agg_policy is not None and kel.peer.seed_only:
                # a learner that only dials out has no inbox: it cannot aggregate for others
                raise RuntimeError("group aggregation by learners is sealed together with learner_serves 0")
            if agg_policy is not None:
                cls = _agg.AggPeer
                named = os.environ.get("MESH_SIM_KIT_EXPERT_AGG_CLASS", "").strip()
                if named:
                    import importlib

                    mod, _, attr = named.partition(":")
                    cls = getattr(importlib.import_module(mod), attr)
                kel.agg = cls(
                    agg_policy, run_id=kel.run_id, participant_id=kel.pid, seeds=seeds,
                    seed_keys=list(swarm_policy.cfg.seed_keys), sign=kel._agg_statement, deliver=kel._deliver,
                    composer_id=lambda: int(kel.cid), ask_seed=kel.peer.seed_call,
                )
                kel.agg.start()
    return kel


# ------------------------------------------------------ one learner, one process

def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="One simulated kit-evidence learner in its own process")
    ap.add_argument("--spec", required=True)
    args = ap.parse_args(argv)
    spec = json.loads(Path(args.spec).read_text(encoding="utf-8"))
    from mesh.runtime.backbone import backbone_pb2_grpc as pb_grpc
    from mesh.runtime.expert_owner_hosts import _load_run_object, owner_hosting_policy
    from mesh.runtime.expert_owner_host import slot_shape

    ro = _load_run_object(Path(spec["run_object"]))
    pol = owner_hosting_policy(ro)
    shape = slot_shape(ro)
    proof_path = Path(spec["proof_file"])
    seed = Path(spec["seed_file"]).read_bytes()
    out_dir = Path(spec["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    stop_file = Path(spec["stop_file"])
    from mesh.runtime.backbone.tls import make_grpc_channel

    channel = make_grpc_channel(
        spec["relay"],
        options=[("grpc.max_send_message_length", 128 << 20), ("grpc.max_receive_message_length", 128 << 20)],
    )
    kel = KitExpertLearner(
        stub=pb_grpc.BackboneStub(channel), run_id=str(ro["run_id"]), composer_id=int(spec["composer_id"]),
        seed=seed, participant_id=str(spec["participant_id"]), incarnation=int(spec.get("incarnation", 1)),
        proof_fn=lambda: proof_path.read_bytes(), policy=pol, layers=shape["layers"], experts=shape["experts"],
        d_in=shape["d_in"], inter=shape["inter"], rank=shape["rank"], slots=int(pol.owner_host_slots),
        fleet_size=int(spec.get("fleet_size", 0)), record_path=out_dir / f"learner_{spec['label']}.evidence.jsonl",
    )
    kel.use_census(ro)
    keys = [(int(l), int(e)) for l, e in spec["keys"]]
    period = float(spec.get("period_s", 0.5))
    summary_path = out_dir / f"learner_{spec['label']}.summary.json"
    while not stop_file.exists():
        try:
            kel.sync()
            kel.contribute(keys)
        except Exception as exc:  # noqa: BLE001
            kel.stats["deliver_errors"] += 1
            print(f"[learner {spec['label']}] {exc!r}", flush=True)
        tmp = summary_path.with_name(summary_path.name + ".tmp")
        tmp.write_text(json.dumps(kel.summary()), encoding="utf-8")
        os.replace(tmp, summary_path)
        time.sleep(period)
    try:
        kel.sync()
    except Exception:  # noqa: BLE001
        pass
    tmp = summary_path.with_name(summary_path.name + ".tmp")
    tmp.write_text(json.dumps(kel.summary()), encoding="utf-8")
    os.replace(tmp, summary_path)
    kel.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
