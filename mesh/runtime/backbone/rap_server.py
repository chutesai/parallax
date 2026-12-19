"""RAP v3: relay-aggregated planes -- window/consensus logic for the relay.

Design: RELAY_AGGREGATED_PLANES.md (v3, anchored-absolute windows). This
module is the HOME-relay side: it owns the window lifecycle
(OPEN -> CLOSED -> COMMITTED | SKIPPED), the merge law, quorum and
exclusion-streak policy, and the persist-before-publish CAS against the
relay's existing sqlite store. It is called from `server.py` RPC handlers --
no new RPCs exist. Everything rides the mailbox/deliver plumbing as
proto-free JSON-over-Deliver kinds:

    rap_contrib    composer -> relay (Deliver), or relay -> home (RelayDeliver,
                   either a forwarded raw contribution or a regional partial)
    rap_consensus  home -> topic slot, fanned to every region; carries the
                   committed C (bf16) or a SEQ_ADVANCE, plus the NEXT window
                   token piggybacked (doc: token rides the consensus fanout)
    rap_window     home -> topic slot; standalone token (GENESIS bootstrap and
                   resume, where there is no consensus to piggyback on)

numpy only, like the rest of the backbone: a relay must never need torch.

Merge law (normative, doc "Per-family normative law"):
    d_i   = x_i - C_v                       (bf16 in, fp32 accumulate)
    d_i'  = d_i * min(1, clip_ratio * median(||d||) / ||d_i||)
    C_{v+1} = C_v + eta * sum(w_i d_i') / sum(w_i),   w_i = 1
The clip scale is the PREVIOUS window's median contributor norm, broadcast in
the window token, so the clip coefficient depends only on (d_i, token) -- which
is what makes regional pre-reduction exactly equal to the single-site merge
(unit-tested bitwise in tests/runtime/test_rap_plane.py). The GENESIS window
has no base: it takes the plain count-weighted mean of the raw x_i, unclipped,
and publishes C_0 like any consensus.

Summation order is canonical everywhere: within a region, composer-id order;
across regions, sorted region name. Both the flat single-site path and the
partial path reduce through the SAME functions below, so the two are
bit-identical by construction, not by luck.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import struct
import threading
import time
from dataclasses import dataclass, field

import numpy as np

from mesh.runtime.backbone import backbone_pb2 as pb
from mesh.runtime.backbone.aggregate import decode_payload, encode_payload

logger = logging.getLogger(__name__)

RAP_GENESIS = "GENESIS"
_HEAD_STRUCT = struct.Struct(">I")


# ------------------------------------------------------------------- wire --
def pack_rap(head: dict, blob: bytes = b"") -> bytes:
    """4-byte big-endian JSON length + JSON head + raw tensor bytes."""
    encoded = json.dumps(head, sort_keys=True, separators=(",", ":")).encode(
        "utf-8"
    )
    return _HEAD_STRUCT.pack(len(encoded)) + encoded + blob


def unpack_rap(payload: bytes) -> tuple[dict, bytes]:
    if len(payload) < _HEAD_STRUCT.size:
        raise ValueError("rap payload shorter than its length prefix")
    (head_len,) = _HEAD_STRUCT.unpack_from(payload)
    end = _HEAD_STRUCT.size + head_len
    if len(payload) < end:
        raise ValueError("rap payload truncated inside its JSON head")
    head = json.loads(payload[_HEAD_STRUCT.size : end].decode("utf-8"))
    return head, payload[end:]


def rap_topic(plane: str) -> str:
    return f"rap-plane-{plane}"


# Dest-split RAP is homed on OWNER (relay_c). Pubsub occupies 1e6..1.1e6
# and poll_channel sends that band to CTL; RAP must not share it or
# Poll(topic_slot) reads relay_d while _publish writes relay_c.
# >= server._TOPIC_SLOT_BASE (1e6) so recovery still treats these as topics.
_RAP_TOPIC_SLOT_BASE = 2_000_000


def rap_topic_slot(plane: str) -> int:
    """Reserved mailbox slot for a plane's consensus topic.

    blake2b, never hash() (Python randomizes str hashing per process).
    Duplicated here rather than imported from client.py: that module
    pulls in torch and the relay must stay numpy-only.
    """
    digest = hashlib.blake2b(
        rap_topic(plane).encode("utf-8"), digest_size=4
    ).digest()
    return _RAP_TOPIC_SLOT_BASE + (int.from_bytes(digest, "big") % 100_000)


def consensus_topic_order(idem: str) -> tuple[tuple[str, str], tuple[int, int]] | None:
    """Parse a consensus idempotency key into ((plane, generation), (term, seq)).

    Key shape: ``rap:{plane}:{generation}:{term}:{seq}:{kind}``. Returns None
    for anything unparseable -- callers must treat that as "do not touch".
    The (term, seq) tuple is the ONLY legal ordering for supersession
    decisions; key inequality once let a delayed old retry prune the newer
    consensus (Review c).
    """
    parts = str(idem).split(":")
    if len(parts) < 6 or parts[0] != "rap":
        return None
    try:
        return (parts[1], parts[2]), (int(parts[3]), int(parts[4]))
    except ValueError:
        return None


def consensus_sha(blob: bytes) -> str:
    return hashlib.sha256(blob).hexdigest()


# -------------------------------------------------------------- merge law --
def clip_coefficient(
    delta_norm: float, clip_scale: float | None, clip_ratio: float
) -> np.float32:
    """min(1, clip_ratio * median_scale / ||d_i||); first window unclipped.

    Depends ONLY on the contributor's own norm and the broadcast scale --
    never on the other contributions in the window -- which is the property
    that lets a regional relay clip before pre-reducing and still land
    bitwise on the single-site merge.
    """
    if clip_scale is None or clip_scale <= 0.0:
        return np.float32(1.0)
    if delta_norm <= 0.0:
        return np.float32(1.0)
    return np.float32(
        min(1.0, float(clip_ratio) * float(clip_scale) / float(delta_norm))
    )


@dataclass
class RapPartial:
    """A region's pre-reduced (or home-computed) share of one window."""

    vector_sum: np.ndarray          # fp32, sum of clipped deltas
    count: int
    # cid -> {"norm": pre-clip ||d_i||, "local_step": int, ...}. The home
    # needs per-member facts even when the vectors were pre-reduced away:
    # median stats, step spread, streaks and applied-version lag all read it.
    members: dict = field(default_factory=dict)


def regional_partial(
    contributions: dict,
    base: np.ndarray | None,
    *,
    clip_scale: float | None,
    clip_ratio: float,
    member_meta: dict | None = None,
) -> RapPartial:
    """Fold one region's contributions, canonical composer-id order.

    `contributions` maps composer_id -> fp32 x_i (the bf16 wire already
    decoded). GENESIS (base None) sums the raw x_i with no clip -- there is
    no base to clip against.
    """
    if not contributions:
        raise ValueError("regional_partial needs at least one contribution")
    total: np.ndarray | None = None
    members: dict = {}
    for cid in sorted(contributions):
        x = np.ascontiguousarray(contributions[cid], dtype=np.float32)
        if base is None:
            delta = x
            norm = float(np.linalg.norm(delta))
            coefficient = np.float32(1.0)
        else:
            delta = x - base
            norm = float(np.linalg.norm(delta))
            coefficient = clip_coefficient(norm, clip_scale, clip_ratio)
        clipped = delta * coefficient
        total = clipped if total is None else total + clipped
        meta = dict((member_meta or {}).get(cid, {}))
        meta["norm"] = norm
        members[int(cid)] = meta
    return RapPartial(
        vector_sum=total, count=len(contributions), members=members
    )


def combine_partials(partials: dict) -> RapPartial:
    """Sum region partials in sorted region order. Disjointness is fatal:
    a composer folded by two regions would be silently double counted."""
    if not partials:
        raise ValueError("combine_partials needs at least one partial")
    total: np.ndarray | None = None
    count = 0
    members: dict = {}
    for region in sorted(partials):
        part = partials[region]
        overlap = set(part.members) & set(members)
        if overlap:
            raise ValueError(
                f"composers {sorted(overlap)} appear in more than one region "
                "partial -- regional bitmaps must be disjoint"
            )
        total = (
            part.vector_sum.copy() if total is None
            else total + part.vector_sum
        )
        count += int(part.count)
        members.update(part.members)
    if count != len(members):
        raise ValueError(
            f"partial counts ({count}) disagree with member set "
            f"({len(members)}) -- a slot was double counted"
        )
    return RapPartial(vector_sum=total, count=count, members=members)


def merge_consensus(
    base: np.ndarray | None, combined: RapPartial, *, eta: float
) -> np.ndarray:
    """C_{v+1} = C_v + eta * count-weighted mean; GENESIS is the plain mean."""
    mean = combined.vector_sum / np.float32(combined.count)
    if base is None:
        return mean
    return base + np.float32(eta) * mean


# ------------------------------------------------------------------ config --
@dataclass
class RapConfig:
    window_s: float = 45.0
    quorum_min: int = 1
    max_step_spread: int = 64
    alarm_streak: int = 5
    pause_streak: int = 20
    applied_lag_limit: int = 2
    # Regional pre-reduce is implemented and proven equal by unit test, but
    # the live default forwards raw contributions to the home: exactly one
    # algebra site until multi-relay timing is qualified on a real fleet.
    edge_prereduce: bool = False
    # Finding #11: edges must ship their partial BEFORE the home's window
    # deadline, or the home has already closed by the time the partial
    # crosses the WAN and every regional row is stale-rejected. 0 = derive
    # from window_s (quarter window, clamped to [1s, 5s]).
    edge_ship_lead_s: float = 0.0

    @classmethod
    def from_env(cls) -> "RapConfig":
        return cls(
            window_s=float(os.environ.get("MESH_RAP_WINDOW_S", "45")),
            quorum_min=int(os.environ.get("MESH_RAP_QUORUM_MIN", "1")),
            max_step_spread=int(
                os.environ.get("MESH_RAP_MAX_STEP_SPREAD", "64")
            ),
            alarm_streak=int(os.environ.get("MESH_RAP_ALARM_STREAK", "5")),
            pause_streak=int(os.environ.get("MESH_RAP_PAUSE_STREAK", "20")),
            applied_lag_limit=int(
                os.environ.get("MESH_RAP_APPLIED_LAG_LIMIT", "2")
            ),
            edge_prereduce=(
                os.environ.get("MESH_RAP_EDGE_PREREDUCE", "0") == "1"
            ),
            edge_ship_lead_s=float(
                os.environ.get("MESH_RAP_EDGE_SHIP_LEAD_S", "0")
            ),
        )

    @property
    def effective_edge_lead_s(self) -> float:
        if self.edge_ship_lead_s > 0.0:
            return float(self.edge_ship_lead_s)
        return max(1.0, min(5.0, float(self.window_s) * 0.25))


# ------------------------------------------------------------- home state --
@dataclass
class _HomeWindow:
    token: dict                     # term/seq/parent_sha/deadline_ts/clip_scale
    contributions: dict = field(default_factory=dict)   # cid -> fp32 x_i
    contribution_meta: dict = field(default_factory=dict)
    partials: dict = field(default_factory=dict)        # region -> RapPartial


class _HomePlane:
    """Consensus state for one (run_id, generation, plane) at its home."""

    def __init__(
        self, *, run_id: str, plane: str, generation: str, term: int
    ) -> None:
        self.run_id = run_id
        self.plane = plane
        self.generation = generation
        self.term = int(term)
        self.seq = 0                     # seq of the NEXT window to open
        self.parent_sha = RAP_GENESIS    # last COMMITTED consensus sha
        self.base: np.ndarray | None = None
        self.base_blob: bytes | None = None
        self.clip_scale: float | None = None   # previous window's median norm
        self.numel: int | None = None
        self.eta: float | None = None
        self.clip_ratio: float | None = None
        self.window: _HomeWindow | None = None
        # cid -> {"region", "incarnation", "streak", "applied": (term, seq)}
        self.roster: dict = {}
        self.superseded: dict = {}       # cid -> set of retired nonces
        self.paused = False
        self.failed = False


@dataclass
class _EdgeWindow:
    token: dict
    payloads: dict = field(default_factory=dict)   # cid -> (head, blob)
    shipped: bool = False
    # A partial delivery was ATTEMPTED (outcome possibly ambiguous): the
    # home may hold this region's partial, so raw contributions for this
    # window must never follow -- the home fatally skips a window where one
    # region shows both (Review round-2 #13).
    partial_attempted: bool = False


class _EdgePlane:
    """A non-home relay's view of a plane (pre-reduce mode only)."""

    def __init__(self) -> None:
        self.token: dict | None = None
        self.base: np.ndarray | None = None
        self.base_sha: str | None = None
        self.windows: dict = {}          # (term, seq) -> _EdgeWindow


# ------------------------------------------------------------ coordinator --
class RapCoordinator:
    """Window/consensus engine. Owned by BackboneServicer, driven by its RPC
    handlers (rap_contrib interception, topic observation) and its sweeper
    (`tick`)."""

    def __init__(self, servicer, config: RapConfig | None = None) -> None:
        self.servicer = servicer
        self.config = config or RapConfig.from_env()
        # term = (boot_epoch_seconds << 16) | restart_counter -- durable and
        # monotonic across relay failovers by construction (doc F1/F2). The
        # counter lives in the sqlite store; without a store this relay is
        # in-memory only and the boot clock alone still orders restarts that
        # are more than a second apart.
        counter = 0
        if servicer.store is not None:
            counter = servicer.store.rap_restart_counter()
        self.term = (int(time.time()) << 16) | (counter & 0xFFFF)
        self.homes: dict = {}            # (run_id, plane) -> _HomePlane
        self.edges: dict = {}            # (run_id, plane) -> _EdgePlane
        self.retired_generations: dict = {}   # (run_id, plane) -> set
        # Finding #12: broadcasts that a peer NACKed or that failed in
        # flight are retried from tick() with backoff (relay mailboxes
        # dedup by idempotency key, so a duplicate is a no-op).
        self._publish_retries: list = []
        self.lock = threading.RLock()

    # -------------------------------------------------------------- helpers --
    def _record(self, name: str, value: float = 1.0) -> None:
        self.servicer._record(f"rap_{name}", value)

    def _home_endpoint(self, run_id: str, plane: str) -> str:
        return self.servicer.committer_for(f"rap:{run_id}:{plane}")

    def _is_home(self, run_id: str, plane: str) -> bool:
        # DEST-SPLIT (ae89 evidence dead-end, 2026-08-25): under
        # SINGLE_HOME the client routing sends each channel's traffic to
        # exactly ONE relay (owner -> relay_c), and consumers Poll that
        # same relay. Hashing the RAP home across all backbones here made
        # relay_c forward ~2/3 of contributions to relay_d/relay_m, whose
        # consensus mail landed in mailboxes nobody polls: owners saw
        # nodes=1/4 forever while every Deliver was dutifully accepted.
        # Same SINGLE_HOME blind spot as the csrda mirror pull (which
        # honors _dest_split_home via _is_committer); a dest-split relay
        # is THE home for every plane that lands on it.
        if self.servicer._dest_split_home():
            return True
        return (
            len(self.servicer.backbones) == 1
            or self._home_endpoint(run_id, plane)
            == self.servicer.self_endpoint
        )

    @staticmethod
    def _reject(reason: str) -> pb.DeliverAck:
        # INFO, not debug: silent rejects kept the evidence lane dark for
        # hours on ae89/ae90 (accepted=False -> client requeue -> HOL
        # alarms with no relay-side story at all).
        logger.info("rap reject reason=%s", reason)
        return pb.DeliverAck(accepted=False, error=f"rap_{reason}")

    # --------------------------------------------------------------- ingress --
    def handle_contrib(self, state, header, payload: bytes, *, relayed: bool):
        """Deliver/RelayDeliver interception for kind == 'rap_contrib'."""
        del relayed  # a forwarded raw contribution is handled like a local one
        try:
            head, blob = unpack_rap(payload)
        except (ValueError, json.JSONDecodeError) as exc:
            self._record("contrib_malformed")
            return self._reject(f"malformed:{exc}")
        run_id = str(head.get("run_id") or header.run_id)
        plane = str(head.get("plane", ""))
        if not plane:
            self._record("contrib_malformed")
            return self._reject("missing_plane")

        if not self._is_home(run_id, plane):
            return self._edge_ingest(header, payload, head, blob)

        with self.lock:
            if head.get("partial"):
                return self._home_ingest_partial(run_id, plane, head, blob)
            return self._home_ingest_raw(run_id, plane, head, blob)

    # ---- home: raw contribution ------------------------------------------
    def _home_plane(self, run_id: str, plane: str, generation: str):
        """Fetch-or-create home state, handling generation fencing.

        Returns (plane_state, ack_or_None). A retired generation is rejected;
        a NEW generation drops the old state entirely (doc: restore resets
        RAP planes to GENESIS; tree<->RAP migration is launch-scoped)."""
        key = (run_id, plane)
        if not generation:
            # An empty generation would silently become a usable plane key;
            # reject it like any other malformed identity (finding #9).
            self._record("contrib_malformed")
            return None, self._reject("missing_generation")
        retired = self.retired_generations.get(key)
        if retired is None:
            # Finding #9 (durability): retirement must survive relay
            # restarts and home failover, or delayed traffic from a dead
            # generation retakes the plane. Seed the in-memory set from the
            # store on first touch of this (run, plane).
            retired = set()
            store = self.servicer.store
            if store is not None:
                try:
                    retired = set(
                        store.rap_retired_generations(run_id, plane)
                    )
                except Exception:  # noqa: BLE001
                    logger.exception(
                        "failed loading retired rap generations for %s/%s",
                        run_id, plane,
                    )
            self.retired_generations[key] = retired
        current = self.homes.get(key)
        if current is not None and current.generation == generation:
            return current, None
        if generation in retired:
            self._record("contrib_retired_generation")
            return None, self._reject("retired_generation")
        if current is None:
            # Review round-2 #11: the pre-restart CURRENT generation must be
            # sticky across restarts. This toucher already passed the
            # retired check (a dead generation's stray packet must never
            # retire the live one); if it differs from the durably stored
            # current, the stored current is being superseded -- retire it
            # so its delayed traffic can never "reset" the plane back onto
            # the persisted old lineage.
            store = self.servicer.store
            if store is not None:
                try:
                    stored_current = store.rap_current_generation(
                        run_id, plane
                    )
                    if (
                        stored_current
                        and stored_current != generation
                        and stored_current not in retired
                    ):
                        retired.add(stored_current)
                        store.rap_retire_generation(
                            run_id, plane, stored_current
                        )
                        self._record("generation_restart_retirements")
                except Exception:  # noqa: BLE001
                    logger.exception(
                        "failed reconciling current rap generation %s/%s",
                        run_id, plane,
                    )
        if current is not None:
            retired.add(current.generation)
            store = self.servicer.store
            if store is not None:
                try:
                    store.rap_retire_generation(
                        run_id, plane, current.generation
                    )
                except Exception:  # noqa: BLE001
                    logger.exception(
                        "failed persisting retired rap generation %s/%s/%s",
                        run_id, plane, current.generation,
                    )
            self._record("generation_resets")
            logger.warning(
                "rap plane %s/%s generation reset: %s -> %s (state dropped, "
                "plane re-enters GENESIS)",
                run_id, plane, current.generation, generation,
            )
        fresh = _HomePlane(
            run_id=run_id, plane=plane, generation=generation, term=self.term
        )
        self._resume_from_store(fresh)
        self.homes[key] = fresh
        store = self.servicer.store
        if store is not None:
            try:
                # Durable current pointer (Review round-2 #11): survives
                # restart so a dead generation can never win first-touch.
                store.rap_set_current_generation(run_id, plane, generation)
            except Exception:  # noqa: BLE001
                logger.exception(
                    "failed persisting current rap generation %s/%s/%s",
                    run_id, plane, generation,
                )
        if fresh.window is None and (fresh.base is not None or fresh.seq > 0):
            # Finding #10: a store-resumed plane has lineage but no open
            # window, so GENESIS contributions bounce as stale_parent and
            # tokened ones as missing_token -- permanently idle. Open a
            # fresh window immediately and publish its token so composers
            # can re-anchor (caller holds self.lock, same as the GENESIS
            # bootstrap path).
            self._open_window(fresh)
            self.publish_window_token(fresh)
        return fresh, None

    def _resume_from_store(self, plane_state: _HomePlane) -> None:
        """A failover/restarted home reads the persisted tuple and continues;
        if the store is lost (or absent) the plane enters GENESIS."""
        store = self.servicer.store
        if store is None:
            return
        head = store.rap_head(
            run_id=plane_state.run_id,
            generation=plane_state.generation,
            plane=plane_state.plane,
        )
        if head is None:
            return
        plane_state.seq = int(head["seq"]) + 1
        committed = head.get("committed")
        if committed is not None:
            plane_state.parent_sha = str(committed["sha"])
            plane_state.base_blob = committed["payload"]
            plane_state.base = decode_payload(committed["payload"], "bf16")
            plane_state.numel = int(plane_state.base.size)
        self._record("planes_resumed_from_store")
        logger.info(
            "rap plane %s/%s resumed from store at seq=%d parent=%s "
            "(new term=%d)",
            plane_state.run_id, plane_state.plane, plane_state.seq - 1,
            plane_state.parent_sha[:12], self.term,
        )

    def _home_ingest_raw(
        self, run_id: str, plane: str, head: dict, blob: bytes
    ):
        generation = str(head.get("generation", ""))
        plane_state, ack = self._home_plane(run_id, plane, generation)
        if ack is not None:
            return ack
        if plane_state.failed:
            return self._reject("plane_failed")
        cid = int(head.get("composer_id", -1))
        incarnation = str(head.get("incarnation", ""))
        if cid < 0 or not incarnation:
            self._record("contrib_malformed")
            return self._reject("missing_identity")

        # One live incarnation per composer: a new nonce supersedes; anything
        # from a superseded nonce is rejected forever (doc F16).
        superseded = plane_state.superseded.setdefault(cid, set())
        if incarnation in superseded:
            self._record("contrib_superseded_incarnation")
            return self._reject("superseded_incarnation")
        entry = plane_state.roster.get(cid)
        if entry is not None and entry["incarnation"] != incarnation:
            superseded.add(entry["incarnation"])
            self._record("incarnation_superseded")
            if (
                plane_state.window is not None
                and cid in plane_state.window.contributions
            ):
                plane_state.window.contributions.pop(cid, None)
                plane_state.window.contribution_meta.pop(cid, None)

        # Plane-uniform recipe: eta/clip_ratio are launch-scoped env-derived
        # config on every composer; a mismatch is a mixed deploy, not a vote.
        eta = float(head.get("eta", 1.0))
        clip_ratio = float(head.get("clip_ratio", 1.0))
        if plane_state.eta is None:
            plane_state.eta = eta
            plane_state.clip_ratio = clip_ratio
        elif plane_state.eta != eta or plane_state.clip_ratio != clip_ratio:
            self._record("contrib_config_mismatch")
            return self._reject("config_mismatch")

        numel = int(head.get("numel", 0))
        if numel <= 0 or len(blob) != numel * 2:
            self._record("contrib_malformed")
            return self._reject(f"payload_size:{len(blob)}_for_numel:{numel}")
        if plane_state.numel is None:
            plane_state.numel = numel
        elif plane_state.numel != numel:
            self._record("contrib_malformed")
            return self._reject(f"numel_mismatch:{numel}!={plane_state.numel}")

        token = head.get("token")
        if token == RAP_GENESIS:
            if plane_state.base is not None or plane_state.seq > 0:
                # This composer has not seen C yet; it will, via the topic.
                self._record("contrib_stale_parent")
                return self._reject("stale_parent")
            if plane_state.window is None:
                self._open_window(plane_state)
                self.publish_window_token(plane_state)
        else:
            window = plane_state.window
            if not isinstance(token, dict) or window is None:
                self._record("contrib_missing_token")
                return self._reject("missing_token")
            if str(token.get("parent_sha")) != str(window.token["parent_sha"]):
                self._record("contrib_stale_parent")
                return self._reject("stale_parent")
            if (
                int(token.get("term", -1)) != int(window.token["term"])
                or int(token.get("seq", -1)) != int(window.token["seq"])
            ):
                self._record("contrib_stale_window")
                return self._reject("stale_window")

        window = plane_state.window
        applied = head.get("applied")
        meta = {
            "local_step": int(head.get("local_step", 0)),
            "tokens_seen": int(head.get("tokens_seen", 0)),
            "applied": tuple(applied) if applied else None,
            "incarnation": incarnation,
            "region": str(head.get("region", "")),
        }
        # One slot per (composer, incarnation): a retry overwrites its own
        # slot -- duplicates are structurally impossible.
        window.contributions[cid] = decode_payload(blob, "bf16")
        window.contribution_meta[cid] = meta
        plane_state.roster[cid] = {
            "region": meta["region"],
            "incarnation": incarnation,
            "streak": plane_state.roster.get(cid, {}).get("streak", 0),
            "applied": meta["applied"],
        }
        self._record("contributions")
        self._observe_applied_lag(plane_state, cid, meta["applied"])
        return pb.DeliverAck(accepted=True, sequence=int(window.token["seq"]))

    def _home_ingest_partial(
        self, run_id: str, plane: str, head: dict, blob: bytes
    ):
        generation = str(head.get("generation", ""))
        plane_state, ack = self._home_plane(run_id, plane, generation)
        if ack is not None:
            return ack
        if plane_state.failed:
            return self._reject("plane_failed")
        window = plane_state.window
        token = head.get("token")
        if window is None or not isinstance(token, dict):
            self._record("partial_missing_token")
            return self._reject("missing_token")
        if (
            int(token.get("term", -1)) != int(window.token["term"])
            or int(token.get("seq", -1)) != int(window.token["seq"])
            or str(token.get("parent_sha")) != str(window.token["parent_sha"])
        ):
            self._record("partial_stale_window")
            return self._reject("stale_window")
        region = str(head.get("region", ""))
        members = {
            int(m["cid"]): {
                "norm": float(m.get("norm", 0.0)),
                "local_step": int(m.get("local_step", 0)),
                "tokens_seen": int(m.get("tokens_seen", 0)),
                "applied": tuple(m["applied"]) if m.get("applied") else None,
                "incarnation": str(m.get("incarnation", "")),
                "region": region,
            }
            for m in head.get("members", [])
        }
        overlap = set(members) & set(window.contributions)
        for part in window.partials.values():
            overlap |= set(members) & set(part.members)
        if overlap:
            # Disjoint bitmaps are an invariant, not a hope (doc F3 step 4).
            self._record("partial_overlap_fatal")
            logger.error(
                "rap plane %s/%s: region %s partial overlaps composers %s -- "
                "refused",
                run_id, plane, region, sorted(overlap),
            )
            return self._reject("partial_overlap")
        vector = np.frombuffer(blob, dtype="<f4").astype(np.float32, copy=True)
        if plane_state.numel is not None and vector.size != plane_state.numel:
            self._record("partial_malformed")
            return self._reject("numel_mismatch")
        window.partials[region] = RapPartial(
            vector_sum=vector,
            count=int(head.get("count", len(members))),
            members=members,
        )
        for cid, meta in members.items():
            plane_state.roster[cid] = {
                "region": region,
                "incarnation": meta["incarnation"],
                "streak": plane_state.roster.get(cid, {}).get("streak", 0),
                "applied": meta["applied"],
            }
            self._observe_applied_lag(plane_state, cid, meta["applied"])
        self._record("partials_ingested")
        return pb.DeliverAck(accepted=True, sequence=int(window.token["seq"]))

    def _observe_applied_lag(self, plane_state, cid: int, applied) -> None:
        """A member > applied_lag_limit committed versions behind is alarmed;
        its stale-parent contributions are already rejected -- this closes the
        observation loop (doc F8)."""
        del cid
        if applied is None:
            return
        applied_term, applied_seq = int(applied[0]), int(applied[1])
        if applied_term == plane_state.term:
            lag = (plane_state.seq - 1) - applied_seq
        else:
            lag = self.config.applied_lag_limit + 1   # older term: behind
        if lag > self.config.applied_lag_limit:
            self._record("member_version_lag_alarms")

    # ---- edge (non-home relay) -------------------------------------------
    def _edge_ingest(self, header, payload, head: dict, blob: bytes):
        run_id = str(head.get("run_id") or header.run_id)
        plane = str(head.get("plane", ""))
        home = self._home_endpoint(run_id, plane)
        token = head.get("token")
        if (
            self.config.edge_prereduce
            and not head.get("partial")
            and isinstance(token, dict)
        ):
            with self.lock:
                edge = self.edges.setdefault((run_id, plane), _EdgePlane())
                key = (int(token["term"]), int(token["seq"]))
                window = edge.windows.get(key)
                if window is None:
                    window = _EdgeWindow(token=dict(token))
                    edge.windows[key] = window
                if not window.shipped and not window.partial_attempted:
                    window.payloads[int(head["composer_id"])] = (head, blob)
                    self._record("edge_contributions")
                    return pb.DeliverAck(
                        accepted=True, sequence=int(token["seq"])
                    )
                # This window's partial already shipped (or its delivery is
                # ambiguous): forwarding raw now would trip the home's
                # region-conflict skip and void the WHOLE region's window
                # (Review round-2 #13). The contribution is late; reject it
                # like the home would.
                self._record("edge_late_contributions_rejected")
                return self._reject("stale_window")
        # Forward raw: one algebra site (the home), zero edge state. The
        # home groups by the region tag, so the merge is identical.
        try:
            self.servicer._relay_to(header, payload, home)
            self._record("forwarded_to_home")
            return pb.DeliverAck(accepted=True, sequence=0)
        except Exception as exc:  # noqa: BLE001
            self._record("forward_failures")
            return self._reject(f"forward_failed:{type(exc).__name__}")

    def _prune_superseded_consensus(
        self, state, *, keep_idem: str, slot: int
    ) -> int:
        """Retire STRICTLY-OLDER consensus payloads from a topic mailbox.

        Consensus is anchored-absolute: only the NEWEST matters to any
        subscriber, so an older multi-MB consensus item is pure backlog. On
        atlas-e a laggard behind W windows had to stream W x ~5.9MB through
        a degraded link to reach the one artifact it needed; pruning bounds
        every laggard's catch-up to ONE payload download regardless of lag
        -- the property that scales to hundreds of nodes. Window and
        seq_advance items are tiny and keep their history.

        Ordering discipline (Review): compare by (term, seq) parsed from the
        idempotency key, same plane AND generation only, STRICTLY older than
        the kept item -- never key inequality. A delayed retry of an OLD
        consensus therefore prunes nothing newer than itself; combined with
        prune-AFTER-store call sites, the newest item can never be deleted
        and then blocked from reinsertion by the dedup window. Durable rows
        are deleted in the same operation so a relay restart cannot
        resurrect the backlog.
        """
        keep = consensus_topic_order(keep_idem)
        if keep is None:
            return 0
        keep_scope, keep_order = keep
        box = state.mailbox(slot)
        pruned: list[int] = []
        with box.arrival:
            for sequence in list(box.items):
                item = box.items[sequence]
                if item.header.kind != "rap_consensus":
                    continue
                parsed = consensus_topic_order(
                    str(item.header.idempotency_key)
                )
                if parsed is None:
                    continue
                scope, order = parsed
                if scope == keep_scope and order < keep_order:
                    box.nbytes -= len(item.payload)
                    del box.items[sequence]
                    pruned.append(sequence)
        store = getattr(self.servicer, "store", None)
        if store is not None:
            for sequence in pruned:
                store.delete_mail(
                    run_id=state.run_id, composer_id=slot, sequence=sequence
                )
        if pruned:
            self._record("consensus_superseded_pruned", float(len(pruned)))
        return len(pruned)

    def prune_after_store(self, state, header) -> None:
        """Post-store hook (server Deliver path AND home publish): prune the
        consensus items this just-stored one supersedes. Runs strictly AFTER
        the replacement insert commits, so the topic always holds at least
        the newest consensus."""
        self._prune_superseded_consensus(
            state,
            keep_idem=str(header.idempotency_key),
            slot=int(header.dest_composer),
        )

    def observe_broadcast(self, state, header, payload: bytes) -> None:
        """Relayed rap_consensus/rap_window topic items passing through this
        relay update its edge token/base cache (pre-reduce needs both).
        Pruning does NOT happen here: this hook runs BEFORE the item is
        stored, and pruning pre-store raced a delayed old retry into
        deleting the newer consensus (Review c) -- the prune lives in the
        post-store hook instead."""
        del state
        if not self.config.edge_prereduce:
            return
        try:
            head, blob = unpack_rap(payload)
        except (ValueError, json.JSONDecodeError):
            return
        run_id = str(head.get("run_id") or header.run_id)
        plane = str(head.get("plane", ""))
        if not plane or self._is_home(run_id, plane):
            return
        with self.lock:
            edge = self.edges.setdefault((run_id, plane), _EdgePlane())
            next_window = head.get("next_window") or (
                head if header.kind == "rap_window" else None
            )
            if next_window:
                edge.token = dict(next_window)
            if head.get("artifact") == "consensus" and blob:
                edge.base = decode_payload(blob, "bf16")
                edge.base_sha = str(head.get("sha", ""))

    # ------------------------------------------------------------ lifecycle --
    def _open_window(self, plane_state: _HomePlane) -> dict:
        logger.info(
            "rap window open plane=%s gen=%s term=%s seq=%s",
            plane_state.plane, plane_state.generation,
            plane_state.term, plane_state.seq,
        )
        token = {
            "generation": plane_state.generation,
            "plane": plane_state.plane,
            "term": plane_state.term,
            "seq": plane_state.seq,
            "parent_sha": plane_state.parent_sha,
            "deadline_ts": time.time() + self.config.window_s,
            "clip_scale": plane_state.clip_scale,
            "window_s": self.config.window_s,
        }
        plane_state.window = _HomeWindow(token=token)
        return token

    def tick(self) -> None:
        """Deadline-close every due window. Called from the server sweeper.
        Windows close at DEADLINE, never early (doc F3)."""
        now = time.time()
        with self.lock:
            for plane_state in list(self.homes.values()):
                window = plane_state.window
                if (
                    plane_state.failed
                    or window is None
                    or now < float(window.token["deadline_ts"])
                ):
                    continue
                try:
                    self._close_window(plane_state)
                except Exception:  # noqa: BLE001
                    logger.exception(
                        "rap window close failed for %s/%s",
                        plane_state.run_id, plane_state.plane,
                    )
                    self._record("close_errors")
            if self.config.edge_prereduce:
                self._ship_due_edge_windows(now)
            due_publishes = (
                self._pump_publish_retries(now)
                if self._publish_retries
                else []
            )
        # Broadcast legs run with the lock RELEASED (Review round-2 #14).
        for entry in due_publishes:
            self._relay_publish(
                entry["header"],
                entry["payload"],
                entry["endpoint"],
                attempts=int(entry["attempts"]),
            )

    def _ship_due_edge_windows(self, now: float) -> None:
        # Finding #11: ship with a LEAD before the home's deadline (a
        # partial leaving AT the deadline arrives after the home closed and
        # is stale-rejected wholesale), keep the window until delivery
        # SUCCEEDS (a transient failure retries next tick), and keep the
        # shipped window resident until a TTL so late same-window
        # contributions take the raw-forward path instead of respawning a
        # fresh, already-expired window that double-ships the region.
        lead = self.config.effective_edge_lead_s
        ttl = max(2.0 * float(self.config.window_s), 30.0)
        for (run_id, plane), edge in self.edges.items():
            for key, window in list(edge.windows.items()):
                deadline = float(window.token["deadline_ts"])
                if now >= deadline + ttl:
                    edge.windows.pop(key, None)
                    if (
                        not window.shipped
                        and window.payloads
                        and not window.partial_attempted
                    ):
                        # Could not deliver the partial for two windows:
                        # last resort raw forward so nothing is silently
                        # lost (the home decides staleness, not the edge).
                        # Never after a partial ATTEMPT: an ambiguous
                        # delivery plus raw rows trips the home's fatal
                        # region-conflict skip (Review round-2 #13).
                        self._forward_window_raw(run_id, plane, window)
                    elif not window.shipped:
                        self._record("edge_windows_abandoned")
                    continue
                if window.shipped or now < deadline - lead:
                    continue
                if not window.payloads:
                    window.shipped = True
                    continue
                if self._ship_partial(run_id, plane, edge, window):
                    window.shipped = True

    def _forward_window_raw(self, run_id, plane, window) -> bool:
        """Forward every buffered contribution unreduced to the home."""
        home = self._home_endpoint(run_id, plane)
        delivered = True
        for _cid, (head, blob) in sorted(window.payloads.items()):
            try:
                header = self._contrib_header(run_id, head, blob)
                ack = self.servicer._relay_to(
                    header, pack_rap(head, blob), home
                )
                if ack is not None and not bool(
                    getattr(ack, "accepted", True)
                ):
                    # The home processed and refused (Review round-2 #12):
                    # count it; a semantic reject will not change on retry.
                    self._record("forward_rejected")
                else:
                    self._record("forwarded_to_home")
            except Exception:  # noqa: BLE001
                self._record("forward_failures")
                delivered = False
        return delivered

    def _ship_partial(self, run_id, plane, edge, window) -> bool:
        token = window.token
        base = edge.base if token["parent_sha"] != RAP_GENESIS else None
        if token["parent_sha"] != RAP_GENESIS and (
            base is None
            or str(edge.base_sha or "") != str(token["parent_sha"])
        ):
            # No base, or a base from a DIFFERENT lineage than the token's
            # parent (this edge missed a consensus broadcast): pre-reducing
            # against it would corrupt the clip algebra with no way for the
            # home to detect it. Forward raw so nothing is lost.
            return self._forward_window_raw(run_id, plane, window)
        contributions = {}
        member_meta = {}
        for cid, (head, blob) in window.payloads.items():
            contributions[cid] = decode_payload(blob, "bf16")
            member_meta[cid] = {
                "local_step": int(head.get("local_step", 0)),
                "tokens_seen": int(head.get("tokens_seen", 0)),
                "applied": head.get("applied"),
                "incarnation": str(head.get("incarnation", "")),
            }
        partial = regional_partial(
            contributions, base,
            clip_scale=token.get("clip_scale"),
            clip_ratio=float(
                next(iter(window.payloads.values()))[0].get("clip_ratio", 1.0)
            ),
            member_meta=member_meta,
        )
        head = {
            "v": 1,
            "partial": True,
            "plane": plane,
            "run_id": run_id,
            "generation": str(token["generation"]),
            "region": self.servicer.region,
            "token": {
                "term": token["term"], "seq": token["seq"],
                "parent_sha": token["parent_sha"],
            },
            "count": partial.count,
            "members": [
                {"cid": cid, **meta}
                for cid, meta in sorted(partial.members.items())
            ],
            "numel": int(partial.vector_sum.size),
            "dtype": "f32",
        }
        blob = np.ascontiguousarray(partial.vector_sum, dtype="<f4").tobytes()
        # Ambiguity fence (Review round-2 #13): from here the home MAY hold
        # this region's partial even if the RPC fails, so raw rows for this
        # window are forever off the table.
        window.partial_attempted = True
        try:
            header = self._contrib_header(run_id, head, blob)
            ack = self.servicer._relay_to(
                header, pack_rap(head, blob),
                self._home_endpoint(run_id, plane),
            )
            if ack is not None and not bool(getattr(ack, "accepted", True)):
                # The home processed and refused -- a semantic reject
                # (stale window, retired generation) that a retry cannot
                # change (Review round-2 #12). Resolve the window.
                self._record("partial_ship_rejected")
                return True
            self._record("partials_shipped")
            return True
        except Exception:  # noqa: BLE001
            # Finding #11: the window stays resident; the next tick retries
            # the PARTIAL (never raw -- see the fence above).
            self._record("partial_ship_failures")
            return False

    def _contrib_header(
        self, run_id: str, head: dict, blob: bytes
    ) -> pb.Header:
        return pb.Header(
            run_id=run_id,
            composer_id=int(head.get("composer_id", 0)),
            dest_composer=rap_topic_slot(str(head.get("plane", ""))),
            kind="rap_contrib",
            total_bytes=len(pack_rap(head, blob)),
            dtype="opaque",
        )

    # -------------------------------------------------------------- closing --
    def _close_window(self, plane_state: _HomePlane) -> None:
        window = plane_state.window
        token = window.token
        partials = dict(window.partials)
        if window.contributions:
            # The home's own raw intake becomes per-region partials through
            # the SAME function the edges use -- one algebra, bitwise equal.
            by_region: dict = {}
            meta_by_region: dict = {}
            for cid, vector in window.contributions.items():
                region = window.contribution_meta[cid]["region"] or "home"
                by_region.setdefault(region, {})[cid] = vector
                meta_by_region.setdefault(region, {})[cid] = (
                    window.contribution_meta[cid]
                )
            for region, contribs in by_region.items():
                if region in partials:
                    self._record("partial_overlap_fatal")
                    logger.error(
                        "rap plane %s/%s: raw contributions and a shipped "
                        "partial both claim region %s -- window skipped",
                        plane_state.run_id, plane_state.plane, region,
                    )
                    self._skip_window(plane_state, reason="region_conflict")
                    return
                partials[region] = regional_partial(
                    contribs, plane_state.base,
                    clip_scale=(
                        token.get("clip_scale")
                        if plane_state.base is not None else None
                    ),
                    clip_ratio=float(plane_state.clip_ratio or 1.0),
                    member_meta=meta_by_region[region],
                )

        if not partials:
            self._skip_window(plane_state, reason="empty")
            return

        combined = combine_partials(partials)
        contributors = set(combined.members)

        # Pause: a member with streak >= pause_streak freezes consensus until
        # it re-appears (its contribution this window lifts the pause).
        if plane_state.paused:
            still_dark = any(
                entry["streak"] >= self.config.pause_streak
                and cid not in contributors
                for cid, entry in plane_state.roster.items()
            )
            if still_dark:
                self._skip_window(
                    plane_state, reason="paused", contributors=contributors
                )
                return
            plane_state.paused = False
            self._record("plane_unpaused")

        # Quorum: overall floor AND >= floor(0.5 * region_size) from EVERY
        # region -- a half-dark region blocks advancement rather than being
        # silently outvoted (doc F6).
        roster_by_region: dict = {}
        for cid, entry in plane_state.roster.items():
            roster_by_region.setdefault(
                entry["region"] or "home", set()
            ).add(cid)
        contributed_by_region: dict = {}
        for cid in contributors:
            region = combined.members[cid].get("region") or (
                plane_state.roster.get(cid, {}).get("region") or "home"
            )
            contributed_by_region.setdefault(region, set()).add(cid)
        quorum_ok = combined.count >= self.config.quorum_min
        for region, members in roster_by_region.items():
            floor_needed = len(members) // 2
            if len(contributed_by_region.get(region, ())) < floor_needed:
                quorum_ok = False
                self._record("region_quorum_blocks")
        if not quorum_ok:
            self._skip_window(
                plane_state, reason="quorum", contributors=contributors
            )
            return

        # Bounded logical-time weighting: alarm past MAX_STEP_SPREAD, skip at
        # 2x the bound (doc F7).
        steps = [
            int(m.get("local_step", 0)) for m in combined.members.values()
        ]
        spread = max(steps) - min(steps) if steps else 0
        if spread > 2 * self.config.max_step_spread:
            self._record("step_spread_skips")
            self._skip_window(
                plane_state, reason="step_spread", contributors=contributors
            )
            return
        if spread > self.config.max_step_spread:
            self._record("step_spread_alarms")

        consensus = merge_consensus(
            plane_state.base, combined, eta=float(plane_state.eta or 1.0)
        )
        # The canonical consensus IS the bf16 wire value: hold the base as the
        # exact fp32 embedding of what was published, so a failover home that
        # reloads the blob continues from bit-identical state.
        blob = encode_payload(consensus, "bf16")
        canonical = decode_payload(blob, "bf16")
        sha = consensus_sha(blob)
        norms = sorted(
            float(m.get("norm", 0.0)) for m in combined.members.values()
        )
        median_norm = float(np.median(np.asarray(norms, dtype=np.float64)))

        # Persist-before-publish CAS on (term, seq, parent_sha). A
        # same-(term,seq)-different-sha observation is FATAL (doc F1/F2).
        if not self._persist(
            plane_state, sha=sha, artifact="consensus", payload=blob
        ):
            return

        committed_seq = plane_state.seq
        plane_state.base = canonical
        plane_state.base_blob = blob
        plane_state.parent_sha = sha
        plane_state.seq += 1
        plane_state.clip_scale = median_norm
        self._update_streaks(plane_state, contributors)
        next_token = self._open_window(plane_state)
        self._record("windows_committed")
        self._publish(
            plane_state,
            head={
                "v": 1,
                "plane": plane_state.plane,
                "run_id": plane_state.run_id,
                "generation": plane_state.generation,
                "artifact": "consensus",
                "term": plane_state.term,
                "seq": committed_seq,
                "parent_sha": token["parent_sha"],
                "sha": sha,
                "count": combined.count,
                "numel": int(canonical.size),
                "dtype": "bf16",
                "stats": {"median_norm": median_norm},
                "next_window": next_token,
            },
            blob=blob,
        )

    def _skip_window(
        self, plane_state: _HomePlane, *, reason: str,
        contributors=frozenset(),
    ) -> None:
        """SKIPPED: publish SEQ_ADVANCE -- watermark moves, parent does not,
        no tensor payload, no parameter operation anywhere (doc F4)."""
        token = plane_state.window.token
        if not self._persist(
            plane_state, sha="", artifact="seq_advance", payload=None
        ):
            return
        logger.info(
            "rap window SKIP plane=%s seq=%s reason=%s contributors=%d",
            plane_state.plane, plane_state.seq, reason, len(contributors),
        )
        skipped_seq = plane_state.seq
        plane_state.seq += 1
        if reason != "paused":
            self._update_streaks(plane_state, set(contributors))
        next_token = self._open_window(plane_state)
        self._record("windows_skipped")
        self._record(f"windows_skipped_{reason}")
        self._publish(
            plane_state,
            head={
                "v": 1,
                "plane": plane_state.plane,
                "run_id": plane_state.run_id,
                "generation": plane_state.generation,
                "artifact": "seq_advance",
                "term": plane_state.term,
                "seq": skipped_seq,
                "parent_sha": token["parent_sha"],
                "sha": "",
                "reason": reason,
                "next_window": next_token,
            },
            blob=b"",
        )

    def _update_streaks(self, plane_state: _HomePlane, contributors) -> None:
        for cid, entry in plane_state.roster.items():
            if cid in contributors:
                entry["streak"] = 0
                continue
            entry["streak"] += 1
            if entry["streak"] == self.config.alarm_streak:
                self._record("member_streak_alarms")
                logger.warning(
                    "rap plane %s/%s: composer %d has missed %d consecutive "
                    "windows",
                    plane_state.run_id, plane_state.plane, cid,
                    entry["streak"],
                )
            if entry["streak"] >= self.config.pause_streak:
                if not plane_state.paused:
                    plane_state.paused = True
                    self._record("plane_paused")
                    logger.error(
                        "rap plane %s/%s PAUSED: composer %d dark for %d "
                        "windows -- consensus frozen until it re-appears",
                        plane_state.run_id, plane_state.plane, cid,
                        entry["streak"],
                    )

    def _persist(
        self, plane_state: _HomePlane, *, sha: str, artifact: str, payload
    ) -> bool:
        store = self.servicer.store
        if store is None:
            return True
        outcome = store.rap_cas_put(
            run_id=plane_state.run_id,
            generation=plane_state.generation,
            plane=plane_state.plane,
            term=plane_state.term,
            seq=plane_state.seq,
            parent_sha=plane_state.parent_sha,
            sha=sha,
            artifact=artifact,
            payload=payload,
            committed_at=time.time(),
        )
        if outcome in ("ok", "duplicate"):
            return True
        if outcome == "conflict":
            # Two different consensuses for one (term, seq): the invariant the
            # whole design rests on is broken. Alarm and freeze the plane; the
            # family falls back to its tree transport at the next launch.
            plane_state.failed = True
            self._record("fatal_conflicts")
            logger.critical(
                "rap plane %s/%s FATAL: same (term=%d, seq=%d) already "
                "persisted with a different sha -- plane frozen",
                plane_state.run_id, plane_state.plane, plane_state.term,
                plane_state.seq,
            )
            return False
        # 'stale': another home advanced past us (failover overlap). Freeze
        # this instance's plane; the surviving home carries on.
        plane_state.failed = True
        self._record("cas_stale")
        logger.error(
            "rap plane %s/%s: CAS stale at (term=%d, seq=%d, parent=%s) -- "
            "another home has advanced; this instance stands down",
            plane_state.run_id, plane_state.plane, plane_state.term,
            plane_state.seq, plane_state.parent_sha[:12],
        )
        return False

    # ------------------------------------------------------------ publishing --
    def publish_window_token(self, plane_state: _HomePlane) -> None:
        """Standalone rap_window (GENESIS bootstrap / resume): there is no
        consensus artifact yet to piggyback the token on."""
        if plane_state.window is None:
            return
        head = {
            "v": 1,
            "plane": plane_state.plane,
            "run_id": plane_state.run_id,
            "generation": plane_state.generation,
            **plane_state.window.token,
        }
        self._publish(plane_state, head=head, blob=b"", kind="rap_window")

    def _publish(
        self, plane_state: _HomePlane, *, head: dict, blob: bytes,
        kind: str = "rap_consensus",
    ) -> None:
        logger.info(
            "rap publish plane=%s kind=%s seq=%s artifact=%s",
            plane_state.plane, kind, head.get("seq"), head.get("artifact"),
        )
        payload = pack_rap(head, blob)
        slot = rap_topic_slot(plane_state.plane)
        idem = (
            f"rap:{plane_state.plane}:{plane_state.generation}:"
            f"{head.get('term')}:{head.get('seq')}:{kind}"
        )
        header = pb.Header(
            run_id=plane_state.run_id,
            composer_id=0,
            dest_composer=slot,
            idempotency_key=idem,
            kind=kind,
            total_bytes=len(payload),
            dtype="opaque",
        )
        state = self.servicer._run(plane_state.run_id)
        self.servicer._store_mailbox_item(
            state, slot, header, payload, idem_key=idem
        )
        if kind == "rap_consensus":
            # Home-side half of the bounded-backlog property; the peer-
            # relay half runs from the server's Deliver path AFTER the
            # fanned copy is stored there. Both sites prune post-store.
            self.prune_after_store(state, header)
        # Peer legs are QUEUED here and sent from tick() OUTSIDE the
        # coordinator lock (Review round-2 #14): a blocking peer RPC under
        # self.lock, while that peer's handler needs its own lock to answer,
        # is an AB/BA wait that stalls every RAP ingest and deadline close
        # for the RPC timeout. Costs at most one sweeper period (0.25s) of
        # broadcast latency against a 45s window.
        for endpoint in self.servicer.peers:
            self._queue_publish(
                header, payload, endpoint, attempts=0, delay_s=0.0
            )
        self._record("artifacts_published")

    def _queue_publish(
        self, header, payload: bytes, endpoint: str, *,
        attempts: int, delay_s: float,
    ) -> None:
        with self.lock:
            if len(self._publish_retries) >= 1024:
                self._publish_retries.pop(0)
                self._record("publish_retry_evictions")
            self._publish_retries.append(
                {
                    "header": header,
                    "payload": payload,
                    "endpoint": endpoint,
                    "attempts": attempts,
                    "next_at": time.time() + delay_s,
                }
            )

    def _relay_publish(
        self, header, payload: bytes, endpoint: str, *, attempts: int
    ) -> None:
        """One broadcast leg; NACKs and errors requeue with backoff (#12).

        A region that misses one consensus broadcast trains blind until the
        next full consensus reaches it, and a SEQ_ADVANCE arriving first
        strands its composers behind an unanchored watermark. Peer relay
        mailboxes dedup by idempotency key, so retries are always safe.
        Runs WITHOUT the coordinator lock (see _publish).
        """
        reason = ""
        try:
            ack = self.servicer._relay_to(header, payload, endpoint)
            if ack is None or bool(getattr(ack, "accepted", True)):
                self._record("publish_relayed")
                return
            reason = str(getattr(ack, "error", "nack"))
        except Exception as error:  # noqa: BLE001
            reason = f"rpc:{type(error).__name__}"
        self._record("publish_relay_failures")
        if attempts + 1 >= 8:
            self._record("publish_retry_drops")
            logger.warning(
                "rap broadcast to %s dropped after %d attempts (%s)",
                endpoint, attempts + 1, reason,
            )
            return
        self._queue_publish(
            header, payload, endpoint,
            attempts=attempts + 1,
            delay_s=min(2.0 ** attempts, 15.0),
        )

    def _pump_publish_retries(self, now: float) -> list:
        """Swap out the due legs; caller sends them OUTSIDE the lock."""
        due: list = []
        keep: list = []
        for entry in self._publish_retries:
            if now >= float(entry["next_at"]):
                due.append(entry)
            else:
                keep.append(entry)
        self._publish_retries = keep
        return due
