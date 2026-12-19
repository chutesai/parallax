"""Sealed trunk routing, shared by deployment, genesis and all wire consumers.

MESH_TRUNK_HOME_MAP is a JSON object or comma-separated ``fragment=relay``
entries. Relays may be endpoints or names from MESH_TRUNK_RELAYS /
MESH_BACKBONE_CSRDA_RELAYS. An explicit map always covers exactly 0..23.

A signed RelaySet (``relay_set=``) selects homes by relay id (B3.2.2,
B3.2.4.6). Endpoint strings are hints loaded from that id.
"""
from __future__ import annotations

import functools
import hashlib
import json
import os
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from mesh.wire.status import DynError, DynStatus

MAP_ENV = "MESH_TRUNK_HOME_MAP"
# NEXT.md section 8 final allocation: relay_a 0,4,8,12,16,20,19,23; relay_b 1,5,9,13,17,21;
# relay_c 2,6,10,14,18,22; relay_d 3,7,11,15.
SEALED_HOME_MAP = {i: ("relay_a" if i in (19, 23) else ("relay_a", "relay_b", "relay_c", "relay_d")[i % 4]) for i in range(24)}
SEALED_HOME_MAP_TEXT = ",".join(f"{p}={SEALED_HOME_MAP[p]}" for p in range(24))


def _default_n_fragments(env: Mapping[str, str], n_fragments: int | None) -> int:
    if n_fragments is not None:
        return int(n_fragments)
    raw = str(env.get("MESH_TRUNK_FRAGMENTS", "") or "").strip()
    if not raw:
        return 24
    try:
        val = int(raw)
    except ValueError:
        return 24
    return val if val >= 1 else 24


def resolve_home_map(relays=None, *, env=None, n_fragments: int | None = None, relay_set=None):
    """fragment -> home for every fragment (a fresh dict per call).

    ``relay_set`` (a RelaySet-like mapping) wins over ``relays`` and returns
    relay ids. When ``MESH_BACKBONE_RELAY_IDS`` is set and no RelaySet is
    passed, endpoint hints in ``relays`` and in the region aliases are
    translated to those ids (ValueError: this is the config channel).
    With neither set, the static path is unchanged.
    """
    env = os.environ if env is None else env
    n_fragments = _default_n_fragments(env, n_fragments)
    if relay_set is not None:
        raw = env.get(MAP_ENV, "").strip()
        home_map = _loose_home_map(raw) if raw else None
        return resolve_homes_from_relay_set(relay_set, home_map, n_fragments)
    aliases = {}
    for name in ("MESH_TRUNK_RELAYS", "MESH_BACKBONE_CSRDA_RELAYS"):
        for entry in env.get(name, "").split(","):
            if "=" in entry:
                key, endpoint = (s.strip() for s in entry.split("=", 1))
                if key in aliases and aliases[key] != endpoint:
                    raise ValueError(f"inconsistent relay alias {key}")
                aliases[key] = endpoint
    if relays is None:
        raw_relays = env.get("MESH_TRUNK_RELAYS") or env.get("MESH_BACKBONE_CSRDA_RELAYS", "")
        relays = [s.strip().split("=", 1)[-1] for s in raw_relays.split(",") if s.strip()]
    relays = tuple(sorted({str(item).strip() for item in relays if str(item).strip()}))
    raw_ids = env.get("MESH_BACKBONE_RELAY_IDS", "").strip()
    explicit_aliases = dict(aliases)
    if raw_ids:
        relays, aliases = _translate_pin(relays, aliases, raw_ids)
    if not relays:
        raise ValueError("home map needs at least one relay")
    raw = env.get(MAP_ENV, "").strip()
    if not raw:
        return {p: relays[p % len(relays)] for p in range(n_fragments)}
    if int(n_fragments) < 1:
        raise ValueError("n_fragments must be >= 1")
    if raw_ids:
        # [DECISION] A region name is an alias only while exactly one relay
        # id carries it. Selecting a name that resolves to more than one id
        # is refused here. An explicit name=endpoint alias that already
        # binds one pin row still wins, so the refusal is only for a value
        # the endpoint table did not bind.
        _refuse_ambiguous_region_alias(raw, raw_ids, explicit_aliases)
    return dict(_parse_home_map(raw, relays, tuple(sorted(aliases.items())), int(n_fragments)))


@functools.lru_cache(maxsize=64)
def _parse_home_map(raw, relays, aliases, n_fragments: int = 24):
    """Pure parse of one explicit map (cached: every envelope, record and
    checkpoint binds the map, and a home resolves it per RPC)."""
    aliases = dict(aliases)
    pairs = json.loads(raw, object_pairs_hook=lambda pairs: pairs) if raw.startswith("{") else [s.split("=", 1) for s in raw.split(",")]
    result = {}
    for key, value in pairs:
        p = int(key)
        if str(p) != str(key).strip() or p in result:
            raise ValueError(f"duplicate or noncanonical fragment {key}")
        endpoint = aliases.get(str(value).strip(), str(value).strip())
        if endpoint not in relays:
            raise ValueError(f"unknown home relay {value}")
        result[p] = endpoint
    if set(result) != set(range(int(n_fragments))):
        raise ValueError(f"home map must contain each fragment 0..{int(n_fragments) - 1} exactly once")
    return result


def compute_home_map(
    homes: Sequence[str],
    *,
    n_fragments: int = 24,
    n_homes: int | None = None,
) -> dict[int, str]:
    """Deterministic fragment -> home mapping parameterized by ``n_homes`` and ``n_fragments``.

    Preserves the caller's endpoint ordering (deduplicating in first-seen order)
    so the first ``n_homes`` entries match the homes started by index regardless
    of whether port numbers sort differently as strings vs integers.
    """
    ordered = list(dict.fromkeys(str(h).strip() for h in homes if str(h).strip()))
    if not ordered:
        raise ValueError("compute_home_map needs at least one home")
    if int(n_fragments) < 1:
        raise ValueError("n_fragments must be >= 1")
    if n_homes is not None:
        k = int(n_homes)
        if k < 1:
            raise ValueError("n_homes must be >= 1")
        ordered = ordered[: min(k, len(ordered))]
    return {p: ordered[p % len(ordered)] for p in range(int(n_fragments))}


def compute_failover_home_map(
    current_map: Mapping[int | str, str],
    surviving_homes: Sequence[str],
    *,
    n_fragments: int = 24,
) -> dict[int, str]:
    """Minimal-disruption failover map: preserve every fragment already owned
    by a surviving home and reassign ONLY fragments of dead/departed homes
    across ``surviving_homes`` balancing fragment counts."""
    ordered = list(dict.fromkeys(str(h).strip() for h in surviving_homes if str(h).strip()))
    if not ordered:
        raise ValueError("compute_failover_home_map needs at least one surviving home")
    if int(n_fragments) < 1:
        raise ValueError("n_fragments must be >= 1")
    surv_set = set(ordered)
    new_map: dict[int, str] = {}
    counts: dict[str, int] = {h: 0 for h in ordered}
    orphans: list[int] = []
    for p in range(int(n_fragments)):
        cur = str(current_map.get(p, current_map.get(str(p), ""))).strip()
        if cur in surv_set:
            new_map[p] = cur
            counts[cur] += 1
        else:
            orphans.append(p)
    for p in orphans:
        pick = min(ordered, key=lambda h: (counts[h], ordered.index(h)))
        new_map[p] = pick
        counts[pick] += 1
    return new_map


DOMAIN_TRUNK_HOME_MAP = b"mesh-trunk-home-map-v1"
MAX_SIGNED_HOME_MAP_BYTES = 64 << 10


def build_home_map_payload(
    *,
    run_object: Mapping,
    epoch: int,
    home_map: Mapping[int | str, str],
    active_homes: Sequence[str] | None = None,
    issued_at_ms: int | None = None,
    seats: Mapping[str, str] | None = None,
) -> dict:
    """Build the canonical unsigned payload dict for a dynamic home map update.

    ``seats`` (seat name -> relay id) is carried only by a run that seals
    ``legacy_trunk_home.relay_ids`` (mesh.runtime.trunk_seats); such a run must carry it.
    """
    import time as _time

    ep = int(epoch)
    if ep < 1:
        raise ValueError("signed home map epoch must be >= 1")
    norm_map = {str(int(k)): str(v).strip() for k, v in sorted(((int(k), v) for k, v in home_map.items()))}
    if not norm_map or set(int(k) for k in norm_map) != set(range(len(norm_map))):
        raise ValueError("home_map must cover contiguous fragments 0..n_fragments-1")
    if any(not v for v in norm_map.values()):
        raise ValueError("home_map values must be non-empty endpoints")
    ts = int(_time.time_ns() // 1_000_000) if issued_at_ms is None else int(issued_at_ms)
    payload: dict = {
        "v": 1,
        "run_id": str(run_object["run_id"]),
        "run_genesis_id": str(run_object["run_genesis_id"]),
        "lineage_id": str(run_object["lineage_id"]),
        "epoch": ep,
        "home_map": norm_map,
        "issued_at_ms": ts,
    }
    if active_homes is not None:
        payload["active_homes"] = [str(h).strip() for h in active_homes if str(h).strip()]
    from mesh.runtime import trunk_seats as _seats
    if seats is not None or _seats.enabled(run_object):
        payload["seats"] = _seats.check_seats(run_object, seats)
    return payload


def sign_home_map_payload_single(
    *,
    run_object: Mapping,
    payload: Mapping,
    validator_id: str,
    validator_seed: bytes,
    active_relay_ids: Sequence[str] | None = None,
) -> dict:
    """Sign a proposed home-map payload using ONLY one validator's Ed25519 seed.

    ``active_relay_ids``: with sealed ``relay_ids``, the relay ids this validator sees ACTIVE in
    the committed relay set; a seat is signed over only to one of them.

    Verifies the payload's run binding and contiguous fragment map before signing.
    """
    from mesh.control import open_admission as OA
    from mesh.wire import cbor

    vmap, _threshold, _policy = OA.validator_map(dict(run_object))
    vid = str(validator_id).strip()
    pub = OA.public_from_seed(bytes(validator_seed))
    if vid not in vmap or vmap[vid] != pub:
        raise DynError(DynStatus.REFUSED_SIGNATURE, f"validator {vid!r} seed does not match sealed RunObject")
    if not isinstance(payload, Mapping) or payload.get("v") != 1:
        raise DynError(DynStatus.RECORD_REJECTED, "invalid home map payload")
    for key in ("run_id", "run_genesis_id", "lineage_id"):
        if str(payload.get(key, "")) != str(run_object.get(key, "")):
            raise DynError(DynStatus.REFUSED_BINDING, f"home map {key} mismatch")
    ep = payload.get("epoch")
    if type(ep) is not int or ep < 1:
        raise DynError(DynStatus.RECORD_REJECTED, f"invalid home map epoch {ep!r}")
    raw_map = payload.get("home_map")
    if not isinstance(raw_map, Mapping) or not raw_map:
        raise DynError(DynStatus.RECORD_REJECTED, "home_map missing")
    fids = {int(k) for k in raw_map}
    if fids != set(range(len(raw_map))):
        raise DynError(DynStatus.RECORD_REJECTED, "home_map must cover contiguous fragments")
    lth = run_object.get("legacy_trunk_home")
    if isinstance(lth, Mapping) and isinstance(lth.get("relays"), list) and lth["relays"]:
        allowed_relays = {str(ep).strip() for ep in lth["relays"] if str(ep).strip()}
        for fid_k, ep_v in raw_map.items():
            ep_s = str(ep_v).strip()
            if ep_s not in allowed_relays:
                raise DynError(
                    DynStatus.REFUSED_BINDING,
                    f"home_map fragment {fid_k} endpoint {ep_s!r} is outside sealed relay set",
                )
        if isinstance(payload.get("active_homes"), list):
            for ep_v in payload["active_homes"]:
                ep_s = str(ep_v).strip()
                if ep_s and ep_s not in allowed_relays:
                    raise DynError(
                        DynStatus.REFUSED_BINDING,
                        f"active_homes endpoint {ep_s!r} is outside sealed relay set",
                    )
    from mesh.runtime import trunk_seats as _seats
    if "seats" in payload or _seats.enabled(run_object):
        _seats.check_seats(run_object, payload.get("seats"), active_ids=active_relay_ids)
    payload_bytes = cbor.encode(dict(payload))
    sig = OA.sign_bytes(bytes(validator_seed), DOMAIN_TRUNK_HOME_MAP + payload_bytes)
    return {"validator_id": vid, "sig": sig}


DOMAIN_TRUNK_HOME_MAP_REQ = b"mesh-trunk-home-map-req-v1\0"


def sign_home_map_request_auth(
    *,
    caller_seed: bytes,
    payload_cbor: bytes,
    ts_ms: int | None = None,
) -> dict:
    """Sign a ``/v1/sign-home-map`` caller authentication envelope using an authorized Ed25519 key."""
    import hashlib as _hl
    import time as _t
    from mesh.control import open_admission as OA

    seed = bytes(caller_seed)
    pub = OA.public_from_seed(seed)
    ts = int(_t.time_ns() // 1_000_000) if ts_ms is None else int(ts_ms)
    p_sha = _hl.sha256(bytes(payload_cbor)).digest()
    msg = DOMAIN_TRUNK_HOME_MAP_REQ + p_sha + int(ts).to_bytes(8, "big", signed=False)
    sig = OA.sign_bytes(seed, msg)
    return {
        "v": 1,
        "caller_pubkey_hex": pub.hex(),
        "ts_ms": ts,
        "sig_hex": sig.hex(),
    }


def _verify_home_map_request_auth(
    caller_auth: Mapping | None,
    *,
    payload_cbor: bytes,
    authorized_pubkeys: set[bytes],
    max_skew_ms: int = 300_000,
) -> None:
    import hashlib as _hl
    import time as _t
    from nacl.signing import VerifyKey

    if not isinstance(caller_auth, Mapping) or caller_auth.get("v") != 1:
        raise DynError(DynStatus.REFUSED_SIGNATURE, "missing or invalid caller_auth on sign-home-map")
    try:
        pub = bytes.fromhex(str(caller_auth.get("caller_pubkey_hex", "")))
        sig = bytes.fromhex(str(caller_auth.get("sig_hex", "")))
        ts = int(caller_auth.get("ts_ms", 0))
    except Exception as exc:
        raise DynError(DynStatus.REFUSED_SIGNATURE, f"malformed caller_auth fields: {exc}") from exc
    if len(pub) != 32 or len(sig) != 64:
        raise DynError(DynStatus.REFUSED_SIGNATURE, "invalid caller_auth Ed25519 key or signature length")
    if pub not in authorized_pubkeys:
        raise DynError(DynStatus.REFUSED_SIGNATURE, "caller_pubkey is not authorized to request home-map signing")
    now_ms = int(_t.time_ns() // 1_000_000)
    if abs(now_ms - ts) > int(max_skew_ms):
        raise DynError(DynStatus.REFUSED_SIGNATURE, "caller_auth timestamp outside skew window")
    p_sha = _hl.sha256(bytes(payload_cbor)).digest()
    msg = DOMAIN_TRUNK_HOME_MAP_REQ + p_sha + int(ts).to_bytes(8, "big", signed=False)
    try:
        VerifyKey(pub).verify(msg, sig)
    except Exception as exc:
        raise DynError(DynStatus.REFUSED_SIGNATURE, f"invalid caller_auth signature: {exc}") from exc


def start_home_map_validator_http(
    *,
    validator_id: str,
    validator_seed: bytes,
    run_object: Mapping,
    host: str = "127.0.0.1",
    port: int = 0,
    authorized_caller_pubkeys: Sequence[bytes] | None = None,
    initial_epoch: int = 0,
    active_relay_ids=None,
):
    """Start an independent single-validator HTTP signer (holds ONLY 1 seed).

    ``active_relay_ids`` (a callable; required by a run that seals ``relay_ids``): the relay ids this
    validator reads as ACTIVE from the committed relay set; a trunk seat is signed over only to one.

    Enforces:
      - strictly increasing monotone epoch (``epoch > last_signed_epoch``),
      - every endpoint in ``home_map`` / ``active_homes`` within sealed ``relays``,
      - Ed25519 caller authentication on every request (403 on a missing or invalid caller
        signature); with no ``authorized_caller_pubkeys`` every request is refused.

    Endpoints:
      - ``GET /healthz`` -> ``{"ok": true, "validator_id": ..., "last_epoch": ...}``
      - ``POST /v1/sign-home-map`` with JSON ``{"payload_cbor_b64": ..., "caller_auth": {...}}`` ->
        ``{"validator_id": ..., "sig_b64": ...}``
    """
    import base64 as _b64
    import http.server as _hs
    import json as _json
    import threading as _th
    from mesh.wire import cbor

    vid = str(validator_id)
    seed = bytes(validator_seed)
    ro = dict(run_object)
    auth_pubs: set[bytes] = {bytes(pk) for pk in (authorized_caller_pubkeys or ()) if len(bytes(pk)) == 32}
    state_lock = _th.Lock()
    state = {"last_epoch": int(initial_epoch)}

    class _Handler(_hs.BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def _send_json(self, code: int, obj: dict) -> None:
            raw = _json.dumps(obj, sort_keys=True).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self):
            if self.path == "/healthz":
                with state_lock:
                    le = state["last_epoch"]
                self._send_json(200, {"ok": True, "validator_id": vid, "last_epoch": le})
                return
            self._send_json(404, {"error": "not_found"})

        def do_POST(self):
            if self.path != "/v1/sign-home-map":
                self._send_json(404, {"error": "not_found"})
                return
            try:
                n = int(self.headers.get("Content-Length", "0"))
                if n <= 0 or n > MAX_SIGNED_HOME_MAP_BYTES * 2:
                    self._send_json(400, {"error": "invalid_length"})
                    return
                body = _json.loads(self.rfile.read(n).decode("utf-8"))
                payload_cbor = _b64.b64decode(body["payload_cbor_b64"])
                # FAIL CLOSED: a signer started with no authorized caller key signs for nobody
                # (it used to sign for anybody).  The caller's signature is checked in every case.
                try:
                    if not auth_pubs:
                        raise DynError(DynStatus.REFUSED_SIGNATURE,
                                       "this signer was started with no authorized caller key")
                    _verify_home_map_request_auth(
                        body.get("caller_auth"),
                        payload_cbor=payload_cbor,
                        authorized_pubkeys=auth_pubs,
                    )
                except DynError as exc:
                    self._send_json(403, {"error": f"forbidden:{exc}"})
                    return
                payload = cbor.decode(payload_cbor, max_size=MAX_SIGNED_HOME_MAP_BYTES)
                ep = payload.get("epoch")
                with state_lock:
                    if type(ep) is not int or ep <= state["last_epoch"]:
                        self._send_json(
                            409,
                            {"error": f"stale_epoch: requested {ep!r} <= last_signed_epoch {state['last_epoch']}"},
                        )
                        return
                    signed_one = sign_home_map_payload_single(
                        run_object=ro, payload=payload, validator_id=vid, validator_seed=seed,
                        active_relay_ids=(None if active_relay_ids is None else list(active_relay_ids())),
                    )
                    state["last_epoch"] = ep
                self._send_json(200, {
                    "validator_id": signed_one["validator_id"],
                    "sig_b64": _b64.b64encode(signed_one["sig"]).decode("ascii"),
                })
            except Exception as exc:  # noqa: BLE001
                self._send_json(400, {"error": f"{type(exc).__name__}: {exc}"})

    srv = _hs.ThreadingHTTPServer((str(host), int(port)), _Handler)
    actual_port = srv.server_address[1]
    t = _th.Thread(target=srv.serve_forever, name=f"val-homemap-{vid}", daemon=True)
    t.start()
    return srv, f"http://{host}:{actual_port}"


def collect_quorum_signed_home_map(
    *,
    run_object: Mapping,
    epoch: int,
    home_map: Mapping[int | str, str],
    validator_urls: Sequence[str],
    active_homes: Sequence[str] | None = None,
    issued_at_ms: int | None = None,
    timeout_s: float = 5.0,
    caller_seed: bytes | None = None,
    seats: Mapping[str, str] | None = None,
) -> tuple[bytes, dict]:
    """Collect validator quorum signatures over HTTP from independent single-seed
    validator processes (caller holds ZERO validator private keys).

    Fails closed (raises ``RuntimeError``) unless ``>= quorum_threshold`` valid
    distinct validator signatures verify against the sealed ``RunObject``.
    """
    import base64 as _b64
    import concurrent.futures as _cf
    import json as _json
    import urllib.request as _ur
    from mesh.wire import cbor

    urls = [str(u).strip().rstrip("/") for u in validator_urls if str(u).strip()]
    if not urls:
        raise RuntimeError("collect_quorum_signed_home_map requires non-empty validator_urls")
    payload = build_home_map_payload(
        run_object=run_object,
        epoch=epoch,
        home_map=home_map,
        active_homes=active_homes,
        issued_at_ms=issued_at_ms,
        seats=seats,
    )
    payload_cbor = cbor.encode(payload)
    payload_cbor_b64 = _b64.b64encode(payload_cbor).decode("ascii")
    req_obj: dict = {"payload_cbor_b64": payload_cbor_b64}
    if caller_seed is not None:
        req_obj["caller_auth"] = sign_home_map_request_auth(
            caller_seed=bytes(caller_seed), payload_cbor=payload_cbor,
        )
    req_bytes = _json.dumps(req_obj).encode("utf-8")

    def _ask(url: str) -> dict | None:
        req = _ur.Request(
            f"{url}/v1/sign-home-map",
            data=req_bytes,
            method="POST",
            headers={"Content-Type": "application/json"},
        )
        try:
            with _ur.urlopen(req, timeout=float(timeout_s)) as resp:
                doc = _json.loads(resp.read().decode("utf-8"))
            vid = str(doc["validator_id"])
            sig = _b64.b64decode(doc["sig_b64"])
            if len(sig) == 64:
                return {"validator_id": vid, "sig": sig}
        except Exception:  # noqa: BLE001
            return None
        return None

    by_vid: dict[str, bytes] = {}
    with _cf.ThreadPoolExecutor(max_workers=min(8, len(urls))) as pool:
        for res in pool.map(_ask, urls):
            if res is not None:
                by_vid[res["validator_id"]] = res["sig"]

    sigs = [{"validator_id": vid, "sig": by_vid[vid]} for vid in sorted(by_vid)]
    raw = cbor.encode({"payload": payload, "signatures": sigs})
    if len(raw) > MAX_SIGNED_HOME_MAP_BYTES:
        raise RuntimeError(f"signed home map exceeds {MAX_SIGNED_HOME_MAP_BYTES} bytes")
    try:
        verified = verify_signed_home_map(
            raw, run_object=run_object, min_epoch=int(epoch), n_fragments=len(payload["home_map"]),
        )
    except Exception as exc:
        raise RuntimeError(f"validator quorum signing failed ({len(sigs)} sigs collected): {exc}") from exc
    return raw, verified


def build_signed_home_map(
    *,
    run_object: Mapping,
    epoch: int,
    home_map: Mapping[int | str, str],
    validator_seeds: Mapping[str, bytes],
    active_homes: Sequence[str] | None = None,
    issued_at_ms: int | None = None,
) -> bytes:
    """Build a validator-quorum-signed canonical CBOR dynamic home map update.

    Uses the exact same validator quorum signing primitive as
    ``mesh.control.open_admission`` so unsigned control-store writes are
    rejected fail-closed by homes and relays.
    """
    from mesh.control import open_admission as OA
    from mesh.wire import cbor

    payload = build_home_map_payload(
        run_object=run_object,
        epoch=epoch,
        home_map=home_map,
        active_homes=active_homes,
        issued_at_ms=issued_at_ms,
    )
    signed = OA.sign_with_validators(DOMAIN_TRUNK_HOME_MAP, payload, validator_seeds)
    raw = cbor.encode(signed)
    if len(raw) > MAX_SIGNED_HOME_MAP_BYTES:
        raise ValueError(f"signed home map exceeds {MAX_SIGNED_HOME_MAP_BYTES} bytes")
    return raw


def verify_signed_home_map(
    raw: bytes,
    *,
    run_object: Mapping,
    min_epoch: int = 1,
    n_fragments: int | None = None,
) -> dict:
    """Verify a validator-quorum-signed dynamic home map fail-closed.

    Returns ``{"epoch": int, "home_map": dict[int, str], "active_homes": list[str], "signers": tuple[str, ...]}``.
    Raises ``DynError`` on unsigned JSON, corrupt CBOR, insufficient validator
    quorum, wrong run binding, or stale epoch.
    """
    from mesh.control import open_admission as OA
    from mesh.wire import cbor

    if not isinstance(raw, (bytes, bytearray)) or not raw or len(raw) > MAX_SIGNED_HOME_MAP_BYTES:
        raise DynError(DynStatus.RECORD_REJECTED, "signed home map size invalid")
    try:
        signed_doc = cbor.decode(bytes(raw), max_size=MAX_SIGNED_HOME_MAP_BYTES)
    except Exception as exc:
        raise DynError(DynStatus.RECORD_REJECTED, f"home map is not valid signed CBOR (unsigned JSON refused): {exc}") from None
    payload, signers = OA.verify_validator_quorum(dict(run_object), DOMAIN_TRUNK_HOME_MAP, signed_doc)
    if not isinstance(payload, Mapping):
        raise DynError(DynStatus.RECORD_REJECTED, "signed home map payload must be a map")
    if payload.get("v") != 1:
        raise DynError(DynStatus.RECORD_REJECTED, f"unsupported signed home map version {payload.get('v')!r}")
    for key in ("run_id", "run_genesis_id", "lineage_id"):
        if str(payload.get(key, "")) != str(run_object.get(key, "")):
            raise DynError(DynStatus.REFUSED_BINDING, f"signed home map {key} mismatch")
    epoch = payload.get("epoch")
    if type(epoch) is not int or epoch < int(min_epoch):
        raise DynError(DynStatus.REFUSED_BINDING, f"signed home map epoch {epoch!r} < min_epoch {min_epoch}")
    raw_map = payload.get("home_map")
    if not isinstance(raw_map, Mapping) or not raw_map:
        raise DynError(DynStatus.RECORD_REJECTED, "signed home map missing home_map dict")
    parsed_map: dict[int, str] = {}
    for k, v in raw_map.items():
        try:
            fid = int(k)
        except (TypeError, ValueError):
            raise DynError(DynStatus.RECORD_REJECTED, f"non-integer fragment key {k!r}") from None
        if str(fid) != str(k) or fid in parsed_map:
            raise DynError(DynStatus.RECORD_REJECTED, f"duplicate or noncanonical fragment {k!r}")
        ep = str(v).strip()
        if not ep:
            raise DynError(DynStatus.RECORD_REJECTED, f"empty endpoint for fragment {fid}")
        parsed_map[fid] = ep
    expected_n = len(parsed_map) if n_fragments is None else int(n_fragments)
    if set(parsed_map) != set(range(expected_n)):
        raise DynError(DynStatus.RECORD_REJECTED, f"signed home map must cover 0..{expected_n - 1}")
    lth = run_object.get("legacy_trunk_home")
    if isinstance(lth, Mapping) and isinstance(lth.get("relays"), list) and lth["relays"]:
        allowed_relays = {str(ep).strip() for ep in lth["relays"] if str(ep).strip()}
        for fid_k, ep_s in parsed_map.items():
            if ep_s not in allowed_relays:
                raise DynError(
                    DynStatus.REFUSED_BINDING,
                    f"signed home map fragment {fid_k} endpoint {ep_s!r} is outside sealed relay set",
                )
    active = payload.get("active_homes")
    active_list = [str(h).strip() for h in active] if isinstance(active, list) else list(dict.fromkeys(parsed_map.values()))
    out = {
        "epoch": epoch,
        "home_map": parsed_map,
        "active_homes": active_list,
        "signers": tuple(signers),
        "issued_at_ms": int(payload.get("issued_at_ms", 0)),
    }
    from mesh.runtime import trunk_seats as _seats
    if "seats" in payload or _seats.enabled(run_object):
        # sealed relay_ids: the record also says which relay KEY holds each seat (required then,
        # refused otherwise)
        out["seats"] = _seats.check_seats(run_object, payload.get("seats"))
    return out


def home_map_binding(run_epoch, *, env=None, relays=None, n_fragments: int | None = None):
    """``{"home_map_digest": sha256(map, run_epoch)}`` from an EXPLICIT env
    mapping (``env=None`` = this process's sealed environment); ``{}`` when
    no explicit map is set."""
    env = os.environ if env is None else env
    raw = env.get(MAP_ENV, "").strip()
    if not raw:
        return {}
    nf = _default_n_fragments(env, n_fragments)
    relay_env = tuple(
        env.get(name, "")
        for name in ("MESH_TRUNK_RELAYS", "MESH_BACKBONE_CSRDA_RELAYS", "MESH_BACKBONE_RELAY_IDS")
    )
    return dict(_binding(raw, relay_env, None if relays is None else tuple(sorted(set(relays))), int(run_epoch), nf))


@functools.lru_cache(maxsize=64)
def _binding(raw, relay_env, relays, run_epoch, n_fragments: int = 24):
    env = {
        MAP_ENV: raw,
        "MESH_TRUNK_RELAYS": relay_env[0],
        "MESH_BACKBONE_CSRDA_RELAYS": relay_env[1],
        "MESH_BACKBONE_RELAY_IDS": relay_env[2] if len(relay_env) > 2 else "",
    }
    homes = resolve_home_map(relays, env=env, n_fragments=int(n_fragments))
    body = {"schema": 1, "run_epoch": int(run_epoch), "homes": homes}
    digest = hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    return {"home_map_digest": digest}


def home_map_document(run_epoch, *, env=None, relays=None, n_fragments: int | None = None):
    """The binding plus the resolved map, for durable documents (genesis
    manifests, init bundles) that must carry the sealed values they were
    written under, not just the digest."""
    env = os.environ if env is None else env
    nf = _default_n_fragments(env, n_fragments)
    binding = home_map_binding(run_epoch, env=env, relays=relays, n_fragments=nf)
    if not binding:
        return {}
    homes = resolve_home_map(relays, env=env, n_fragments=nf)
    return {**binding, "home_map": {str(p): homes[p] for p in sorted(homes)}}


def check_home_map_binding(doc: Mapping, expected: Mapping | None):
    """Compare a document's binding with an EXPLICIT expected binding (never
    the validator's ambient environment). ``expected=None`` skips the check."""
    if expected is None:
        return
    have = doc.get("home_map_digest") or None
    want = expected.get("home_map_digest") or None
    if have != want:
        raise ValueError("trunk home map / run epoch mismatch"
                         + (" (document carries no home map binding)" if have is None else "")
                         + (" (no explicit map expected)" if want is None else ""))


def validate_home_map_binding(doc: Mapping, *, env=None, relays=None, n_fragments: int | None = None):
    """Wire-level check against this process's sealed environment (envelopes,
    records, checkpoints: every peer runs under the same sealed env)."""
    check_home_map_binding(doc, home_map_binding(doc.get("run_epoch", 0), env=env, relays=relays, n_fragments=n_fragments))


def round_periods(rows, homes):
    """Recent committed-version gaps, normalized per fragment (not home load)."""
    import math
    import statistics
    gaps = {home: [] for home in set(homes.values())}
    previous = {}
    for fragment, version, stamp in sorted(rows):
        if fragment in previous:
            v0, t0 = previous[fragment]
            if version == v0 + 1 and stamp > t0:
                gaps[homes[fragment]].append(stamp - t0)
        previous[fragment] = (version, stamp)
    out = {}
    for home, values in gaps.items():
        if values:
            values.sort()
            median = statistics.median(values)
            out[home] = {"n": len(values), "median_s": median,
                         "p90_s": values[min(len(values) - 1, max(0, math.ceil(.9 * len(values)) - 1))],
                         "versions_per_hour": 3600 / median}
    fleet = statistics.median([v["versions_per_hour"] for v in out.values()]) if out else 0
    for v in out.values():
        v["trailing"] = len(out) == len(gaps) and v["versions_per_hour"] < .97 * fleet
    return out


# --- relay identity (B3.2.2 / B3.2.4). Static pins stay on the functions above. ---

_IPV4 = re.compile(r"(?:\d{1,3}\.){3}\d{1,3}")
_DNS_LABEL = re.compile(r"[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?")
_HEX = frozenset("0123456789abcdefABCDEF")


def _ipv4_ok(host: str) -> bool:
    """Four ASCII decimal octets in 0..255.

    [DECISION] ``str.isdigit`` is true for non-ASCII numeric characters such
    as superscript two, and ``int`` of those raises ``ValueError``. An octet
    must be ASCII ``0-9`` before conversion. Anything else returns False.
    """
    parts = host.split(".")
    if len(parts) != 4:
        return False
    for part in parts:
        if not part.isascii() or not part.isdecimal() or len(part) > 3:
            return False
        if int(part) > 255:
            return False
    return True


def _ipv6_side(side: str) -> list[str] | None:
    if side == "":
        return []
    groups = side.split(":")
    if any(group == "" for group in groups):
        return None
    return groups


def _ipv6_ok(host: str) -> bool:
    """Compressed or 8-group IPv6. IPv4-mapped tails are not accepted."""
    if not host or any(ch in host for ch in "/%[]"):
        return False
    if host.count("::") > 1:
        return False
    if "::" in host:
        left, right = host.split("::")
        left_groups = _ipv6_side(left)
        right_groups = _ipv6_side(right)
        if left_groups is None or right_groups is None:
            return False
        # ``::`` has to compress at least one group.
        if len(left_groups) + len(right_groups) > 7:
            return False
        groups = left_groups + right_groups
    else:
        groups = host.split(":")
        if len(groups) != 8:
            return False
    return all(1 <= len(group) <= 4 and all(ch in _HEX for ch in group) for group in groups)


def _dns_ok(host: str) -> bool:
    if not host or len(host) > 253 or host.endswith("."):
        return False
    labels = host.split(".")
    if any(not label or len(label) > 63 for label in labels):
        return False
    return all(_DNS_LABEL.fullmatch(label) is not None for label in labels)


def _parse_tcp_multiaddr(text: str) -> tuple[str, str] | None:
    """Dial form of a supported TCP multiaddr, plus the stack transport.

    [DECISION] A None result does not reject a relay id. Homes are relay
    ids. ``endpoint_hint`` fails closed when a dial was requested and no
    supported TCP stack was found. Supported stacks are ``/ip4``, ``/ip6``,
    ``/dns4``, ``/dns6``, and ``/dns``, each followed by ``/tcp/<port>``.
    IPv6 is returned as bracketed ``[host]:port`` so the port stays a
    separate dial field.
    The protocol component must be ``tcp``. Any other protocol token,
    including ``udp``, returns None before the host or the port is
    converted. The only suffixes
    after ``/tcp/<port>`` are ``/tls`` and ``/p2p/<id>`` (in that order when
    both appear). Any other suffix, including a bare ``/p2p``, is not a dial
    form. ``/tls`` makes the stack transport ``tls``; otherwise it is
    ``tcp``. The port is ASCII digits in ``1..65535``. This function returns
    None instead of raising. IPv4-mapped IPv6 is not a supported dial form.
    """
    parts = text.strip().split("/")
    if not parts or parts[0] != "":
        return None
    parts = parts[1:]
    if len(parts) < 4:
        return None
    proto, host, transport, port_text = parts[0], parts[1], parts[2], parts[3]
    # [DECISION] Only a ``tcp`` protocol component is a dial stack. Check it
    # before host or port conversion so ``/udp/...`` cannot become a TCP hint.
    if transport != "tcp":
        return None
    # ASCII digits only. ``str.isdigit`` is true for characters such as
    # superscript two, and ``int`` of those raises ValueError. A dial hint
    # must not escape this parser as a bare exception.
    if not port_text.isascii() or not port_text.isdigit():
        return None
    try:
        port = int(port_text)
    except ValueError:
        return None
    if port < 1 or port > 65535:
        return None
    if proto == "ip4":
        if not _ipv4_ok(host):
            return None
        dial = f"{host}:{port}"
    elif proto == "ip6":
        if not _ipv6_ok(host):
            return None
        dial = f"[{host}]:{port}"
    elif proto in {"dns4", "dns6", "dns"}:
        if not _dns_ok(host):
            return None
        dial = f"{host}:{port}"
    else:
        return None
    rest = parts[4:]
    stack_transport = "tcp"
    if rest[:1] == ["tls"]:
        stack_transport = "tls"
        rest = rest[1:]
    # A peer-id component is ``/p2p/<id>``. A bare ``/p2p`` or any other
    # suffix is not a supported dial stack.
    if rest and (len(rest) != 2 or rest[0] != "p2p" or not rest[1]):
        return None
    return dial, stack_transport


def is_relay_id(value: str) -> bool:
    """Stage 1 relay id: hex of the Ed25519 libp2p PeerId (B1.7, RelayRecord).

    [DECISION] Uppercase hex is folded. A ``0x`` prefix is rejected. The
    encoding is the 38-byte identity multihash from ``mesh.wire.ids`` (76 hex
    chars). A 64-hex SHA-256 of the raw key is not a PeerId and is rejected.
    """
    text = str(value).strip()
    if text[:2].lower() == "0x":
        return False
    folded = text.lower()
    if len(folded) != 76:
        return False
    try:
        raw = bytes.fromhex(folded)
    except ValueError:
        return False
    from mesh.wire.ids import PEER_ID_PREFIX

    return len(raw) == 38 and raw.startswith(PEER_ID_PREFIX)


def _peer_id_hex(peer) -> str:
    """Hex of a RelayRecord ``peer_id`` (bytes, or the same 76-char hex)."""
    if isinstance(peer, (bytes, bytearray)):
        return bytes(peer).hex()
    if isinstance(peer, str):
        folded = peer.strip().lower()
        if is_relay_id(folded):
            return folded
    raise DynError(DynStatus.RECORD_REJECTED, "peer_id is not a PeerId")


def parse_relay_id_pin(raw: str) -> list[dict[str, str]]:
    """``relay_id=region@host:port`` or ``relay_id=host:port``, comma-separated.

    Static configuration channel (ValueError). Not a RelaySet.
    """
    rows: list[dict[str, str]] = []
    seen_ids: set[str] = set()
    seen_endpoints: set[str] = set()
    for chunk in str(raw).split(","):
        chunk = chunk.strip()
        if not chunk:
            continue
        if "=" not in chunk:
            raise ValueError(f"relay id pin entry {chunk!r} needs relay_id=endpoint")
        rid, rest = chunk.split("=", 1)
        rid = rid.strip().lower()
        rest = rest.strip()
        if not is_relay_id(rid):
            raise ValueError(f"relay id {rid!r} is not the hex of a PeerId")
        if "@" in rest:
            region, endpoint = rest.split("@", 1)
            region = region.strip()
            endpoint = endpoint.strip()
        else:
            region, endpoint = "", rest
        if not endpoint:
            raise ValueError("relay id pin entry is missing an endpoint hint")
        if rid in seen_ids:
            raise ValueError(f"duplicate relay id {rid}")
        # [DECISION] Regions are not unique (B3.2 identity is the relay id).
        # A repeated region stays in the pin; selecting that name is refused
        # later, only when the name is used as a home alias.
        if endpoint in seen_endpoints:
            raise ValueError(f"duplicate endpoint hint {endpoint}")
        seen_ids.add(rid)
        seen_endpoints.add(endpoint)
        rows.append({"relay_id": rid, "region": region, "endpoint": endpoint})
    if not rows:
        raise ValueError("relay id pin is empty")
    return rows


def _translate_pin(relays, aliases: dict[str, str], raw_ids: str):
    """Config-channel translation of endpoint hints through the id pin.

    [DECISION] A bad pin or an unmapped hint raises ValueError, the same
    class as a bad static home map. DynError is reserved for a RelaySet
    object (``relay_set=``).
    """
    rows = parse_relay_id_pin(raw_ids)
    by_endpoint = {row["endpoint"]: row["relay_id"] for row in rows}
    if relays:
        relays = tuple(sorted(set(endpoints_to_relay_ids(relays, rows))))
    else:
        relays = tuple(sorted(row["relay_id"] for row in rows))
    translated: dict[str, str] = {}
    for key, endpoint in aliases.items():
        rid = by_endpoint.get(endpoint)
        if rid is None and is_relay_id(str(endpoint).lower()):
            rid = str(endpoint).lower()
        if rid is None:
            raise ValueError(f"no relay id for alias {key}")
        translated[key] = rid
    # A region name binds only when one relay id carries it. An explicit
    # name=endpoint alias already in ``translated`` keeps that single id
    # even if other relays share the region label.
    by_region: dict[str, list[str]] = {}
    for row in rows:
        region = row["region"]
        if not region:
            continue
        bucket = by_region.setdefault(region, [])
        if row["relay_id"] not in bucket:
            bucket.append(row["relay_id"])
    for region, ids in by_region.items():
        if region not in translated and len(ids) == 1:
            translated[region] = ids[0]
    return relays, translated


def _home_map_values(raw: str) -> list[str]:
    pairs = (
        json.loads(raw, object_pairs_hook=lambda items: items)
        if raw.startswith("{")
        else [item.split("=", 1) for item in raw.split(",") if item.strip()]
    )
    return [str(value).strip() for _key, value in pairs]


def _refuse_ambiguous_region_alias(raw: str, raw_ids: str, explicit_aliases: dict[str, str]) -> None:
    """Refuse a selected region name that resolves to more than one relay id."""
    grouped: dict[str, set[str]] = {}
    for row in parse_relay_id_pin(raw_ids):
        region = row["region"]
        if region:
            grouped.setdefault(region, set()).add(row["relay_id"])
    ambiguous = {region for region, ids in grouped.items() if len(ids) > 1}
    for value in _home_map_values(raw):
        if value in ambiguous and explicit_aliases.get(value) is None:
            raise ValueError(f"ambiguous region alias {value}")


def endpoints_to_relay_ids(items, pin) -> list[str]:
    """Translate endpoint hints through a relay-id pin. Ids already in the pin pass through."""
    rows = parse_relay_id_pin(pin) if isinstance(pin, str) else list(pin)
    by_endpoint = {row["endpoint"]: row["relay_id"] for row in rows}
    known = {row["relay_id"] for row in rows}
    out: list[str] = []
    for item in items:
        text = str(item).strip()
        if not text:
            continue
        if is_relay_id(text) and text.lower() in known:
            out.append(text.lower())
            continue
        endpoint = text.split("=", 1)[-1].strip()
        rid = by_endpoint.get(endpoint)
        if rid is None:
            raise ValueError(f"no relay id for endpoint hint {endpoint}")
        out.append(rid)
    return out


@dataclass(frozen=True)
class RelayHint:
    """One active relay. ``endpoint`` is a TCP dial hint, or empty.

    ``transport`` is the Endpoint.transport of the hint chosen for bulk
    (``tcp``, ``quic``, or ``tls``), or the transport implied by the
    multiaddr when the record omitted the field. Homes do not read either
    hint field.
    """

    relay_id: str
    region: str
    endpoint: str
    transport: str = ""


@dataclass(frozen=True)
class _ServiceEndpoint:
    """One public endpoint for a service. ``dial`` is empty when it is not a TCP host:port."""

    multiaddr: str
    dial: str | None
    transport: str


def _endpoint_items(entry: Mapping, field: str) -> list:
    raw = entry.get(field)
    if raw is None:
        return []
    if not isinstance(raw, list):
        raise DynError(DynStatus.RECORD_REJECTED, f"{field} must be a list")
    return raw


def _public_candidates(entry: Mapping, service: str) -> list[_ServiceEndpoint]:
    """Public endpoints for ``service``. Dial conversion is not a failure.

    Structural problems (not a list, not an object, missing fields, a
    non-public family, a multiaddr that is not utf-8) still fail closed.
    A multiaddr that is not a supported TCP dial is kept, with its
    transport, and ``dial`` left empty.
    """
    found: list[_ServiceEndpoint] = []
    for item in _endpoint_items(entry, "public_endpoints"):
        if not isinstance(item, Mapping):
            raise DynError(DynStatus.RECORD_REJECTED, "public endpoint must be an object")
        family = item.get("family")
        item_service = item.get("service")
        multi = item.get("multiaddr")
        if family is None or item_service is None or multi is None:
            raise DynError(DynStatus.MISSING_FIELD, "public endpoint requires family, service, multiaddr")
        if str(family) != "public":
            raise DynError(DynStatus.RECORD_REJECTED, "public_endpoints entries must be family=public")
        if str(item_service) != service:
            continue
        try:
            multi_text = multi.decode("utf-8") if isinstance(multi, (bytes, bytearray)) else str(multi)
        except UnicodeDecodeError as exc:
            raise DynError(DynStatus.RECORD_REJECTED, "public multiaddr is not utf-8") from exc
        declared = item.get("transport")
        declared_text = "" if declared is None else str(declared).strip()
        parsed = _parse_tcp_multiaddr(multi_text)
        dial = None
        transport = declared_text
        # tcp and tls both dial as host:port. quic (and anything else) keeps
        # its transport and is not reduced to a TCP dial address.
        if parsed is not None and declared_text in {"", "tcp", "tls"}:
            dial, inferred = parsed
            transport = declared_text or inferred
        found.append(_ServiceEndpoint(multi_text, dial, transport))
    return found


def _tcp_dial_broken(candidates: list[_ServiceEndpoint]) -> bool:
    """A tcp/tls (or undeclared) endpoint that did not produce a dial form.

    Quic and any other declared non-TCP transport are not broken TCP dials.
    They stay on the candidate so service resolution does not flatten them
    into host:port.
    """
    return any(item.transport in {"", "tcp", "tls"} and not item.dial for item in candidates)


def _choose_dial(candidates: list[_ServiceEndpoint]) -> _ServiceEndpoint | None:
    """Lex-smallest supported TCP multiaddr for one service, or None.

    [DECISION] Several public endpoints for one service resolve to the
    lexicographically smallest multiaddr string that is a supported TCP
    dial, then to host:port. The candidate keeps Endpoint.transport
    (a declared ``tls`` is not rewritten to ``tcp``). A non-TCP endpoint
    is not converted and does not, by itself, reject the relay.
    """
    dialable = [item for item in candidates if item.dial]
    if not dialable:
        return None
    return min(dialable, key=lambda item: item.multiaddr)


def _require_text(entry: Mapping, field: str) -> str:
    if field not in entry or entry.get(field) is None or str(entry.get(field)).strip() == "":
        raise DynError(DynStatus.MISSING_FIELD, f"relay set entry requires {field}")
    return str(entry[field]).strip()


def active_relays(relay_set) -> tuple[RelayHint, ...]:
    """Active RelaySet entries as relay ids.

    [DECISION] This helper does not re-verify the RelaySet signature. It
    rejects a set that is not a list of status=active records (B3.2.3).
    Regions are not unique: B3.2 identity is the relay id. A region name
    that resolves to more than one id is refused only when that name is
    selected as a home. Dial conversion is not part of that check: an
    unsupported public hint leaves the relay id in the set.
    """
    if not isinstance(relay_set, Mapping) or "entries" not in relay_set:
        raise DynError(DynStatus.MISSING_FIELD, "relay set requires entries")
    entries = relay_set["entries"]
    if not isinstance(entries, list):
        raise DynError(DynStatus.RECORD_REJECTED, "relay set entries must be a list")
    hints: list[RelayHint] = []
    seen_ids: set[str] = set()
    for entry in entries:
        if not isinstance(entry, Mapping):
            raise DynError(DynStatus.RECORD_REJECTED, "relay set entry must be an object")
        status = _require_text(entry, "status")
        if status != "active":
            raise DynError(DynStatus.RECORD_REJECTED, "relay set entries must be status=active")
        rid = _require_text(entry, "relay_id").lower()
        if not is_relay_id(rid):
            raise DynError(DynStatus.RECORD_REJECTED, "relay_id must be the hex of a PeerId")
        peer = entry.get("peer_id")
        if peer is not None and _peer_id_hex(peer) != rid:
            # Stage 1: relay_id equals hex(peer_id). A present peer_id that
            # disagrees is the duplicate-identity case of B3.2.3's peer_id key.
            raise DynError(DynStatus.RECORD_REJECTED, "relay_id is not the hex of peer_id")
        region = _require_text(entry, "region")
        if rid in seen_ids:
            raise DynError(DynStatus.RECORD_REJECTED, "duplicate relay_id")
        seen_ids.add(rid)
        # [DECISION] Public endpoint hints are not an identity key. Two
        # relay ids may share a bulk hint. The static pin still rejects a
        # repeated endpoint, because that channel translates hints to ids.
        # Identity does not depend on dial conversion: a DNS, IPv6, or
        # non-TCP hint leaves this relay in the set. ``endpoint_hint`` is
        # what turns a supported TCP multiaddr into host:port.
        candidates = _public_candidates(entry, "bulk")
        # A broken TCP multiaddr is not a dial hint. The relay id still stands.
        picked = None if _tcp_dial_broken(candidates) else _choose_dial(candidates)
        if picked is not None:
            endpoint = picked.dial or ""
            transport = picked.transport
        elif candidates:
            preserved = min(candidates, key=lambda item: item.multiaddr)
            endpoint = ""
            transport = preserved.transport
        else:
            endpoint = ""
            transport = ""
        has_contract = (
            ("public_endpoints" in entry and entry.get("public_endpoints") is not None)
            or bool(_endpoint_items(entry, "backend_endpoints"))
        )
        if not endpoint and not has_contract and entry.get("endpoint"):
            # [DECISION] A string endpoint hint is accepted only when the
            # entry has neither public_endpoints nor backend_endpoints
            # (static pin lifted into a RelaySet-like object). A contract
            # list, including a backend-only list, is never replaced by
            # that string.
            endpoint = str(entry["endpoint"]).strip()
        hints.append(RelayHint(rid, region, endpoint, transport))
    return tuple(sorted(hints, key=lambda hint: hint.relay_id))


def _loose_home_map(raw: str) -> dict[str, str]:
    try:
        if raw.startswith("{"):
            def _pairs(pairs):
                if not isinstance(pairs, list):
                    raise DynError(DynStatus.RECORD_REJECTED, "home map JSON must be an object")
                return pairs

            loaded = json.loads(raw, object_pairs_hook=_pairs)
            if isinstance(loaded, list):
                pairs = loaded
            elif isinstance(loaded, Mapping):
                pairs = list(loaded.items())
            else:
                raise DynError(DynStatus.RECORD_REJECTED, "home map JSON must be an object")
        else:
            pairs = []
            for chunk in raw.split(","):
                chunk = chunk.strip()
                if not chunk:
                    continue
                if "=" not in chunk:
                    raise DynError(DynStatus.RECORD_REJECTED, "home map entry needs fragment=home")
                pairs.append(tuple(chunk.split("=", 1)))
    except json.JSONDecodeError as exc:
        raise DynError(DynStatus.RECORD_REJECTED, "home map JSON is not readable") from exc
    out: dict[str, str] = {}
    for key, value in pairs:
        text = str(key).strip()
        if text in out:
            raise DynError(DynStatus.RECORD_REJECTED, f"duplicate home map key {text}")
        out[text] = str(value).strip()
    return out


def _is_address_selector(value: str) -> bool:
    """True when a home-map value is an address rather than a relay id or region.

    Bracketed IPv6 and a supported TCP multiaddr are addresses (B3.2.4.6).
    """
    text = value.strip()
    if not text:
        return False
    if _IPV4.search(text):
        return True
    if _parse_tcp_multiaddr(text) is not None:
        return True
    if re.fullmatch(r"\[[0-9A-Fa-f:.]+\]:\d{1,5}", text):
        return True
    return bool(re.fullmatch(r"[^:\s]+:\d+", text))


def resolve_homes_from_relay_set(relay_set, home_map=None, n_fragments=24) -> dict[int, str]:
    """fragment -> relay_id. Address selectors are RECORD_REJECTED (B3.2.4.6)."""
    hints = active_relays(relay_set)
    if not hints:
        raise DynError(DynStatus.NOT_IN_RELAY_SET, "no active relay")
    by_id = {hint.relay_id: hint for hint in hints}
    # Hints are already sorted by relay id, so a unique region keeps that id.
    by_region: dict[str, list[str]] = {}
    for hint in hints:
        by_region.setdefault(hint.region, []).append(hint.relay_id)
    ids = tuple(hint.relay_id for hint in hints)
    try:
        width = int(n_fragments)
    except (TypeError, ValueError) as exc:
        raise DynError(DynStatus.RECORD_REJECTED, "n_fragments must be an integer") from exc
    if isinstance(n_fragments, bool) or width < 1:
        raise DynError(DynStatus.RECORD_REJECTED, "n_fragments must be a positive integer")
    if home_map is None:
        return {fragment: ids[fragment % len(ids)] for fragment in range(width)}
    if not isinstance(home_map, Mapping):
        raise DynError(DynStatus.RECORD_REJECTED, "home map must be an object")
    result: dict[int, str] = {}
    for key, value in home_map.items():
        try:
            fragment = int(str(key).strip())
        except (TypeError, ValueError) as exc:
            raise DynError(DynStatus.RECORD_REJECTED, f"fragment {key!r} is not an integer") from exc
        if str(fragment) != str(key).strip() or fragment in result:
            raise DynError(DynStatus.RECORD_REJECTED, f"duplicate or noncanonical fragment {key}")
        if fragment < 0 or fragment >= width:
            raise DynError(DynStatus.RECORD_REJECTED, f"fragment {fragment} is outside the map")
        raw = str(value).strip()
        if _is_address_selector(raw):
            raise DynError(DynStatus.RECORD_REJECTED, "home map selects a relay by address")
        folded = raw.lower()
        if is_relay_id(folded):
            if folded not in by_id:
                raise DynError(DynStatus.NOT_IN_RELAY_SET, "relay id is not in the relay set")
            result[fragment] = folded
        elif raw in by_region:
            ids = by_region[raw]
            if len(ids) > 1:
                raise DynError(DynStatus.RECORD_REJECTED, f"ambiguous region alias {raw}")
            result[fragment] = ids[0]
        else:
            raise DynError(DynStatus.RECORD_REJECTED, f"unknown home {raw}")
    if set(result) != set(range(width)):
        raise DynError(DynStatus.RECORD_REJECTED, "home map must cover every fragment")
    return result


def endpoint_hint(relay_id: str, relay_set, service: str = "bulk") -> str:
    """Public host:port hint for ``relay_id``. Never a backend address (B3.2.4.5)."""
    rid = str(relay_id).strip().lower()
    if not is_relay_id(rid):
        raise DynError(DynStatus.RECORD_REJECTED, "not a relay id")
    known = {hint.relay_id for hint in active_relays(relay_set)}
    if rid not in known:
        raise DynError(DynStatus.NOT_IN_RELAY_SET, "relay id is not in the relay set")
    matched = None
    for entry in relay_set["entries"]:
        if isinstance(entry, Mapping) and str(entry.get("relay_id", "")).strip().lower() == rid:
            matched = entry
            break
    if matched is None:
        raise DynError(DynStatus.NOT_IN_RELAY_SET, "relay id is not in the relay set")
    candidates = _public_candidates(matched, service)
    # One undecodable TCP hint fails the dial even when a sibling parsed.
    # Home resolution has already kept the relay id.
    if _tcp_dial_broken(candidates):
        raise DynError(DynStatus.RECORD_REJECTED, "public multiaddr is not a supported tcp multiaddr")
    picked = _choose_dial(candidates)
    if picked is not None and picked.dial:
        return picked.dial
    # A public endpoint for this service that is not a supported TCP dial
    # fails closed here. It does not remove the relay from home resolution.
    if candidates:
        raise DynError(DynStatus.RECORD_REJECTED, "public multiaddr is not a supported tcp multiaddr")
    has_contract = (
        ("public_endpoints" in matched and matched.get("public_endpoints") is not None)
        or bool(_endpoint_items(matched, "backend_endpoints"))
    )
    if has_contract and _endpoint_items(matched, "backend_endpoints"):
        raise DynError(DynStatus.BACKEND_DIAL_FORBIDDEN, "no public endpoint for this service")
    if service == "bulk" and not has_contract and matched.get("endpoint"):
        return str(matched["endpoint"]).strip()
    raise DynError(DynStatus.MISSING_FIELD, "no public endpoint hint")


def committer_id(round_key: str, relay_ids) -> str:
    """A6-01: deterministic committer from relay ids, never from endpoint strings."""
    folded = tuple(sorted({str(item).strip().lower() for item in relay_ids}))
    if not folded or any(not is_relay_id(item) for item in folded):
        raise DynError(DynStatus.RECORD_REJECTED, "committer domain must be relay ids")
    from mesh.runtime.backbone.server import stable_index

    return folded[stable_index(str(round_key), len(folded))]


def _cli_main(argv: Sequence[str] | None = None) -> int:
    """Standalone single-seed validator process for home-map signing (Review F6)."""
    import argparse
    import signal
    import time
    from pathlib import Path
    from mesh.control import schema as S
    from mesh.wire import envelope as _env

    ap = argparse.ArgumentParser(description="Single-seed validator HTTP signer for trunk home maps")
    ap.add_argument("--validator-id", required=True)
    ap.add_argument("--seed-file", required=True)
    ap.add_argument("--run-object", required=True)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--authorized-caller-pub", action="append", default=[])
    ap.add_argument("--initial-epoch", type=int, default=0)
    ap.add_argument("--etcd-endpoints", default="",
                    help="control store endpoints (a run that seals relay_ids: this validator signs a trunk seat "
                         "over only to a relay it reads as active in the committed relay set)")
    args = ap.parse_args(argv)

    ro_raw = Path(args.run_object).read_bytes()
    ro = S.RUN_OBJECTS.decode(_env.open_envelope(ro_raw)["body"])
    seed = Path(args.seed_file).read_bytes()
    auth_pubs = [Path(p).read_bytes() for p in args.authorized_caller_pub]     # a missing file is an error
    if not auth_pubs or any(len(pk) != 32 for pk in auth_pubs):
        raise SystemExit("--authorized-caller-pub is required (a file holding a 32-byte Ed25519 public key; "
                         "repeat for several): a home map signer with no authorized caller signs for nobody")
    active_ids = None
    from mesh.runtime import trunk_seats as _seats
    if _seats.enabled(ro):
        if not str(args.etcd_endpoints).strip():
            raise SystemExit("this run seals legacy_trunk_home.relay_ids: --etcd-endpoints is required")
        from mesh.control.client import EtcdControlStore, follow_members_if_sealed
        _store = EtcdControlStore([e if "://" in e else f"http://{e}" for e in str(args.etcd_endpoints).split(",") if e.strip()],
                                  timeout=5.0)
        follow_members_if_sealed(_store, ro)
        active_ids = lambda: sorted(_seats.endpoints_of(_seats.read_committed_relays(_store, str(ro["run_id"]))))  # noqa: E731
    srv, url = start_home_map_validator_http(
        validator_id=args.validator_id,
        validator_seed=seed,
        run_object=ro,
        host=args.host,
        port=args.port,
        authorized_caller_pubkeys=auth_pubs or None,
        initial_epoch=args.initial_epoch,
        active_relay_ids=active_ids,
    )
    print(f"[home-map-validator] {args.validator_id} READY url={url} caller_auth={bool(auth_pubs)}", flush=True)
    stop = {"flag": False}

    def _on_sig(_s, _f):
        stop["flag"] = True

    signal.signal(signal.SIGTERM, _on_sig)
    signal.signal(signal.SIGINT, _on_sig)
    try:
        while not stop["flag"]:
            time.sleep(0.2)
    finally:
        srv.shutdown()
        srv.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(_cli_main())
