"""The relay's side of the writers' statements of expert versions (trusted owner hosting).

A relay is trusted to be available, not to say who wrote something.  A slot's host signs what
each version of its experts IS (``expert_owner_hosts.sign_version_head``) and sends that beside
its writer statement.  The relay checks it once (the same function a learner uses), keeps it
with the version together with the validator-signed owner host map it verified under, and
serves both to any reader that asks (request metadata ``x-mesh-evl-writer-stmts: 1``): as extra
``ServeItem`` messages placed BEFORE the item they speak for, so no message of the wire format
changes and a reader that did not ask sees nothing new.

Nothing here runs unless the sealed expert profile selects trusted owner hosts.
"""
from __future__ import annotations

import hashlib
from typing import Any, Callable

from mesh.runtime import expert_owner_hosts as OH

REQUEST_METADATA_KEY = "x-mesh-evl-writer-stmts"
KNOWN_MAPS_METADATA_KEY = "x-mesh-evl-maps-known"
KIND_STATEMENT = "writer_stmt"
KIND_OWNER_MAP = "owner_host_map"
SPECIAL_KINDS = frozenset({KIND_STATEMENT, KIND_OWNER_MAP})
MAX_KNOWN_MAPS = 16


def map_sha(raw: bytes) -> str:
    return hashlib.sha256(bytes(raw)).hexdigest()


def capture(store: Any, view: Any, run_id: str, auth_raw: bytes | None, frames: list,
            record: Callable[[str], None]) -> bool:
    """Keep the statement a publication carries for its one artifact, when it verifies against
    the relay's own verified owner host map.  Never raises; never refuses the publication (the
    writer statement already decided that): a version without a kept statement is simply one
    that learners of this relay will refuse."""
    try:
        head = OH.version_head_of_writer_auth(auth_raw)
        if not head:
            record("evl_writer_stmt_absent")
            return False
        if len(frames) != 1:
            record("evl_writer_stmt_not_single_artifact")
            return False
        from mesh.runtime.async_expert_state import ExpertStateArtifact

        manifest = ExpertStateArtifact.from_bytes(bytes(frames[0])).manifest
        current = view.current()
        raw = bytes(getattr(view, "raw", lambda: b"")() or b"")
        if not raw:
            record("evl_writer_stmt_no_map")
            return False
        why, _term = OH.verify_version_head(
            head, run_id=str(run_id), slots=int(view.slots), manifest=manifest, maps=(current,))
        if why:
            record("evl_writer_stmt_refused")
            record(f"evl_writer_stmt_refused_{why}")
            return False
        store.evl_writer_stmt_put(
            str(run_id), str(manifest.key.wire_key), int(manifest.new_version), str(manifest.new_checksum),
            head, map_sha(raw), raw,
        )
        record("evl_writer_stmt_kept")
        return True
    except Exception:  # noqa: BLE001 - keeping a statement must never fail a publish
        record("evl_writer_stmt_errors")
        return False


def wanted(md: dict) -> bool:
    return str((md or {}).get(REQUEST_METADATA_KEY, "")) == "1"


def known_maps(md: dict) -> set:
    raw = str((md or {}).get(KNOWN_MAPS_METADATA_KEY, "") or "")
    return {p for p in raw.split(",")[:MAX_KNOWN_MAPS] if len(p) == 64}


def extra_items(store: Any, run_id: str, item: Any, sent_maps: set, make_item: Callable[..., Any]) -> list:
    """The messages to send before ``item``: the map its statement verifies under (once per
    stream, and not when the reader said it holds it) and the statement.  Empty when the relay
    holds no statement for this version: the reader decides what that means."""
    try:
        got = store.evl_writer_stmt_get(str(run_id), str(item.wire_key), int(item.new_version), str(item.new_checksum or ""))
    except Exception:  # noqa: BLE001
        got = None
    if got is None:
        return []
    stmt, sha = got
    out = []
    if sha not in sent_maps:
        raw = store.evl_owner_map_get(str(run_id), sha)
        if raw:
            out.append(make_item(kind=KIND_OWNER_MAP, wire_key="", new_version=0, new_checksum=sha, payload=raw))
            sent_maps.add(sha)
    out.append(make_item(kind=KIND_STATEMENT, wire_key=str(item.wire_key), new_version=int(item.new_version),
                         new_checksum=str(item.new_checksum or ""), payload=stmt))
    return out


def request_metadata() -> tuple:
    return ((REQUEST_METADATA_KEY, "1"),)


class PullVerifier:
    """A relay reading expert state from ANOTHER relay (the anti-entropy pull) under trusted
    owner hosting.  The peer is trusted to be available, not to say who wrote something, and
    much of what it serves it built itself: so a frame enters this relay's log only with the
    slot host's statement of that version, verified here (the learner's check,
    ``expert_owner_hosts.verify_version_head``) under this relay's own view of the owner host
    map or under a map the peer shows that carries the sealed validator quorum.  The statement
    is then kept, so this relay can serve it to learners in turn."""

    MAX_MAPS = 16
    MAX_STATEMENTS = 16384

    def __init__(self, store: Any, view: Any, run_object: Any, run_id: str, record: Callable[[str], None]) -> None:
        self.store, self.view, self.ro, self.run_id, self.record = store, view, run_object, str(run_id), record
        self._maps: dict[str, tuple[Any, bytes]] = {}
        self._stmts: dict[tuple[str, int, str], bytes] = {}
        self._ok: dict[bytes, tuple] = {}

    def take_special(self, item: Any) -> bool:
        kind = str(getattr(item, "kind", "") or "")
        if kind not in SPECIAL_KINDS:
            return False
        payload = bytes(getattr(item, "payload", b"") or b"")
        if kind == KIND_OWNER_MAP:
            if 0 < len(payload) <= (1 << 20) and len(self._maps) < self.MAX_MAPS:
                try:
                    m = OH.verify_map_bytes(payload, run_object=self.ro, slots=int(self.view.slots))
                    self._maps[map_sha(payload)] = (m, payload)
                except Exception:  # noqa: BLE001
                    self.record("evl_anti_entropy_map_refused")
        elif 0 < len(payload) <= OH.VERSION_HEAD_MAX_BYTES and len(self._stmts) < self.MAX_STATEMENTS:
            self._stmts[(str(item.wire_key), int(item.new_version), str(item.new_checksum))] = payload
        return True

    def verified(self, frame: bytes) -> bool:
        """True when ``frame`` is a version the slot's host stated; remembers what ``keep`` stores."""
        try:
            from mesh.runtime.async_expert_state import ExpertStateArtifact

            manifest = ExpertStateArtifact.from_bytes(bytes(frame)).manifest
            key = (str(manifest.key.wire_key), int(manifest.new_version), str(manifest.new_checksum))
            head = self._stmts.get(key)
            if head is None:
                # a version this relay already holds the statement of (a frame the peer rebuilt)
                got = self.store.evl_writer_stmt_get(self.run_id, *key)
                if got is not None:
                    head = got[0]
                    raw_known = self.store.evl_owner_map_get(self.run_id, got[1])
                    if raw_known and got[1] not in self._maps:
                        self._maps[got[1]] = (
                            OH.verify_map_bytes(raw_known, run_object=self.ro, slots=int(self.view.slots)), raw_known)
            candidates = list(self._maps.values())
            own_raw = bytes(self.view.raw() or b"")
            if own_raw:
                candidates.append((self.view.current(), own_raw))
            for m, raw in candidates:
                why, _term = OH.verify_version_head(
                    head, run_id=self.run_id, slots=int(self.view.slots), manifest=manifest, maps=(m,))
                if not why:
                    self._ok[hashlib.sha256(bytes(frame)).digest()] = (key, head, raw)
                    return True
            self.record("evl_anti_entropy_refused_author")
            return False
        except Exception:  # noqa: BLE001 - unreadable is not verified
            self.record("evl_anti_entropy_refused_author")
            return False

    def keep(self, frame: bytes) -> None:
        got = self._ok.pop(hashlib.sha256(bytes(frame)).digest(), None)
        if got is None:
            return
        key, head, raw = got
        try:
            self.store.evl_writer_stmt_put(self.run_id, key[0], key[1], key[2], head, map_sha(raw), raw)
            self.record("evl_writer_stmt_kept")
        except Exception:  # noqa: BLE001
            self.record("evl_writer_stmt_errors")
