"""An owner slot's durable state, copied to standby owner hosts.

Why.  A slot's holder keeps its fold journal and checkpoints in ``--state-dir``
(mesh/runtime/expert_owner_host.py).  A host that takes the slot over builds it
from those files.  Hosts in different regions share no disk, so without this a
slot whose host is lost has no host that can build it: its experts stay fenced
until that host returns.

What this does, only when the sealed expert profile carries
``MESH_EVL_OWNER_HOST_REPLICA`` (the number of standby hosts a slot keeps, 1 or
2; absent: nothing here runs and nothing changes):

* Every owner host runs a RECEIVER (a thread of the host process) and keeps a
  signed, leased record of its address in the control store.
* A slot's holder keeps a link to each of its standby hosts and sends them the
  files of the slot's state directory as it writes them: every journal record,
  the checkpoint files of experts as they change, the signed manifest, and the
  deletions.  The standby's own state directory then holds, for that slot, what
  a shared directory would hold, in the same layout, so the takeover code of
  the slot worker runs on it unchanged.
* THE IN-SYNC SET.  The holder publishes a version only after every standby of
  the slot's in-sync set has the fold's journal record on its disk, or after
  the holder has taken that standby out of the set in a signed record in the
  control store (the slot's MARK).  So at any moment every host named in the
  slot's mark has every fold the holder published.  The mark is written before
  the first publication of a term.
* The validators' map planner moves a slot whose holder is lost only to a host
  of the mark's in-sync set, and a host that is given a slot refuses it unless
  the mark names it.  The slot worker's own fence stays: it publishes nothing
  when a relay has a newer version of any of its experts than it rebuilt, and
  (with this setting) when a relay has the same version with another checksum.

What is copied, and what is not.  Journal records carry the cohort's rows as
the learners sent them (what the fold needs and the independent check reads).
Checkpoint files carry an expert's masters, codes and kept contributor rows;
``MESH_EVL_OWNER_HOST_REPLICA_CKPT_EVERY`` = R sends an expert's checkpoint
file only when it is R versions ahead of the one the standby has (the standby
then replays up to R - 1 journal records an expert at a takeover).  R = 0:
NO checkpoint file crosses the link after a standby's first copy (its seed).
Only journal records do, and the standby's host makes the standby's own
checkpoints by replaying the journal it holds (``expert_owner_host compact``:
the slot worker's build and replay, each replayed fold checked against the
checksum the holder recorded, no relay, no publication).  A reconnecting
standby is sent only the journal it lacks when the holder still has it.  The mapped
bank of a slot (work directory) is scratch and never copied.

The link.  One TCP connection a (slot, standby), opened by the holder.  Both
ends sign the connection's transcript with their host keys; the receiver
serves only the key the validator-signed owner host map names as the slot's
holder at the stated term; every frame after the greeting is sealed with a key
derived from the two host keys.  A sender writes only names of its own term,
creates names of earlier terms only where the receiver lacks them, and the
receiver stops every link of a slot before its own host starts a worker for
that slot.
"""
from __future__ import annotations

import hashlib
import os
import re
import socket
import struct
import threading
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from mesh.wire import cbor

SEALED_REPLICA = "MESH_EVL_OWNER_HOST_REPLICA"
SEALED_REPLICA_ACK_S = "MESH_EVL_OWNER_HOST_REPLICA_ACK_S"
SEALED_REPLICA_CKPT_EVERY = "MESH_EVL_OWNER_HOST_REPLICA_CKPT_EVERY"

PREFIX_ENDPOINT = "owner-hosts/replica-endpoint/"
PREFIX_MARK = "owner-hosts/replica-mark/"
DOMAIN_ENDPOINT = b"mesh/expert/owner-host-replica-endpoint/v1\x00"
DOMAIN_MARK = b"mesh/expert/owner-host-replica-mark/v1\x00"
DOMAIN_HELLO = b"mesh/expert/owner-host-replica-hello/v1\x00"

MAX_FRAME = 96 << 20
FILE_CHUNK = 4 << 20
_JOURNAL_RE = re.compile(r"folds\.t(\d{6})(?:\.b\d{9})?\.journal")
_BIN_RE = re.compile(r"checkpoint/moe\d+\.expert\d+\.t(\d{6})\.v\d{9}\.bin")
_MANIFEST_RE = re.compile(r"checkpoint/manifest\.t(\d{6})\.cbor")


class ReplicaError(Exception):
    pass


# --------------------------------------------------------------------- policy

@dataclass(frozen=True)
class ReplicaPolicy:
    standbys: int
    ack_s: float
    ckpt_every: int


def sealed_replica_policy(env: Mapping[str, str] | None) -> ReplicaPolicy | None:
    """The sealed replication setting, or None when the profile seals none."""
    env = env or {}
    raw = str(env.get(SEALED_REPLICA, "") or "").strip()
    if not raw:
        for dep in (SEALED_REPLICA_ACK_S, SEALED_REPLICA_CKPT_EVERY):
            if str(env.get(dep, "") or "").strip():
                raise ValueError(f"{dep} needs {SEALED_REPLICA}")
        return None
    if raw not in ("1", "2"):
        raise ValueError(f"{SEALED_REPLICA} must be 1 or 2, got {raw!r}")
    ack_raw = str(env.get(SEALED_REPLICA_ACK_S, "") or "").strip()
    try:
        ack_s = float(ack_raw) if ack_raw else 5.0
    except ValueError:
        raise ValueError(f"{SEALED_REPLICA_ACK_S} must be a number of seconds, got {ack_raw!r}") from None
    if not 0.2 <= ack_s <= 120.0:
        raise ValueError(f"{SEALED_REPLICA_ACK_S} must be between 0.2 and 120, got {ack_raw!r}")
    every_raw = str(env.get(SEALED_REPLICA_CKPT_EVERY, "") or "").strip()
    try:
        every = int(every_raw) if every_raw else 1
    except ValueError:
        raise ValueError(f"{SEALED_REPLICA_CKPT_EVERY} must be an integer, got {every_raw!r}") from None
    if not 0 <= every <= 64:
        raise ValueError(f"{SEALED_REPLICA_CKPT_EVERY} must be between 0 and 64, got {every_raw!r}")
    return ReplicaPolicy(standbys=int(raw), ack_s=ack_s, ckpt_every=every)


def replica_policy_of_run_object(run_object: Mapping[str, Any]) -> ReplicaPolicy | None:
    from mesh.runtime.legacy_expert_profile import extract_sealed_expert_lane_config

    elc = extract_sealed_expert_lane_config(dict(run_object)) or {}
    return sealed_replica_policy(elc.get("env") or {})


def _partition(run_id: str):
    from mesh.runtime.expert_owner_hosts import _partition as part

    return part(run_id)


# ----------------------------------------------------------- endpoint records

def sign_endpoint_record(*, run_id: str, host_seed: bytes, endpoint: str) -> bytes:
    from nacl.signing import SigningKey

    sk = SigningKey(bytes(host_seed))
    body = {"v": 1, "run_id": str(run_id), "host_pubkey": bytes(sk.verify_key), "endpoint": str(endpoint),
            "signed_at_ms": int(time.time() * 1000)}
    return cbor.encode({"body": body, "sig": bytes(sk.sign(DOMAIN_ENDPOINT + cbor.encode(body)).signature)})


def verify_endpoint_record(raw: bytes, *, run_id: str) -> dict[str, Any]:
    from nacl.signing import VerifyKey

    try:
        obj = cbor.decode(bytes(raw))
        body, sig = obj["body"], obj["sig"]
        if (type(body) is not dict or set(body) != {"v", "run_id", "host_pubkey", "endpoint", "signed_at_ms"}
                or body["v"] != 1 or body["run_id"] != str(run_id) or type(body["host_pubkey"]) is not bytes
                or len(body["host_pubkey"]) != 32 or type(body["endpoint"]) is not str
                or not 3 <= len(body["endpoint"]) <= 255):
            raise ValueError("fields")
        VerifyKey(body["host_pubkey"]).verify(DOMAIN_ENDPOINT + cbor.encode(body), sig)
    except Exception as exc:  # noqa: BLE001
        raise ReplicaError(f"bad endpoint record: {exc!r}"[:160]) from None
    return body


def replica_endpoints(store: Any, run_id: str) -> dict[bytes, str]:
    """Hosts with a verified, still-leased receiver address, keyed by host key."""
    rows, _rev = store.range_prefix(_partition(run_id).key(PREFIX_ENDPOINT), page=256)
    out: dict[bytes, str] = {}
    for row in rows:
        try:
            body = verify_endpoint_record(row.value, run_id=run_id)
        except ReplicaError:
            continue
        if row.key.rsplit("/", 1)[-1] != bytes(body["host_pubkey"]).hex() or not int(getattr(row, "lease", 0) or 0):
            continue
        out[bytes(body["host_pubkey"])] = str(body["endpoint"])
    return out


class EndpointLease:
    """A host's leased receiver address record, renewed from a thread."""

    def __init__(self, store: Any, *, run_id: str, host_seed: bytes, endpoint: str, lease_s: float) -> None:
        from nacl.signing import SigningKey

        self._store, self._run_id, self._seed = store, str(run_id), bytes(host_seed)
        self._endpoint = str(endpoint)
        self._lease_s = max(2, int(round(float(lease_s))))
        self.pubkey = bytes(SigningKey(self._seed).verify_key)
        self._stop = threading.Event()
        self._lease_id = 0
        self.failures = 0

    def _put(self) -> None:
        from mesh.control.client import Put

        lease_id, _ttl = self._store.lease_grant(self._lease_s)
        self._lease_id = int(lease_id)
        key = _partition(self._run_id).key(PREFIX_ENDPOINT + self.pubkey.hex())
        raw = sign_endpoint_record(run_id=self._run_id, host_seed=self._seed, endpoint=self._endpoint)
        self._store.txn([], [Put(key, raw, lease=self._lease_id)])

    def start(self) -> "EndpointLease":
        self._put()
        threading.Thread(target=self._loop, name="owner-host-replica-endpoint", daemon=True).start()
        return self

    def _loop(self) -> None:
        period = max(0.5, self._lease_s / 3.0)
        while not self._stop.wait(period):
            try:
                if int(self._store.lease_keepalive_once(self._lease_id)) <= 0:
                    self._put()
            except Exception:  # noqa: BLE001
                self.failures += 1
                try:
                    self._put()
                except Exception:  # noqa: BLE001
                    pass

    def stop(self, *, revoke: bool = True) -> None:
        self._stop.set()
        if revoke and self._lease_id:
            try:
                self._store.lease_revoke(self._lease_id)
            except Exception:  # noqa: BLE001
                pass


# ----------------------------------------------------------------------- marks

_MARK_FIELDS = frozenset({"v", "run_id", "slot", "term", "holder", "in_sync", "entries", "seq", "signed_at_ms"})


def sign_mark(*, host_seed: bytes, run_id: str, slot: int, term: int, in_sync: Sequence[bytes], entries: int,
              seq: int) -> bytes:
    """The holder's statement of which hosts have every fold it published (or will publish next)."""
    from nacl.signing import SigningKey

    sk = SigningKey(bytes(host_seed))
    body = {"v": 1, "run_id": str(run_id), "slot": int(slot), "term": int(term), "holder": bytes(sk.verify_key),
            "in_sync": [bytes(h) for h in in_sync], "entries": int(entries), "seq": int(seq),
            "signed_at_ms": int(time.time() * 1000)}
    return cbor.encode({"body": body, "sig": bytes(sk.sign(DOMAIN_MARK + cbor.encode(body)).signature)})


def verify_mark(raw: bytes, *, run_id: str, slot: int) -> dict[str, Any]:
    from nacl.signing import VerifyKey

    try:
        obj = cbor.decode(bytes(raw))
        body, sig = obj["body"], obj["sig"]
        if (type(body) is not dict or set(body) != _MARK_FIELDS or body["v"] != 1 or body["run_id"] != str(run_id)
                or body["slot"] != int(slot) or type(body["term"]) is not int or body["term"] < 1
                or type(body["holder"]) is not bytes or len(body["holder"]) != 32
                or type(body["in_sync"]) is not list or len(body["in_sync"]) > 8
                or any(type(h) is not bytes or len(h) != 32 for h in body["in_sync"])
                or type(body["entries"]) is not int or type(body["seq"]) is not int):
            raise ValueError("fields")
        VerifyKey(body["holder"]).verify(DOMAIN_MARK + cbor.encode(body), sig)
    except Exception as exc:  # noqa: BLE001
        raise ReplicaError(f"bad mark: {exc!r}"[:160]) from None
    return body


def read_mark(store: Any, run_id: str, slot: int) -> tuple[dict[str, Any] | None, int]:
    """``(verified mark body or None, the record's revision)``.  A record that does not verify raises."""
    row, _rev = store.get(_partition(run_id).key(f"{PREFIX_MARK}{int(slot)}"))
    if row is None:
        return None, 0
    return verify_mark(row.value, run_id=run_id, slot=slot), int(row.mod_revision)


def write_mark(store: Any, *, run_id: str, slot: int, raw: bytes, expect_revision: int) -> bool:
    """Store a mark only if the record is still the one that was read (``expect_revision``; 0: none
    existed).  False: somebody wrote in between; read again and decide again."""
    from mesh.control.client import Cmp, Put

    key = _partition(run_id).key(f"{PREFIX_MARK}{int(slot)}")
    compare = Cmp(key, "MOD", "EQUAL", int(expect_revision)) if int(expect_revision) else Cmp(key, "CREATE", "EQUAL", 0)
    return bool(getattr(store.txn([compare], [Put(key, bytes(raw))]), "succeeded", False))


def gate_of_mark(mark: Mapping[str, Any] | None, *, term: int, pubkey: bytes) -> tuple[str, list[bytes]]:
    """May the host ``pubkey`` serve the slot at ``term`` from its own state directory, given the slot's
    stored mark?  ``("", the hosts that have every published fold besides itself)`` or ``(reason, [])``."""
    if mark is None:
        return "", []             # nothing was ever published for this slot under this setting
    m_term, holder = int(mark["term"]), bytes(mark["holder"])
    members = [bytes(h) for h in mark["in_sync"]]
    me = bytes(pubkey)
    if m_term > int(term):
        return f"a mark of term {m_term} exists (this worker is at term {term})", []
    if m_term == int(term) and holder != me:
        return f"another host wrote the mark of term {m_term}", []
    if holder != me and me not in members:
        return (f"this host is not in the in-sync set of the slot's mark (term {m_term}, "
                f"{len(members)} hosts in it)"), []
    return "", list(dict.fromkeys(h for h in members + [holder] if h != me))


FROZEN = "frozen"


def hosts_with_published_state(mark: Mapping[str, Any] | None, *, cur_holder: bytes, cur_term: int):
    """Which hosts have every fold published for a slot whose map entry is (``cur_holder``,
    ``cur_term``), by its mark.

    None: the slot has no mark (nothing was published under this setting): any host may take it.
    ``FROZEN``: a mark this reading of the map does not explain (a later term, or another holder at
    the same term): the planner leaves the slot alone until its next reading.
    A list: exactly these hosts.  It always holds the mark's own holder (its directory has what it
    published; a holder of a later term publishes nothing before it has written its own mark), so
    the map's holder is on it unless the map gave the slot to a host the mark does not name.
    """
    if mark is None:
        return None
    term, holder = int(mark["term"]), bytes(mark["holder"])
    if term > int(cur_term) or (term == int(cur_term) and holder != bytes(cur_holder)):
        return FROZEN
    out = [bytes(h) for h in mark["in_sync"]]
    if holder not in out:
        out.append(holder)
    return out


def marks_in_sync(store: Any, run_id: str, cur: Any) -> dict[int, Any]:
    """For the map planner: ``{slot: hosts or FROZEN}`` for every slot that has a mark."""
    rows, _rev = store.range_prefix(_partition(run_id).key(PREFIX_MARK), page=256)
    out: dict[int, list[bytes]] = {}
    for row in rows:
        try:
            slot = int(row.key.rsplit("/", 1)[-1])
        except ValueError:
            continue
        holder, term = cur.holder(slot)
        try:
            mark = verify_mark(row.value, run_id=run_id, slot=slot)
        except ReplicaError:
            out[slot] = FROZEN    # a record that does not verify: the slot is left alone
            continue
        hosts = hosts_with_published_state(mark, cur_holder=holder, cur_term=term)
        if hosts is not None:
            out[slot] = hosts
    return out


def standby_order(slot: int, holder: bytes, hosts: Sequence[bytes]) -> list[bytes]:
    """Candidate standbys of a slot in the order they are taken: the other hosts by key, starting
    at a place that depends on the slot, so that a host's slots spread over the others."""
    others = sorted({bytes(h) for h in hosts if bytes(h) != bytes(holder)})
    if not others:
        return []
    start = (int(slot) // (len(others) + 1)) % len(others)
    return others[start:] + others[:start]


# ------------------------------------------------------------------- the link

def _curve_keys(seed: bytes, peer_pub: bytes):
    from nacl.public import Box
    from nacl.signing import SigningKey, VerifyKey

    return Box(SigningKey(bytes(seed)).to_curve25519_private_key(), VerifyKey(bytes(peer_pub)).to_curve25519_public_key())


def _recv_exact(sock: socket.socket, n: int) -> bytes:
    buf = bytearray(n)
    view = memoryview(buf)
    got = 0
    while got < n:
        k = sock.recv_into(view[got:], n - got)
        if k == 0:
            raise ConnectionError("closed")
        got += k
    return bytes(buf)


def _send_plain(sock: socket.socket, doc: Mapping[str, Any]) -> None:
    raw = cbor.encode(dict(doc))
    sock.sendall(struct.pack("<I", len(raw)) + raw)


def _recv_plain(sock: socket.socket) -> dict[str, Any]:
    (n,) = struct.unpack("<I", _recv_exact(sock, 4))
    if n > 65536:
        raise ConnectionError("greeting too large")
    return cbor.decode(_recv_exact(sock, n))


class _Channel:
    """Sealed frames over one connection: a small header and raw bytes beside it."""

    def __init__(self, sock: socket.socket, box: Any, salt: bytes, *, sender: bool) -> None:
        self.sock, self._box = sock, box
        self._n_out = hashlib.sha256(salt + (b"S" if sender else b"R")).digest()[:16]
        self._n_in = hashlib.sha256(salt + (b"R" if sender else b"S")).digest()[:16]
        self._c_out = 0
        self._c_in = 0
        self.bytes_out = 0
        self._wlock = threading.Lock()

    def send(self, head: Mapping[str, Any], data: bytes = b"") -> int:
        h = cbor.encode(dict(head))
        with self._wlock:
            nonce = self._n_out + struct.pack("<Q", self._c_out)
            self._c_out += 1
            ct = self._box.encrypt(struct.pack("<I", len(h)) + h + bytes(data), nonce).ciphertext
            self.sock.sendall(struct.pack("<I", len(ct)) + ct)
            self.bytes_out += 4 + len(ct)
            return 4 + len(ct)

    def recv(self) -> tuple[dict[str, Any], bytes]:
        (n,) = struct.unpack("<I", _recv_exact(self.sock, 4))
        if n > MAX_FRAME:
            raise ConnectionError("frame too large")
        nonce = self._n_in + struct.pack("<Q", self._c_in)
        self._c_in += 1
        pt = self._box.decrypt(_recv_exact(self.sock, n), nonce)
        (hn,) = struct.unpack_from("<I", pt, 0)
        return cbor.decode(pt[4:4 + hn]), pt[4 + hn:]

    def close(self) -> None:
        try:
            self.sock.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        try:
            self.sock.close()
        except OSError:
            pass


def _transcript(run_id: str, slot: int, term: int, sender: bytes, receiver: bytes, nc: bytes, ns: bytes) -> bytes:
    return DOMAIN_HELLO + cbor.encode({"run_id": str(run_id), "slot": int(slot), "term": int(term),
                                       "sender": bytes(sender), "receiver": bytes(receiver), "nc": bytes(nc), "ns": bytes(ns)})


def _name_term(name: str) -> int | None:
    for rx in (_JOURNAL_RE, _BIN_RE, _MANIFEST_RE):
        m = rx.fullmatch(name)
        if m is not None:
            return int(m.group(1))
    return None


def _inventory(slot_dir: Path) -> dict[str, int]:
    out: dict[str, int] = {}
    for base, pattern, prefix in ((slot_dir, "folds.t*.journal", ""), (slot_dir / "checkpoint", "*.bin", "checkpoint/"),
                                  (slot_dir / "checkpoint", "manifest.t*.cbor", "checkpoint/")):
        try:
            for p in base.glob(pattern):
                name = prefix + p.name
                if _name_term(name) is None:
                    continue
                try:
                    out[name] = int(p.stat().st_size)
                except OSError:
                    continue
        except OSError:
            continue
    return out


COMPACT_LOCK = ".compact.lock"


def journal_ends(slot_dir: Path) -> dict[int, int]:
    """``{term: the number after the last fold entry on disk}`` (the last file of each term is read)."""
    from mesh.runtime.expert_owner_host import FoldJournal

    last: dict[int, tuple[int, Path]] = {}
    for p in Path(slot_dir).glob("folds.t*.journal"):
        parsed = FoldJournal._parse_name(p.name)
        if parsed is not None and (parsed[0] not in last or parsed[1] >= last[parsed[0]][0]):
            last[parsed[0]] = (parsed[1], p)
    out: dict[int, int] = {}
    for t, (base, path) in last.items():
        recs, _valid = FoldJournal._read_file(path)
        out[t] = base + sum(1 for r in recs if r.get("kind", "fold") == "fold")
    return out


def newest_manifest_coverage(slot_dir: Path) -> dict[int, int] | None:
    """The coverage of the newest readable manifest of a directory, or None when it has none."""
    best = None
    for p in (Path(slot_dir) / "checkpoint").glob("manifest.t*.cbor"):
        try:
            body = cbor.decode(bytes(cbor.decode(p.read_bytes())["body"]))
            key = (int(body["term"]), int(body["seq"]))
            if best is None or key > best[0]:
                best = (key, {int(t): int(n) for t, n in (body.get("coverage") or {}).items()})
        except Exception:  # noqa: BLE001
            continue
    return None if best is None else best[1]


def newest_manifest_versions(slot_dir: Path) -> dict[str, int]:
    best = None
    for p in (Path(slot_dir) / "checkpoint").glob("manifest.t*.cbor"):
        try:
            body = cbor.decode(bytes(cbor.decode(p.read_bytes())["body"]))
            key = (int(body["term"]), int(body["seq"]))
            if best is None or key > best[0]:
                best = (key, {str(wk): int(row["version"]) for wk, row in (body.get("experts") or {}).items()})
        except Exception:  # noqa: BLE001
            continue
    return {} if best is None else best[1]


def try_compact_lock(slot_dir: Path):
    """The lock a standby's compaction and a holder's seed of the same directory exclude each other
    with: an open file with an exclusive lock, or None when the other has it."""
    import fcntl

    Path(slot_dir).mkdir(parents=True, exist_ok=True)
    fh = open(Path(slot_dir) / COMPACT_LOCK, "a+")
    try:
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        fh.close()
        return None
    return fh


# First copies, a stated number at a time.  After a host loss many slots of one host need a new standby
# at once, and a first copy is the whole slot (gigabytes).  The slot workers of a host are separate
# processes; their host process gives out turns: a worker that needs to make a first copy writes
# ``slot_NNNN.want`` (with the time of its last fold) into the host's queue directory and waits for
# ``slot_NNNN.go``; the host keeps at most ``at_once`` turns out and gives the next to the slot that
# folded most recently (its experts are the ones in use, and its loss would cost the most).

def want_seed_turn(queue_dir: Path, slot: int, last_fold_ts: float, standby: bytes) -> None:
    queue_dir = Path(queue_dir)
    queue_dir.mkdir(parents=True, exist_ok=True)
    tmp = queue_dir / f"slot_{int(slot):04d}.want.tmp"
    tmp.write_text(__import__("json").dumps({"slot": int(slot), "last_fold_ts": float(last_fold_ts),
                                             "standby": bytes(standby).hex(), "asked_ts": time.time(), "pid": os.getpid()}))
    tmp.replace(queue_dir / f"slot_{int(slot):04d}.want")


def has_seed_turn(queue_dir: Path, slot: int) -> bool:
    return (Path(queue_dir) / f"slot_{int(slot):04d}.go").is_file()


def release_seed_turn(queue_dir: Path, slot: int) -> None:
    for suffix in ("want", "go"):
        try:
            (Path(queue_dir) / f"slot_{int(slot):04d}.{suffix}").unlink()
        except OSError:
            pass


def grant_seed_turns(queue_dir: Path, alive_slots, at_once: int) -> dict[str, Any]:
    """The host's part, called from its loop: forget the requests of slots it no longer runs, then give
    turns, most recent fold first, until ``at_once`` are out.  Returns what is out and what waits."""
    import json as _json

    queue_dir = Path(queue_dir)
    alive = {int(s) for s in alive_slots}
    wants: dict[int, dict[str, Any]] = {}
    out: list[int] = []
    for p in sorted(queue_dir.glob("slot_*.want")) if queue_dir.is_dir() else []:
        try:
            slot = int(p.name.split("_")[1].split(".")[0])
            doc = _json.loads(p.read_text())
        except (OSError, ValueError, IndexError):
            continue
        if slot not in alive:
            release_seed_turn(queue_dir, slot)
            continue
        wants[slot] = doc
    for p in sorted(queue_dir.glob("slot_*.go")) if queue_dir.is_dir() else []:
        try:
            slot = int(p.name.split("_")[1].split(".")[0])
        except (ValueError, IndexError):
            continue
        if slot not in wants:
            try:
                p.unlink()
            except OSError:
                pass
            continue
        out.append(slot)
    waiting = sorted((s for s in wants if s not in out), key=lambda s: (-float(wants[s].get("last_fold_ts", 0.0)), s))
    while waiting and len(out) < max(1, int(at_once)):
        slot = waiting.pop(0)
        (queue_dir / f"slot_{slot:04d}.go").write_text(str(time.time()))
        out.append(slot)
    return {"first_copies_now": sorted(out), "first_copies_waiting": waiting}


def _fsync_dir(path: Path) -> None:
    try:
        fd = os.open(str(path), os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    except OSError:
        pass


# ------------------------------------------------------------------- receiver

class ReplicaReceiver:
    """The standby side: accepts the links of slot holders and writes what they send into this
    host's state directory, under ``slot_NNNN/`` exactly as the holder's own directory."""

    def __init__(self, *, store: Any, run_object: Mapping[str, Any], host_seed: bytes, state_dir: Path, slots: int,
                 listen: str) -> None:
        from nacl.signing import SigningKey

        from mesh.runtime import expert_owner_hosts as OH

        self._store, self._ro = store, dict(run_object)
        self.run_id = str(run_object["run_id"])
        self._seed = bytes(host_seed)
        self.pubkey = bytes(SigningKey(self._seed).verify_key)
        self.state_dir = Path(state_dir)
        self.slots = int(slots)
        self._map_view = OH.OwnerHostMapView(store, self._ro, slots=self.slots, max_age_s=0.5)
        host, _, port = str(listen).rpartition(":")
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._sock.bind((host or "0.0.0.0", int(port or 0)))
        self._sock.listen(64)
        self.port = int(self._sock.getsockname()[1])
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._held: dict[int, int] = {}              # slot -> term this host's own worker runs (or ran) it at
        self._conns: dict[int, list[tuple[int, _Channel, threading.Lock]]] = {}
        self.stats: dict[int, dict[str, Any]] = {}
        self.refused: dict[str, int] = {}
        self._seed_locks: dict[int, Any] = {}

    def start(self) -> "ReplicaReceiver":
        threading.Thread(target=self._accept_loop, name="owner-host-replica-accept", daemon=True).start()
        return self

    def stop(self) -> None:
        self._stop.set()
        try:
            self._sock.close()
        except OSError:
            pass
        with self._lock:
            conns = [c for lst in self._conns.values() for c in lst]
        for _term, ch, _busy in conns:
            ch.close()

    def fence(self, slot: int, term: int) -> None:
        """This host starts a worker for ``slot`` at ``term``: end every link of that slot that is
        not of a later term and wait until nothing of them is being written."""
        with self._lock:
            self._held[int(slot)] = max(int(term), self._held.get(int(slot), 0))
            conns = [c for c in self._conns.get(int(slot), []) if c[0] <= int(term)]
        for _t, ch, busy in conns:
            ch.close()
            with busy:
                pass

    def _refuse(self, why: str) -> None:
        with self._lock:
            self.refused[why] = self.refused.get(why, 0) + 1

    def _accept_loop(self) -> None:
        while not self._stop.is_set():
            try:
                sock, _addr = self._sock.accept()
            except OSError:
                return
            threading.Thread(target=self._serve, args=(sock,), name="owner-host-replica-link", daemon=True).start()

    def _serve(self, sock: socket.socket) -> None:
        from nacl.signing import SigningKey, VerifyKey

        ch = None
        slot = -1
        entry = None
        try:
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            sock.settimeout(30.0)
            hello = _recv_plain(sock)
            slot, term = int(hello["slot"]), int(hello["term"])
            sender, nc = bytes(hello["sender"]), bytes(hello["nc"])
            if str(hello.get("run_id")) != self.run_id or not 0 <= slot < self.slots or len(sender) != 32 or len(nc) != 24:
                self._refuse("malformed_greeting")
                return
            holder, held_term = self._map_view.current(force=True).holder(slot)
            if bytes(holder) != sender or int(held_term) != term:
                self._refuse("not_the_slots_holder")
                _send_plain(sock, {"err": "not_the_slots_holder"})
                return
            with self._lock:
                if self._held.get(slot, 0) >= term:
                    self._refuse("this_host_holds_the_slot")
                    _send_plain(sock, {"err": "this_host_holds_the_slot"})
                    return
            ns = os.urandom(24)
            tr = _transcript(self.run_id, slot, term, sender, self.pubkey, nc, ns)
            _send_plain(sock, {"receiver": self.pubkey, "ns": ns, "sig": bytes(SigningKey(self._seed).sign(tr).signature)})
            VerifyKey(sender).verify(tr, bytes(_recv_plain(sock)["sig"]))
            ch = _Channel(sock, _curve_keys(self._seed, sender), nc + ns, sender=False)
            busy = threading.Lock()
            entry = (term, ch, busy)
            with self._lock:
                if self._held.get(slot, 0) >= term:
                    return
                self._conns.setdefault(slot, []).append(entry)
                st = self.stats.setdefault(slot, {"bytes_in": 0, "appends": 0, "files": 0, "links": 0, "deletes": 0,
                                                  "journal_bytes_in": 0})
                st.update(term=term, sender=sender.hex(), connected_ts=round(time.time(), 3))
            sock.settimeout(None)
            self._apply_loop(slot, term, ch, busy, st)
        except Exception as exc:  # noqa: BLE001 - one link's failure ends that link only
            self._refuse(f"link_ended:{type(exc).__name__}")
        finally:
            if ch is not None:
                ch.close()
            else:
                try:
                    sock.close()
                except OSError:
                    pass
            if entry is not None:
                with self._lock:
                    lst = self._conns.get(slot, [])
                    if entry in lst:
                        lst.remove(entry)

    def _path(self, slot_dir: Path, name: str, term: int, *, write: bool) -> tuple[Path, int]:
        t = _name_term(str(name))
        if t is None or t > term:
            raise ReplicaError(f"name not permitted: {name!r}")
        return slot_dir / str(name), t

    def _apply_loop(self, slot: int, term: int, ch: _Channel, busy: threading.Lock, st: dict[str, Any]) -> None:
        slot_dir = self.state_dir / f"slot_{slot:04d}"
        (slot_dir / "checkpoint").mkdir(parents=True, exist_ok=True)
        for stale in (slot_dir / "checkpoint").glob("*.rtmp"):      # a file an earlier link did not finish
            try:
                stale.unlink()
            except OSError:
                pass
        put: dict[str, Any] | None = None
        checked = time.monotonic()
        seed_lock = None
        try:
            self._apply_ops(slot, term, ch, busy, st, slot_dir, put, checked, seed_lock)
        finally:
            lock = self._seed_locks.pop(id(ch), None)
            if lock is not None:
                lock.close()

    def _apply_ops(self, slot, term, ch, busy, st, slot_dir, put, checked, seed_lock) -> None:
        while not self._stop.is_set():
            head, data = ch.recv()
            op = str(head.get("op"))
            st["bytes_in"] += len(data)
            if time.monotonic() - checked >= 1.0:
                checked = time.monotonic()
                holder, held_term = self._map_view.current().holder(slot)
                if int(held_term) != term:
                    self._refuse("slot_moved")
                    return
            with busy:
                with self._lock:
                    if self._held.get(slot, 0) >= term:
                        return
                if op == "inv":
                    cov = newest_manifest_coverage(slot_dir)
                    ch.send({"re": "inv", "id": int(head["id"]), "files": _inventory(slot_dir),
                             "jend": {str(t): n for t, n in journal_ends(slot_dir).items()},
                             "cov": {str(t): n for t, n in (cov or {}).items()}, "has_manifest": cov is not None})
                elif op == "seed_begin":
                    # A holder is about to send checkpoint files: not while this host is compacting the slot.
                    lock = self._seed_locks.get(id(ch)) or try_compact_lock(slot_dir)
                    if lock is not None:
                        self._seed_locks[id(ch)] = lock
                        st["seeds"] = int(st.get("seeds", 0)) + 1
                    ch.send({"re": "seed_begin", "id": int(head["id"]), **({} if lock is not None else {"busy": 1})})
                elif op == "seed_done":
                    lock = self._seed_locks.pop(id(ch), None)
                    if lock is not None:
                        lock.close()
                    ch.send({"re": "seed_done", "id": int(head["id"])})
                elif op == "append":
                    path, t = self._path(slot_dir, head["name"], term, write=True)
                    if _JOURNAL_RE.fullmatch(str(head["name"])) is None:
                        raise ReplicaError("append to a file that is not a journal")
                    off = int(head["off"])
                    size = path.stat().st_size if path.exists() else 0
                    if off > size:
                        ch.send({"re": "append", "id": int(head["id"]), "err": "gap", "size": size})
                        continue
                    if off + len(data) > size:
                        with open(path, "ab") as fh:
                            fh.write(data[size - off:])
                            fh.flush()
                            os.fsync(fh.fileno())
                        if size == 0:
                            _fsync_dir(slot_dir)
                        st["appends"] += 1
                        st["journal_bytes_in"] += len(data)
                    ch.send({"re": "append", "id": int(head["id"]), "size": max(size, off + len(data))})
                elif op == "truncate":
                    path, t = self._path(slot_dir, head["name"], term, write=True)
                    if _JOURNAL_RE.fullmatch(str(head["name"])) is None:
                        raise ReplicaError("truncate of a file that is not a journal")
                    if path.exists() and path.stat().st_size > int(head["size"]):
                        with open(path, "r+b") as fh:
                            fh.truncate(int(head["size"]))
                            os.fsync(fh.fileno())
                    ch.send({"re": "truncate", "id": int(head["id"])})
                elif op == "put":
                    path, t = self._path(slot_dir, head["name"], term, write=True)
                    if _JOURNAL_RE.fullmatch(str(head["name"])) is not None:
                        raise ReplicaError("a journal is appended, not put")
                    if t < term and path.exists() and _BIN_RE.fullmatch(str(head["name"])) is not None:
                        raise ReplicaError("a checkpoint file of an earlier term is never replaced")
                    tmp = path.with_name(path.name + ".rtmp")
                    put = {"path": path, "tmp": tmp, "fh": open(tmp, "wb"), "sha": hashlib.sha256(),
                           "want": bytes(head["sha256"]), "size": int(head["size"]), "got": 0}
                elif op == "chunk":
                    if put is None:
                        raise ReplicaError("chunk without a file")
                    put["fh"].write(data)
                    put["sha"].update(data)
                    put["got"] += len(data)
                elif op == "end":
                    if put is None:
                        raise ReplicaError("end without a file")
                    fh = put["fh"]
                    fh.flush()
                    os.fsync(fh.fileno())
                    fh.close()
                    ok = put["got"] == put["size"] and put["sha"].digest() == put["want"]
                    if ok:
                        os.replace(put["tmp"], put["path"])
                        _fsync_dir(put["path"].parent)
                        st["files"] += 1
                    else:
                        try:
                            put["tmp"].unlink()
                        except OSError:
                            pass
                    put = None
                    ch.send({"re": "end", "id": int(head["id"]), **({} if ok else {"err": "digest"})})
                elif op == "link":
                    src, _ts = self._path(slot_dir, head["src"], term, write=False)
                    dst, t = self._path(slot_dir, head["dst"], term, write=True)
                    err = ""
                    if _BIN_RE.fullmatch(str(head["src"])) is None or _BIN_RE.fullmatch(str(head["dst"])) is None:
                        raise ReplicaError("link of a file that is not a checkpoint file")
                    if not dst.exists():
                        if not src.is_file() or src.stat().st_size != int(head["size"]):
                            err = "no_source"
                        else:
                            os.link(src, dst)
                            _fsync_dir(dst.parent)
                            st["links"] += 1
                    ch.send({"re": "link", "id": int(head["id"]), **({"err": err} if err else {})})
                elif op == "delete":
                    for name in head["names"]:
                        path, t = self._path(slot_dir, name, term, write=True)
                        try:
                            path.unlink()
                            st["deletes"] += 1
                        except OSError:
                            pass
                    _fsync_dir(slot_dir)
                    _fsync_dir(slot_dir / "checkpoint")
                    ch.send({"re": "delete", "id": int(head["id"])})
                elif op == "ping":
                    # with the answer: the version of every expert in this copy's newest checkpoint (how far
                    # this host's compaction has come), for a holder that deletes journal by it
                    ch.send({"re": "ping", "id": int(head["id"]), "versions": newest_manifest_versions(slot_dir)})
                else:
                    raise ReplicaError(f"unknown op {op!r}")

    def status(self) -> dict[str, Any]:
        with self._lock:
            return {"port": self.port, "slots": {str(s): dict(v) for s, v in self.stats.items()},
                    "held": {str(s): t for s, t in self._held.items()}, "refused": dict(self.refused)}


# --------------------------------------------------------------------- sender

class _Reconnect(Exception):
    """The standby needs no first copy: connect again and stream (nothing was queued on the first look)."""


class _Link:
    """The holder's link to one standby: a thread that brings the standby's copy of the slot
    directory to the holder's and then keeps it there."""

    def __init__(self, rep: "SlotReplicator", host: bytes) -> None:
        self.rep = rep
        self.host = bytes(host)
        self.q: deque[tuple[int, str, int, bytes]] = deque()
        self.cv = threading.Condition()
        self.stop = threading.Event()
        self.streaming = False          # connected and taking journal records as they are written
        self.caught_up = False          # has had the whole directory once on this connection
        self.acked_seq = 0
        self.sent_seq = 0
        self.ckpt_dirty = True
        self.have: dict[str, int] = {}
        self.rows: dict[str, dict[str, Any]] = {}
        self.manifest_sent = b""
        self.standby_versions: dict[str, int] | None = None     # the standby's own checkpointed versions, as it last said
        self.have_turn = False          # this host's turn to make a first copy (or: no copy was needed at the first look)
        self.pending: deque[tuple[str, Any]] = deque()
        self.replies: dict[int, dict[str, Any]] = {}
        self.next_id = 1
        self.ch: _Channel | None = None
        self.stats = {"connects": 0, "journal_bytes": 0, "journal_records": 0, "file_bytes": 0, "files": 0,
                      "links": 0, "deletes": 0, "manifests": 0, "errors": 0, "last_error": "", "wire_bytes": 0,
                      "seed_s": 0.0}
        self.thread = threading.Thread(target=self._run, name=f"owner-slot-replica-{self.host.hex()[:8]}", daemon=True)

    # -- called by the worker thread
    def offer(self, seq: int, name: str, off: int, data: bytes) -> None:
        with self.cv:
            if self.streaming:
                self.q.append((seq, name, off, data))
                self.cv.notify_all()

    def note_checkpoint(self) -> None:
        with self.cv:
            self.ckpt_dirty = True
            self.cv.notify_all()

    # -- the link's own thread
    def _run(self) -> None:
        while not self.stop.is_set() and not self.rep.stopped.is_set():
            again_at_once = False
            try:
                self._session()
            except _Reconnect:
                self.have_turn = True
                again_at_once = True
            except Exception as exc:  # noqa: BLE001 - reconnect and bring the standby up again
                if "has its turn" in str(exc):
                    again_at_once = True
                else:
                    self.stats["errors"] += 1
                    self.stats["last_error"] = repr(exc)[:200]
                    if self.rep.seed_queue_dir is not None:
                        # a turn is not kept through a failure: another slot's copy may go first, and the
                        # next connection asks again what the standby has
                        release_seed_turn(self.rep.seed_queue_dir, self.rep.slot)
                    self.have_turn = False
            finally:
                with self.cv:
                    self.streaming = False
                    self.caught_up = False
                    self.q.clear()
                    self.pending.clear()
                    if self.ch is not None:
                        self.stats["wire_bytes"] += self.ch.bytes_out
                        self.ch.close()
                        self.ch = None
                    self.cv.notify_all()
                self.rep._wake()
            if not again_at_once:
                self.stop.wait(1.0)

    def _connect(self) -> _Channel:
        from nacl.signing import SigningKey, VerifyKey

        rep = self.rep
        endpoint = rep.endpoints().get(self.host, "")
        if not endpoint:
            raise ReplicaError("the standby has no live receiver record")
        host, _, port = endpoint.rpartition(":")
        sock = socket.create_connection((host, int(port)), timeout=20.0)
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        nc = os.urandom(24)
        _send_plain(sock, {"v": 1, "run_id": rep.run_id, "slot": rep.slot, "term": rep.term, "sender": rep.pubkey, "nc": nc})
        ans = _recv_plain(sock)
        if ans.get("err"):
            sock.close()
            raise ReplicaError(f"refused by the standby: {ans['err']}")
        if bytes(ans["receiver"]) != self.host:
            sock.close()
            raise ReplicaError("the address is not the standby's")
        tr = _transcript(rep.run_id, rep.slot, rep.term, rep.pubkey, self.host, nc, bytes(ans["ns"]))
        VerifyKey(self.host).verify(tr, bytes(ans["sig"]))
        _send_plain(sock, {"sig": bytes(SigningKey(rep.seed).sign(tr).signature)})
        sock.settimeout(None)
        self.stats["connects"] += 1
        return _Channel(sock, _curve_keys(rep.seed, self.host), nc + bytes(ans["ns"]), sender=True)

    def _reader(self, ch: _Channel) -> None:
        try:
            while True:
                head, _data = ch.recv()
                with self.cv:
                    kind, ref = self.pending.popleft()
                    if head.get("re") != kind:
                        raise ReplicaError(f"reply {head.get('re')!r} to a {kind!r}")
                    if kind == "append":
                        if head.get("err"):
                            raise ReplicaError(f"append refused: {head['err']}")
                        if ref:
                            self.acked_seq = max(self.acked_seq, int(ref))
                    else:
                        self.replies[int(head["id"])] = head
                    self.cv.notify_all()
                if kind == "append":
                    self.rep._wake()
        except Exception as exc:  # noqa: BLE001
            self.stats["last_error"] = repr(exc)[:200]
            ch.close()
            with self.cv:
                self.cv.notify_all()

    def _call(self, ch: _Channel, head: dict[str, Any], data: bytes = b"", *, kind: str | None = None, wait: bool = True):
        with self.cv:
            rid = self.next_id
            self.next_id += 1
            self.pending.append((kind or str(head["op"]), None))
        ch.send(dict(head, id=rid), data)
        if not wait:
            return rid
        return self._wait_reply(ch, rid)

    def _wait_reply(self, ch: _Channel, rid: int) -> dict[str, Any]:
        deadline = time.monotonic() + 600.0
        with self.cv:
            while rid not in self.replies:
                if self.stop.is_set() or self.rep.stopped.is_set() or ch.sock.fileno() < 0 or time.monotonic() > deadline:
                    raise ReplicaError("the link ended while waiting for the standby")
                self.cv.wait(0.5)
            return self.replies.pop(rid)

    def _drain_journal(self, ch: _Channel) -> None:
        while True:
            with self.cv:
                if not self.q:
                    return
                seq, name, off, data = self.q.popleft()
                self.pending.append(("append", seq))
                rid = self.next_id
                self.next_id += 1
            ch.send({"op": "append", "name": name, "off": off, "id": rid}, data)
            self.sent_seq = seq
            self.stats["journal_bytes"] += len(data)
            self.stats["journal_records"] += 1

    def _send_range(self, ch: _Channel, name: str, start: int, end: int) -> None:
        path = self.rep.slot_dir / name
        with open(path, "rb") as fh:
            fh.seek(start)
            pos = start
            while pos < end:
                data = fh.read(min(FILE_CHUNK, end - pos))
                if not data:
                    break
                with self.cv:
                    self.pending.append(("append", 0))
                    rid = self.next_id
                    self.next_id += 1
                ch.send({"op": "append", "name": name, "off": pos, "id": rid}, data)
                self.stats["journal_bytes"] += len(data)
                pos += len(data)

    def _send_file(self, ch: _Channel, name: str) -> bool:
        path = self.rep.slot_dir / name
        try:
            fh = open(path, "rb")
        except OSError:
            return False                   # replaced by a newer checkpoint meanwhile: the next pass sends that
        with fh:
            size = os.fstat(fh.fileno()).st_size
            h = hashlib.sha256()
            while True:
                chunk = fh.read(8 << 20)
                if not chunk:
                    break
                h.update(chunk)
            fh.seek(0)
            ch.send({"op": "put", "name": name, "size": size, "sha256": h.digest()})
            sent = 0
            while sent < size:
                self._drain_journal(ch)     # a fold's record never waits behind a checkpoint file
                data = fh.read(min(FILE_CHUNK, size - sent))
                if not data:
                    break
                ch.send({"op": "chunk"}, data)
                sent += len(data)
            ans = self._call(ch, {"op": "end"})
        if ans.get("err"):
            raise ReplicaError(f"file {name} refused: {ans['err']}")
        self.have[name] = size
        self.stats["file_bytes"] += size
        self.stats["files"] += 1
        return True

    def _sync_journal_files(self, ch: _Channel, covered: Mapping[int, int] | None = None) -> None:
        """``covered``: journal entries the standby's checkpoint reflects (or will, after a seed): a file
        the standby does not have and whose every entry is among them is not sent."""
        mine = {n: s for n, s in _inventory(self.rep.slot_dir).items() if _JOURNAL_RE.fullmatch(n)}
        bases: dict[int, list[int]] = {}
        for name in mine:
            bases.setdefault(_name_term(name) or 0, []).append(int(name.split(".b", 1)[1].split(".", 1)[0]) if ".b" in name else 0)
        for name in sorted(mine):
            size = mine[name]
            there = int(self.have.get(name, 0))
            if covered and name not in self.have and not self.rep.keep_journal_history:
                t = _name_term(name) or 0
                base = int(name.split(".b", 1)[1].split(".", 1)[0]) if ".b" in name else 0
                later = [b for b in bases.get(t, []) if b > base]
                if (later and min(later) <= int(covered.get(t, 0))) or (not later and t < self.rep.term and t in covered):
                    continue
            if there > size:
                self._call(ch, {"op": "truncate", "name": name, "size": size})
                there = size
            if there < size:
                self._send_range(ch, name, there, size)
            self.have[name] = max(there, size)

    def _needs_seed(self, inv: Mapping[str, Any]) -> bool:
        rep = self.rep
        if rep.target_manifest(self) is None:
            return False                 # the holder has no checkpoint: the journal files are the whole state
        if not inv.get("has_manifest"):
            return True
        jend = {int(t): int(n) for t, n in (inv.get("jend") or {}).items()}
        cov = {int(t): int(n) for t, n in (inv.get("cov") or {}).items()}
        for t, (first, counted) in rep.journal_state().items():
            through = max(jend.get(t, 0), cov.get(t, 0))
            if counted > through and first > through:
                return True              # entries the standby lacks and the holder no longer has
        return False

    def _sync_checkpoint(self, ch: _Channel) -> bool:
        rep = self.rep
        target = rep.target_manifest(self)
        if target is None:
            return True                     # the holder has no checkpoint yet: the journal is the whole state
        raw, body = target
        if raw == self.manifest_sent:
            return True
        seq_at = rep.journal_seq()
        rows = dict(body.get("experts") or {})
        inode: dict[tuple[int, int], str] = {}
        for name in list(self.have):
            if _BIN_RE.fullmatch(name):
                try:
                    stt = os.stat(rep.slot_dir / name)
                    inode.setdefault((stt.st_dev, stt.st_ino), name)
                except OSError:
                    pass
        for wk in sorted(rows):
            name = "checkpoint/" + str(rows[wk]["file"])
            size = int(rows[wk]["bytes"])
            if self.have.get(name) == size:
                continue
            self._drain_journal(ch)
            try:
                stt = os.stat(rep.slot_dir / name)
            except OSError:
                return False                # a newer checkpoint replaced it: the next pass
            src = inode.get((stt.st_dev, stt.st_ino))
            if src is not None and src != name:
                ans = self._call(ch, {"op": "link", "src": src, "dst": name, "size": size})
                if not ans.get("err"):
                    self.have[name] = size
                    self.stats["links"] += 1
                    continue
            if not self._send_file(ch, name):
                return False
            inode.setdefault((stt.st_dev, stt.st_ino), name)
        # The manifest names journal positions: the standby must hold them first.
        deadline = time.monotonic() + 600.0
        while True:
            self._drain_journal(ch)
            with self.cv:
                if self.acked_seq >= seq_at:
                    break
                if time.monotonic() > deadline or ch.sock.fileno() < 0 or self.stop.is_set():
                    raise ReplicaError("journal records not acknowledged before the manifest")
                self.cv.wait(0.2)
        mname = f"checkpoint/manifest.t{int(body['term']):06d}.cbor"
        ch.send({"op": "put", "name": mname, "size": len(raw), "sha256": hashlib.sha256(raw).digest()})
        ch.send({"op": "chunk"}, raw)
        ans = self._call(ch, {"op": "end"})
        if ans.get("err"):
            raise ReplicaError(f"manifest refused: {ans['err']}")
        self.have[mname] = len(raw)
        self.manifest_sent = raw
        self.rows = rows
        self.stats["manifests"] += 1
        self.stats["file_bytes"] += len(raw)
        # What the standby no longer needs, by the rule the holder applies to its own directory.
        mterm = int(body["term"])
        cov = {int(t): int(n) for t, n in (body.get("coverage") or {}).items()}
        keep = {"checkpoint/" + str(r["file"]) for r in rows.values()} | {mname}
        drop = []
        journals: dict[int, list[tuple[int, str]]] = {}
        for name in self.have:
            if _JOURNAL_RE.fullmatch(name):
                t = _name_term(name) or 0
                base = int(name.split(".b", 1)[1].split(".", 1)[0]) if ".b" in name else 0
                journals.setdefault(t, []).append((base, name))
            elif name not in keep and (_name_term(name) or 0) <= mterm:
                if _BIN_RE.fullmatch(name) or (_MANIFEST_RE.fullmatch(name) and (_name_term(name) or 0) < mterm):
                    drop.append(name)
        # A journal file goes only when the holder has deleted its own (it keeps them all under
        # --journal-history keep) AND this standby's manifest covers every entry of it.
        if mterm == rep.term:
            mine = _inventory(rep.slot_dir)
            for t, files in journals.items():
                files.sort()
                for i, (base, name) in enumerate(files):
                    if name in mine:
                        continue
                    if t < rep.term:
                        if t in cov:
                            drop.append(name)
                    elif i + 1 < len(files) and files[i + 1][0] <= cov.get(t, 0):
                        drop.append(name)
        if drop:
            self._call(ch, {"op": "delete", "names": sorted(drop)})
            for name in drop:
                self.have.pop(name, None)
            self.stats["deletes"] += len(drop)
        return True

    def _session(self) -> None:
        ch = self._connect()
        self.ch = ch
        t0 = time.monotonic()
        rep = self.rep
        if int(rep.policy.ckpt_every) == 0 and rep.seed_queue_dir is not None and not self.have_turn:
            # A first copy needs a turn from this host.  Ask what the standby has before anything is queued
            # for it; when a copy is needed, give the connection up and wait for the turn holding nothing.
            with self.cv:
                self.pending.clear()
                self.replies.clear()
            threading.Thread(target=self._reader, args=(ch,), name="owner-slot-replica-acks", daemon=True).start()
            if self._needs_seed(self._call(ch, {"op": "inv"})):
                ch.close()
                asked = time.monotonic()
                want_seed_turn(rep.seed_queue_dir, rep.slot, rep.last_fold_ts(), self.host)
                while not has_seed_turn(rep.seed_queue_dir, rep.slot):
                    if self.stop.is_set() or rep.stopped.is_set():
                        release_seed_turn(rep.seed_queue_dir, rep.slot)
                        raise ReplicaError("stopped while waiting for a turn to make a first copy")
                    time.sleep(0.25)
                self.have_turn = True
                self.stats["first_copy_turn_wait_s"] = round(time.monotonic() - asked, 2)
                raise ReplicaError("has its turn for a first copy: connecting again")
            ch.close()
            raise _Reconnect()
        with self.cv:
            self.pending.clear()
            self.replies.clear()
            self.q.clear()
            self.acked_seq = 0
            self.streaming = True           # records written from here on are queued for this standby
            self.ckpt_dirty = True
            self.manifest_sent = b""
            # The standby may have missed journal records while it was away: its first manifest of this
            # connection is the holder's own (every expert at the holder's checkpointed version).
            self.rows = {}
        base_seq = self.rep.journal_seq()
        threading.Thread(target=self._reader, args=(ch,), name="owner-slot-replica-acks", daemon=True).start()
        inv = self._call(ch, {"op": "inv"})
        self.have = {str(k): int(v) for k, v in (inv.get("files") or {}).items()}
        journal_only = int(self.rep.policy.ckpt_every) == 0
        seeding = False
        covered = None
        if journal_only:
            # After its first copy a standby gets journal records only.  It needs a copy of the checkpoint
            # files (a seed) when it has none, or when its journal ends before what this holder can send.
            seeding = self._needs_seed(inv)
            if seeding:
                if self._call(ch, {"op": "seed_begin"}).get("busy"):
                    self.stats["seed_waits"] = int(self.stats.get("seed_waits", 0)) + 1
                    raise ReplicaError("the standby is compacting this slot: the seed waits")
                target = self.rep.target_manifest(self)
                covered = {int(t): int(n) for t, n in ((target[1].get("coverage") if target else None) or {}).items()}
                self.stats["seeds"] = int(self.stats.get("seeds", 0)) + 1
                seed_t0, seed_b0 = time.monotonic(), int(self.stats["file_bytes"]) + int(self.stats["journal_bytes"])
            else:
                covered = {int(t): int(n) for t, n in (inv.get("cov") or {}).items()}
        self._sync_journal_files(ch, covered)
        # Everything written before the connection is in the files just sent.
        ans = self._call(ch, {"op": "ping"})
        del ans
        with self.cv:
            self.acked_seq = max(self.acked_seq, base_seq)
            if journal_only and not seeding:
                self.ckpt_dirty = False
                self.caught_up = True
                self.stats["seed_s"] = round(time.monotonic() - t0, 3)
        if journal_only and not seeding:
            self.rep._wake()
        last_ping = time.monotonic()
        while not self.stop.is_set() and not self.rep.stopped.is_set():
            if ch.sock.fileno() < 0:
                raise ReplicaError("the connection ended")
            self._drain_journal(ch)
            with self.cv:
                dirty = self.ckpt_dirty
                self.ckpt_dirty = False
            if dirty and journal_only and not seeding:
                dirty = False            # the holder's later checkpoints stay on the holder
            if dirty:
                if not self._sync_checkpoint(ch):
                    with self.cv:
                        self.ckpt_dirty = True
                    time.sleep(0.05)
                else:
                    if seeding:
                        self._call(ch, {"op": "seed_done"})
                        seeding = False
                        self.stats["first_copy_s"] = round(time.monotonic() - seed_t0, 3)
                        self.stats["first_copy_bytes"] = int(self.stats["file_bytes"]) + int(self.stats["journal_bytes"]) - seed_b0
                        if self.rep.seed_queue_dir is not None:
                            release_seed_turn(self.rep.seed_queue_dir, self.rep.slot)
                    if not self.caught_up:
                        with self.cv:
                            self.caught_up = True
                        self.stats["seed_s"] = round(time.monotonic() - t0, 3)
                self.rep._wake()
            if time.monotonic() - last_ping >= 5.0:
                last_ping = time.monotonic()
                ans = self._call(ch, {"op": "ping"})
                if isinstance(ans.get("versions"), dict):
                    self.standby_versions = {str(k): int(v) for k, v in ans["versions"].items()}
            with self.cv:
                if not self.q and not self.ckpt_dirty:
                    self.cv.wait(0.5)


class SlotReplicator:
    """The holder side for one slot: its links, its in-sync set and its mark."""

    def __init__(self, *, store: Any, run_id: str, slot: int, term: int, host_seed: bytes, slot_dir: Path,
                 policy: ReplicaPolicy, inherited_in_sync: Sequence[bytes] = (),
                 coverage_fn: Callable[[Mapping[str, int]], Mapping[int, int]] | None = None,
                 entries_fn: Callable[[], int] | None = None, live_fn: Callable[[], Sequence[bytes]] | None = None,
                 journal_state_fn: Callable[[], Mapping[int, tuple[int, int]]] | None = None,
                 keep_journal_history: bool = False, seed_queue_dir: Path | None = None,
                 last_fold_fn: Callable[[], float] | None = None) -> None:
        from nacl.signing import SigningKey

        self.store, self.run_id, self.slot, self.term = store, str(run_id), int(slot), int(term)
        self.seed = bytes(host_seed)
        self.pubkey = bytes(SigningKey(self.seed).verify_key)
        self.slot_dir = Path(slot_dir)
        self.policy = policy
        self._coverage_fn = coverage_fn
        self._entries_fn = entries_fn or (lambda: 0)
        self._journal_state_fn = journal_state_fn
        # A holder told to keep its journal history sends a standby the whole of it (the independent
        # check recomputes every fold from the journal of whichever host holds the slot); otherwise a
        # journal file the standby's checkpoint already covers is not sent.
        self.keep_journal_history = bool(keep_journal_history)
        # First copies wait for a turn from this slot worker's host (None: no host hands out turns).
        self.seed_queue_dir = Path(seed_queue_dir) if seed_queue_dir else None
        self._last_fold_fn = last_fold_fn
        self._live_fn = live_fn
        self.stopped = threading.Event()
        self._lock = threading.Condition()
        self._links: dict[bytes, _Link] = {}
        self._in_sync: list[bytes] = [bytes(h) for h in inherited_in_sync if bytes(h) != self.pubkey]
        self._jseq = 0
        self._mark_seq = 0
        self._mark_dirty = False
        self._mark_written: list[bytes] | None = None
        self._mark_mutex = threading.Lock()
        self._endpoints: dict[bytes, str] = {}
        self._endpoints_at = 0.0
        self.deposed = ""
        self.stats = {"waits": 0, "wait_ms_total": 0.0, "wait_ms_max": 0.0, "published_with_no_standby": 0,
                      "taken_out_of_sync": 0, "marks_written": 0, "mark_failures": 0}
        self._thread = threading.Thread(target=self._manage, name="owner-slot-replica-manager", daemon=True)

    # -- reading the fleet
    def endpoints(self) -> dict[bytes, str]:
        now = time.monotonic()
        if now - self._endpoints_at > 2.0:
            try:
                eps = replica_endpoints(self.store, self.run_id)
                if self._live_fn is not None:
                    live = {bytes(h) for h in self._live_fn()}
                    eps = {h: e for h, e in eps.items() if h in live}
                self._endpoints = eps
                self._endpoints_at = now
            except Exception:  # noqa: BLE001 - keep the last reading
                pass
        return self._endpoints

    def in_sync_standby_versions(self) -> list[dict[str, int]] | None:
        """For every standby of the in-sync set, the versions its own checkpoint holds; None when one of
        them has not said yet (then nothing may be deleted by it)."""
        with self._lock:
            members = list(self._in_sync)
            links = dict(self._links)
        out = []
        for h in members:
            link = links.get(h)
            if link is None or link.standby_versions is None:
                return None
            out.append(dict(link.standby_versions))
        return out

    def journal_state(self) -> dict[int, tuple[int, int]]:
        """``{term: (number of the first entry the holder still has on disk, entries that count)}``."""
        return dict(self._journal_state_fn()) if self._journal_state_fn is not None else {}

    def last_fold_ts(self) -> float:
        try:
            return float(self._last_fold_fn()) if self._last_fold_fn is not None else 0.0
        except Exception:  # noqa: BLE001
            return 0.0

    def journal_seq(self) -> int:
        with self._lock:
            return self._jseq

    def _wake(self) -> None:
        with self._lock:
            self._lock.notify_all()

    # -- lifecycle
    def start(self) -> "SlotReplicator":
        """Take the slot's mark: read it, check once more that it lets this host serve the slot from its
        own directory, and replace it by this term's first mark only if nobody wrote in between (a
        holder of the earlier term that takes this host out of the set after this point finds this
        mark and stops).  Nothing is published at this term before this returns.  Then start the links."""
        while True:
            mark, rev = read_mark(self.store, self.run_id, self.slot)
            why, inherited = gate_of_mark(mark, term=self.term, pubkey=self.pubkey)
            if why:
                raise ReplicaError(why)
            with self._lock:
                self._in_sync = list(inherited)
                self._mark_seq += 1
                seq = self._mark_seq
            raw = sign_mark(host_seed=self.seed, run_id=self.run_id, slot=self.slot, term=self.term,
                            in_sync=inherited, entries=int(self._entries_fn()), seq=seq)
            if write_mark(self.store, run_id=self.run_id, slot=self.slot, raw=raw, expect_revision=rev):
                with self._lock:
                    self._mark_written = list(inherited)
                    self.stats["marks_written"] += 1
                break
        self._thread.start()
        return self

    def stop(self) -> None:
        self.stopped.set()
        with self._lock:
            links = list(self._links.values())
            self._lock.notify_all()
        for link in links:
            link.stop.set()
            with link.cv:
                if link.ch is not None:
                    link.ch.close()
                link.cv.notify_all()

    # -- the mark
    def _write_mark(self, *, sync: bool) -> bool:
        # One writer at a time, and each writes the set of that moment: a late write of an
        # earlier set can never put back a standby that was taken out.
        with self._mark_mutex:
            return self._write_mark_locked(sync=sync)

    def _write_mark_locked(self, *, sync: bool) -> bool:
        while True:
            with self._lock:
                members = list(self._in_sync)
                self._mark_seq += 1
                seq = self._mark_seq
            raw = sign_mark(host_seed=self.seed, run_id=self.run_id, slot=self.slot, term=self.term, in_sync=members,
                            entries=int(self._entries_fn()), seq=seq)
            try:
                cur, rev = read_mark(self.store, self.run_id, self.slot)
                if cur is None or int(cur["term"]) != self.term or bytes(cur["holder"]) != self.pubkey:
                    # Only this holder's own mark is ever replaced here: any other means the slot moved.
                    self.deposed = (f"slot {self.slot}: the stored mark is no longer this holder's "
                                    f"(term {None if cur is None else cur['term']}, this holder is at term {self.term})")
                    raise ReplicaError(self.deposed)
                if write_mark(self.store, run_id=self.run_id, slot=self.slot, raw=raw, expect_revision=rev):
                    with self._lock:
                        self._mark_written = members
                        self.stats["marks_written"] += 1
                    return True
                continue
            except ReplicaError:
                if self.deposed:
                    raise
                self.stats["mark_failures"] += 1
            except Exception:  # noqa: BLE001 - the control store did not answer
                self.stats["mark_failures"] += 1
            if not sync or self.stopped.is_set():
                return False
            time.sleep(0.5)

    def _manage(self) -> None:
        last_mark = 0.0
        while not self.stopped.is_set():
            try:
                eps = self.endpoints()
                with self._lock:
                    current = [h for h in self._links if h in eps]
                    for h in list(self._links):
                        if h not in eps and not self._links[h].streaming:
                            self._links.pop(h).stop.set()
                    want = current[:self.policy.standbys]
                    # first the hosts already in the set (inherited from the previous holder's mark), then by order
                    for h in [m for m in self._in_sync if m in eps] + standby_order(self.slot, self.pubkey, list(eps)):
                        if len(want) >= self.policy.standbys:
                            break
                        if h not in want:
                            want.append(h)
                    for h in want:
                        if h not in self._links:
                            link = self._links[h] = _Link(self, h)
                            link.thread.start()
                    # A standby joins the in-sync set once it has the whole directory and nothing is unacknowledged.
                    for h, link in self._links.items():
                        if h not in self._in_sync and link.streaming and link.caught_up and link.acked_seq >= self._jseq:
                            self._in_sync.append(h)
                            self._mark_dirty = True
                    dirty = self._mark_dirty or self._mark_written != self._in_sync
                if dirty and time.monotonic() - last_mark >= 0.2:
                    with self._lock:
                        self._mark_dirty = False
                    self._write_mark(sync=False)
                    last_mark = time.monotonic()
            except ReplicaError:
                if self.deposed:
                    return
            except Exception:  # noqa: BLE001
                pass
            with self._lock:
                self._lock.wait(0.5)

    # -- called by the slot worker
    def journal_record(self, name: str, offset: int, raw: bytes) -> None:
        """A record the worker has just written to its own journal and synced."""
        with self._lock:
            self._jseq += 1
            seq = self._jseq
            links = list(self._links.values())
        for link in links:
            link.offer(seq, str(name), int(offset), bytes(raw))

    def checkpoint_changed(self) -> None:
        with self._lock:
            links = list(self._links.values())
        for link in links:
            link.note_checkpoint()

    def wait_durable(self) -> dict[str, Any]:
        """Before a publication: every standby of the in-sync set has every journal record, or is
        taken out of the set in the stored mark first."""
        if self.deposed:
            raise ReplicaError(self.deposed)
        t0 = time.monotonic()
        deadline = t0 + float(self.policy.ack_s)
        out: list[bytes] = []
        with self._lock:
            target = self._jseq
            while True:
                behind = []
                waiting = False
                for h in self._in_sync:
                    link = self._links.get(h)
                    if link is not None and link.streaming and link.caught_up and link.acked_seq >= target:
                        continue
                    behind.append(h)
                    if link is not None and link.streaming:
                        waiting = True
                if not behind:
                    break
                if not waiting or time.monotonic() >= deadline or self.stopped.is_set():
                    out = behind
                    break
                self._lock.wait(min(0.05, max(0.001, deadline - time.monotonic())))
            if out:
                self._in_sync = [h for h in self._in_sync if h not in out]
                self.stats["taken_out_of_sync"] += len(out)
            acked_by = len(self._in_sync)
        if out or self._mark_written is None or any(h not in self._in_sync for h in (self._mark_written or [])):
            self._write_mark(sync=True)
        ms = (time.monotonic() - t0) * 1000.0
        self.stats["waits"] += 1
        self.stats["wait_ms_total"] += ms
        self.stats["wait_ms_max"] = max(self.stats["wait_ms_max"], ms)
        if not acked_by:
            self.stats["published_with_no_standby"] += 1
        return {"ms": round(ms, 2), "standbys": acked_by, "taken_out": len(out)}

    # -- what a standby's checkpoint should be
    def target_manifest(self, link: _Link) -> tuple[bytes, dict[str, Any]] | None:
        """The manifest a standby is brought to: the holder's newest, or (``ckpt_every`` above 1) one
        that keeps the standby's file of an expert until the holder's is that many versions ahead."""
        from nacl.signing import SigningKey

        from mesh.runtime.expert_owner_host import CHECKPOINT_DOMAIN

        best = None
        for p in (self.slot_dir / "checkpoint").glob("manifest.t*.cbor"):
            try:
                raw_file = p.read_bytes()
                obj = cbor.decode(raw_file)
                body = cbor.decode(bytes(obj["body"]))
                if int(body["term"]) <= self.term and (best is None or (int(body["term"]), int(body["seq"])) > best[2]):
                    best = (raw_file, body, (int(body["term"]), int(body["seq"])))
            except Exception:  # noqa: BLE001
                continue
        if best is None:
            return None
        raw, body, _key = best
        every = int(self.policy.ckpt_every)
        if every <= 1 or int(body["term"]) != self.term or self._coverage_fn is None or not link.rows:
            return raw, body
        rows = {}
        changed = False
        for wk, row in (body.get("experts") or {}).items():
            old = link.rows.get(wk)
            if (old is not None and 0 < int(row["version"]) - int(old["version"]) < every
                    and link.have.get("checkpoint/" + str(old["file"])) == int(old["bytes"])):
                rows[wk] = old
                changed = True
            else:
                rows[wk] = row
        if not changed:
            return raw, body
        cov = self._coverage_fn({wk: int(r["version"]) for wk, r in rows.items()})
        body2 = dict(body, experts=rows, coverage={str(int(t)): int(n) for t, n in sorted(cov.items())})
        raw_body = cbor.encode(body2)
        sig = SigningKey(self.seed).sign(CHECKPOINT_DOMAIN + raw_body).signature
        return cbor.encode({"body": raw_body, "sig": bytes(sig)}), body2

    def status(self) -> dict[str, Any]:
        with self._lock:
            links = dict(self._links)
            doc = {"standbys_sealed": self.policy.standbys, "ack_s": self.policy.ack_s, "ckpt_every": self.policy.ckpt_every,
                   "in_sync": [h.hex() for h in self._in_sync], "journal_records": self._jseq, **self.stats}
        doc["links"] = {
            h.hex(): dict(link.stats, streaming=link.streaming, caught_up=link.caught_up, acked=link.acked_seq,
                          wire_bytes=link.stats["wire_bytes"] + (link.ch.bytes_out if link.ch is not None else 0))
            for h, link in links.items()
        }
        return doc


# ------------------------------------------------------- the successor's gate

def successor_gate(store: Any, *, run_id: str, slot: int, term: int, pubkey: bytes) -> tuple[str, list[bytes]]:
    """May this host build ``slot`` at ``term`` from its own state directory?  (Asked before the
    slot is built; asked again, against the same record, when the worker takes the mark.)"""
    mark, _rev = read_mark(store, run_id, slot)
    return gate_of_mark(mark, term=term, pubkey=pubkey)
