"""node.key in the form pxp2p reads (libp2p protobuf Ed25519 keypair).

Layout, rust-libp2p 0.56 ``Keypair::to_protobuf_encoding`` for Ed25519:
``08 01 12 40 || seed(32) || public(32)``. The 64-byte body is
``ed25519_dalek`` ``to_keypair_bytes`` (seed concatenated with the public
key). PeerId bytes are ``mesh.wire.ids.peer_id(public_key)`` and nothing else.
Package B's ``NodeIdentity`` writes this same encoding (C-RC2-20).

[DECISION] Mode must be exactly 0600, not merely "no group or other bits".
The owner uid must equal this process. A symlink is refused (O_NOFOLLOW).
Creation is serialized, then the finished temp file is fsynced, the target
name is rechecked absent, and the temp file is renamed into place before
the directory is fsynced. POSIX ``rename(2)`` replaces an existing file, so
the publish call is ``renamex_np(RENAME_EXCL)`` on macOS and
``renameat2(RENAME_NOREPLACE)`` on Linux. A name that appears after the
recheck, including one written by pxp2p (which does not take this lock), is
left in place. A mismatch is CONFIG, not SEQ_STATE_LOST.
"""

from __future__ import annotations

import fcntl
import os
import stat
import threading
from dataclasses import dataclass
from pathlib import Path

from nacl.signing import SigningKey

from mesh.atomic_fs import rename_exclusive
from mesh.node_supervisor.status_codes import ConfigError
from mesh.wire.ids import peer_id

_PREFIX = b"\x08\x01\x12\x40"
_BODY = 64
_WIRE = len(_PREFIX) + _BODY
_MODE = 0o600
# [DECISION] flock(2) on macOS does not exclude other threads of this process,
# so creation also takes a process-local lock keyed by the volume path.
_VOLUME_GUARD = threading.Lock()
_VOLUME_LOCKS: dict[str, threading.Lock] = {}


@dataclass(frozen=True)
class NodeKeyMaterial:
    path: Path
    public_key: bytes
    peer_id: bytes
    seed: bytes

    def __repr__(self) -> str:
        return (
            f"NodeKeyMaterial(path={self.path!r}, public_key={self.public_key.hex()}, "
            f"peer_id={self.peer_id.hex()})"
        )


def encode_libp2p_private(seed: bytes) -> bytes:
    """Protobuf PrivateKey that ``Keypair::from_protobuf_encoding`` accepts."""
    raw = bytes(seed)
    if len(raw) != 32:
        raise ConfigError("Ed25519 seed must be 32 bytes")
    public = bytes(SigningKey(raw).verify_key)
    return _PREFIX + raw + public


def decode_libp2p_private(blob: bytes) -> tuple[bytes, bytes]:
    """Return ``(seed, public_key)``. Reject every other shape, including a raw seed."""
    data = bytes(blob)
    if len(data) != _WIRE or not data.startswith(_PREFIX):
        raise ConfigError("node.key is not a libp2p Ed25519 protobuf keypair")
    body = data[len(_PREFIX):]
    seed, public = body[:32], body[32:]
    if bytes(SigningKey(seed).verify_key) != public:
        raise ConfigError("node.key public half does not match the seed")
    return seed, public


def _thread_lock(volume: Path) -> threading.Lock:
    key = os.path.realpath(volume)
    with _VOLUME_GUARD:
        lock = _VOLUME_LOCKS.get(key)
        if lock is None:
            lock = threading.Lock()
            _VOLUME_LOCKS[key] = lock
        return lock


def _open_creation_lock(volume: Path) -> int:
    """Same exclusive lock file package B's ``NodeIdentity.start`` takes.

    [DECISION] Sharing ``volume/.identity.lock`` keeps B's rename and this
    rename from replacing each other's ``node.key``. A symlink lock is CONFIG.
    """
    path = volume / ".identity.lock"
    try:
        fd = os.open(path, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, _MODE)
    except OSError as exc:
        raise ConfigError("cannot serialize node.key creation") from exc
    try:
        os.fchmod(fd, _MODE)
    except OSError as exc:
        os.close(fd)
        raise ConfigError("cannot serialize node.key creation") from exc
    return fd


def _name_occupied(path: Path) -> bool:
    try:
        os.lstat(path)
    except FileNotFoundError:
        return False
    return True


def _rename_exclusive(src: Path, dst: Path) -> None:
    try:
        rename_exclusive(src, dst)
    except FileExistsError as exc:
        raise ConfigError("node.key already exists") from exc
    except NotImplementedError as exc:
        raise ConfigError("node.key publish cannot refuse an existing name") from exc


def create_node_key(volume: Path, seed: bytes | None = None) -> NodeKeyMaterial:
    """Create ``volume/node.key`` exactly once. Refuse to replace an existing key.

    C-RC2-20: temp file, fsync, rename, directory fsync. The target name is
    rechecked absent under the creation lock immediately before the rename.
    """
    volume = Path(volume)
    with _thread_lock(volume):
        lock_fd = _open_creation_lock(volume)
        try:
            fcntl.flock(lock_fd, fcntl.LOCK_EX)
            return _create_locked(volume, seed)
        finally:
            os.close(lock_fd)


def _create_locked(volume: Path, seed: bytes | None) -> NodeKeyMaterial:
    target = volume / "node.key"
    if _name_occupied(target):
        raise ConfigError("node.key already exists")
    raw = bytes(SigningKey.generate()) if seed is None else bytes(seed)
    blob = encode_libp2p_private(raw)
    tmp_name = volume / f".node.key.{os.getpid()}.{os.urandom(4).hex()}.tmp"
    fd = os.open(tmp_name, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, _MODE)
    try:
        os.fchmod(fd, _MODE)
        written = os.write(fd, blob)
        if written != len(blob):
            raise ConfigError("short write creating node.key")
        os.fsync(fd)
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or stat.S_IMODE(info.st_mode) != _MODE:
            raise ConfigError("node.key temp file mode is not 0600")
        if info.st_uid != os.getuid():
            raise ConfigError("node.key temp file owner does not match this process")
    except Exception:
        os.close(fd)
        tmp_name.unlink(missing_ok=True)
        raise
    os.close(fd)
    try:
        if _name_occupied(target):
            raise ConfigError("node.key already exists")
        _rename_exclusive(tmp_name, target)
        _fsync_dir(volume)
    except Exception:
        tmp_name.unlink(missing_ok=True)
        raise
    return open_node_key(volume)


def open_node_key(volume: Path) -> NodeKeyMaterial:
    """Reopen node.key only when it is a regular 0600 file owned by this uid."""
    path = Path(volume) / "node.key"
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    except OSError as exc:
        raise ConfigError("node.key is missing or is not a regular file") from exc
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or stat.S_IMODE(info.st_mode) != _MODE:
            raise ConfigError("node.key mode is not 0600")
        if info.st_uid != os.getuid():
            raise ConfigError("node.key owner does not match this process")
        blob = os.read(fd, _WIRE + 1)
    finally:
        os.close(fd)
    seed, public = decode_libp2p_private(blob)
    derived = peer_id(public)
    return NodeKeyMaterial(path=path, public_key=public, peer_id=derived, seed=seed)


def require_matching_identity(volume: Path, identity: object) -> NodeKeyMaterial:
    """Every identity must match this protobuf file (C-RC2-20).

    ``node_pubkey`` is the field package B uses. The file must be the libp2p
    Ed25519 keypair, mode 0600, owned by this process, and not a symlink.
    """
    material = open_node_key(volume)
    public = getattr(identity, "node_pubkey", None)
    claimed = getattr(identity, "peer_id", None)
    if not isinstance(public, (bytes, bytearray)) or bytes(public) != material.public_key:
        raise ConfigError("identity public key does not match node.key")
    if not isinstance(claimed, (bytes, bytearray)) or bytes(claimed) != material.peer_id:
        raise ConfigError("identity PeerId does not match node.key")
    return material


def _fsync_dir(directory: Path) -> None:
    fd = os.open(directory, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)
