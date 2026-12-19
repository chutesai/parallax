"""B2.1/B2.5 durable node identity. A failed persistence step never starts Join."""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import fcntl
import os
from pathlib import Path
import stat
import tempfile

from nacl.signing import SigningKey
from mesh.wire import cbor, ids

FIXTURE_PUBKEY = bytes.fromhex('d75a980182b10ab7d54bfed3c964073a0ee172f3daa62325af021a68f707511a')
UINT64_MAX = (1 << 64) - 1
# libp2p PrivateKey protobuf: field 1 (KeyType=Ed25519), field 2 (64 bytes).
_ED25519_KEY_HEADER = b'\x08\x01\x12\x40'


def _encode_node_key(seed: bytes) -> bytes:
    return _ED25519_KEY_HEADER + seed + bytes(SigningKey(seed).verify_key)


def _decode_node_key(encoded: bytes) -> bytes:
    # [DECISION] Accept only the exact 68-byte encoding emitted by libp2p's
    # encoder; alternate protobuf layouts/unknown fields fail closed.
    if len(encoded) != 68 or not encoded.startswith(_ED25519_KEY_HEADER):
        raise SeqStateLost('SEQ_STATE_LOST: unreadable node key')
    seed = encoded[4:36]
    if encoded[36:] != bytes(SigningKey(seed).verify_key):
        raise SeqStateLost('SEQ_STATE_LOST: unreadable node key')
    return seed


class SeqStateLost(RuntimeError):
    """Supervisor exit reason SEQ_STATE_LOST; never reset existing identity state."""


def guard_fixture_key(pubkey: bytes, role: str, *, testing: bool = False) -> None:
    """B1.8.2: callers provisioning privileged keys MUST call this guard."""
    if len(pubkey) != 32:
        raise ValueError('Ed25519 public key must be 32 bytes')
    if role in {'root', 'operator', 'control-service'} and ids.kid(pubkey) == ids.kid(FIXTURE_PUBKEY) and not testing:
        raise ValueError('RFC 8032 TEST 1 key is forbidden for privileged roles')


def _atomic_write(path: Path, data: bytes) -> None:
    fd, temp = tempfile.mkstemp(prefix=f'.{path.name}.', dir=path.parent)
    try:
        with os.fdopen(fd, 'wb') as f:
            os.fchmod(f.fileno(), 0o600)
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(temp, path)
        directory = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        if os.path.exists(temp):
            os.unlink(temp)


@contextmanager
def _locked(volume: Path):
    fd = os.open(volume/'.identity.lock', os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        os.close(fd)


def _prepare_volume(volume: str | Path) -> Path:
    volume = Path(volume)
    volume.mkdir(parents=True, exist_ok=True, mode=0o700)
    os.chmod(volume, 0o700)
    if volume.stat().st_mode & 0o077:
        raise PermissionError('identity directory must be private (0700)')
    return volume


def _state(volume: Path, peer: bytes) -> tuple[int, int]:
    try:
        seq = cbor.decode((volume/'node.seq').read_bytes())
        raw = (volume/'launch_generation').read_bytes()
        generation = int(raw)
        if raw != str(generation).encode() or seq.keys() != {'peer_id', 'last_seq'} or seq['peer_id'] != peer:
            raise ValueError('corrupt identity state')
        last_seq = seq['last_seq']
        if type(last_seq) is not int or not 0 <= last_seq <= UINT64_MAX or not 0 <= generation <= UINT64_MAX:
            raise ValueError('counter outside uint64')
        # C-RC2-23: zero sequence remains valid after starts without publication.
        # [DECISION] A never-started generation can only have sequence zero.
        if generation == 0 and last_seq != 0:
            raise ValueError('sequence advanced before first start')
        return last_seq, generation
    except (OSError, ValueError, AttributeError, KeyError):
        raise SeqStateLost('SEQ_STATE_LOST') from None


def _join_state(volume: Path, peer: bytes) -> dict[str, int]:
    try:
        state = cbor.decode((volume/'join.seq').read_bytes())
        if state.keys() != {'peer_id', 'sequences'} or state['peer_id'] != peer:
            raise ValueError('Join sequence identity mismatch')
        sequences = state['sequences']
        if not isinstance(sequences, dict) or any(
            not ids.is_hex32(k) or type(v) is not int or not 1 <= v <= UINT64_MAX
            for k, v in sequences.items()
        ):
            raise ValueError('corrupt Join sequence state')
        return sequences
    except (OSError, ValueError, AttributeError, KeyError):
        raise SeqStateLost('SEQ_STATE_LOST: Join sequence state') from None


# Sealed relay_tier_policy.pure_memo (mesh/control/relay_memo.py) sets this in a relay process. False (the
# default, and whenever the key is not sealed): the public key is derived from the seed on every read.
_PUBKEY_MEMO = False


@dataclass
class NodeIdentity:
    volume: Path
    seed: bytes
    launch_generation: int
    launch_nonce: bytes
    last_seq: int

    @property
    def node_pubkey(self) -> bytes:
        if _PUBKEY_MEMO:
            # sealed relay_tier_policy.pure_memo: the public key of this seed, derived once per seed
            held = self.__dict__.get("_pubkey_of_seed")
            if held is None or held[0] != self.seed:
                held = self.__dict__["_pubkey_of_seed"] = (bytes(self.seed), bytes(SigningKey(self.seed).verify_key))
            return held[1]
        return bytes(SigningKey(self.seed).verify_key)

    @property
    def peer_id(self) -> bytes:
        return ids.peer_id(self.node_pubkey)

    @property
    def participant_id(self) -> str:
        return ids.participant_id(self.node_pubkey)

    @property
    def kid(self) -> bytes:
        return ids.kid(self.node_pubkey)

    @classmethod
    def start(cls, volume: str | Path) -> NodeIdentity:
        volume = _prepare_volume(volume)
        with _locked(volume):
            key = volume/'node.key'
            if key.exists() or key.is_symlink():
                # Nonblocking open lets the regular-file check reject FIFOs.
                fd = os.open(key, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
                try:
                    info = os.fstat(fd)
                    if (not stat.S_ISREG(info.st_mode)
                            or stat.S_IMODE(info.st_mode) != 0o600
                            or info.st_uid != os.getuid()):
                        raise PermissionError('node.key must be an owned private regular file (0600)')
                    seed = _decode_node_key(os.read(fd, 69))
                finally:
                    os.close(fd)
                peer = ids.peer_id(bytes(SigningKey(seed).verify_key))
                seq, previous = _state(volume, peer)
                sequences = _join_state(volume, peer)
                # [DECISION] Offline state cannot already have reserved a Join.
                if previous == 0 and sequences:
                    raise SeqStateLost('SEQ_STATE_LOST: Join before first start')
                if previous == UINT64_MAX:
                    raise SeqStateLost('launch_generation exhausted')
                generation = previous + 1
                _atomic_write(volume/'launch_generation', str(generation).encode())
            else:
                # Orphaned state must not be silently replaced with another identity.
                if any((volume/name).exists() or (volume/name).is_symlink()
                       for name in ('node.seq', 'launch_generation', 'join.seq')):
                    raise SeqStateLost('SEQ_STATE_LOST: node.key missing')
                seed = bytes(SigningKey.generate())
                _atomic_write(key, _encode_node_key(seed))
                seq = generation = 1
                _atomic_write(volume/'node.seq', cbor.encode({'peer_id': ids.peer_id(bytes(SigningKey(seed).verify_key)), 'last_seq': seq}))
                _atomic_write(volume/'launch_generation', b'1')
                _atomic_write(volume/'join.seq', cbor.encode({'peer_id': ids.peer_id(bytes(SigningKey(seed).verify_key)), 'sequences': {}}))
        return cls(volume, seed, generation, os.urandom(16), seq)

    def next_peer_sequence(self) -> int:
        with _locked(self.volume):
            seq, generation = _state(self.volume, self.peer_id)
            if generation != self.launch_generation or seq == UINT64_MAX:
                raise SeqStateLost('identity superseded or sequence exhausted')
            seq += 1
            _atomic_write(self.volume/'node.seq', cbor.encode({'peer_id': self.peer_id, 'last_seq': seq}))
            self.last_seq = seq
            return seq

    def join_sequence_floor(self, run_genesis_id: str) -> int:
        with _locked(self.volume):
            _, generation = _state(self.volume, self.peer_id)
            if generation != self.launch_generation:
                raise SeqStateLost('identity superseded')
            return _join_state(self.volume, self.peer_id).get(run_genesis_id, 0)

    def reserve_join_sequence(self, run_genesis_id: str, sequence: int | None = None) -> int:
        """B3.5.3: reserve before returning signed bytes; crash gaps are allowed."""
        if not ids.is_hex32(run_genesis_id):
            raise ValueError('invalid run genesis id')
        with _locked(self.volume):
            _, generation = _state(self.volume, self.peer_id)
            if generation != self.launch_generation:
                raise SeqStateLost('identity superseded')
            sequences = _join_state(self.volume, self.peer_id)
            floor = sequences.get(run_genesis_id, 0)
            sequence = floor+1 if sequence is None else sequence
            if type(sequence) is not int or not floor < sequence <= UINT64_MAX:
                raise SeqStateLost('Join sequence reused or exhausted')
            sequences[run_genesis_id] = sequence
            _atomic_write(self.volume/'join.seq', cbor.encode({'peer_id': self.peer_id, 'sequences': sequences}))
            return sequence
