"""B2.1.3 JoinToken credentials, sourced only from env or mounted binary files."""
from __future__ import annotations
from dataclasses import asdict, dataclass
import base64
import binascii
from pathlib import Path
import os
from typing import Mapping, TYPE_CHECKING
from mesh.wire import envelope, ids
from mesh.wire.status import DynError, DynStatus as S
from .certificates import DAY, schema, digest_check, reject
from .keys import guard_fixture_key
if TYPE_CHECKING:
    from .certificates import TrustStore

TOKEN_SCHEMA = {'v': int, 'run_id': str, 'token_id': str, 'node_pubkey_digest': bytes, 'not_before_unix_ms': int, 'expiry_unix_ms': int, 'capacity_class': str}


def _validate(b: dict):
    schema(b, TOKEN_SCHEMA)
    digest_check(b['node_pubkey_digest'], 'node_pubkey_digest')
    if not ids.is_hex32(b['run_id']) or not ids.is_hex32(b['token_id']) or not b['capacity_class']:
        reject(S.TOKEN_REJECTED, 'token identifiers/capacity')
    if not 0 < b['expiry_unix_ms']-b['not_before_unix_ms'] <= 30*DAY:
        reject(S.TOKEN_REJECTED, 'token lifetime')


@dataclass(frozen=True)
class JoinToken:
    run_id: str
    token_id: str
    node_pubkey_digest: bytes
    not_before_unix_ms: int
    expiry_unix_ms: int
    capacity_class: str

    def sign(self, seed: bytes, *, testing: bool = False) -> bytes:
        # Every allowed issuer is privileged; fixture refusal is identical for all.
        guard_fixture_key(envelope.pubkey_of_seed(seed), 'operator', testing=testing)
        b = {'v': 1, **asdict(self)}
        _validate(b)
        return envelope.sign('join-token', b, seed)


def verify_token(data: bytes, *, trust_store: TrustStore, node_pubkey: bytes, capacity_classes: set[str]):
    if trust_store.current_crl is None:
        reject(S.CERT_INVALID, 'token admission requires accepted-head CRL snapshot')
    v = envelope.verify('join-token', data, lambda k: trust_store.issuer(k, 'issue-token'), max_size=16*1024)
    _validate(v.body)
    if len(node_pubkey) != 32 or v.body['node_pubkey_digest'] != ids.sha256(node_pubkey):
        reject(S.TOKEN_REJECTED, 'node key digest mismatch (G4)')
    if v.body['run_id'] != trust_store.binding['run_id']:
        reject(S.WRONG_RUN, 'token run')
    if v.body['capacity_class'] not in capacity_classes:
        reject(S.TOKEN_REJECTED, 'capacity class is not allowed by run')
    trust_store._live(v.body, record=v.record)
    crl = trust_store.current_crl
    if crl and any(row['issuer_kid'] == v.signer_key_id and row['token_id'] == v.body['token_id'] for row in crl.body['revoked_tokens']):
        reject(S.REVOKED, 'token id listed in CRL')
    return v


def load_token(*, env: Mapping[str, str] | None = None, mounted_file: str | Path | None = None) -> bytes:
    """No positional arguments and no argv API.

    [DECISION] PARALLAX_JOIN_TOKEN is strict standard base64 of envelope bytes;
    mounted_file (or PARALLAX_JOIN_TOKEN_FILE) holds binary bytes. Ambiguous sources
    fail closed rather than silently choosing a credential.
    """
    env = os.environ if env is None else env
    inline = env.get('PARALLAX_JOIN_TOKEN')
    env_file = env.get('PARALLAX_JOIN_TOKEN_FILE')
    if mounted_file is not None and env_file is not None:
        reject(S.TOKEN_REJECTED, 'ambiguous mounted token sources')
    file = mounted_file if mounted_file is not None else env_file
    if (inline is not None) == (file is not None):
        reject(S.TOKEN_REJECTED, 'exactly one token source required')
    if inline is not None:
        if len(inline) > 4*((16*1024+2)//3):
            reject(S.SIZE_LIMIT, 'JoinToken env size')
        try:
            data = base64.b64decode(inline, validate=True)
        except (ValueError, binascii.Error):
            reject(S.TOKEN_REJECTED, 'invalid base64 token')
    else:
        try:
            with Path(file).open('rb') as f:
                data = f.read(16*1024+1)
        except OSError:
            raise DynError(S.TOKEN_REJECTED, 'mounted token unreadable') from None
    if not data or len(data) > 16*1024:
        reject(S.SIZE_LIMIT if data else S.TOKEN_REJECTED, 'JoinToken size')
    return data
