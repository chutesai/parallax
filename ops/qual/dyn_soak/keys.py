"""STUB — replaced by Stage 1 packages X/Y/A/B. JSON is NOT the CONTRACTS Part B encoding."""
import hashlib
import json
import time
from pathlib import Path
from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey, Ed25519PublicKey

OPERATOR_DOMAIN = 'dynsoak/operator-cert'
ROLE_DOMAIN = 'dynsoak/role-cert'
RECORD_DOMAIN = 'dynsoak/peer-record'
HEAD_DOMAIN = 'dynsoak/control-head'
TOKEN_DOMAIN = 'dynsoak/join-token'
POP_DOMAIN = 'dynsoak/join-pop'
JOIN_DOMAIN = 'dynsoak/join-cert'


class BadSignature(ValueError):
    def __init__(self, reason):
        self.reason = self.code = reason
        super().__init__(reason)


def canonical(obj) -> bytes:
    """Deterministic STUB JSON; real encoding belongs to CONTRACTS Part B."""
    return json.dumps(obj, sort_keys=True, separators=(',', ':'), ensure_ascii=False, allow_nan=False).encode()


def load_key(key):
    if isinstance(key, Ed25519PrivateKey):
        return key
    raw = Path(key).read_bytes() if isinstance(key, (str, Path)) else key
    if raw.startswith(b'-----'):
        return serialization.load_pem_private_key(raw, password=None)
    return Ed25519PrivateKey.from_private_bytes(bytes.fromhex(raw.decode().strip()) if len(raw) != 32 else raw)


def public_hex(key):
    key = load_key(key).public_key() if not isinstance(key, Ed25519PublicKey) else key
    return key.public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw).hex()


def sign(key, domain: str, body: dict) -> dict:
    key = load_key(key)
    return {'body': body, 'signer': public_hex(key), 'domain': domain,
            'sig': key.sign(domain.encode() + b'\x00' + canonical(body)).hex()}


def verify(signed, expected_domain) -> dict:
    try:
        if signed['domain'] != expected_domain:
            raise BadSignature('WRONG_DOMAIN')
        Ed25519PublicKey.from_public_bytes(bytes.fromhex(signed['signer'])).verify(
            bytes.fromhex(signed['sig']), expected_domain.encode() + b'\x00' + canonical(signed['body']))
        return signed['body']
    except BadSignature:
        raise
    except (InvalidSignature, ValueError, KeyError, TypeError) as exc:
        raise BadSignature('BAD_SIGNATURE') from exc


def verify_chain(record_signed, role_cert_signed, operator_cert_signed, root_pub, *, role, now):
    root_pub = root_pub.hex() if isinstance(root_pub, bytes) else root_pub
    operator = verify(operator_cert_signed, OPERATOR_DOMAIN)
    cert = verify(role_cert_signed, ROLE_DOMAIN)
    record = verify(record_signed, HEAD_DOMAIN if role == 'head' else RECORD_DOMAIN)
    if operator_cert_signed['signer'] != root_pub:
        raise BadSignature('WRONG_ROOT')
    if operator.get('role') != 'operator':
        raise BadSignature('WRONG_OPERATOR_ROLE')
    if role_cert_signed['signer'] != operator.get('subject'):
        raise BadSignature('WRONG_ISSUER')
    if cert.get('run_id') != operator.get('run_id'):
        raise BadSignature('WRONG_RUN')
    if role == 'head' and record.get('lineage') != cert.get('run_id'):
        raise BadSignature('WRONG_RUN')
    if record_signed['signer'] != cert.get('subject'):
        raise BadSignature('WRONG_SUBJECT')
    if cert.get('role') != role:
        raise BadSignature('WRONG_ROLE')
    if any(item.get('expiry', 0) <= now for item in (operator, cert, record)):
        raise BadSignature('EXPIRED')
    if 'peer_id' in record and record['peer_id'] != cert['subject']:
        raise BadSignature('WRONG_PEER_ID')
    if 'roles' in record and role not in record['roles']:
        raise BadSignature('WRONG_ROLE')
    return record


def generate_keyset(out_dir, *, relays: int, trainers: int, operators: int = 1,
                    run_id='dynsoak', seed: int | None = None):
    if operators < 1:
        raise ValueError('at least one operator required')
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths = {}
    def make(name):
        key = (Ed25519PrivateKey.generate() if seed is None else
               Ed25519PrivateKey.from_private_bytes(hashlib.sha256(f'{seed}:{run_id}:{name}'.encode()).digest()))
        path = out / (name + '.key')
        path.write_bytes(key.private_bytes(serialization.Encoding.Raw, serialization.PrivateFormat.Raw,
                                          serialization.NoEncryption()))
        path.chmod(0o600)
        paths[name + '.key'] = str(path)
        return key
    def write(name, value):
        path = out / name
        path.write_bytes(canonical(value))
        paths[name] = str(path)
    root = make('root')
    (out / 'root.pub').write_text(public_hex(root))
    paths['root.pub'] = str(out / 'root.pub')
    # Fixed validity in seeded fixtures makes the entire output reproducible.
    expiry = 4102444800 if seed is not None else int(time.time()) + 86400
    ops = []
    for i in range(operators):
        key = make(f'operator{i}')
        ops.append(key)
        write(f'operator{i}.cert', sign(root, OPERATOR_DOMAIN,
              {'subject': public_hex(key), 'role': 'operator', 'expiry': expiry, 'run_id': run_id}))
    for i in range(relays):
        key = make(f'relay{i}')
        write(f'relay{i}.cert', sign(ops[i % operators], ROLE_DOMAIN,
              {'subject': public_hex(key), 'role': 'relay', 'expiry': expiry, 'run_id': run_id}))
    head = make('head')
    write('head.cert', sign(ops[0], ROLE_DOMAIN,
          {'subject': public_hex(head), 'role': 'head', 'expiry': expiry, 'run_id': run_id}))
    for i in range(trainers):
        key = make(f'trainer{i}')
        write(f'token{i}.json', sign(root, TOKEN_DOMAIN, {'run_id': run_id, 'token_id': f'{run_id}-{i}',
              'node_pubkey_digest': hashlib.sha256(bytes.fromhex(public_hex(key))).hexdigest(),
              'expiry': expiry, 'capacity_class': 'stub'}))
    write('anchors.json', {'root_pub': public_hex(root), 'protocol_id': '/parallax/dynsoak/0.1', 'run_id': run_id})
    return paths
