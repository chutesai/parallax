"""Ed25519 verification math with the original NaCl acceptance boundary.

The optional native path checks the strict verification equation. Its public
key constructor admits only canonical, nonidentity prime-order points; R and
S retain NaCl's canonical and small-order checks on EVERY signature. A strict
successful equation therefore also puts R in the prime-order subgroup. Every
other input or failed native equation uses the original NaCl verifier.

Reference implementations reviewed for this path:
https://github.com/pyca/pynacl/blob/1.6.2/src/libsodium/src/libsodium/crypto_sign/ed25519/ref10/open.c
https://github.com/openssl/openssl/blob/openssl-3.5.6/crypto/ec/curve25519.c#L5549
"""
from functools import lru_cache

from nacl.signing import VerifyKey

try:
    from nacl.bindings import crypto_core_ed25519_is_valid_point as _prime_point
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey as _PublicKey
except ImportError:
    _prime_point = _PublicKey = None

from ._ed25519_native import public_key_class
_PublicKey = public_key_class() or _PublicKey

_P = 2**255-19
_L = 2**252+27742317777372353535851937790883648493
_Y_MASK = 2**255-1
# The five canonical y coordinates of points of order dividing eight.
# Both x signs are excluded. Noncanonical encodings use NaCl directly.
_SMALL_Y = frozenset((0,1,_P-1,
    2707385501144840649318225287225658788936804267575313519463743609750303402022,
    55188659117513257062467267217118295137698188065244968500265048394206261417927))


def _canonical_non_small(point):
    y = int.from_bytes(point,'little') & _Y_MASK
    return y < _P and y not in _SMALL_Y


# Bounded for a 1k-learner dynamic fleet plus trusted roles and key-rotation
# headroom (~8x a 1,000-node active set). Memory is strictly capped at ~6 MiB
# worst case (~700 B per cached curve point/key handle). Unauthenticated peers
# cannot grow the cache unboundedly: steady-state RPCs look up admitted/session
# keys before verifying (per-relay admitted sessions bound the working set), and
# open-admission endpoints are rate-limited while LRU eviction stays O(1).
_PUBLIC_KEY_CACHE_MAXSIZE = 8192


@lru_cache(maxsize=_PUBLIC_KEY_CACHE_MAXSIZE)
def _native_public_key(raw):
    """Bounded public curve representation, never a signature/authority result.

    No message, signature, certificate, lease, fence or deadline enters this
    cache. Prime-order construction selects the mathematical fast domain;
    it cannot authenticate a message. Required signature checks run anew.
    """
    if _PublicKey is None or _prime_point is None:
        return None
    try:
        if not _prime_point(raw):
            return None
        return _PublicKey.from_public_bytes(raw)
    except Exception:
        # An unavailable optional implementation grants no acceptance.
        return None


# Sealed relay_tier_policy.pure_memo (mesh/control/relay_memo.py): a bounded set of the triples this
# process has verified. None (the default, and whenever the key is not sealed): no memory, the function
# below is the whole of verify.
_VERIFIED = None


def verify(public_key, message, signature):
    memo = _VERIFIED
    if (memo is None or type(public_key) is not bytes or type(message) is not bytes
            or type(signature) is not bytes):
        return _verify(public_key, message, signature)
    tag = memo.tag(public_key, message, signature)
    if memo.seen(tag):
        return None                 # this exact triple was accepted before: the same answer
    _verify(public_key, message, signature)     # raises on any refusal; a refusal is never remembered
    memo.add(tag)
    return None


def _verify(public_key, message, signature):
    from mesh.native import native_kernels_enabled
    if native_kernels_enabled(kernel="wire_auth"):
        if (type(public_key) is bytes and len(public_key) == 32
                and type(message) is bytes and type(signature) is bytes and len(signature) == 64):
            from mesh.native.wire_auth import ed25519_verify_one
            if ed25519_verify_one(public_key, message, signature):
                return
            from nacl.exceptions import BadSignatureError
            raise BadSignatureError("Signature was forged or corrupt")
        # Malformed types/lengths: raise exact NaCl input-validation error.
        VerifyKey(public_key).verify(message, signature)
        return
    if (type(public_key) is bytes and len(public_key) == 32
            and type(message) is bytes and type(signature) is bytes and len(signature) == 64
            and _canonical_non_small(public_key) and _canonical_non_small(signature[:32])
            and int.from_bytes(signature[32:],'little') < _L):
        key = _native_public_key(public_key)
        if key is not None:
            try:
                result = key.verify(signature,message)
            except Exception:
                pass
            else:
                if result is None:
                    return
    # Preserve NaCl's full behavior, including uncommon accepted key domains,
    # malformed-input errors and every failed optional verification.
    VerifyKey(public_key).verify(message,signature)
