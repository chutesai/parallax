"""THE release manifest digest: one function, imported by every lane.

A release manifest (RELEASE_LAYOUT.md section 3) is hashed and signed in ONE canonical form:

    canonical bytes = UTF-8 JSON, object keys sorted ascending by code point, separators "," and ":",
                      no other whitespace, non-ASCII characters written as themselves (not escaped),
                      integers only (no floats), and EXACTLY ONE trailing newline byte (0x0A).
    manifest digest = SHA-256(canonical bytes of the manifest WITHOUT its "created_utc" key)
    signed message  = b"mesh-release/1\n" || the 32 raw digest bytes

The trailing newline is part of the hashed bytes. A digest computed without it names nothing: every
verifier refuses it, because the release keys never signed it.

Who must agree with this file:
  - Python code in the tree imports it (release tooling, attestation, the protection loader's Python
    fallback, the Mac package builder, the Spark image's golden tool).
  - Code that cannot import it (the C protection library, the frozen stand-alone release verifier, the
    programs inside the Spark image, the Mac guard) carries its own implementation and is held to the
    committed vectors in ``manifest_digest_vectors.json`` by ``tests/trust/test_seam_manifest_digest.py``.
"""
from __future__ import annotations

import hashlib
import json
from typing import Any, Mapping

DOMAIN_RELEASE = b"mesh-release/1\n"           # k of n release keys sign DOMAIN_RELEASE || manifest digest
# There is NO second signing prefix for platform identity files (the Spark image's golden measurements, the
# Mac application's code identity): they count because the signed release manifest lists their SHA-256.
DIGEST_EXCLUDED_KEYS = ("created_utc",)        # informational, not reproducible, never hashed


class ManifestEncodingError(ValueError):
    pass


def _check(obj: Any) -> None:
    if isinstance(obj, bool) or obj is None or isinstance(obj, (int, str)):
        return
    if isinstance(obj, float):
        raise ManifestEncodingError("floats are not allowed in a canonical manifest")
    if isinstance(obj, Mapping):
        for k, v in obj.items():
            if not isinstance(k, str):
                raise ManifestEncodingError("manifest object keys must be strings")
            _check(v)
        return
    if isinstance(obj, (list, tuple)):
        for v in obj:
            _check(v)
        return
    raise ManifestEncodingError(f"type {type(obj).__name__} is not allowed in a canonical manifest")


def canonical_bytes(obj: Any) -> bytes:
    """The canonical bytes of a JSON value: what is hashed and signed. Ends with exactly one newline."""
    _check(obj)
    return (json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False) + "\n").encode("utf-8")


def digest_payload(manifest: Mapping[str, Any]) -> dict:
    """The manifest as it is hashed: without the informational keys."""
    if not isinstance(manifest, Mapping):
        raise ManifestEncodingError("a release manifest is a JSON object")
    return {k: v for k, v in manifest.items() if k not in DIGEST_EXCLUDED_KEYS}


def manifest_digest(manifest: Mapping[str, Any]) -> bytes:
    """The 32-byte release manifest digest."""
    return hashlib.sha256(canonical_bytes(digest_payload(manifest))).digest()


def manifest_digest_hex(manifest: Mapping[str, Any]) -> str:
    return manifest_digest(manifest).hex()


def manifest_digest_of_bytes(manifest_json: bytes) -> bytes:
    """The digest of a manifest held as bytes, in any key order or spacing (it is re-serialised)."""
    return manifest_digest(json.loads(bytes(manifest_json).decode("utf-8")))


def release_signing_message(digest: bytes) -> bytes:
    digest = bytes(digest)
    if len(digest) != 32:
        raise ManifestEncodingError("a manifest digest is 32 bytes")
    return DOMAIN_RELEASE + digest
