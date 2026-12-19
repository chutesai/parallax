"""Signed nginx blob URLs for the Expert Version Log data plane (Stage C).

The relay advertises ``MESH_EVL_BLOB_BASE_URL`` (``http://<public ip>:9602``)
and signs every served item with nginx's ``secure_link_md5`` semantics,
byte for byte::

    location /evl/blobs/ {
        secure_link      $arg_md5,$arg_expires;
        secure_link_md5  "$secure_link_expires$uri$evl_secret";
        ...
    }

``uri`` is ``/evl/blobs/<64-hex>`` (the content id WITHOUT its ``b2:``
prefix), ``expires`` a unix time, and the signature
``base64url(md5(f"{expires}{uri}{secret}"))`` with ``=`` padding stripped --
the nginx docs' ``openssl md5 -binary | openssl base64 | tr +/ -_ | tr -d
=`` recipe. ``ops/a0/evl_blob_url.py`` (the deploy-side reference) computes
the same values; tests cross-check the two. Torch-free, stdlib only.
"""

from __future__ import annotations

import base64
import hashlib
import os
import re
import time

_HEX64 = re.compile(r"^(?:b2:)?([0-9a-f]{64})$")

__all__ = ["secure_link_md5", "blob_uri", "sign_blob_url", "blob_base_url"]


def secure_link_md5(expires: int, uri: str, secret: str) -> str:
    """nginx ``secure_link_md5 "$secure_link_expires$uri$secret"``."""
    digest = hashlib.md5(f"{int(expires)}{uri}{secret}".encode()).digest()
    return base64.urlsafe_b64encode(digest).decode("ascii").rstrip("=")


def blob_uri(cid: str) -> str:
    """``/evl/blobs/<64-hex>`` for ``b2:<64-hex>`` (or bare hex); '' when
    the cid is not of that shape (never build a path from an arbitrary
    string)."""
    match = _HEX64.match(str(cid or "").strip())
    return f"/evl/blobs/{match.group(1)}" if match else ""


def blob_base_url() -> str:
    return os.environ.get("MESH_EVL_BLOB_BASE_URL", "").strip().rstrip("/")


def sign_blob_url(
    base_url: str, cid: str, *, secret: str | None = None,
    ttl_s: int | None = None, now: float | None = None,
) -> str:
    """``<base><uri>?md5=<sig>&expires=<unix>`` or '' when unsignable (no
    base, no secret, malformed cid). Secret/TTL default to
    MESH_EVL_BLOB_SECRET / MESH_EVL_BLOB_URL_TTL_S (3600)."""
    if secret is None:
        secret = os.environ.get("MESH_EVL_BLOB_SECRET", "")
    uri = blob_uri(cid)
    if not base_url or not secret or not uri:
        return ""
    if ttl_s is None:
        try:
            ttl_s = int(os.environ.get("MESH_EVL_BLOB_URL_TTL_S", "3600") or 3600)
        except ValueError:
            ttl_s = 3600
    expires = int(time.time() if now is None else now) + max(1, int(ttl_s))
    sig = secure_link_md5(expires, uri, secret)
    return f"{base_url.rstrip('/')}{uri}?md5={sig}&expires={expires}"
