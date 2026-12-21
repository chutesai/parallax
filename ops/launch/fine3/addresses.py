"""Address text of the launcher: the textual multiaddr of a relay, and the class of an address in a command."""
from __future__ import annotations

import ipaddress
import re

_B58 = "123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz"
_IPV4 = re.compile(r"\d{1,3}(?:\.\d{1,3}){3}")


def _b58(data: bytes) -> str:
    number = int.from_bytes(data, "big")
    chars = []
    while number:
        number, rem = divmod(number, 58)
        chars.append(_B58[rem])
    pad = 0
    for byte in data:
        if byte == 0:
            pad += 1
        else:
            break
    return ("1" * pad) + "".join(reversed(chars))


def textual_multiaddr(ip: str, port: int, peer: bytes) -> str:
    return f"/ip4/{ip}/tcp/{port}/p2p/{_b58(peer)}"


def lab_address_class(text: str) -> str | None:
    """Classify an IPv4 embedded in lab command text.

    ``wildcard`` is an unspecified address. ``global`` is a publicly routable
    address. Neither is authorized by this classification.
    """
    if not isinstance(text, str):
        return None
    if text in {"::", "::/0", "*"}:
        return "wildcard"
    for match in _IPV4.finditer(text):
        try:
            parsed = ipaddress.ip_address(match.group(0))
        except ValueError:
            continue
        if parsed.is_unspecified:
            return "wildcard"
        if parsed.is_global:
            return "global"
    return None
