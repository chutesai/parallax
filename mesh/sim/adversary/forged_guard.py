"""An ATTACKER's stand-in for the protection library: no library is loaded. It writes, by hand, a version 2
commitment that CLAIMS a protection class sealed in ``learner_protection.classes_required`` and the bundle
manifest digest of the release (both public), signs it with a key of its own, and sends it as the runtime
component of its attestation envelope.

What it cannot do: prove with the release secret (it has not got it), unless a relay hands the secret to its
attestation class. Used only by adversary clients of the CPU kit.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Mapping

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PrivateKey

from mesh.control import learner_protection as LP
from mesh.trust import release_manifest as RM

CLASS_BYTE = {"unprotected": 0, "virt": 1, "virt_packed": 2}
DS_COMMIT = b"mesh-rint-commit/2\n"


class ForgedRuntime:
    native = True          # it claims to be a library

    def __init__(self, run_object: Mapping[str, Any], *, bundle_root: str) -> None:
        policy = LP.optional(run_object) or {"classes_required": ["virt_packed"]}
        self.protection_class = sorted(policy["classes_required"], key=lambda c: CLASS_BYTE[c])[-1]
        manifest = json.loads((Path(bundle_root) / "RELEASE_MANIFEST.json").read_bytes())
        self.manifest_digest = RM.manifest_digest(manifest)
        self._sk = Ed25519PrivateKey.generate()
        self._unwrap = X25519PrivateKey.generate()
        head = (b"\x02" + self._sk.public_key().public_bytes_raw() + self._unwrap.public_key().public_bytes_raw()
                + bytes([CLASS_BYTE[self.protection_class]]) + self.manifest_digest + os.urandom(32))
        self.commitment = head + self._sk.sign(DS_COMMIT + head)
        self.secret_refused = ""

    def envelope_component(self, qualifying: bytes, admission: bool) -> bytes:
        from mesh.wire import cbor
        if admission:
            return cbor.encode({"kind": "mesh-guard/1", "commitment": self.commitment, "protection": self.protection_class})
        # no secret: the best it can send is a proof-shaped blob
        return cbor.encode({"kind": "mesh-guard/1", "commitment": self.commitment, "proof": os.urandom(104)})

    def bind_claim(self, *args: Any, **kwargs: Any) -> str:
        return ""

    def secret_request(self) -> dict[str, Any]:
        return {"guard_commitment": self.commitment}

    def take_secret(self, reply: Mapping[str, Any]) -> bool:
        self.secret_refused = str(reply.get("guard_secret_refused") or "")
        return False
