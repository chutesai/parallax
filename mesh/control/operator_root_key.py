"""The operator of a run hands the run's root public key to the processes it starts.

A trusted process (relay, trunk home, signer, validator, corpus origin, coordinator) of a run with a version 3
genesis takes the root public key from OUTSIDE the work tree: ``<work>/trust/root.pub`` is not read as a pin and
a ``--root-pub`` path inside the work tree is refused (``mesh.control.production_policy
.resolve_pinned_root_pubkey``). That check is not changed here and nothing in this module is called by a trusted
process.

This module is for the OTHER side: the process that ran the ceremony itself (the simulator, a proof driver, the
hardware driver). It made the root key, so the key is its own knowledge; it reads the public key its own
ceremony just wrote, once, and puts it into the environments of the processes it starts from then on. The
started process still receives the key from its parent, never from a file in the work tree.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import MutableMapping

ROOT_KEY_ENV = "MESH_ROOT_PUBKEY_HEX"
# where a ceremony writes the root public key, relative to the work directory, in the order tried
_CEREMONY_FILES = ("root.pub", "trust/root.pub", "keys/root.pub", "run/root.pub")


def root_key_hex_of_own_ceremony(root_pub: "bytes | bytearray | str | os.PathLike[str]") -> str:
    """The root public key of the caller's own ceremony as 64 hex characters.

    ``root_pub`` is the 32 key bytes, the file the ceremony wrote, or a directory holding it (the trust
    directory, or the work directory: ``trust/root.pub``, then ``keys/root.pub``, then ``run/root.pub``).
    Raises ``ValueError`` when there is no such file or it is not a 32 byte key: a driver must not go on to
    start processes that would all be refused."""
    if isinstance(root_pub, (bytes, bytearray)):
        raw = bytes(root_pub)
        src = "the key given"
    else:
        p = Path(root_pub)
        if p.is_dir():
            found = [p / rel for rel in _CEREMONY_FILES if (p / rel).is_file()]
            if not found:
                raise ValueError(f"no root public key of a ceremony under {p} (tried {', '.join(_CEREMONY_FILES)})")
            p = found[0]
        if not p.is_file():
            raise ValueError(f"the ceremony's root public key file {p} does not exist")
        raw = p.read_bytes()
        src = str(p)
    if len(raw) != 32:
        raise ValueError(f"{src} is not a 32 byte root public key ({len(raw)} bytes)")
    return raw.hex()


def hand_root_key_to_started_processes(
    root_pub: "bytes | bytearray | str | os.PathLike[str]", *envs: MutableMapping[str, str]
) -> str:
    """Called by the process that ran the ceremony, right after it: put the run's root public key into every
    environment in ``envs`` (the ones its processes are started with; pass ``os.environ`` as one of them when
    the driver starts processes from its own environment or reads the run object itself). Returns the hex key.

    The key set is the one of THIS ceremony; a different one inherited from the caller's shell is replaced,
    since a process started with another run's key would refuse this run."""
    hexkey = root_key_hex_of_own_ceremony(root_pub)
    for env in envs:
        env[ROOT_KEY_ENV] = hexkey
    return hexkey
