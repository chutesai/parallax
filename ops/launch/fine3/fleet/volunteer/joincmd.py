"""The ONE command a volunteer pastes, for a Spark or a Mac (VOLUNTEER.md).

The package is fetched over plain HTTP from a distribution server and is trusted ONLY through the SHA-256
written in the command itself: whoever publishes the command vouches for the package; the server is not
trusted.  The run itself is then trusted only through the two digests the installer is given (the root
public key and the run's certificate authority), which the join client pins.
"""
from __future__ import annotations

import re

# os_name -> (name in the file, architecture, digest command)
TARGETS = {
    "linux": ("linux", "aarch64", "sha256sum -c -"),
    "spark": ("linux", "aarch64", "sha256sum -c -"),
    "mac": ("macos", "arm64", "shasum -a 256 -c -"),
    "macos": ("macos", "arm64", "shasum -a 256 -c -"),
    "linux-x86_64": ("linux", "x86_64", "sha256sum -c -"),     # tests on a CPU machine only (--allow-cpu)
}
_HEX = re.compile(r"[0-9a-f]{64}")


def package_name(os_name: str) -> str:
    osn, arch, _ = TARGETS[os_name]
    return f"mesh-learner-{osn}-{arch}.tar.gz"


def _plain(value: str, what: str) -> str:
    v = str(value).strip()
    if not v or re.search(r"[\s'\"`$;&|<>\\]", v):
        raise ValueError(f"{what} {value!r} cannot be written into a shell command")
    return v


def _mirror(value: str) -> str:
    v = _plain(value, "blob_mirror_url")
    if not v.startswith(("http://", "https://")):
        raise ValueError(f"blob_mirror_url {value!r} must be an http or https address")
    return v.rstrip("/")


def join_command(release_url: str, release_sha256: str, params_url: str, trust_root_sha256: str,
                 tls_ca_sha256: str, admission_url: str, os_name: str, blob_mirror_urls=()) -> str:
    """``blob_mirror_urls``: the operator's export blob mirrors (plain HTTP, NOT trusted: the learner checks every
    blob against its id; a mirror only saves the relays the bulk of the first download)."""
    if os_name not in TARGETS:
        raise ValueError(f"os_name must be one of {sorted(TARGETS)}")
    for what, v in (("release_sha256", release_sha256), ("trust_root_sha256", trust_root_sha256),
                    ("tls_ca_sha256", tls_ca_sha256)):
        if not _HEX.fullmatch(str(v).strip().lower()):
            raise ValueError(f"{what} must be 64 hex characters")
    rel = _plain(release_url, "release_url").rstrip("/")
    _, _, check = TARGETS[os_name]
    return (
        f"curl -fsSL {rel}/{package_name(os_name)} -o /tmp/mesh-learner.tgz"
        f" && echo \"{release_sha256.strip().lower()}  /tmp/mesh-learner.tgz\" | {check}"
        f" && mkdir -p ~/.mesh-learner/pkg && tar -xzf /tmp/mesh-learner.tgz -C ~/.mesh-learner/pkg"
        f" && sh ~/.mesh-learner/pkg/install.sh --params-url {_plain(params_url, 'params_url')}"
        f" --trust-root-sha256 {trust_root_sha256.strip().lower()} --tls-ca-sha256 {tls_ca_sha256.strip().lower()}"
        f" --admission-url {_plain(admission_url, 'admission_url')}"
        + "".join(f" --blob-mirror-url {_mirror(u)}" for u in blob_mirror_urls)
    )
