"""Executable selection shared by local qualification and voter launch."""
import shutil
from collections.abc import Mapping
from pathlib import Path


_CAMPAIGN_ETCD = "/opt/parallax/mesh/_tools/etcd/etcd-v3.5.17-darwin-arm64/etcd"


def etcd_path(env: Mapping[str, str]) -> Path:
    chosen = env.get("DYN_ETCD_BIN") or shutil.which("etcd", path=env.get("PATH", "")) or _CAMPAIGN_ETCD
    return Path(chosen).absolute()
