"""Diagnose selected CUDA input without rewriting caller environment."""
import os
from pathlib import Path


def require_cuda_home():
    current = os.environ.get('CUDA_HOME')
    expected = os.environ.get('MESH_SPARKNET_CUDA_HOME', '/usr/local/cuda-13.0')
    if not current or Path(current).resolve() != Path(expected).resolve() or '13.3' in current:
        raise RuntimeError('CUDA_HOME must explicitly select the pinned CUDA 13.0 toolchain; no automatic rewrite')
    return current
