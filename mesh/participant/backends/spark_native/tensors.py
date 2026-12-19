"""Compatibility exports for the shared exact PyTorch tensor adapters."""
from mesh.runtime.fleet_formats.torch_tensors import (
    capture_tensor, tensor_from_bytes, install_tensor, snapshot_tree, materialize_tree,
)
