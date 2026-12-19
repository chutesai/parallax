"""Raw, named tensor transfer through the merged fleet format contract."""

import sys

from mesh.runtime.fleet_formats.tensors import TensorBytes, TensorSpec, capture, require_spec, require


def capture_tensor(tensor, *, source_spec, expected_spec):
    import torch

    require(sys.byteorder == 'little', 'exact tensor transfer requires LE host')
    require_spec(source_spec, expected_spec)
    actual = TensorSpec(source_spec.name, str(tensor.dtype).removeprefix('torch.'),
                        tuple(tensor.shape), source_spec.axes)
    require_spec(actual, expected_spec)
    require(tensor.is_contiguous(), 'capture requires materialized original C axes')
    cpu = tensor.detach().cpu().reshape(-1)
    # BF16 crosses the interface as raw uint16 bits, including NaN payloads.
    view = cpu.view(torch.uint16) if tensor.dtype == torch.bfloat16 else cpu.view(torch.uint8)
    return capture(expected_spec, view.numpy(), byteorder='little', layout='C',
                   raw_byte_view=tensor.dtype != torch.bfloat16)


def tensor_from_bytes(value, *, device='cpu'):
    import torch

    require(type(value) is TensorBytes, 'canonical tensor bytes required')
    dtype = getattr(torch, value.dtype)
    if not value.data:
        return torch.empty(value.shape, dtype=dtype, device=device)
    # No numerical conversion, even for BF16. Clone owns the incoming buffer.
    return torch.frombuffer(bytearray(value.data), dtype=dtype).clone().reshape(value.shape).to(device)


def install_tensor(tensor, value, *, source_spec, expected_spec):
    import torch

    require_spec(source_spec, expected_spec)
    require(type(value) is TensorBytes and (value.dtype, value.shape) ==
            (expected_spec.dtype, expected_spec.shape), 'incoming dtype/shape differs')
    actual = TensorSpec(expected_spec.name, str(tensor.dtype).removeprefix('torch.'),
                        tuple(tensor.shape), source_spec.axes)
    require_spec(actual, expected_spec)
    require(tensor.is_contiguous(), 'install requires original C axes')
    with torch.no_grad():
        tensor.copy_(tensor_from_bytes(value, device=tensor.device))
    require(capture_tensor(tensor, source_spec=source_spec, expected_spec=expected_spec) == value,
            'installed tensor raw readback differs')


def snapshot_tree(value):
    """Use the current exact-state grammar; no pickle or second encoder."""
    from mesh.runtime.dyn_ownership.state import pack
    from mesh.runtime.fleet_formats.tensors import unpack

    return unpack(pack(value))


def materialize_tree(value, *, device='cpu'):
    if isinstance(value, TensorBytes):
        return tensor_from_bytes(value, device=device)
    if type(value) is dict:
        return {k: materialize_tree(v, device=device) for k, v in value.items()}
    if type(value) in (tuple, list):
        return type(value)(materialize_tree(v, device=device) for v in value)
    if type(value) is set:
        return {materialize_tree(v, device=device) for v in value}
    return value
