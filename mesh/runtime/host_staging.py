"""Reusable host buffers with an explicit CUDA fence before CPU reuse.

Call acquire before writing, and record after all copies consuming the views.
The CPU mode exercises the same staging/copy code without a CUDA allocator.
"""
from __future__ import annotations

import threading

import torch


class HostStaging:
    def __init__(self, capacity: int, *, device="cpu"):
        self.capacity = capacity
        self.device = torch.device(device)
        self.buffers = {}
        self.event = torch.cuda.Event() if self.device.type == "cuda" else None
        self.inflight = False
        self.allocations = 0
        self.lock = threading.Lock()

    def acquire(self):
        if self.inflight:
            self.event.synchronize()
            self.inflight = False

    def _buffer(self, name, shape, dtype):
        buf = self.buffers.get(name)
        if buf is None:
            buf = torch.empty(shape, dtype=dtype, pin_memory=self.event is not None)
            self.buffers[name] = buf
            self.allocations += 1
        elif buf.shape != shape or buf.dtype != dtype:
            raise ValueError(f"staging shape/dtype changed for {name}")
        return buf

    def copy(self, name, source):
        if source.device.type != "cpu" or source.shape[0] > self.capacity:
            raise ValueError("host staging requires CPU rows within capacity")
        buf = self._buffer(name, (self.capacity, *source.shape[1:]), source.dtype)
        view = buf[:source.shape[0]]
        view.copy_(source)
        return view

    def gather(self, name, source, ids):
        if source.device.type != "cpu" or ids.device.type != "cpu" or ids.numel() > self.capacity:
            raise ValueError("host gather requires CPU tensors within capacity")
        buf = self._buffer(name, (self.capacity, *source.shape[1:]), source.dtype)
        view = buf[:ids.numel()]
        torch.index_select(source, 0, ids, out=view)
        return view

    def upload(self, sources):
        """Stage pageable inputs and upload atomically w.r.t. buffer reuse.

        Pinned inputs already managed by a caller keep their existing fences.
        GPU dtype conversion remains in the consumer, preserving its math.
        """
        with self.lock:
            self.acquire()
            result = []
            for name, source in sources:
                if source is None:
                    result.append(None)
                    continue
                if source.device.type == "cpu" and not source.is_pinned():
                    source = self.copy(name, source)
                result.append(source.to(self.device, non_blocking=True))
            self.record()
            return result

    def record(self):
        if self.event is not None:
            self.event.record(torch.cuda.current_stream(self.device))
            self.inflight = True


class BatchedReadback:
    """Reuse pinned storage and fence once after a set of same-dtype D2H reads.

    Views are valid until the next read. Call only at a model-safe boundary;
    this deliberately retains the existing host-visible read barrier.
    Capacity is an element count, reserved lazily and never shrunk. Routing ID
    readers reserve the full expert roster so changing selections only slice.
    """
    def __init__(self, capacity=0):
        self.capacity = capacity
        self.host = None
        self.event = None
        self.signature = None

    def read(self, tensors):
        if not tensors:
            return []
        device, dtype = tensors[0].device, tensors[0].dtype
        if any(t.device != device or t.dtype != dtype for t in tensors):
            raise ValueError("batched readback requires a common device and dtype")
        total = sum(t.numel() for t in tensors)
        signature = (device, dtype)
        if signature != self.signature or total > self.host.numel():
            self.capacity = max(self.capacity, total)
            self.host = torch.empty(self.capacity, dtype=dtype, pin_memory=device.type == "cuda")
            self.event = torch.cuda.Event() if device.type == "cuda" else None
            self.signature = signature
        views, offset = [], 0
        for tensor in tensors:
            view = self.host[offset:offset+tensor.numel()].view(tensor.shape)
            view.copy_(tensor.detach(), non_blocking=True)
            views.append(view)
            offset += tensor.numel()
        if self.event is not None:
            self.event.record(torch.cuda.current_stream(device))
            self.event.synchronize()
        return views
