"""Deterministic tiny CPU reference. Explicit simulation, never a native fallback."""
from dataclasses import replace
import math

from mesh.runtime.fleet_formats.tensors import TensorBytes, require
from .backend import GradientResult


class CPUReference:
    """Bigram cross entropy + FP32 SGD/momentum, solely an interface oracle.

    It updates `reference.logits` and its actual momentum/counter state. This
    is deliberately NOT the production optimizer or the fine3 architecture.
    """
    execution_profile = 'cpu'

    def __init__(self, *, learning_rate=0.01, momentum=0.9):
        require(math.isfinite(learning_rate) and learning_rate > 0 and 0 <= momentum < 1,
                'reference optimizer configuration')
        self.lr, self.momentum = learning_rate, momentum

    def gradients(self, state, documents, *, boundary):
        import numpy as np
        tensor = state.tensors['reference.logits']
        require(tensor.dtype == 'float32' and len(tensor.shape) == 2 and tensor.shape[0] == tensor.shape[1],
                'tiny square reference logits required')
        logits = np.frombuffer(tensor.data, dtype='<f4').reshape(tensor.shape).astype(np.float64)
        inputs, targets, mask = documents.arrays()
        require(max(inputs + targets) < tensor.shape[0], 'token outside tiny reference vocabulary')
        grad = np.zeros_like(logits)
        loss = 0.
        for start, length in documents.segments():
            boundary('reference-document')
            for i in range(start, start + length):
                if not mask[i]:
                    continue
                row = logits[inputs[i]]
                shifted = row - row.max()
                p = np.exp(shifted) / np.exp(shifted).sum()
                loss += float(-shifted[targets[i]] + np.log(np.exp(shifted).sum()))
                grad[inputs[i]] += p
                grad[inputs[i], targets[i]] -= 1
        count = documents.tokens.actual_tokens
        require(count > 0 and math.isfinite(loss), 'productive finite loss required')
        return GradientResult(loss / count,
            {'reference.logits': TensorBytes('float32', tensor.shape, (grad / count).astype('<f4').tobytes())}, None)

    def apply(self, state, result, *, boundary):
        import numpy as np
        boundary('reference-update')
        tensors, warm = state.snapshot().tensors, state.snapshot().warm
        t, g = tensors['reference.logits'], result.gradients['reference.logits']
        moment = warm['optimizer_moments']['reference.logits']
        p = np.frombuffer(t.data, '<f4').reshape(t.shape)
        v = np.frombuffer(moment.data, '<f4').reshape(moment.shape)
        v = self.momentum * v + np.frombuffer(g.data, '<f4').reshape(g.shape)
        tensors['reference.logits'] = TensorBytes('float32', t.shape, (p - self.lr * v).astype('<f4').tobytes())
        warm['optimizer_moments']['reference.logits'] = TensorBytes('float32', t.shape, v.astype('<f4').tobytes())
        warm['optimizer_steps']['reference.logits'] += 1
        warm['fp32_masters']['reference.logits'] = tensors['reference.logits']
        return replace(state, tensors=tensors, warm=warm)
