"""Optional fixture instrumentation; CUDA events never enter checkpoint state."""
from dataclasses import replace
import time


class UpdateBudget:
    def __init__(self):
        self.enabled = True
        self.events = []
        self.host = {}
        self.backward_active = False

    def begin(self, name):
        import torch
        if name == 'backward':
            self.backward_active = True
        event = torch.cuda.Event(enable_timing=True)
        event.record()
        return name, event, time.perf_counter()

    def end(self, token):
        import torch
        name, start, host_start = token
        end = torch.cuda.Event(enable_timing=True)
        end.record()
        self.events.append((name, start, end))
        self.host[name] = self.host.get(name, 0.) + time.perf_counter()-host_start
        if name == 'backward':
            self.backward_active = False

    def wrap(self, name, function):
        def measured(*args, **kwargs):
            if not self.enabled: return function(*args, **kwargs)
            token = self.begin(name)
            try:
                return function(*args, **kwargs)
            finally:
                self.end(token)
        return measured

    def bindings(self, bindings):
        backward = []
        original_loss = bindings.loss_sum
        measured_loss = self.wrap('forward', original_loss)
        def loss(*args):
            if not self.enabled: return original_loss(*args)
            value = measured_loss(*args)
            def start_backward(gradient):
                backward.append(self.begin('backward'))
                return gradient
            value.register_hook(start_backward)
            return value
        def finish():
            if bindings.finish_microbatch is not None:
                bindings.finish_microbatch()
            if self.enabled: self.end(backward.pop())
        return replace(bindings, loss_sum=loss, finish_microbatch=finish,
                       zero_grad=self.wrap('zero_grad', bindings.zero_grad),
                       optimizer_step=self.wrap('optimizer', bindings.optimizer_step))

    def result(self, total):
        import torch
        torch.cuda.synchronize()
        seconds = {}
        for name, start, end in self.events:
            seconds[name] = seconds.get(name, 0.) + start.elapsed_time(end)/1000
        if 'detail/expert_forward_initial' in seconds:
            seconds['detail/expert_forward'] = seconds.get('detail/expert_forward_initial', 0.) + seconds.get('detail/expert_forward_replay', 0.)
        seconds['host_accounting_gaps'] = total-sum(v for k, v in seconds.items() if not k.startswith('optimizer_'))
        result = dict(cuda_timeline_seconds=seconds, host_enqueue_seconds=self.host, total_seconds=total)
        self.events, self.host = [], {}
        return result
