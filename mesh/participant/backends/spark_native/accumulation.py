"""Exact partial main-recipe gradient windows; no optimizer or authority here."""
from mesh.runtime.fleet_formats.tensors import require


class GradientWindow:
    """Checkpoint gradients plus nonpersistent router/assignment observations.

    Main averages productive microbatch means (trainer's micro_total/_accum).
    A masked microbatch does not tick this window. Count is a trusted mount
    input, and must be checked against the live authenticated class by caller.
    """
    def __init__(self, model, count, auxiliary=None):
        require(type(count) is int and count > 1, 'positive multi-microstep window required')
        self.model, self.count = model, count
        self.auxiliary = dict(auxiliary or {})
        self.microsteps = self.tokens = self.total_microsteps = self.sub_microsteps = 0

    def state_dict(self):
        out = dict(count=self.count, microsteps=self.microsteps, tokens=self.tokens,
            total_microsteps=self.total_microsteps,
            gradients={n: p.grad for n, p in self.model.named_parameters() if p.grad is not None}
                      if self.microsteps else {}, auxiliary=self.auxiliary)
        if self.sub_microsteps != self.microsteps:
            out['sub_microsteps'] = self.sub_microsteps
        return out

    def load_state_dict(self, row):
        import torch
        base_keys = {'count', 'microsteps', 'tokens', 'total_microsteps', 'gradients', 'auxiliary'}
        require(type(row) is dict and (set(row) == base_keys or set(row) == (base_keys | {'sub_microsteps'})),
                'gradient window inventory differs')
        sub_microsteps = row.get('sub_microsteps', row['microsteps'])
        require(row['count'] == self.count and type(row['microsteps']) is int and
                0 <= row['microsteps'] < self.count and type(row['tokens']) is int and
                row['tokens'] >= row['microsteps'] and bool(row['tokens']) == bool(row['microsteps']) and
                type(row['total_microsteps']) is int and row['total_microsteps'] >= row['microsteps'] and
                type(sub_microsteps) is int and sub_microsteps >= row['microsteps'],
                'gradient window counters/count differ')
        params = dict(self.model.named_parameters())
        require(type(row['gradients']) is dict and set(row['gradients']) <= set(params) and
                bool(row['gradients']) == bool(row['microsteps']) and
                set(row['auxiliary']) == set(self.auxiliary), 'gradient/auxiliary inventory differs')
        for name, tensor in {**row['gradients'], **row['auxiliary']}.items():
            expected = params[name] if name in row['gradients'] else self.auxiliary[name]
            require(isinstance(tensor, torch.Tensor) and tensor.shape == expected.shape and
                    tensor.dtype == expected.dtype, 'gradient/auxiliary layout differs')
        # Complete preflight precedes writes to gradients and aliased observations.
        gradients = {n: g.to(params[n].device).clone() for n, g in row['gradients'].items()}
        with torch.no_grad():
            for n, p in params.items(): p.grad = gradients.get(n)
            for n, a in self.auxiliary.items(): a.copy_(row['auxiliary'][n].to(a.device))
        self.microsteps, self.tokens, self.total_microsteps = (row[n] for n in
            ('microsteps', 'tokens', 'total_microsteps'))
        self.sub_microsteps = sub_microsteps
