"""Transactional main microbatch-mean accumulation, usable with MLX or NumPy."""
from mesh.runtime.fleet_formats.tensors import require


class GradientWindow:
    def __init__(self, count):
        require(type(count) is int and count > 0, 'accepted accumulation count required')
        self.count = count
        self.clear()

    def clear(self):
        self.microsteps = self.tokens = 0
        self.gradients, self.counts, self.targets, self.samples = {}, {}, {}, {}
        self.owner_gradients = None

    def stage(self, gradients, counts, targets, tokens, *, owner_gradients=None, accumulate=None):
        """Return a candidate; cancellation before swap preserves the old window."""
        require(type(tokens) is int and tokens > 0 and self.microsteps < self.count,
                'productive microstep required')
        require(not self.gradients or set(gradients) == set(self.gradients), 'gradient inventory changed')
        candidate = GradientWindow(self.count)
        candidate.microsteps, candidate.tokens = self.microsteps + 1, self.tokens + tokens
        def add(n, g):
            if n not in self.gradients:
                return g if self.count == 1 else g / self.count
            if accumulate is not None:
                return accumulate(self.gradients[n], g, self.count)
            return self.gradients[n] + g / self.count
        candidate.gradients = {n: add(n, g) for n, g in gradients.items()}
        if owner_gradients is not None:
            require(type(owner_gradients) is dict, 'owner gradient inventory differs')
            candidate.owner_gradients = dict(self.owner_gradients or {})
            for name, value in owner_gradients.items():
                candidate.owner_gradients[name] = candidate.owner_gradients[name]+value/self.count if name in candidate.owner_gradients else value/self.count
        else:
            require(self.owner_gradients is None, 'owner accumulator cannot disappear')
        candidate.counts = dict(self.counts)
        candidate.targets, candidate.samples = dict(self.targets), dict(self.samples)
        for n, count in counts.items():
            candidate.counts[n] = self.counts[n] + count if n in self.counts else count
        for n, target in targets.items():
            candidate.targets[n] = self.targets[n] + target if n in self.targets else target
            candidate.samples[n] = self.samples.get(n, 0) + 1
        return candidate

    @property
    def ready(self):
        return self.microsteps == self.count

    def metadata(self):
        return dict(count=self.count, microsteps=self.microsteps, tokens=self.tokens, samples=self.samples,
                    **({} if self.owner_gradients is None else dict(owner_v=1)))

    def arrays(self):
        result = {f'accum/{kind}/{n}': value for kind in ('gradients', 'counts', 'targets')
                for n, value in getattr(self, kind).items()}
        result.update({f'accum/owner_gradients/{n}': value for n, value in (self.owner_gradients or {}).items()})
        return result

    @classmethod
    def restore(cls, metadata, arrays, *, count, specs, layers, owner_specs=None, num_experts=96):
        dense = type(metadata) is dict and 'owner_v' in metadata
        require(type(metadata) is dict and set(metadata) == {'count', 'microsteps', 'tokens', 'samples'} | ({'owner_v'} if dense else set()) and
                (not dense or type(metadata['owner_v']) is int and metadata['owner_v'] == 1 and owner_specs is not None) and
                metadata['count'] == count, 'checkpoint accumulation policy differs')
        window = cls(count)
        if dense:window.owner_gradients = {}
        microsteps, tokens = metadata['microsteps'], metadata['tokens']
        require(type(microsteps) is int and 0 <= microsteps < count and type(tokens) is int and
                tokens >= microsteps and bool(tokens) == bool(microsteps) and
                type(metadata['samples']) is dict and all(type(k) is int and k in layers and
                    type(v) is int and 0 < v <= microsteps for k, v in metadata['samples'].items()),
                'checkpoint accumulation metadata differs')
        window.microsteps, window.tokens, window.samples = microsteps, tokens, dict(metadata['samples'])
        require(owner_specs is None or microsteps == 0 or dense,
                'partial owned window lacks its independently bound dense gradients')
        for path, value in arrays.items():
            prefix, kind, name = path.split('/', 2)
            require(prefix == 'accum' and kind in ('gradients', 'counts', 'targets', 'owner_gradients'), 'unknown accumulation array')
            if kind == 'owner_gradients':
                require(dense and name in owner_specs and tuple(value.shape) == owner_specs[name], 'owner accumulator shape differs')
                window.owner_gradients[name] = value
                continue
            if kind == 'gradients':
                require(name in specs and tuple(value.shape) == specs[name].shape, 'accumulated gradient shape differs')
                key = name
            else:
                require(name.isdecimal() and int(name) in layers and tuple(value.shape) == (num_experts,),
                        'accumulated router/assignment shape differs')
                key = int(name)
            getattr(window, kind)[key] = value
        require(set(window.gradients) == (set(specs) if microsteps else set()) and
                set(window.counts) <= layers and set(window.targets) == set(window.samples) and
                (microsteps > 0 or not window.counts), 'checkpoint partial window inventory differs')
        return window


class RouterLookup(dict):
    """Explicit layer ID at the driver lookup; independent of MLX array identity."""
    current_layer = None

    def __getitem__(self, layer):
        self.current_layer = layer
        return super().__getitem__(layer)
