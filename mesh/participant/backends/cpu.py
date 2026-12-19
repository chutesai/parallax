"""Sealed CPU embedding/AdamW numerics and lossless bounded state capture.

This is the CPU execution profile, never a hardware capacity qualification.
Checkpoint roots provide integrity only: callers must obtain the expected CID
from the authenticated publication or handoff cut before calling install.
Numerical counters do not replace G completions or signed productive work.
"""
from dataclasses import dataclass
import struct
import threading
import time
from types import MappingProxyType, SimpleNamespace

import torch

from mesh.control import schema as S
from mesh.data.fleet_stream import TokenBatch
from mesh.runtime.fleet_formats import torch_checkpoint as chunks
from mesh.runtime.fleet_formats import tensors as F
from mesh.runtime.join_control_pack import require
from mesh.wire import cbor, ids
from mesh.wire.status import DynError, DynStatus as D

PAGE_BYTES = 256 << 10
MAX_CAPTURE_BYTES = 32 << 20


@dataclass(frozen=True)
class CpuStep:
    step: int
    loss: float
    input_tokens: int
    actual_tokens: int
    before_digest: bytes
    after_digest: bytes
    elapsed_ns: int


@dataclass(frozen=True)
class CpuCapture:
    root: bytes
    blobs: object

    @property
    def cid(self):
        return ids.cid(self.root)

    def get(self, cid):
        return self.blobs[cid]


NORMAL_LABEL = 'cpu-embedding-weight'


def _normal_rule(recipe):
    """Which seeded normal draw makes the initial embedding: the recipe key
    `normal_rule`, absent or 0 = the tensor library's (as before; NOT the same
    bytes on arm64 and x86_64), 1 = the project's own. No sealed recipe carries
    the key yet (cpu_seal() has none and a signed recipe document contributes
    only `steps`), so every existing run is as it was."""
    from mesh.utils.det_normal import require_rule
    return require_rule(recipe.get('normal_rule', 0))


def _bytes(tensor):
    return tensor.detach().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()


class CpuEmbedding:
    """One model lock covers optimizer, capture, candidate install and readback.

    The owner of the accepted RunObject supplies the recipe bytes. The same
    sealed initializer and optimizer used by the CPU trainer are retained; no
    quantization, pickle, regenerated installed tensors or masters-only state.
    """
    @staticmethod
    def _configuration(run_object, recipe_raw):
        from ops.fleet.artifacts.v2 import cpu_seal, require_trainer_seal
        from ops.fleet.artifacts.layout import ArtifactError
        ro = S.RUN_OBJECTS.validate(run_object)
        shape, recipe, shape_cid, base_recipe_cid = cpu_seal(hidden=S.cpu_model_width(ro['model']['shape_cid']))
        require(ro['v'] == 2 and ro['execution_profile'] in ('cpu', 'sim')
                and ro['rank_count'] == 1, D.REFUSED_POLICY)
        recipe = dict(recipe)
        recipe_cid = ro['model']['recipe_cid']
        if recipe_cid != base_recipe_cid:
            require(type(recipe_raw) is bytes and ids.cid(recipe_raw) == recipe_cid, D.REFUSED_DIGEST)
            document = S.validate_cpu_recipe(S.CPU_RECIPES.decode(recipe_raw), run_object=ro)
            try:
                require_trainer_seal(document)
            except ArtifactError as exc:
                raise DynError(D.REFUSED_POLICY, 'CPU recipe differs from trainer seal') from exc
            recipe['steps'] = document['steps']
        else:
            require(shape['hidden'] == 8, D.REFUSED_POLICY)
        require(ro['model'] == dict(v=1, shape_id=shape['shape_id'], tokenizer_id='o200k-d1',
            sequence_length=shape['sequence_length'], adapter_rank=2, shape_cid=shape_cid,
            recipe_cid=recipe_cid), D.REFUSED_POLICY)
        return ro,shape,recipe,shape_cid,recipe_cid

    def __init__(self, run_object, *, recipe_raw=None):
        ro,shape,recipe,shape_cid,recipe_cid=self._configuration(run_object,recipe_raw)
        self.run, self.shape, self.recipe = cbor.decode(S.RUN_OBJECTS.encode(ro)), shape, recipe
        self.recipe_raw = recipe_raw
        self.context = dict(run_object_cid=ids.cid(S.RUN_OBJECTS.encode(ro)), shape_cid=shape_cid,
            recipe_cid=recipe_cid, **S.binding_of(ro))
        self._initialize_numerics(shape, recipe)

    @classmethod
    def initial_prefix(cls, run_object, *, recipe_raw):
        """Generate the exact two-row FAA seed; retain no trainer/RNG state.

        CPU contiguous float normal_ transforms independent 16-value blocks.
        Both sealed dimensions are multiples of that block, so the first
        block uses the identical uniforms and transform as the full model.
        Other dimensions retain the original complete initialization path.
        """
        _,shape,recipe,_,_=cls._configuration(run_object,recipe_raw)
        if not _normal_rule(recipe) and (2*shape['hidden']!=16 or shape['vocab']*shape['hidden']%16):
            return cls(run_object,recipe_raw=recipe_raw).model.weight[:2].detach().clone()
        if _normal_rule(recipe):
            # Value i of the project's draw is defined on its own: the first
            # two rows are the first 2*hidden values, whatever the dimensions.
            from mesh.utils.det_normal import det_randn
            return det_randn((2,shape['hidden']),seed=recipe['seed'],label=NORMAL_LABEL)
        generator=torch.Generator(device='cpu').manual_seed(recipe['seed'])
        return torch.empty((2,shape['hidden']),device='cpu',dtype=torch.float32).normal_(generator=generator)

    def _initialize_numerics(self, shape, recipe):
        self.shape, self.recipe = shape, recipe
        self._lock = threading.RLock()
        self._chunk_encodings = ()
        # A private generator preserves the trainer's seeded normal embedding
        # without changing process-global RNG state during construction/install.
        self.generator = torch.Generator(device='cpu').manual_seed(recipe['seed'])
        if _normal_rule(recipe):
            # The project's own draw (mesh/utils/det_normal.py): the same bytes
            # on every processor type. The private generator stays as seeded.
            from mesh.utils.det_normal import det_randn
            weight = det_randn((shape['vocab'], shape['hidden']), seed=recipe['seed'], label=NORMAL_LABEL)
        else:
            weight = torch.empty((shape['vocab'], shape['hidden']), device='cpu', dtype=torch.float32)
            weight.normal_(generator=self.generator)
        self.model = torch.nn.Embedding.from_pretrained(weight, freeze=False)
        self.initial = weight.detach().clone()
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=recipe['lr_ppm']/1e6,
            weight_decay=recipe['weight_decay_ppm']/1e6,
            betas=(recipe['beta1_ppm']/1e6, recipe['beta2_ppm']/1e6), eps=recipe['eps_nano']/1e9,
            amsgrad=recipe['amsgrad'], foreach=recipe['foreach'], fused=recipe['fused'])
        self.steps = self.input_tokens = self.actual_tokens = self.elapsed_ns = 0
        self.failed = False

    @classmethod
    def measure_recipe(cls, recipe_raw):
        """A distinct benchmark, using the exact numerical training path.

        It returns measurements only, earns no G credit and creates no owner
        state. The author must separately bind/sign the result and obtain the
        control signer's explicit CPU test authorization.
        """
        from ops.fleet.artifacts.v2 import cpu_seal, require_trainer_seal
        document = S.CPU_RECIPES.decode(recipe_raw)
        require_trainer_seal(document)
        shape, recipe, shape_cid, _ = cpu_seal(hidden=S.cpu_model_width(document['shape_cid']))
        require(document['shape_cid'] == shape_cid, D.REFUSED_POLICY)
        model = object.__new__(cls)
        model._initialize_numerics(shape, dict(recipe, steps=document['steps']))
        inputs = list(range(70000, 70008))
        batch = TokenBatch(1, struct.pack('<8I', *inputs), struct.pack('<8I', *(inputs[1:]+[0])),
            bytes([1]*7+[0]), 1, 8, 8, 7, 8, (), 'o200k-d1', 201216)
        return model.step(batch)

    def step(self, batch):
        """One non-retryable optimizer boundary; the caller owns G/permission."""
        with self._lock:
            require(getattr(self,'_handoff_stopped_term',None) is None,D.REFUSED_STATE,
                'CPU donor stopped folding at its committed HANDOFF')
            require(not self.failed and self.steps < self.recipe['steps'], D.REFUSED_STATE)
            require(type(batch) is TokenBatch and batch.tokenizer == 'o200k-d1'
                    and batch.vocab == self.shape['vocab'] and type(batch.rows) is int
                    and 0 < batch.rows <= self.recipe['batch_rows']
                    and batch.seq_len == self.shape['sequence_length'], D.REFUSED_BINDING)
            count = batch.rows*batch.seq_len
            require(all(type(getattr(batch, k)) is int for k in
                        ('seq_len', 'input_tokens', 'actual_tokens', 'slot_capacity'))
                    and len(batch.inputs) == len(batch.targets) == 4*count and len(batch.mask) == count
                    and all(m in (0, 1) for m in batch.mask)
                    and type(batch.actual_tokens) is int and 0 < batch.actual_tokens == sum(batch.mask)
                    and batch.input_tokens == count and batch.slot_capacity ==
                        self.recipe['batch_rows']*self.shape['sequence_length'], D.REFUSED_BINDING)
            x = torch.tensor(struct.unpack('<'+'I'*count, batch.inputs), dtype=torch.long)
            y = torch.tensor(struct.unpack('<'+'I'*count, batch.targets), dtype=torch.long)
            require(bool((x < self.shape['vocab']).all()) and bool((y < self.shape['vocab']).all()),
                    D.REFUSED_BINDING)
            y[~torch.tensor(list(batch.mask), dtype=torch.bool)] = -100
            before = ids.sha256(_bytes(self.model.weight))
            started = time.monotonic_ns()
            try:
                self.optimizer.zero_grad(set_to_none=True)
                hidden = self.model(x).reshape(count, self.shape['hidden'])
                logits = hidden @ self.model.weight.T
                faa = getattr(self,'faa_capture',None)
                auxiliary = None if faa is None else faa.prepare(hidden,y,batch)
                loss = torch.nn.functional.cross_entropy(logits, y, ignore_index=-100)
                require(bool(torch.isfinite(loss)), D.REFUSED_STATE)
                loss.backward()
                require(self.model.weight.grad is not None
                        and bool(torch.isfinite(self.model.weight.grad).all()), D.REFUSED_STATE)
                self.optimizer.step()
                self.optimizer.zero_grad(set_to_none=True)
                require(bool(torch.isfinite(self.model.weight).all()), D.REFUSED_STATE)
                after = ids.sha256(_bytes(self.model.weight))
                require(before != after, D.REFUSED_STATE, 'CPU optimizer did not change parameters')
            except BaseException:
                self.failed = True  # Never repeat a potentially committed update.
                raise
            elapsed = time.monotonic_ns()-started
            self.steps += 1
            self.input_tokens += batch.input_tokens
            self.actual_tokens += batch.actual_tokens
            self.elapsed_ns += elapsed
            if faa is not None:
                try:faa.commit(auxiliary)
                except BaseException:
                    self.failed = True
                    raise
            return CpuStep(self.steps, float(loss.detach()), batch.input_tokens, batch.actual_tokens,
                before, after, elapsed)

    def contribution(self):
        with self._lock:
            require(not self.failed and self.steps > 0, D.REFUSED_STATE)
            return _bytes(self.model.weight.detach()-self.initial)

    def work_digest(self):
        """Complete numerical/RNG/configuration state for exact CPU replay.

        Only nondeterministic elapsed wall time is normalized. The immutable
        checkpoint itself retains the original timing bytes for installation.
        This digest is a candidate until G independently replays the recipe.
        """
        with self._lock:
            row = F.unpack(self.capture().root)
            row['elapsed_ns'] = 0
            return ids.sha256(F.pack(row))

    def capture(self):
        """Full immutable model, anchor, optimizer, RNG and counter bytes.

        The existing checkpoint tensor grammar splits each resident tensor;
        every resulting blob fits the unchanged production bulk limit.
        """
        with self._lock, ids.digesting_scope():
            require(not self.failed, D.REFUSED_STATE)
            previous = self._chunk_encodings
            # Each digest belongs to the exact immutable encoding read from
            # this backend. Tensor capture below still checks every live bit.
            digests = {raw: digest for _, raw, digest in previous}
            def digest_chunk(raw):
                known = digests.get(raw)
                return ids.sha256(raw) if known is None else known

            encodings = []
            retained_bytes = 0
            position = 0

            def encode(chunk):
                nonlocal position, retained_bytes
                index = position
                position += 1
                # capture_tensor has already copied the resident bits and
                # checked dtype/shape/layout. Reuse only their pure encoding.
                if index < len(previous) and previous[index][0] == chunk:
                    entry = previous[index]
                else:
                    raw = F.pack(chunk)
                    entry = chunk, raw, digest_chunk(raw)
                if index == len(encodings) and retained_bytes + len(entry[1]) <= MAX_CAPTURE_BYTES:
                    encodings.append(entry)
                    digests[entry[1]] = entry[2]
                    retained_bytes += len(entry[1])
                return entry[1]

            blobs = {}
            def put(digest, raw):
                require(type(raw) is bytes and len(raw) <= S.BULK_BYTES, D.REFUSED_LIMIT)
                cid = ids.CID_PREFIX + digest_chunk(raw)
                require(cid[len(ids.CID_PREFIX):].hex() == digest, D.REFUSED_DIGEST)
                blobs[cid] = raw
            tree = chunks._tree(dict(model=self.model.state_dict(), optimizer=self.optimizer.state_dict(),
                initial=self.initial, rng=self.generator.get_state()), put, chunk_bytes=PAGE_BYTES,
                encode_chunk=encode, digest_chunk=digest_chunk)
            root = F.pack(dict(format='cpu-embedding-chunks-v1', context=self.context, state=tree,
                steps=self.steps, input_tokens=self.input_tokens, actual_tokens=self.actual_tokens,
                elapsed_ns=self.elapsed_ns))
            require(len(root) <= S.BULK_BYTES and sum(map(len, blobs.values())) <= MAX_CAPTURE_BYTES,
                    D.REFUSED_LIMIT)
            self._chunk_encodings = tuple(encodings)
            return CpuCapture(root, MappingProxyType(blobs))

    def _tensor_ref(self, node, dtype, shape):
        require(type(node) is dict and set(node) == {chunks.REF}, D.REFUSED_BINDING)
        reference = node[chunks.REF]
        require(type(reference) is tuple and len(reference) == 3 and reference[:2] == (dtype, shape)
                and type(reference[2]) is tuple and len(reference[2]) <= 128, D.REFUSED_BINDING)

    def install(self, root, *, expected_cid, fetch_blob):
        """Preflight all pages and restore off to the side, then compare readback.

        This integrity boundary cannot authorize publication, ownership, READY
        or departure; their authenticated cuts and fences remain caller-owned.
        A failed candidate never mutates the resident model or optimizer.
        """
        with self._lock:
            require(not hasattr(self, '_owner_state'), D.REFUSED_STATE,
                    'restore attached CPU state through its complete ownership adapter')
            require(not self.failed and type(root) is bytes and len(root) <= S.BULK_BYTES
                    and ids.cid(root) == expected_cid, D.REFUSED_DIGEST)
            row = F.unpack(root)
            require(type(row) is dict and set(row) == {'format', 'context', 'state', 'steps',
                'input_tokens', 'actual_tokens', 'elapsed_ns'} and row['format'] == 'cpu-embedding-chunks-v1'
                and row['context'] == self.context, D.REFUSED_BINDING)
            require(all(type(row[k]) is int and row[k] >= 0 for k in
                ('steps', 'input_tokens', 'actual_tokens', 'elapsed_ns'))
                and self.steps <= row['steps'] <= self.recipe['steps']
                and row['steps'] <= row['actual_tokens'] <= row['input_tokens']
                and (row['elapsed_ns'] > 0 or row['steps'] == 0)
                and row['input_tokens'] == row['steps']*self.recipe['batch_rows']*self.shape['sequence_length'],
                    D.REFUSED_PREDECESSOR)
            state = row['state']
            require(type(state) is dict and set(state) == {'model', 'optimizer', 'initial', 'rng'}
                    and type(state['model']) is dict and set(state['model']) == {'weight'}, D.REFUSED_BINDING)
            shape = (self.shape['vocab'], self.shape['hidden'])
            self._tensor_ref(state['model']['weight'], 'float32', shape)
            self._tensor_ref(state['initial'], 'float32', shape)
            self._tensor_ref(state['rng'], 'uint8', tuple(self.generator.get_state().shape))
            opt = state['optimizer']
            require(type(opt) is dict and set(opt) == {'state', 'param_groups'}
                    and opt['param_groups'] == self.optimizer.state_dict()['param_groups']
                    and type(opt['state']) is dict and set(opt['state']) == ({0} if row['steps'] else set()),
                    D.REFUSED_BINDING)
            if row['steps']:
                moment = opt['state'][0]
                require(type(moment) is dict and set(moment) == {'step', 'exp_avg', 'exp_avg_sq'}, D.REFUSED_BINDING)
                for name in ('exp_avg', 'exp_avg_sq'):
                    self._tensor_ref(moment[name], 'float32', shape)
                self._tensor_ref(moment['step'], 'float32', ())
            cache = {}
            def get(digest):
                require(type(digest) is str and len(digest) == 64
                        and all(ch in '0123456789abcdef' for ch in digest), D.REFUSED_DIGEST)
                cid = ids.CID_PREFIX+bytes.fromhex(digest)
                if cid not in cache:
                    raw = fetch_blob(cid)
                    require(type(raw) is bytes and len(raw) <= S.BULK_BYTES and ids.cid(raw) == cid, D.REFUSED_DIGEST)
                    cache[cid] = raw
                    require(len(cache) <= 256 and sum(map(len, cache.values())) <= MAX_CAPTURE_BYTES, D.REFUSED_LIMIT)
                return cache[cid]
            bundle = SimpleNamespace(get=get)
            chunks._validate(state, bundle)
            decoded = chunks._decode(state, bundle)
            require(all(bool(torch.isfinite(decoded['model'][k]).all()) for k in decoded['model'])
                    and bool(torch.isfinite(decoded['initial']).all()), D.REFUSED_DIGEST)
            if row['steps']:
                moment = decoded['optimizer']['state'][0]
                require(float(moment['step']) == row['steps'] and all(
                    bool(torch.isfinite(moment[n]).all()) for n in ('exp_avg', 'exp_avg_sq')), D.REFUSED_DIGEST)
            candidate = CpuEmbedding(self.run, recipe_raw=self.recipe_raw)
            require(_bytes(candidate.initial) == _bytes(decoded['initial']), D.REFUSED_DIGEST,
                    'CPU initial contribution anchor differs from sealed initializer')
            candidate.model.load_state_dict(decoded['model'])
            candidate.optimizer.load_state_dict(decoded['optimizer'])
            candidate.initial = decoded['initial']
            candidate.generator.set_state(decoded['rng'])
            for name in ('steps', 'input_tokens', 'actual_tokens', 'elapsed_ns'):
                setattr(candidate, name, row[name])
            require(candidate.capture().root == root, D.REFUSED_DIGEST, 'CPU final installed bytes differ')
            for name in ('model', 'optimizer', 'initial', 'generator', 'steps', 'input_tokens',
                         'actual_tokens', 'elapsed_ns'):
                setattr(self, name, getattr(candidate, name))
            return ids.cid(self.capture().root)
