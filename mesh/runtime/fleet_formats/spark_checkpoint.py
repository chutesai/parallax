"""Device-independent Spark checkpoint identities used by both installed classes."""
from dataclasses import asdict, dataclass
import hashlib
import math
import os
from pathlib import Path

from mesh.runtime.capability import SPARK_DEFAULT_RECIPE, SPARK_EXECUTION_RECIPES
from mesh.runtime.fleet_formats import tensors as F
from mesh.runtime.fleet_formats.torch_checkpoint import REF
from mesh.wire import ids
from mesh.wire.status import DynStatus as D

_OPTIMIZED_SHAPES = (
    'fine3_f7168_k10',
    'fine3_p20_e80_k4_f7168',
    'fine3_p16_e80_k4_f7680',
    'fine3_p14_e96_k4_f7168',
    'fine3_p12_e64_k6_f14080',
    'fine3_p12_e80_k8_f11008_nosh',
    'fine3_p20_e96_k10_f7168',
    'fine3_p16_e112_k10_f7168',
    'fine3_p2_e8_k2_f1024',
    'fine3_p2_e8_k2_d128_cpu',
)


def validate_recipe(recipe_id):
    F.require(type(recipe_id) is str and recipe_id in SPARK_EXECUTION_RECIPES, 'unknown Spark execution recipe')
    return recipe_id


@dataclass(frozen=True)
class BackendContext:
    run_genesis_id: str
    run_id: str
    lineage_id: str
    recipe_digest: bytes
    shape_id: str = 'fine3_f7168_k10'
    capacity_class: str = 'spark-gb10-128'
    execution_profile: str = 'cpu'
    execution_recipe_id: str = SPARK_DEFAULT_RECIPE
    optimized_recipe: bool = False
    ordered_reductions: bool = False

    def __post_init__(self):
        F.require(all(ids.is_hex32(v) for v in (self.run_genesis_id, self.run_id, self.lineage_id)),
                  'explicit run lineage required')
        F.require(type(self.recipe_digest) is bytes and len(self.recipe_digest) == 32,
                  'authenticated main recipe digest required')
        F.require(type(self.optimized_recipe) is bool, 'boolean optimized_recipe flag required')
        F.require(type(self.ordered_reductions) is bool, 'boolean ordered_reductions flag required')
        F.require(not (self.ordered_reductions and not self.optimized_recipe),
                  'ordered_reductions requires optimized_recipe=True')
        if self.optimized_recipe:
            F.require(self.capacity_class == 'spark-gb10-128' and self.shape_id in _OPTIMIZED_SHAPES,
                      'unsupported Spark optimized target')
        else:
            F.require(self.capacity_class == 'spark-gb10-128' and self.shape_id == 'fine3_f7168_k10',
                      'unsupported frozen target')
        F.require(self.execution_profile in ('cpu', 'sim', 'cuda'), 'unsupported execution profile')
        validate_recipe(self.execution_recipe_id)


def context_as_dict(context: BackendContext) -> dict:
    """Serialize BackendContext while keeping default flags byte-identical to parent."""
    row = asdict(context)
    if not row.get('optimized_recipe', False):
        row.pop('optimized_recipe', None)
    if not row.get('ordered_reductions', False):
        row.pop('ordered_reductions', None)
    return row


@dataclass(frozen=True)
class CheckpointBundle:
    directory: Path
    manifest: bytes
    read_chunk: object = None
    read_small_chunks: object = None
    # A validated export transport (mesh/backends/spark_gb10/export_transport.py), or None: how a
    # joiner obtains the chunks the export does not store as they are.  Never set for a local checkpoint.
    transport: object = None

    @property
    def digest(self): return ids.sha256(self.manifest)

    @classmethod
    def open(cls, directory):
        directory = Path(directory)
        return cls(directory, (directory/'manifest.cbor').read_bytes())

    def get(self, digest):
        F.require(type(digest) is str and len(digest) == 64 and all(c in '0123456789abcdef' for c in digest), 'invalid chunk identity')
        if self.read_chunk is None:
            path = self.directory / digest
            with open(path, 'rb') as fh:
                raw = fh.read()
                if len(raw) >= 65536 and hasattr(os, 'posix_fadvise') and hasattr(os, 'POSIX_FADV_DONTNEED'):
                    try:
                        os.posix_fadvise(fh.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
                    except OSError:
                        pass
        else:
            raw = self.read_chunk(digest)
        F.require(hashlib.sha256(raw).hexdigest() == digest, 'checkpoint chunk digest differs', D.REFUSED_DIGEST)
        return raw


def validate_chunk_inventory(value, metadata):
    if type(value) is dict and set(value) == {REF}:
        dtype, shape, chunks = value[REF]
        F.require(type(dtype) is str and dtype in F.ITEMSIZE and type(shape) is tuple
                  and all(type(n) is int and n >= 0 for n in shape), 'checkpoint tensor shape differs')
        count = 0
        for digest in chunks:
            part_dtype, elements = metadata[digest]
            F.require(part_dtype == dtype, 'checkpoint chunk schema differs')
            count += elements
        F.require(count == math.prod(shape), 'checkpoint chunk inventory differs')
    elif type(value) is dict:
        for item in value.values(): validate_chunk_inventory(item, metadata)
    elif type(value) in (tuple, list, set):
        for item in value: validate_chunk_inventory(item, metadata)
