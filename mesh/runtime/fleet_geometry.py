"""The original full owner geometry validator, shared by both trainer hosts."""
from mesh.runtime.dyn_ownership.protocol import require
from mesh.wire.status import DynStatus as D


def validate_geometry(geometry, run):
    require(geometry.rank_count == run['rank_count'] and geometry.record_version == run['v'],
            'geometry version/rank differs from sealed run', D.REFUSED_BINDING)
    if run['v'] == 2:
        g = run['geometry']
        slots = tuple(sorted((n % g['B'], l, e) for n, (l, e) in enumerate(
            (l, e) for l in range(g['layers']) for e in range(g['experts']))))
        require(geometry.slots == slots and len(slots) == g['slots'],
                'geometry must inventory the sealed layer/expert set', D.REFUSED_BINDING)
