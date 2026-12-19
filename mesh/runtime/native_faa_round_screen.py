"""Original N screen for the first productive native batch, before numerical aggregation."""
from mesh.control import schema as S
from mesh.runtime.async_canonical_faa import canonical_async_set
from mesh.runtime.join_control_pack import require
from mesh.wire import cbor, ids
from mesh.wire.status import DynStatus as D


def vector(name, raw):
    from mesh.runtime import indexer_faa, router_faa
    require(name in S.FAA_NAMES, D.REFUSED_BINDING)
    kernel = indexer_faa if name == 'indexer' else router_faa
    packet = kernel.decode_packet(raw)
    group = packet['gradient_sums' if name == 'indexer' else 'G_lm']
    return tuple(component for key in sorted(group) for component in group[key].reshape(-1).double().tolist())


def screen_round(screen, kernel, tx, reads, *, parent, originals, budget):
    """Use the CPU host's first-N reference rule with independently certified G sample bytes."""
    from mesh.runtime.cpu_faa_work import measure_norm
    from mesh.runtime.fleet_screen import FleetScreen
    from mesh.runtime import native_faa_work as W
    from mesh.runtime.native_faa_work_import import physical_measurement, _pin_sources

    name, run = kernel.name, kernel.r.ro
    from mesh.runtime.native_faa_round_history import previous
    seen, reference = previous(screen.cut, parent)
    require(screen.seen(reads) == seen, D.REFUSED_PREDECESSOR)
    require(bool(originals), D.REFUSED_RECEIPT)
    by_raw = {}
    reference_packet = None
    def fetch(cid):
        budget.check()
        return kernel.read(cid)
    for key, admission, contribution, work in originals:
        budget.check()
        applicant = screen._cut(*admission.identity[:2])
        history = W.window(applicant, work['capture_seq'])
        measured = physical_measurement(applicant, work, history, fetch=fetch)
        require(measured['packet'] == admission.packet and
                measured['work'] == S.PRODUCTIVE_WORK_EVIDENCE_V2.encode(work), D.REFUSED_DIGEST)
        _pin_sources(kernel.r, tx, applicant, reads.revision, history)
        # The first member in the elected queue fixes the N reference. Rebuild
        # its original independently witnessed gradients from G's sample pages.
        if reference is None:
            reference_packet = measured['packet']
            reference = vector(name, reference_packet)
        require(admission.raw not in by_raw, D.REFUSED_DUPLICATE)
        by_raw[admission.raw] = key, contribution
    def authenticate(raw, current):
        require(current is reads and raw in by_raw, D.REFUSED_RECEIPT)
        key, contribution = by_raw[raw]
        require(current.get(key) is not None and current.get(key).value == raw, D.REFUSED_PREDECESSOR)
        return contribution
    gateway = FleetScreen(run, owner_policy=screen.policy, fetch_blob=screen.cut.blob, source=screen,
        authenticate=authenticate, decode=lambda raw: reference if raw == reference_packet else vector(name, raw),
        payload_norm=lambda raw: measure_norm(name, raw), reference=lambda _: reference)
    result = gateway.screen_set(tuple(by_raw), tx=tx, reads=reads, now_ms=kernel.r.clock())
    canonical = canonical_async_set(result, tuple(a for _,a,_,_ in originals))
    budget.check()
    return canonical, sorted(seen.union(result.seen_additions))
