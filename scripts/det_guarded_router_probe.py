#!/usr/bin/env python3
"""The router fragment under update guards: is the published state what a replay would rebuild?

usage: MESH_TRUNK_ROUTER_FAMILY=1 det_guarded_router_probe.py

Thirteen snapshots a round, one with six times the displacement of the others (the guards clip it; nothing
is rejected). The engine with guards attached publishes the guarded mean; an engine without guards (what
`replay()` and the adoption path build) takes the plain mean of the same accepted snapshots. A replay
compares the state digest it rebuilt with the record's: where the two differ here, a replay must take the
guards' per-snapshot clip scale and weight from the record (router_avg.publish_pinned_mean, added after this
probe was first run: tests/guards/test_guarded_replay.py). This probe shows why: it gives the second
engine no pins.
"""
import importlib.util
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("det_cross_host", ROOT / "scripts" / "det_cross_host.py")
DC = importlib.util.module_from_spec(spec)
spec.loader.exec_module(DC)
DV = DC.DV

from mesh.runtime.coupled_sparse_rda import TensorFragmentView  # noqa: E402
from mesh.runtime.trunk_syncer import router_avg as R  # noqa: E402
from mesh.runtime.trunk_syncer.admission import Cohort  # noqa: E402
from mesh.runtime.trunk_syncer.learner import FragmentLayout  # noqa: E402
from mesh.runtime.trunk_syncer.merge import SyncerConfig, class_views  # noqa: E402
from mesh.runtime.trunk_syncer.syncer import FragmentSyncState, SyncerEngine  # noqa: E402
from mesh.runtime.trunk_syncer.wire import Envelope, LanePacket, cid_of  # noqa: E402

name, rows, cols, boxes = "layers.0.router.gate.weight", 64, 32, 13
param = torch.nn.Parameter(torch.zeros(rows, cols))
layout = FragmentLayout.from_views(0, [TensorFragmentView(name)], {name: param})
views = class_views(layout)
n = rows * cols
st = FragmentSyncState.genesis(0, DV.pub0_of(n), classes=(R.FAMILY,), views=views)
guarded = SyncerEngine(cfg=SyncerConfig(outer_arithmetic=1), bounds=DV.BOUNDS)
guarded.update_guards = DC.make_guard()
plain = SyncerEngine(cfg=SyncerConfig(outer_arithmetic=1), bounds=DV.BOUNDS)
differ = 0
for r in range(4):
    envs, packets = [], {}
    for node in range(boxes):
        gain = 6.0 if node == 5 else 1.0
        snap = st.pub.float().reshape(-1) + (DV.vec(f"rt {r} {node}", n, 0.004) + np.float32(0.002)) * np.float32(gain)
        kw = dict(run_epoch=0, term=1, fragment_id=0, version=st.version, node_id=node, incarnation=1, offer_id=f"{node}-{r}")
        blob = R.encode(snap, **kw, keys=list(layout.key_order))
        envs.append(Envelope(**kw, c_tokens=24, c_steps=24, base_digest=st.digest,
                             lanes=(LanePacket(R.FAMILY, 1.0, 0.0, cid_of(blob), "", len(blob), 0),)))
        packets[(f"{node}-{r}", R.FAMILY)] = (blob, b"")
    cohort = Cohort(fragment_id=0, version=st.version, envelopes=tuple(envs), packets=packets,
                    weights={e.offer_id: 1.0 for e in envs}, owners=0)
    cg = guarded.compute(st, cohort, version=st.version + 1, views=views)
    cp = plain.compute(st, cohort, version=st.version + 1, views=views)
    same = str(cg.publication.digest) == str(cp.publication.digest)
    differ += int(not same)
    stats = {k: v for k, v in (cg.publication.stats or {}).items() if "guard" in k}
    print(f"round {r}: guarded halt {cg.halt}; guard statistics in the publication {stats}; "
          f"guarded state digest equals the plain mean's: {same}")
    st.pub, st.version, st.digest = cg.publication.pub_new.reshape(-1).clone(), st.version + 1, str(cg.publication.digest)
print(f"{differ} of 4 guarded router versions are not the state a replay without guards rebuilds")
