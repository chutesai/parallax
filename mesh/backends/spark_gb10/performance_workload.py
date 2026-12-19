"""Explicit synthetic workload control matching truth-r1 condition (e).

Only document lengths are replayed; no private corpus/token data are packaged.
Routing replacement is confined to this opt-in smoke fixture.
"""
from contextlib import contextmanager
import contextvars
import types

# From spark_truth/tree/truth/documents.json, provisional-mix-v0 ordered
# windows; manifest 4857c1a9ec62448c1bcb9d1fd7574dc804d1f4f7ddd861cd8aed6c4a88bd3fca.
LAYOUTS = (
    (4096,), (4015,81), (642,666,118,1150,706,411,403), (4096,), (4096,), (4096,), (4096,),
    (455,1449,241,73,1120,434,202,122), (1533,2563), (1172,167,2007,750), (4096,),
    (85,399,1007,1127,262,326,729,161), (213,3883), (518,1623,613,796,546),
    (1867,1218,625,386), (120,568,311,908,604,434,954,85,112), (982,191,716,1601,479,127),
    (2095,567,280,893,261), (4096,), (16,389,318,68,460,1163,774,908), (1077,719,2300),
    (387,2412,1297), (4096,), (4096,), (4096,), (4096,), (378,421,901,526,1870),
    (4096,), (3366,730), (4096,), (2125,1971), (970,407,702,2017))


def lengths_for_batch(batch_id, condition):
    if condition == 'smoke': return ((1024,)*4,)*16
    if condition != 'e': raise ValueError('unknown workload condition')
    return tuple(LAYOUTS[((batch_id-1)*16+row) % len(LAYOUTS)] for row in range(16))


@contextmanager
def balanced_routing(model):
    import numpy as np
    import torch
    from unittest.mock import patch
    from mesh.model import router as router_module
    active = contextvars.ContextVar('sparkperf_router')
    original = router_module.quantile_balancing_dual_update
    routers = []
    plans = {}
    for moe in model.moes:
        router = moe.router
        rng = np.random.default_rng(10101+moe.layer_id)
        plan = np.arange(4096*10).reshape(4096, 10) % 96
        plan = rng.permutation(96)[plan[rng.permutation(4096)]]
        plans[id(router)] = torch.as_tensor(plan, device=next(router.parameters()).device, dtype=torch.int64)
        old = router.forward
        def routed(self, *args, _old=old, **kwargs):
            token = active.set(id(self))
            try: return _old(*args, **kwargs)
            finally: active.reset(token)
        router.forward = types.MethodType(routed, router)
        routers.append((router, old))
    def selected(scores, k, beta, *, update_beta=True):
        _, target = original(scores, k, beta, update_beta=update_beta)
        return plans[active.get()], target
    try:
        with patch.object(router_module, 'quantile_balancing_dual_update', selected): yield
    finally:
        for router, old in routers: router.forward = old
