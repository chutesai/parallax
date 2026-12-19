#!/usr/bin/env python3
"""Create an independent full inference state census with the real model factory.

CPU/meta construction only. A production R-layer config REQUIRES the NVIDIA
backend and refuses fallback; run in the qualified runtime with its dependencies.
Input is the exact MeshModelConfig JSON object, not a training args dictionary.

Router family (NEXT.md section 3): the census must be built the way the fleet
builds the model. Pass ``--router-family on|off`` explicitly or ``--wrappers
<release>/WRAPPERS.json`` to take the sealed fleet-wide value; a release whose
wrappers disagree is refused. Without either, the caller's environment decides
(the pre-family behaviour).
"""
import argparse
import hashlib
import json
import os
from pathlib import Path

ROUTER_FAMILY_ENV = {'MESH_TRUNK_ROUTER_FAMILY': '1', 'MESH_ROUTER_FAA': '0'}


def router_family_from_wrappers(path):
    """The sealed fleet-wide router-family setting of a release's WRAPPERS.json."""
    rows = json.loads(Path(path).read_text())['wrappers'].values()
    flags = {row['env'].get('MESH_TRUNK_ROUTER_FAMILY', '0') for row in rows}
    if len(flags) != 1:
        raise ValueError('wrappers disagree on MESH_TRUNK_ROUTER_FAMILY: ' + str(sorted(flags)))
    family = flags.pop() == '1'
    if family and any(row['env'].get('MESH_ROUTER_FAA', '0') != '0' for row in rows):
        raise ValueError('router family sealed with Router FAA still on')
    return family


def generate(config_bytes, *, run_id, generation, attention_mode='dense', router_family=None):
    import torch
    from mesh.model.config import MeshModelConfig
    from mesh.model.hybrid import MeshModel
    from mesh.runtime.relay_model_export import coverage_for_mesh_model
    config=MeshModelConfig(**json.loads(config_bytes))
    saved={k: os.environ.get(k) for k in ('MESH_REQUIRE_FAST_GDN2', *ROUTER_FAMILY_ENV)}
    old_dtype=torch.get_default_dtype()
    try:
        if config.recurrent_backend == 'gdn2' and 'R' in config.hybrid_override_pattern:
            os.environ['MESH_REQUIRE_FAST_GDN2']='1'
        if router_family is not None:
            # Construct the routers exactly as the sealed fleet does: the family's
            # fp32 gate/bias ABI and the averaged-bias export policy come from the module.
            os.environ['MESH_TRUNK_ROUTER_FAMILY']='1' if router_family else '0'
            if router_family:
                os.environ['MESH_ROUTER_FAA']='0'
        # Match trainer construction: general tensors BF16; explicit FP32
        # recurrence controls and buffers retain their declared ABI.
        torch.set_default_dtype(torch.bfloat16)
        with torch.device('meta'):
            model=MeshModel(config)
        coverage=coverage_for_mesh_model(model,run_id=run_id,generation=generation,
            model_config_sha256=hashlib.sha256(config_bytes).hexdigest(), attention_mode=attention_mode)
        policy=coverage.get('inference_policy') or {}
        if bool(router_family) != (policy.get('router_weight_source') == 'trunk_router_avg') and router_family is not None:
            raise RuntimeError('census inference policy does not match the requested router family')
        return coverage
    finally:
        torch.set_default_dtype(old_dtype)
        for key, value in saved.items():
            if value is None:os.environ.pop(key,None)
            else:os.environ[key]=value


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model-config',required=True)
    p.add_argument('--run-id',required=True)
    p.add_argument('--generation',required=True)
    p.add_argument('--output',required=True)
    p.add_argument('--attention-mode',choices=('dense','sparse'),default='dense',help='Explicit inference policy; sparse does not assert measured selector readiness')
    p.add_argument('--router-family',choices=('on','off'),default=None,help='NEXT.md section 3 router parameter-average family (fp32 gates + bias, router_bias_policy=averaged)')
    p.add_argument('--wrappers',default=None,help='release WRAPPERS.json: take the sealed fleet-wide router-family value (refused when the wrappers disagree)')
    a=p.parse_args()
    if a.router_family is not None and a.wrappers is not None:
        raise SystemExit('pass --router-family or --wrappers, not both')
    router_family=None
    if a.router_family is not None:
        router_family=a.router_family=='on'
    elif a.wrappers is not None:
        router_family=router_family_from_wrappers(a.wrappers)
    result=generate(Path(a.model_config).read_bytes(),run_id=a.run_id,generation=a.generation,
                    attention_mode=a.attention_mode,router_family=router_family)
    output=Path(a.output);output.parent.mkdir(parents=True,exist_ok=True)
    with output.open('x') as f:
        json.dump(result,f,sort_keys=True,indent=2);f.write('\n')
    print(json.dumps(dict(tensors=len(result['tensors']),experts=len(result['experts']),output=str(output),
                          router_family=router_family)))


if __name__=='__main__':main()
