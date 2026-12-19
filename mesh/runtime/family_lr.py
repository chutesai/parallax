"""Live family LR scales for optimizer groups fixed at sealed construction.

LR = m * sched(T) * mesh_lr_mult * min(4, live[family] * live[family@layer] * sealed[family]).
Routed experts have no LR family and use the existing expert multiplier.
"""
import math
import os
import re

from mesh.runtime.param_families import is_gdn2_name, is_gdn2_tiny
from mesh.runtime.lambda_seal import lambda_seal_active, LambdaSealRefusal

FAMILIES = ("gdn2_tiny", "gdn2_matrix", "attention", "shared", "latent", "router", "head")
GDN2_FAMILIES = ("gdn2_tiny", "gdn2_matrix")


def parse_family_key(key):
    """Validate syntax; model R-layer membership is checked at install."""
    if key in FAMILIES:
        return key, None
    match = re.fullmatch(r"(gdn2_tiny|gdn2_matrix)@(0|[1-9][0-9]*)", key)
    if match is None:
        raise ValueError(f"unknown LR family/scope: {key}")
    return match[1], int(match[2])


def lr_family_of(name, ndim, gdn2_layers, base_family):
    if base_family == "routed" or (".experts." in name and ".shared_experts." not in name):
        return None
    # Clip's exact layer predicate has priority over telemetry name buckets.
    if is_gdn2_tiny(name, ndim, gdn2_layers):
        return "gdn2_tiny"
    if is_gdn2_name(name, gdn2_layers):
        return "gdn2_matrix"
    if base_family in ("shared", "latent", "router"):
        return base_family
    if any(tag in name for tag in (".latent_shared_mixer.", ".shared_latent_down.", ".shared_latent_up.")):
        return "latent"
    if base_family in ("tied_head", "logit_scale", "embedding", "lm_head"):
        return "head"
    if base_family in ("attention", "msa_index"):
        return "attention"
    return None


def sealed_tiny_multiplier():
    raw = os.environ.get("MESH_GDN2_TINY_LR_MULT", "").strip()
    value = float(raw) if raw else 1.0
    if value != 1.0 and not lambda_seal_active():
        raise LambdaSealRefusal("family_lr requires MESH_LAMBDA_SEAL=1 static family groups")
    high = 1.0
    if not math.isfinite(value) or not 0 < value <= high:
        raise LambdaSealRefusal(f"MESH_GDN2_TINY_LR_MULT must be in (0, {high:g}]")
    return value


class FamilyLR:
    def __init__(self):
        self.live = dict.fromkeys(FAMILIES, 1.0)
        self.sealed_tiny = 1.0
        self.gdn2_layers = None

    @property
    def multipliers_active(self):
        return any(self.multiplier(f) != 1.0 for f in self.live)

    def bind_layers(self, layers):
        self.gdn2_layers = set(layers)
        self.install(self.live)

    def install(self, fields=None, *, restoring=False):
        fields = fields or {}
        live = dict.fromkeys(FAMILIES, 1.0)
        for family, value in fields.items():
            _, layer = parse_family_key(family)
            if layer is not None and not lambda_seal_active():
                raise LambdaSealRefusal("family_lr requires MESH_LAMBDA_SEAL=1 static family groups")
            if layer is not None and not restoring and (self.gdn2_layers is None or layer not in self.gdn2_layers):
                raise ValueError(f"family_lr scope {family} is not a GDN2 (R) layer of the built model")
            if isinstance(value, bool) or not isinstance(value, (float, int)) or not math.isfinite(value) or not 0 < value <= 4:
                raise ValueError("family LR multiplier must be in (0, 4]")
            live[family] = float(value)
        if (any(v != 1.0 for v in live.values()) or any("@" in f for f in live)) and not lambda_seal_active():
            raise LambdaSealRefusal("family_lr requires MESH_LAMBDA_SEAL=1 static family groups")
        self.live = live

    def multiplier(self, family, layer=None):
        if family in (None, "none"):
            return 1.0
        family, scoped_layer = parse_family_key(family)
        layer = scoped_layer if scoped_layer is not None else layer
        value = self.live[family] * self.live.get(f"{family}@{layer}", 1.0)
        return min(4.0, value * (self.sealed_tiny if family == "gdn2_tiny" else 1.0))

    def snapshot(self):
        return dict(live={f: v for f, v in self.live.items() if "@" not in f or v != 1.0}, sealed_tiny=self.sealed_tiny)

    def restore(self, saved):
        tiny = float(saved.get("sealed_tiny", 1.0))
        if tiny != 1.0 and not lambda_seal_active():
            raise LambdaSealRefusal("family_lr requires MESH_LAMBDA_SEAL=1 static family groups")
        if not math.isfinite(tiny) or not 0 < tiny <= 1:
            raise ValueError("invalid checkpoint sealed tiny LR multiplier")
        if tiny != self.sealed_tiny:
            raise ValueError("checkpoint MESH_GDN2_TINY_LR_MULT differs from launch seal")
        self.install(saved.get("live", {}), restoring=self.gdn2_layers is None)


def split_groups(groups, families, layers=None):
    result = []
    for group in groups:
        buckets = {}
        for p in group["params"]:
            family = families.get(id(p))
            layer = (layers or {}).get(id(p)) if family in GDN2_FAMILIES else None
            buckets.setdefault((family, layer), []).append(p)
        for (family, layer), params in buckets.items():
            scoped = {**group, "params": params, "mesh_lr_family": family or "none"}
            if layer is not None:
                scoped["mesh_lr_layer"] = layer
            result.append(scoped)
    return result
