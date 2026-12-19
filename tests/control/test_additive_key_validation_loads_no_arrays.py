"""Validating a run object that seals ``legacy_trunk_home.publication_additive`` loads no numerical library.

``trunk_authority.validate`` took the key's three integers through ``mesh.runtime.trunk_syncer.pub_additive``,
which imports numpy. Every process that decodes a run object then got numpy and, on Linux, its pool of one
thread per core: the admission service and each validator signer of the paired 1,024 rungs had 25 more threads
and 9 to 10 MiB more with the key sealed (an unpublished measurement). The rule is now in
``mesh.control.publication_additive_rule``; the arithmetic keeps numpy and takes the rule from there.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]

_PROBE = r"""
import sys
from mesh.control import trunk_authority as TA
cfg = {"publication_additive": {"v": 1, "per_block": 205, "value_bits": 1}}
# the same statements validate() runs for the key (the whole function needs a whole run object)
import inspect, textwrap
src = inspect.getsource(TA.validate)
start = src.index('if "publication_additive" in cfg:')
end = src.index('if cfg.get("install_on_turn")', start)
block = textwrap.dedent(src[start:end])
exec(compile(block, "validate-publication_additive", "exec"), {"cfg": cfg, "_reject": TA._reject})
print("numpy" in sys.modules, "mesh.runtime.trunk_syncer" in sys.modules)
"""


def test_validating_the_sealed_additive_key_imports_no_numpy():
    out = subprocess.run([sys.executable, "-c", _PROBE], cwd=str(ROOT), capture_output=True, text=True, timeout=120)
    assert out.returncode == 0, out.stderr[-2000:]
    assert out.stdout.split() == ["False", "False"], (
        "validating legacy_trunk_home.publication_additive loaded numpy / the trunk syncer package: " + out.stdout)


def test_the_rule_is_the_same_object_in_both_modules_and_refuses_what_it_refused():
    from mesh.control import publication_additive_rule as rule
    from mesh.runtime.trunk_syncer import pub_additive
    for name in rule.__all__:
        assert getattr(pub_additive, name) is getattr(rule, name), name
    got = rule.validate_sealed({"v": 1, "per_block": 205, "value_bits": 1})
    assert got.mode == "add:205:1" and got.stats() == {"xadd": 1.0, "xadd_per_block": 205.0, "xadd_form": 1.0}
    assert rule.parse_mode("add:205:1") == got and rule.mode_of_record_stats({"pub.xadd": 1.0, "pub.xadd_per_block": 205.0, "pub.xadd_form": 1.0}) == "add:205:1"
    for bad in ({"v": 2, "per_block": 205, "value_bits": 1}, {"v": 1, "per_block": 0, "value_bits": 1},
                {"v": 1, "per_block": 205, "value_bits": 3}, {"v": 1, "per_block": 205}, {"v": 1, "per_block": 205, "value_bits": 1, "x": 1}):
        with pytest.raises(rule.AdditiveError):
            rule.validate_sealed(bad)
    assert rule.from_sealed({"legacy_trunk_home": {}}) is None
