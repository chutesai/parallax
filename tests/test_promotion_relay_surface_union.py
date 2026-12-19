"""PromotionRelaySurface.get_heads unions every relay (soak finding F14)."""
import json

from mesh.runtime import promotion_relay as pr


class _State:
    def __init__(self, items):
        self.items = [type("I", (), {"key": k, "record_json": v})() for k, v in items]


class _Stub:
    def __init__(self, rows, fail=False):
        self.rows, self.fail = rows, fail

    def GetPromotionHeads(self, query, timeout=None):
        if self.fail:
            raise RuntimeError("relay down")
        keys = set(query.keys)
        return _State([(k, v) for k, v in self.rows.items() if not keys or k in keys])


def _surface(stubs):
    s = pr.PromotionRelaySurface.__new__(pr.PromotionRelaySurface)
    s.run_id, s.stubs = "run", stubs
    return s


def test_union_prefers_highest_writer_term_and_skips_dead_relays():
    a = {"promotion_intent:slot=1": json.dumps({"writer_term": 2, "adopter_node": 3})}
    b = {"promotion_intent:slot=1": json.dumps({"writer_term": 3, "adopter_node": 4}),
         "holder_drained:slot=1": json.dumps({"writer_term": 3})}
    s = _surface({"a": _Stub(a), "dead": _Stub({}, fail=True), "b": _Stub(b)})
    heads = s.get_heads(["promotion_intent:slot=1", "holder_drained:slot=1"])
    assert json.loads(heads["promotion_intent:slot=1"])["adopter_node"] == 4
    assert "holder_drained:slot=1" in heads


def test_all_relays_down_is_a_read_failure():
    s = _surface({"a": _Stub({}, fail=True), "b": _Stub({}, fail=True)})
    try:
        s.get_heads(["x"])
    except RuntimeError as exc:
        assert "every relay" in str(exc)
    else:
        raise AssertionError("expected a read failure")
