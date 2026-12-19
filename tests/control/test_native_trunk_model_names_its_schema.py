"""The validator of the signed native trunk model origin names the schema module it calls.

`mesh/control/native_trunk_model.py` called `S.is_native_owner_layout(run)` without importing `S`: a run
object whose `native_trunk_model` policy passed every earlier check of `validate` raised `NameError` instead
of being judged (found by the ninth integration shift; ten test files of the slow directories hit it).
"""
import pytest

from mesh.control import native_trunk_model as NTM
from mesh.control import schema as S
from mesh.wire import ids
from mesh.wire.status import DynError, DynStatus as D


def _cid(n: int) -> bytes:
    return ids.CID_PREFIX + bytes([n]) * 32


def _run(layout):
    run = {
        'native_trunk_model': {'v': 1, 'mode': NTM.MODE, 'export_cid': _cid(1), 'layout_cid': _cid(2), 'index_cid': _cid(3)},
        'native_exports_cid': _cid(4),
        'execution_profile': 'production',
    }
    if layout is not None:
        run['native_owner_layout'] = layout
    return run


def test_the_policy_is_well_formed_for_every_earlier_check():
    assert all(ids.is_cid(_cid(i)) for i in (1, 2, 3, 4))


def test_a_run_without_a_native_owner_layout_is_refused_by_name_not_by_an_undefined_name():
    with pytest.raises(DynError) as e:
        NTM.validate(_run(None))
    assert e.value.status == D.REFUSED_POLICY
    assert 'invalid signed native trunk model origin' in str(e.value)


def test_a_run_with_a_native_owner_layout_gets_past_the_origin_check():
    layout = sorted(S.NATIVE_OWNER_LAYOUTS)[0]
    try:
        policy = NTM.validate(_run(layout))
    except DynError as exc:
        # the state paging policy that follows may refuse this small run object; the origin check must not
        assert 'invalid signed native trunk model origin' not in str(exc)
    else:
        assert policy['mode'] == NTM.MODE


def test_optional_judges_a_present_policy_the_same_way():
    with pytest.raises(DynError):
        NTM.optional(_run(None))
