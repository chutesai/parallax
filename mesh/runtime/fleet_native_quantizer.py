"""Initialize the main pair8 fold controls from the rank's signed recipe."""
import os

from mesh.runtime.join_control_pack import require
from mesh.wire.status import DynStatus as D


def check(hysteresis):
    from mesh.model import federated_relora as main
    try:
        matches = (main._ternary_24_enabled() and main._ternary_24_pattern() == 'pair8'
            and main._ternary_24_hysteresis() == hysteresis)
    except ValueError:
        matches = False
    require(matches, D.REFUSED_POLICY, 'main pair8 controls differ from the signed owner recipe')


def initialize(hysteresis):
    """Supply missing controls once at native attach, before model allocation."""
    from mesh.model.federated_relora import TERNARY_HYSTERESIS_MAX
    require(type(hysteresis) is float and 0 <= hysteresis <= TERNARY_HYSTERESIS_MAX, D.REFUSED_POLICY)
    expected = {'MESH_TERNARY_24': '1', 'MESH_TERNARY_24_PATTERN': 'pair8',
        'MESH_TERNARY_24_HYSTERESIS': str(hysteresis)}
    for key, value in expected.items():
        inherited = os.environ.get(key, value).strip()
        if key == 'MESH_TERNARY_24_HYSTERESIS':
            try:
                compatible = float(inherited) == hysteresis
            except ValueError:
                compatible = False
        elif key == 'MESH_TERNARY_24_PATTERN':
            compatible = (inherited or 'pair8') == value
        else:
            compatible = inherited == value
        require(compatible, D.REFUSED_POLICY, 'inherited pair8 controls differ from the signed owner recipe')
    for key, value in expected.items():
        os.environ.setdefault(key, value)
    check(hysteresis)


def initialize_mlx(sync):
    from mesh.participant.backends.mlx_native.owner_optimizer import policy
    execution = policy(sync)
    if execution is not None and execution['v'] == 2:
        initialize(execution['fold']['hysteresis'])
