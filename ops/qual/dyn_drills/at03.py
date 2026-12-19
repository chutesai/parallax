"""AT-3 acceptance plan; source fixtures remain owned by their packages."""
from .model import Drill

HISTORICAL_DRILL = Drill(
    'AT-3',
    ('A1', 'A2', 'B', 'E0', 'G', 'K', 'L1', 'L2'),
    ('tests/qual/dyn_drills/test_cases.py::test_AT3_two_joiners_read_and_train_same_source_address',),
    ('C-RC2-13', 'C-RC2-26', 'C-RC2-27'),
    ('Two local participants share a source address; actual shared SNAT and container isolation require a Linux '
     'network namespace/container host. This loopback surrogate does not qualify the SNAT pass line.',),
)


# Default dispatch calls the sole production registry; old authorities are historical.
from .model import production_drill
DRILL = production_drill('AT-3')
