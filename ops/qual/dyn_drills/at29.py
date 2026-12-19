"""AT-29: reuse merged package tests; fixture cells remain explicit."""
from .model import Drill, FIXTURE_RELEASE, E_AUTHORITY, I_AUTHORITY, Q_AUTHORITY

HISTORICAL_DRILL = Drill(
    "AT-29",
    ('A1', 'R0', 'E0', 'E', 'G', 'K', 'J', 'I', 'F', 'Q', 'L3', 'L4'),
    ("tests/dyn/q/test_relays.py","tests/dyn/q/test_moves.py","tests/dyn/l4/test_placement.py",),
    ("C-RC2-37","C-RC2-45",),
    ("Probe and placement inputs are fixture-produced; no live AutoNAT traversal or end-to-end network shard-copy claim.",),
    timeout_s=600,
    test_authority=FIXTURE_RELEASE + Q_AUTHORITY,
)


# Default dispatch calls the sole production registry; old authorities are historical.
from .model import production_drill
DRILL = production_drill('AT-29')
