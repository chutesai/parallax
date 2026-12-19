"""AT-30: reuse merged package tests; fixture cells remain explicit."""
from .model import Drill, FIXTURE_RELEASE, E_AUTHORITY, I_AUTHORITY, Q_AUTHORITY

HISTORICAL_DRILL = Drill(
    "AT-30",
    ('A1', 'R0', 'E0', 'E', 'G', 'K', 'J', 'I', 'F', 'Q', 'L3', 'L4'),
    ("tests/qual/dyn_drills/test_cases.py::test_AT30_real_relay_process_kill_restart","tests/dyn/q/test_death.py","tests/dyn/q/test_window.py","tests/dyn/l4/test_trunk_epoch_floor.py",),
    ("C-RC2-37","C-RC2-45","C-RC2-47",),
    ("Real relay processes are killed/restarted by Q; replica bytes use Q ByteReplicas and failure/receipt producers. Origin tile rebuild remains a Q-G ask; double-loss FROZEN is reported, no rollback claimed.",),
    timeout_s=960,
    test_authority=FIXTURE_RELEASE + Q_AUTHORITY,
)


# Default dispatch calls the sole production registry; old authorities are historical.
from .model import production_drill
DRILL = production_drill('AT-30')
