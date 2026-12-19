"""tests/data is not a package: put THIS tree's root first so ``mesh`` and
``ops`` resolve to the checkout under test, never to an editable install of
another checkout (the runtime/ops packages insert the root themselves)."""
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
