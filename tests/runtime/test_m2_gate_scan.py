"""The reading of the source for library reductions (review finding M2).

The gate read the TEXT of each module with one regular expression. An independent review named six ways a
library reduction passes that reading. Each is a small piece of source here. `OLD_FORBIDDEN` and
`_old_caught` are the reading as it was (kept as a record: the first test shows which samples it missed);
the syntax tree reader in `tests/runtime/runtime_gate.py` must catch every one.
"""
from __future__ import annotations

import re

import pytest

# ---- the reading as it was (tests/runtime/test_cross_host_gate.py before this change) -----------------
OLD_FORBIDDEN = re.compile(
    r"torch\.dot\(|torch\.linalg\.|\.norm\(|torch\.sum\(|torch\.mean\(|\.mean\(\)|\.std\(|\.var\(|torch\.matmul\(|torch\.bmm\(|"
    r"torch\.einsum\(|np\.dot\(|np\.vdot\(|np\.inner\(|np\.matmul\(|np\.einsum\(|np\.linalg\.norm\(|\S @ \S"
)
MERGE = "mesh/runtime/trunk_syncer/merge.py"
OLD_ALLOWED = ((MERGE, "w.sum()", "weighted_consensus_rda: a dense test oracle, not the production merge"),)


def _old_caught(source: str, rel: str = MERGE) -> bool:
    for line in source.splitlines():
        code = line.split("#", 1)[0]
        if OLD_FORBIDDEN.search(code) and not any(rel == f and text in line for f, text, _why in OLD_ALLOWED):
            return True
    return False


# ---- the six classes: (class, name, source) --------------------------------------------------------------------
SAMPLES = (
    (1, "sum()", "s = x.sum()"),
    (1, "sum(dim)", "s = x.sum(dim=0)"),
    (1, "mean(dim)", "m = x.mean(dim=0)"),
    (1, "method matmul", "p = a.matmul(b)"),
    (1, "method bmm", "p = a.bmm(b)"),
    (1, "method dot", "p = a.dot(b)"),
    (1, "torch.mm", "import torch\np = torch.mm(a, b)"),
    (1, "torch.mv", "import torch\np = torch.mv(a, b)"),
    (1, "torch.addmm", "import torch\np = torch.addmm(c, a, b)"),
    (1, "cosine_similarity", "import torch\nc = torch.cosine_similarity(a, b, dim=0)"),
    (1, "prod", "p = x.prod()"),
    (1, "cumsum", "c = x.cumsum(0)"),
    (2, "import torch as th", "import torch as th\ns = th.dot(a, b)"),
    (2, "import numpy as n", "import numpy as n\ns = n.dot(a, b)"),
    (2, "from numpy import dot", "from numpy import dot\ns = dot(a, b)"),
    (2, "from numpy import dot as d", "from numpy import dot as d\ns = d(a, b)"),
    (2, "th.einsum", "import torch as th\ns = th.einsum('i,i->', a, b)"),
    (2, "getattr(torch, 'dot')", "import torch\ns = getattr(torch, 'dot')(a, b)"),
    (2, "getattr with a variable name", "import torch\ns = getattr(torch, name)(a, b)"),
    (2, "from torch import linalg as la", "from torch import linalg as la\nn = la.vector_norm(t)"),
    (2, "functional alias", "import torch.nn.functional as F\nu = F.normalize(t, dim=0)"),
    (2, "stored under another name", "import numpy as n\n_d = n.dot\ns = _d(a, b)"),
    (3, "@ without spaces", "g = a@b"),
    (3, "@=", "a @= b"),
    (3, "space before the bracket", "import torch\ns = torch.dot (a, b)"),
    (3, "call over two lines", "import torch\ns = (torch\n     .dot(a, b))"),
    (4, "np.mean", "import numpy as np\nm = np.mean(x)"),
    (4, "np.std", "import numpy as np\nm = np.std(x)"),
    (4, "np.var", "import numpy as np\nm = np.var(x)"),
    (4, "np.median", "import numpy as np\nm = np.median(x)"),
    (4, "np.tensordot", "import numpy as np\nm = np.tensordot(a, b, axes=1)"),
    (4, "np.linalg.svd", "import numpy as np\nu, s, v = np.linalg.svd(a)"),
    (4, "np.linalg.qr", "import numpy as np\nq, r = np.linalg.qr(a)"),
    (4, "np.linalg.lstsq", "import numpy as np\nr = np.linalg.lstsq(a, b)"),
    (4, "np.linalg.vector_norm", "import numpy as np\nr = np.linalg.vector_norm(a)"),
    (4, "np.linalg.matrix_norm", "import numpy as np\nr = np.linalg.matrix_norm(a)"),
    (4, "np.sum single precision", "import numpy as np\ns = np.sum(f32_arr)"),
    (4, "np.sum asked in single precision", "import numpy as np\ns = np.sum(x, dtype=np.float32)"),
    (4, "np.add.reduce", "import numpy as np\ns = np.add.reduce(x)"),
    (6, "an allowed text in a comment", "import torch\nx = torch.dot(a, b)  # w.sum()"),
)
# The samples the reading as it was DID catch (found by running it: an unpublished measurement).
# The review listed `np.std(` and `np.var(` among the missed ones; the old patterns `\.std\(` and `\.var\(` match them.
OLD_CAUGHT = {"np.std", "np.var"}


def _new():
    from tests.runtime import runtime_gate as RG
    return RG


def test_the_reading_as_it_was_missed_these():
    """A record of the review's claim, sample by sample (this case passes before and after the change)."""
    missed = {name for _c, name, src in SAMPLES if not _old_caught(src)}
    caught = {name for _c, name, src in SAMPLES} - missed
    assert caught == OLD_CAUGHT, f"caught by the old reading: {sorted(caught)}"
    for cls in (1, 2, 3, 4, 6):
        assert any(c == cls and n in missed for c, n, _s in SAMPLES), f"class {cls}: no sample was missed"


@pytest.mark.parametrize("cls,name,src", SAMPLES, ids=[f"class{c}-{n}" for c, n, _s in SAMPLES])
def test_the_syntax_reader_catches(cls, name, src):
    found = _new().scan_source(src, MERGE)
    assert found, f"class {cls} ({name}) passes the reader:\n{src}"


def test_an_allowed_text_in_a_comment_allows_nothing():
    """Class 6. An allowed entry names (file, function, text of the node); a comment is not a node."""
    RG = _new()
    src = "import torch\ndef weighted_consensus_rda(a, b, w):\n    x = torch.dot(a, b)  # w.sum()\n    return x\n"
    allowed = {(MERGE, "weighted_consensus_rda", "w.sum()")}
    left = [f for f in RG.scan_source(src, MERGE) if f.key() not in allowed]
    assert [f.text for f in left] == ["torch.dot(a, b)"] and left[0].function == "weighted_consensus_rda"


def test_comments_and_docstrings_are_not_code():
    RG = _new()
    src = 'import torch\ndef f(a):\n    """`.norm()` and `torch.dot`: prose; g = a @ b."""\n    # s = torch.dot(a, a); m = a.mean()\n    return a  # a @ a\n'
    assert RG.scan_source(src) == []


def test_what_the_rule_itself_uses_is_not_a_finding():
    RG = _new()
    for good in ("import numpy as np\ntotal = np.sum(x * y, dtype=np.float64)", "s = f64_dot(a, b)", "n = f64_norm(t)",
                 "from dataclasses import dataclass\n@dataclass\nclass C:\n    x: int = 0", "x = a.max()",
                 "import math\nn = math.prod(shape)", "import statistics\nm = statistics.median(vals)", "t = sum(vals)"):
        assert RG.scan_source(good) == [], good
    # ... but only through NumPy and only with the double precision type written in the call
    for bad in ("import numpy as np\ntotal = np.sum(x * y)", "import torch\ntotal = torch.sum(x, dtype=torch.float64)",
                "total = x.sum(dtype=np.float64)"):
        assert RG.scan_source(bad), bad


def test_the_finding_names_its_function_and_its_text():
    RG = _new()
    src = "import torch as th\nclass K:\n    def m(self, a,\n          b):\n        return th.dot(a,\n                      b)\nv = a @ b\n"
    got = sorted((f.function, f.text, f.line) for f in RG.scan_source(src, "x.py"))
    assert got == [("<module>", "a @ b", 7), ("K.m", "th.dot(a, b)", 5)]


# ---- class 5: a helper in a module nobody listed ---------------------------------------------------------------
CHECKED_SRC = "from mesh.other.helpers import total, harmless\nfrom mesh.other import tools as T\n\ndef use(x):\n    return total(x) + harmless(x) + T.inner_product(x, x)\n"
HELPERS_SRC = "import numpy as n\n\ndef total(x):\n    return float(n.dot(x, x))\n\ndef harmless(x):\n    return x + 1\n\ndef unused(x):\n    return x.sum()\n"
TOOLS_SRC = "def inner_product(a, b):\n    return a @ b\n"


def test_class_5_the_old_reading_sees_nothing_in_the_checked_module():
    assert not _old_caught(CHECKED_SRC, "mesh/checked/mod.py")


def test_class_5_a_reduction_in_an_imported_helper_of_an_unchecked_module_is_found():
    RG = _new()
    sources = {"mesh/checked/mod.py": CHECKED_SRC, "mesh/other/helpers.py": HELPERS_SRC, "mesh/other/tools.py": TOOLS_SRC}
    assert RG.scan_source(CHECKED_SRC) == []                      # nothing in the checked module itself
    got = RG.imported_helper_findings("mesh/checked/mod.py", {"mesh/checked/mod.py"}, sources=sources)
    assert sorted((local, f.file, f.function, f.text) for local, f in got) == [
        ("T.inner_product", "mesh/other/tools.py", "inner_product", "a @ b"),
        ("total", "mesh/other/helpers.py", "total", "n.dot(x, x)"),
    ]
    # a helper in a module that IS checked is read there, not twice
    assert RG.imported_helper_findings("mesh/checked/mod.py", {"mesh/checked/mod.py", "mesh/other/helpers.py", "mesh/other/tools.py"},
                                       sources=sources) == []


def test_class_5_on_the_real_tree_the_helper_of_the_review_is_seen():
    """`trunk_chain._finite_stats` (reached from `syncer.csrc_lane_stats`) holds a BLAS dot product: the
    module is in the gate's list now, and the reader finds the node."""
    RG = _new()
    found = [f for f in RG.scan_file("mesh/runtime/backbone/trunk_chain.py") if f.function == "_finite_stats"]
    assert [f.text for f in found] == ["np.dot(flat, flat)"]
    # one level of imports from the trunk's outer step reaches the encoder module's library debt scale
    got = RG.imported_helper_findings("mesh/runtime/trunk_syncer/outer.py", {"mesh/runtime/trunk_syncer/outer.py"})
    assert any(f.function == "maximum_debt_scale_for_stale_cap" and "torch.dot" in f.text for _l, f in got)
