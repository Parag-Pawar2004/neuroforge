"""Documentation contract: every diagnostic code emitted by the code base is documented."""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_every_code_in_source_is_documented():
    used = set()
    for p in (ROOT / "src").rglob("*.py"):
        used |= set(re.findall(r'"(NF\d{4})"', p.read_text()))
    docs = (ROOT / "docs" / "error-codes.md").read_text()
    missing = sorted(c for c in used if c not in docs)
    assert not missing, f"undocumented codes: {missing}"
    assert len(used) >= 25


def test_every_op_has_a_docs_entry_and_explain_card():
    from neuroforge.ops import REGISTRY

    for name, spec in REGISTRY.items():
        assert spec.description.strip() and spec.explain.strip(), name
