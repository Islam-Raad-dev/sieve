"""TabPFN availability check (A3). TabPFN is optional and experimental (T-024)."""

from __future__ import annotations

import importlib.util


def tabpfn_status() -> tuple[bool, str | None]:
    """Return (available, reason). Never imports TabPFN itself (it is heavy)."""
    if importlib.util.find_spec("tabpfn") is None:
        return False, "TabPFN is not installed (optional, see requirements-optional.txt)."
    return True, None
