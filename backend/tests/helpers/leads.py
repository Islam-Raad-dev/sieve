"""Synthetic leads for A4 tests: small, seeded, with a known signal and a pure-noise column."""

from __future__ import annotations

import numpy as np
import pandas as pd


def make_leads(n: int = 400, seed: int = 1, *, leaky: bool = False) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(
        {
            "industry": rng.choice(["tech", "retail", "health"], n),
            "lead_source": rng.choice(["web", "ref", "ad", "event"], n),
            "company_size": rng.integers(5, 500, n),
            "noise": rng.normal(size=n),
        }
    )
    p = (
        0.12
        + 0.3 * (df.industry == "tech")
        + 0.25 * (df.lead_source == "ref")
        + 0.0004 * df.company_size
    )
    df["converted"] = (rng.random(n) < p).astype(int)
    if leaky:
        df["deal_signed"] = df["converted"]  # a column that is the target in disguise
    return df


def to_csv_bytes(df: pd.DataFrame) -> bytes:
    return df.to_csv(index=False).encode("utf-8")
