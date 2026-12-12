"""Generate a realistic 1,200-row synthetic demo dataset for Sieve (T-039).

Usage (from the repo root):
    python scripts/make_demo_leads.py
    python scripts/make_demo_leads.py --verify

Design:
- Exactly 1,200 rows with a ~27-28% conversion rate (within the 25-30% target agreed with A4).
- Matches the column schema and naming of `backend/tests/fixtures/clean_leads.csv`:
  lead_id, account_id, created_at, industry, company_size, lead_source, country,
  pages_visited, emails_opened, days_since_first_touch, converted.
- 240 distinct accounts (5 leads per account), so BOTH stratified splitting (default) and
  optional group splitting (`group_column="account_id"`) comfortably pass the T-047
  default sufficiency gate (>=20 positives and >=20 negatives in every split part, and
  >=5 distinct groups per part for group splits).
- 60/10/10/20 split yields 720 train / 120 calibration / 120 selection / 240 test rows,
  keeping train <= 1,000 rows so TabPFN v2 runs on CPU without hitting its row limit.
- Deterministic output (fixed seed). No real people, PII, or external data.
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import random
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from _common import BACKEND, REPO, venv_python

SEED = 2301
N_ROWS = 1_200
N_ACCOUNTS = 240
DEFAULT_OUT = REPO / "demo" / "demo_leads_1200.csv"

INDUSTRIES = [
    "software",
    "retail",
    "finance",
    "healthcare",
    "education",
    "manufacturing",
]
SOURCES = ["website", "referral", "event", "cold_outreach", "partner"]
COUNTRIES = ["JO", "LB", "AE", "SA", "EG"]
SIZES = ["1-10", "11-50", "51-200", "201-1000"]

BASE_FIELDS = [
    "lead_id",
    "account_id",
    "created_at",
    "industry",
    "company_size",
    "lead_source",
    "country",
    "pages_visited",
    "emails_opened",
    "days_since_first_touch",
    "converted",
]

DEFAULT_FEATURES = [
    "industry",
    "company_size",
    "lead_source",
    "country",
    "pages_visited",
    "emails_opened",
    "days_since_first_touch",
]

_INDUSTRY_EFFECT = {
    "software": 0.45,
    "finance": 0.30,
    "healthcare": 0.15,
    "education": -0.10,
    "retail": -0.25,
    "manufacturing": -0.30,
}
_SOURCE_EFFECT = {
    "referral": 0.95,
    "partner": 0.55,
    "event": 0.15,
    "website": -0.10,
    "cold_outreach": -0.75,
}
_SIZE_EFFECT = {
    "1-10": -0.35,
    "11-50": 0.10,
    "51-200": 0.35,
    "201-1000": 0.25,
}


def generate_rows(n_rows: int = N_ROWS, seed: int = SEED) -> list[dict[str, object]]:
    """Build `n_rows` deterministic synthetic B2B lead rows with ~27-28% conversion rate."""
    rng = random.Random(seed)
    # Assign a mild account-level latent propensity so group splits test real account structure.
    account_effects = [rng.gauss(0.0, 0.35) for _ in range(N_ACCOUNTS)]
    rows: list[dict[str, object]] = []

    for i in range(n_rows):
        account = i % N_ACCOUNTS
        industry = rng.choice(INDUSTRIES)
        size = rng.choice(SIZES)
        source = rng.choice(SOURCES)
        country = rng.choice(COUNTRIES)
        pages = rng.randint(0, 30)
        emails = rng.randint(0, 12)
        days = rng.randint(1, 120)

        # Realistic engagement + segment + mild nonlinear interaction signal (~27-28% positive).
        interaction = 0.65 if (pages >= 14 and emails >= 5) else 0.0
        cold_long_penalty = -0.50 if (source == "cold_outreach" and days > 60) else 0.0
        logit = (
            -3.00
            + 0.065 * pages
            + 0.145 * emails
            - 0.011 * days
            + _INDUSTRY_EFFECT[industry]
            + _SOURCE_EFFECT[source]
            + _SIZE_EFFECT[size]
            + interaction
            + cold_long_penalty
            + account_effects[account]
        )
        prob = 1.0 / (1.0 + math.exp(-logit))
        converted = int(rng.random() < prob)

        # Spread timestamps chronologically across 2025 (monotonic by day index).
        day_offset = (i * 360) // n_rows
        month = 1 + (day_offset // 30)
        day = 1 + (day_offset % 28)

        rows.append(
            {
                "lead_id": f"lead_{i:05d}",
                "account_id": f"acct_{account:04d}",
                "created_at": f"2025-{month:02d}-{day:02d}",
                "industry": industry,
                "company_size": size,
                "lead_source": source,
                "country": country,
                "pages_visited": pages if rng.random() > 0.05 else "",
                "emails_opened": emails,
                "days_since_first_touch": days,
                "converted": converted,
            }
        )
    return rows


def write_demo_csv(out_path: Path = DEFAULT_OUT, seed: int = SEED) -> tuple[Path, int, int]:
    """Write the deterministic 1,200-row CSV and return (path, total_rows, positive_count)."""
    rows = generate_rows(N_ROWS, seed=seed)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=BASE_FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    positives = sum(int(r["converted"]) for r in rows)
    return out_path, len(rows), positives


def _peak_rss_mib() -> float:
    """Return process peak RSS (VmHWM on Linux, else ru_maxrss) in MiB."""
    status_path = Path("/proc/self/status")
    if status_path.is_file():
        for line in status_path.read_text(encoding="utf-8").splitlines():
            if line.startswith("VmHWM:"):
                kb = int(line.split()[1])
                return kb / 1024.0
    import resource

    usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return usage / (1024.0 * 1024.0)
    return usage / 1024.0


def verify_demo_csv(csv_path: Path, *, run_training: bool = True, seed: int = 42) -> None:
    """Verify quality, default sufficiency gate (stratified & group), and 4-model training."""
    sys.path.insert(0, str(BACKEND))

    from app.config.thresholds import get_thresholds
    from app.core.session_store import SessionStore
    from app.data.leakage import detect_leakage
    from app.data.pii import detect_pii
    from app.data.quality import assess_quality
    from app.data.split_prepared import prepare_split
    from app.data.upload import parse_csv
    from app.ml.compare import compare_models
    from app.ml.storage import load_experiment_record
    from app.ml.sufficiency import check_split_sufficiency
    from app.ml.train import train_models_job
    from app.schemas.workflow import PrimaryMetric, SessionConfigRequest

    raw_bytes = csv_path.read_bytes()
    df = parse_csv(raw_bytes)
    thresholds = get_thresholds()

    print(f"\n=== Dataset summary: {csv_path.relative_to(REPO)} ===")
    pos_total = int((df["converted"] == 1).sum())
    neg_total = int((df["converted"] == 0).sum())
    print(
        f"Rows: {len(df)} | Cols: {df.shape[1]} "
        f"| Positives: {pos_total} ({pos_total / len(df):.2%}) "
        f"| Negatives: {neg_total} | Distinct accounts: {df['account_id'].nunique()} "
        f"| Exact duplicates: {int(df.duplicated().sum())}"
    )

    # 1. Quality / leakage / PII check under A1 services
    q_findings = assess_quality(df, "converted", thresholds, DEFAULT_FEATURES)
    p_findings = detect_pii(df, thresholds, DEFAULT_FEATURES)
    l_findings = detect_leakage(
        df, "converted", "before contacting the client", thresholds, DEFAULT_FEATURES
    )
    all_findings = q_findings + p_findings + l_findings
    print(
        f"A1 findings (confirmed features): total={len(all_findings)} "
        f"| blockers={sum(1 for f in all_findings if f.severity.value == 'BLOCKER')} "
        f"| warnings={sum(1 for f in all_findings if f.severity.value == 'WARNING')} "
        f"| info={sum(1 for f in all_findings if f.severity.value == 'INFO')}"
    )
    for finding in all_findings:
        print(f"  - [{finding.severity.value}] {finding.code} ({finding.column}): {finding.title}")

    # 2. Sufficiency gate check for BOTH stratified (default) and optional group split
    for mode, group_col in (("stratified (default)", None), ("group (account_id)", "account_id")):
        full_split = prepare_split(
            df,
            target_column="converted",
            positive_label="1",
            confirmed_features=DEFAULT_FEATURES,
            seed=seed,
            group_column=group_col,
            full_level=True,
            thresholds=thresholds,
        )
        suff = check_split_sufficiency(
            full_split,
            thresholds=thresholds,
            group_values=df[group_col] if group_col is not None else None,
        )
        print(f"\n--- Sufficiency gate PASSED ({mode}, seed={seed}) ---")
        for part in ("train", "calibration", "selection", "test"):
            counts = suff.part_class_counts[part]
            total_part = counts["0"] + counts["1"]
            grp_note = (
                f", groups={suff.part_group_counts[part]}"
                if suff.part_group_counts is not None
                else ""
            )
            print(
                f"  {part:11s}: total={total_part:3d} | pos={counts['1']:3d} "
                f"({counts['1'] / total_part:.1%}) | neg={counts['0']:3d}{grp_note}"
            )
        if suff.warnings:
            print(f"  warnings: {suff.warnings}")

    if not run_training:
        return

    # 3. Real end-to-end 4-model training via production train_models_job
    print(
        "\n=== End-to-end 4-model training (production train_models_job, stratified, seed=42) ==="
    )
    with tempfile.TemporaryDirectory(prefix="sieve-demo-verify-") as tmpdir:
        store = SessionStore(Path(tmpdir), expiry_hours=72.0)
        session = store.create(raw_bytes)
        cfg = SessionConfigRequest(
            target_column="converted",
            positive_label="1",
            prediction_moment="before contacting the client",
            confirmed_features=DEFAULT_FEATURES,
            primary_metric=PrimaryMetric.PR_AUC,
            k=30,
        )
        meta = store.load(session.session_id)
        store.save_metadata(
            meta.model_copy(
                update={
                    "config": {
                        **cfg.model_dump(mode="json"),
                        "session_id": session.session_id,
                        "updated_at": meta.created_at.isoformat(),
                    }
                }
            )
        )

        wall_start = time.perf_counter()
        result = train_models_job(
            {
                "session_id": session.session_id,
                "models": ["logistic_regression", "random_forest", "xgboost", "tabpfn"],
                "seed": seed,
            },
            lambda _p, _m: None,
            store=store,
            thresholds=thresholds,
            enforce_sufficiency_gate=True,
        )
        wall_s = time.perf_counter() - wall_start
        peak_mib = _peak_rss_mib()

        comparison = compare_models(store, session.session_id)
        print(
            f"Job completed in {wall_s:.2f}s | Peak RSS: {peak_mib:.1f} MiB | "
            f"Selected: {result['selected_model']} ({result['selected_run_id']}) | "
            f"test_evaluation_count={result['test_evaluation_count']}"
        )
        print("\nPer-model results:")
        by_model_run = {
            m["model_name"]: m.get("run_id") for m in result["models"] if m.get("run_id")
        }
        for model_res in comparison.models:
            if model_res.status != "ok":
                print(
                    f"  {model_res.model_name:20s} | status={model_res.status} "
                    f"| reason={model_res.reason}"
                )
                continue
            vm = model_res.validation_metrics
            tm = model_res.test_metrics
            cal = model_res.calibration
            rid = by_model_run.get(model_res.model_name)
            rec = load_experiment_record(store, session.session_id, rid) if rid else None
            uncal_brier = None
            if cal is not None:
                for cand in cal.candidates:
                    if cand.method == "uncalibrated":
                        uncal_brier = cand.brier
            test_pr = f"{tm.pr_auc:.4f}" if tm and tm.pr_auc is not None else "n/a"
            cal_method = cal.selected_method if cal else "none"
            score_kind = rec.score_type if rec else "?"
            print(
                f"  {model_res.model_name:20s} | status=ok | "
                f"sel_pr_auc={vm.pr_auc:.4f} | test_pr_auc={test_pr} | "
                f"sel_p@30={vm.precision_at_k:.4f} | "
                f"brier(uncal->sel)={uncal_brier:.4f}->{vm.brier:.4f} | "
                f"log_loss={vm.log_loss:.4f} | "
                f"cal={cal_method} ({score_kind}) | "
                f"train={model_res.training_time_s:.3f}s | "
                f"infer={model_res.inference_time_s:.3f}s | "
                f"split_ref={rec.split_artifact_ref if rec else None}"
            )
        print("\nBaselines:")
        for base in comparison.baselines:
            bm = base.validation_metrics
            btm = base.test_metrics
            test_pr = f"{btm.pr_auc:.4f}" if btm and btm.pr_auc is not None else "n/a"
            print(
                f"  {base.name:20s} | sel_pr_auc={bm.pr_auc:.4f} | test_pr_auc={test_pr} | "
                f"sel_p@30={bm.precision_at_k:.4f} | brier={bm.brier:.4f} | "
                f"log_loss={bm.log_loss:.4f}"
            )


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate and optionally verify Sieve demo CSV.")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="Output CSV path.")
    parser.add_argument("--seed", type=int, default=SEED, help="Generator RNG seed.")
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Verify quality, default sufficiency gate, and end-to-end 4-model training.",
    )
    parser.add_argument(
        "--gate-only",
        action="store_true",
        help="With --verify, run quality and sufficiency checks without model training.",
    )
    args = parser.parse_args()

    out_path, total, positives = write_demo_csv(args.out, seed=args.seed)
    print(
        f"Wrote {out_path.relative_to(REPO)} ({total} rows, {positives} positives = "
        f"{positives / total:.2%}, seed={args.seed})"
    )

    if args.verify:
        try:
            import pandas  # noqa: F401
        except ImportError:
            py = venv_python()
            if not py.exists() or os.environ.get("SIEVE_DEMO_REEXEC"):
                sys.exit("backend/.venv is missing dependencies. Run: python scripts/setup.py")
            env = {**os.environ, "SIEVE_DEMO_REEXEC": "1"}
            sys.exit(subprocess.call([str(py), __file__, *sys.argv[1:]], env=env))
        verify_demo_csv(out_path, run_training=not args.gate_only)


if __name__ == "__main__":
    main()
