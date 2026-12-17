"""Explicit offline release gate for A5; not an implicitly skipped unit test.

Run: python -m pytest tests/acceptance/eda_cloud_contract.py -q
This intentionally fails until the A5 production boundary enforces withheld/unapproved
EDA semantics. It never transmits requests or changes filters. After joint adoption,
A6 must add it to mandatory integrated CI; it must not be hidden behind a Git-object skip.
"""

from __future__ import annotations

import json

import pytest

from app.agent.llm_input import BLOCK_END, BLOCK_START, build_llm_input


@pytest.mark.parametrize("status", [None, "suppressed", "unavailable"])
def test_withheld_or_missing_status_cannot_disclose_cells_or_narrative(status):
    record = {
        "tool": "run_eda",
        "analysis_status": status,
        "conversion_rate": 0.314159,
        "target_distribution": {"0": 71, "1": 29},
        "insights": ["PRIVATE_EDA_CANARY_9247"],
        "limitations": ["PRIVATE_LIMITATION_CANARY_8247"],
        "raw_rows": [{"email": "private@synthetic.invalid"}],
        "provenance": {"revision": 987654, "identity_sha256": "PRIVATE_IDENTITY_CANARY"},
        "cohort_job": {"result": "PRIVATE_JOB_CANARY"},
    }
    if status is None:
        record.pop("analysis_status")
    # Missing/withheld status cannot authorize cells or narrative. The available
    # projection's policy/provenance proof must be agreed by A5/A6 separately.
    messages = build_llm_input("Summarize the analysis", [record])
    serialized = json.dumps(messages)
    content = messages[-1]["content"]
    payload = json.loads(content.split(BLOCK_START, 1)[1].rsplit(BLOCK_END, 1)[0])
    released = payload[0].get("result", {})
    assert released.get("conversion_rate") is None, "Unapproved conversion rate was released."
    assert released.get("target_distribution") is None, "Unapproved class counts were released."
    for canary in (
        "0.3142",
        "PRIVATE_EDA_CANARY",
        "PRIVATE_LIMITATION_CANARY",
        "synthetic.invalid",
        "PRIVATE_IDENTITY_CANARY",
        "PRIVATE_JOB_CANARY",
    ):
        assert canary not in serialized, (
            "Unapproved EDA disclosure reached the assembled provider request."
        )


def test_raw_rows_cohort_reference_and_job_payload_are_never_cloud_fields():
    record = {
        "tool": "run_eda",
        "analysis_status": "suppressed",
        "conversion_rate": None,
        "target_distribution": None,
        "insights": [],
        "limitations": [],
        "raw_rows": [{"email": "private@synthetic.invalid"}],
        "provenance": {"revision": 987654, "identity_sha256": "PRIVATE_IDENTITY_CANARY"},
        "cohort_job": {"result": "PRIVATE_JOB_CANARY"},
    }
    serialized = json.dumps(build_llm_input("Summarize", [record]))
    for canary in ("synthetic.invalid", "PRIVATE_IDENTITY_CANARY", "PRIVATE_JOB_CANARY"):
        assert canary not in serialized
