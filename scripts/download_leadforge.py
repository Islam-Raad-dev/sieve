"""Print the manual steps to get the LeadForge dataset. Downloads nothing.

Datasets are never committed (see .gitignore: data/). Verify the license of the exact
version you download and record it in docs/BRD.md (Dataset licenses) before using it.
"""

STEPS = """
LeadForge B2B Lead Scoring (synthetic) - manual download
---------------------------------------------------------
1. Open https://huggingface.co/datasets/shaypal5/leadforge-lead-scoring-v1
2. Read the dataset card and license. The page metadata tag shows "mit" (checked
   2026-11-25); confirm it in the README for the version you download.
3. In "Files and versions", download the split files you need into:  data/leadforge/
   (create the folder; it is gitignored).
4. Target column: converted_within_90_days. Rows repeat per account (account IDs), so
   use group-aware splitting (T-016). Review opportunity_* / expected_acv columns for
   leakage against your prediction moment (T-013).
5. Record the version/date and license in docs/BRD.md and docs/PROJECT_CONTEXT.md.

UCI Bank Marketing (secondary benchmark, evaluate separately, never combine):
  https://archive.ics.uci.edu/dataset/222/bank+marketing  (CC BY 4.0, cite Moro et al. 2014)
  Its `duration` column is not known before a call: leakage for "before contacting".
"""

if __name__ == "__main__":
    print(STEPS)
