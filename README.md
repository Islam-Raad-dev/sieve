# Sieve

Lead-conversion intelligence for non-technical startup sales teams. Upload a CSV of past
leads, check data quality and leakage, compare Logistic Regression, Random Forest, XGBoost, and
TabPFN, understand the results, and rank new leads. One task only: binary lead-conversion
classification. Samsung Innovation Campus capstone, team DataHolics (Group 23).

> **Implementation status (2026-12-10):** Upload, setup, data quality, model training and
> comparison, dashboard, and export are available on `main`. The complete product is still in
> progress; see [TASKS.md](TASKS.md) for authoritative task status.

### Current implementation

- **Available on `main`:** CSV upload and inspection; session management; prediction setup,
  including target, positive label, confirmed features, primary metric, K, and optional split
  columns; data-quality, leakage, and personal-data findings; warning acknowledgement; Logistic
  Regression, Random Forest, XGBoost, and TabPFN training with baselines; validation-based model
  comparison and single-touch holdout evaluation with calibration reporting; dashboard and local
  report export.
- **Still in progress:** Training still uses a temporary preprocessing/splitting adapter while
  A2 integration is completed. EDA, agent-backed chat, and the user-facing Explain and Score
  workflows are incomplete. Local Logistic Regression scoring and SHAP services exist, but their
  API/UI integration and XGBoost support remain pending.
- **Mock mode:** The frontend can demonstrate the workflow using sample fixtures. Model metrics,
  rankings, and other fixture values are examples only—not results from a user's uploaded data.

## Prerequisites
- Python 3.11 or newer
- Node.js LTS (includes npm)
- Git

## Setup
```bash
python scripts/setup.py
```
Creates `backend/.venv` and installs backend and frontend dependencies (including TabPFN with
CPU-only PyTorch on Linux machines without an NVIDIA GPU). Optional extra:
`--with-agent` (LangGraph + Ollama client).

Configuration: copy the backend part of [.env.example](.env.example) to `backend/.env`. The app
works without any Ollama Cloud key; chat then shows "LLM unavailable".

## Run
```bash
python scripts/dev.py          # backend :8000 + frontend :5173
python scripts/dev.py --mock   # frontend only, mock data, no backend needed
```
Open http://localhost:5173. Your uploaded data stays on your computer in `storage/`.

## Test
```bash
cd backend && .venv/bin/python -m pytest && .venv/bin/ruff check .      # Windows: .venv\Scripts\...
cd frontend && npm run lint && npm test && npm run build
python scripts/export_openapi.py   # after any API change; a test checks it
```

## Folders
| Folder | What |
|---|---|
| `backend/app` | FastAPI app: `api/v1` routers, `tools` registry, `data` / `ml` / `explain` / `scoring` services, `agent`, `core` (sessions, jobs, errors), `schemas`, `config` |
| `backend/tests` | pytest tests and small synthetic fixtures |
| `frontend/src` | React app: `app` shell, `api` client + mocks, `pages`, `components`, `hooks` |
| `scripts` | setup, dev, fixtures, OpenAPI export, dataset instructions |
| `docs` | [BRD](docs/BRD.md), [Architecture](docs/ARCHITECTURE.md), [Project context](docs/PROJECT_CONTEXT.md), [detection evaluation](docs/detection_evaluation.md), `openapi.json` |
| `report` | Capstone final report (draft, Word) |

Start with [AGENTS.md](AGENTS.md) (rules for people and AI tools) and [TASKS.md](TASKS.md).

## Git workflow
Full rules: [AGENTS.md §7](AGENTS.md#7-git-workflow-personal-branches--pull-requests-into-main).
`main` is protected; everyone works on a personal branch and opens a Pull Request into `main`.

| Member | Branch |
|---|---|
| Islam | `islam.dev` |
| Heba | `heba.dev` |
| Nataly | `nataly.dev` |
| Kefah | `kefah.dev` |
| Kareem | `kareem.dev` |
| Azzahraa | `azzahraa.dev` |

```bash
git checkout <you>.dev
git fetch origin
git merge origin/main
git commit -m "T-012: <what>"        # after running the tests
git push origin <you>.dev            # then open a PR <you>.dev → main
```
Merge with "Create a merge commit" (not squash).

### GitHub `main` branch protection

Repository administrators should configure **Settings → Rules → Rulesets** (or **Branches → Branch protection rules**) for `main`:

1. Require a pull request before merging.
2. Require at least 1 approval.
3. Require status checks `backend` and `frontend` from the **CI** workflow.
4. Require branches to be up to date before merging.
5. Prevent force pushes and direct deletion of `main`.
6. Add the repository owner or an approved maintainer as fallback `CODEOWNERS` until area owners confirm GitHub usernames.

## Attribution and Third-Party Licenses

**Built with PriorLabs-TabPFN**

- TabPFN Python package (`tabpfn==10.3.0`): licensed under **Apache-2.0**
  (https://github.com/PriorLabs/TabPFN/blob/main/LICENSE).
- TabPFN v2 classifier model weights (`Prior-Labs/TabPFN-v2-clf`, `ModelVersion.V2`): licensed
  under **Prior Labs License v1.1** (Apache 2.0 + Section 10 attribution;
  https://huggingface.co/Prior-Labs/TabPFN-v2-clf/blob/main/LICENSE.txt).
- A verbatim copy of Prior Labs License v1.1 and third-party notices is provided in
  [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
