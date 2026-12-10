"""Install backend and frontend dependencies.

Usage (from the repo root):
    python scripts/setup.py                 core + dev backend deps (incl. TabPFN), frontend deps
    python scripts/setup.py --with-agent    also LangGraph + Ollama client (T-031)

Creates backend/.venv (gitignored). Never installs anything globally.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys

from _common import BACKEND, FRONTEND, VENV, check_python, npm, venv_python


def run(cmd: list[str], cwd=None) -> None:
    print("+", " ".join(str(c) for c in cmd), flush=True)
    subprocess.run([str(c) for c in cmd], cwd=cwd, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--with-agent", action="store_true")
    parser.add_argument("--skip-frontend", action="store_true")
    args = parser.parse_args()

    check_python()
    if not venv_python().exists():
        run([sys.executable, "-m", "venv", VENV])
    py = venv_python()
    run([py, "-m", "pip", "install", "--upgrade", "pip"])
    if sys.platform == "linux" and shutil.which("nvidia-smi") is None:
        run(
            [
                py,
                "-m",
                "pip",
                "install",
                "torch",
                "--index-url",
                "https://download.pytorch.org/whl/cpu",
            ]
        )
    run([py, "-m", "pip", "install", "-r", BACKEND / "requirements-dev.txt"])
    if args.with_agent:
        run([py, "-m", "pip", "install", "-r", BACKEND / "requirements-agent.txt"])

    if not args.skip_frontend:
        run([npm(), "install"], cwd=FRONTEND)

    print("\nSetup complete. Start both servers with: python scripts/dev.py")


if __name__ == "__main__":
    try:
        main()
    except subprocess.CalledProcessError as exc:
        sys.exit(f"\nSetup failed while running: {exc.cmd}")
