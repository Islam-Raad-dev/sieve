"""Start the backend (http://localhost:8000) and frontend (http://localhost:5173) together.

Usage (from the repo root):
    python scripts/dev.py            both servers, frontend talks to the real backend
    python scripts/dev.py --mock     frontend only, with mock data (no backend needed)

Press Ctrl+C to stop both.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time

from _common import BACKEND, FRONTEND, check_python, npm, venv_python


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--mock", action="store_true", help="frontend only, mock data")
    parser.add_argument("--port", type=int, default=8000, help="backend port")
    args = parser.parse_args()
    check_python()

    procs: list[subprocess.Popen] = []
    try:
        if not args.mock:
            py = venv_python()
            if not py.exists():
                sys.exit("backend/.venv not found. Run: python scripts/setup.py")
            procs.append(
                subprocess.Popen(
                    [
                        str(py),
                        "-m",
                        "uvicorn",
                        "app.main:app",
                        "--reload",
                        "--port",
                        str(args.port),
                    ],
                    cwd=BACKEND,
                )
            )
        frontend_cmd = [npm(), "run", "dev:mock" if args.mock else "dev"]
        procs.append(subprocess.Popen(frontend_cmd, cwd=FRONTEND))
        print(
            "\nBackend:  http://localhost:%d/api/v1/health" % args.port
            if not args.mock
            else ""
        )
        print("Frontend: http://localhost:5173  (Ctrl+C to stop)\n", flush=True)
        while all(p.poll() is None for p in procs):
            time.sleep(0.5)
        print("A server stopped; shutting down the other one.")
    except KeyboardInterrupt:
        pass
    finally:
        for p in procs:
            if p.poll() is None:
                p.terminate()
        for p in procs:
            try:
                p.wait(timeout=10)
            except subprocess.TimeoutExpired:
                p.kill()


if __name__ == "__main__":
    main()
