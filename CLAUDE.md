@AGENTS.md

# Claude Code notes

- `AGENTS.md` above is the shared contract for every AI tool on this project. Follow it.
- Only make changes directly required by the current task. Do not add features, refactor unrelated code, or "improve" things nobody asked for.
- Before editing, read the files you will change. Run the relevant tests after editing and report the real result.
- Before every commit run `git branch --show-current`. Commit only on the person's own `<firstname>.dev` branch (or `bootstrap` for the one-time bootstrap), never on `main`.
- Use plan mode for anything that touches more than one area (A1–A6) or changes the API contract.
