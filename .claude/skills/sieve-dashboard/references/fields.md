# Dashboard fields

| Path | What it is |
|---|---|
| `nodes.<id>.state / change / what / suggest` | Workflow step details (`change` is a list) |
| `comps.<id>.what` | Architecture part details |
| `overview.0-3.t / x` | The four "Where the project stands" tiles: title and sentence |
| `people.<name>.note` | Note shown when a person is clicked |
| `tasks.<id>.n / w` | Task note; what it waits for, as `[["Islam", "why"]]` |
| `comments.<n>.st / d / n` | Mrad's comment: status, done list, not-done list |
| `decisions.<id>.x / st / l` | Decision text, status, short label |
| `texts.*` | Fixed sentences, such as the 5 Dec meeting block |

Status values: `done`, `review`, `progress`, `todo`, `none`. On comments they read: review = "Built, waiting to merge", progress = "Partly done", todo = "Not started", none = "Needs confirming".

## What the script does by itself
Task status and owner, new tasks, shape colors, last commit, PR counts, dates, and removing a "waiting for" once the other task is done or the PR merged.

Task status comes from `TASKS.md` on main. A row that a personal branch changed since it left main wins over main; the newest branch wins over older ones.

## Changing the dashboard itself
Only when Heba asks. The layout is in `.claude/sieve-project-map.html`, and every refresh builds the page from that file plus the remembered data.
- Layout: edit the HTML, then run a normal refresh.
- New comment, decision or step: run `embed W` after a normal refresh so the file holds the live data, edit its snapshot, then `prepare W --snapshot`, `apply W`, publish and `commit`.
- `hidden-entries.md` holds entries Heba hid on purpose.
