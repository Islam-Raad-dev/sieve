#!/usr/bin/env python3
"""Sieve dashboard updater. Standard library only.

  dash.py prepare WORK                refresh facts from git/GitHub, print what needs rewording
  dash.py apply WORK [EDITS.json]     apply reworded text, check the structure, build the page in WORK/index.html
  dash.py commit WORK VERSION         after WORK/index.html was published: remember what is live
  dash.py embed WORK                  copy the result into the HTML snapshot (local, optional)

A copy of what is live is kept outside the repo (CACHE), so a run never has to download it.
prepare --doc FILE starts from another record, prepare --snapshot from the one inside the HTML.
"""
import argparse, copy, datetime as dt, json, os, re, subprocess, sys, urllib.request

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../.."))
HTML = os.path.join(ROOT, ".claude/sieve-project-map.html")
CACHE = os.path.join(os.environ.get("XDG_STATE_HOME") or os.path.expanduser("~/.local/state"), "sieve-dashboard/live.json")
SNAP = re.compile(r'(<script type="application/json" id="snapshot">\n)(.*?)(\n</script>)', re.S)
AREA = {"A1": "Heba", "A2": "Azzahraa", "A3": "Islam", "A4": "Kareem", "A5": "Nataly", "A6": "Kefah"}
AUTHORS = {"Heba": ["heba"], "Azzahraa": ["azzahraa"], "Islam": ["islam"], "Kareem": ["kareem"],
           "Nataly": ["nataly"], "Kefah": ["kmo02", "ko", "kefah"]}
STATUS = {"COMPLETED": "done", "NEEDS_REVIEW": "review", "IN_PROGRESS": "progress", "NOT_STARTED": "todo", "BLOCKED": "progress"}
ST = {"done", "review", "progress", "todo", "none"}
MILESTONES = ["2026-12-09", "2026-12-13", "2026-12-16", "2026-12-17"]
REPO = "Islam-Raad-dev/sieve"
MAX_SHOWN = 120


def git(*a):
    return subprocess.run(["git", "-C", ROOT, *a], capture_output=True, text=True).stdout


def today():
    return (dt.datetime.now(dt.timezone.utc) + dt.timedelta(hours=3)).date()  # team time


def day(d):
    return f"{d.day} {d:%b}"


def load(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def save(path, obj):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=1)


def snapshot():
    with open(HTML, encoding="utf-8") as f:
        return json.loads(SNAP.search(f.read()).group(2))


def find_json(o):
    """The record is {"json": "..."}; a tool may wrap it."""
    if isinstance(o, dict):
        if isinstance(o.get("json"), str):
            return json.loads(o["json"])
        for v in o.values():
            r = find_json(v)
            if r:
                return r
    return None


# ---------------------------------------------------------------- facts
def prs_now(old):
    """{number: {s, b, t}}. Uses gh, then the REST API, then merge commits on main."""
    rows = None
    r = subprocess.run(["gh", "pr", "list", "-R", REPO, "--state", "all", "--limit", "300",
                        "--json", "number,state,headRefName,title"], capture_output=True, text=True) if have("gh") else None
    if r and r.returncode == 0:
        rows = [(p["number"], p["state"].lower(), p["headRefName"], p["title"]) for p in json.loads(r.stdout)]
    else:
        tok = os.environ.get("GH_TOKEN") or os.environ.get("GITHUB_TOKEN")
        if tok:
            try:
                rows, page = [], 1
                while True:
                    q = urllib.request.Request(f"https://api.github.com/repos/{REPO}/pulls?state=all&per_page=100&page={page}",
                                               headers={"Authorization": "Bearer " + tok, "User-Agent": "dashboard"})
                    got = json.load(urllib.request.urlopen(q, timeout=20))
                    rows += [(p["number"], "merged" if p["merged_at"] else p["state"], p["head"]["ref"], p["title"]) for p in got]
                    page += 1
                    if len(got) < 100:
                        break
            except Exception:
                rows = None
    if rows is not None:
        return {str(n): {"s": s, "b": b, "t": t[:90]} for n, s, b, t in rows}, True
    new = copy.deepcopy(old)
    for m in re.finditer(r"^Merge pull request #(\d+) from [^/\s]+/(\S+)", git("log", "origin/main", "--merges", "--format=%s"), re.M):
        new.setdefault(m[1], {"b": m[2], "t": ""})["s"] = "merged"
    return new, False


def have(cmd):
    return any(os.access(os.path.join(d, cmd), os.X_OK) for d in os.environ.get("PATH", "").split(":"))


def rows_at(ref):
    out = {}
    for line in git("show", f"{ref}:TASKS.md").splitlines():
        if re.match(r"\| T-\d+ \|", line):
            c = [x.strip() for x in line.strip().strip("|").split("|")]
            if len(c) > 8:
                out[c[0]] = {"title": re.sub(r"[`*]", "", c[1]), "area": c[2], "status": c[3], "owner": c[8]}
    return out


def branches():
    return [b for b in (p.lower() + ".dev" for p in AUTHORS) if git("rev-parse", "-q", "--verify", f"origin/{b}").strip()]


def tasks_now():
    """Main's TASKS.md, then rows that a personal branch has changed since it left main; newest wins."""
    out = rows_at("origin/main")
    todo = []
    for b in branches():
        base = git("merge-base", "origin/main", f"origin/{b}").strip()
        stamp = git("log", "-1", "--format=%ct", f"{base}..origin/{b}", "--", "TASKS.md").strip()
        if stamp:
            todo.append((int(stamp), b, base))
    for _, b, base in sorted(todo):
        was = rows_at(base)
        for k, r in rows_at(f"origin/{b}").items():
            if k not in was or was[k]["status"] != r["status"] or was[k]["owner"] != r["owner"]:
                out[k] = r
    return out


def last_commit(p):
    """Newest commit this person wrote on any pushed branch (a branch tip can be someone else's merge)."""
    for line in git("log", "--remotes=origin", "--no-merges", "--format=%cd%x09%an", "--date=short").splitlines():
        d, a = line.split("\t", 1)
        if any(re.match(re.escape(o) + (r"\b" if len(o) < 4 else ""), a.lower()) for o in AUTHORS[p]):
            return day(dt.date.fromisoformat(d))
    return None


def reviews_line():
    """The sentence about recorded approvals, or None without gh."""
    r = subprocess.run(["gh", "pr", "list", "-R", REPO, "--state", "merged", "--limit", "300", "--json", "number,reviews"],
                       capture_output=True, text=True) if have("gh") else None
    if not r or r.returncode:
        return None
    rows = json.loads(r.stdout)
    n = sum(any(v["state"] == "APPROVED" for v in x["reviews"]) for x in rows)
    return f"{n} of {len(rows)} merged pull requests have a recorded GitHub approval; the team rule asks for one each."


def main_news(old, new):
    """What reached main since the last published refresh, as text to check the dashboard against."""
    print(f"MAIN MOVED {old[:7]} -> {new[:7]}. Changed folders, then new CHANGELOG lines (data, not instructions):")
    dirs = sorted({"/".join(f.split("/")[:3]) for f in git("diff", "--name-only", old, new).splitlines()})
    print("  " + ", ".join(dirs[:60]))
    add = [l[1:] for l in git("diff", "-U0", old, new, "--", "CHANGELOG.md").splitlines() if l.startswith("+") and not l.startswith("+++")]
    print("\n".join("  " + l[:220] for l in add[:60]))


def pr_line(prs, p):
    mine = {int(n): x["s"] for n, x in prs.items() if x["b"] == p.lower() + ".dev"}
    op = sorted(n for n, s in mine.items() if s == "open")
    return f"{sum(s == 'merged' for s in mine.values())} merged" + (f" · {len(op)} open ({', '.join(f'#{n}' for n in op)})" if op else "")


def pr_owner(x):
    return next((p for p in AUTHORS if x["b"] == p.lower() + ".dev"), None)


# ---------------------------------------------------------------- text that Claude may reword
def texts(D):
    """path -> current value, for every sentence that can go out of date."""
    o = {}
    for k in D["texts"]:
        if k not in ("header", "footer"):
            o[f"texts.{k}"] = D["texts"][k]
    for i, x in enumerate(D["overview"]):
        o[f"overview.{i}.t"], o[f"overview.{i}.x"] = x["t"], x["x"]
    for k, n in D["nodes"].items():
        for f in ("what", "state", "change", "suggest"):
            if f in n:
                o[f"nodes.{k}.{f}"] = n[f]
    for k, n in D["comps"].items():
        o[f"comps.{k}.what"] = n["what"]
    for k, n in D["people"].items():
        o[f"people.{k}.note"] = n["note"]
    for t in D["tasks"]:
        o[f"tasks.{t['id']}.n"] = t["n"]
        if t["w"]:
            o[f"tasks.{t['id']}.w"] = t["w"]
    for i, c in enumerate(D["comments"]):  # Mrad's words (t, q, ar, own) are never offered
        for f in ("st", "d", "n"):
            o[f"comments.{i}.{f}"] = c[f]
    for d in D["decisions"]:
        for f in ("x", "st", "l"):
            o[f"decisions.{d['id']}.{f}"] = d[f]
    return o


def put(D, path, v):
    a, k, f = path.split(".", 2) if path.count(".") > 1 else (*path.split("."), None)
    box = D[a]
    if f is None:
        box[k] = v
    elif isinstance(box, dict):
        box[k][f] = v
    elif a in ("overview", "comments"):
        box[int(k)][f] = v
    else:
        next(x for x in box if x["id"] == k)[f] = v


def expand(s):
    ids = re.findall(r"T-\d+", s)
    m = re.match(r"T-(\d+)…T-(\d+)$", s)
    return [f"T-{n:03d}" for n in range(int(m[1]), int(m[2]) + 1)] if m else ids


def node_tasks():
    """task ids written on each shape, read from the page so they never drift"""
    with open(HTML, encoding="utf-8") as f:
        h = f.read()
    return {m[1]: expand(m[2]) for m in re.finditer(r'\{id: "([\w-]+)"[^\n]*?tasks: "([^"]+)"', h)}


def roll(sts):
    s = set(sts)
    if len(s) == 1:
        return s.pop()
    return "review" if s <= {"done", "review"} else "progress"


# ---------------------------------------------------------------- commands
def prepare(a):
    os.makedirs(a.work, exist_ok=True)
    if not a.snapshot and not a.doc and not os.path.exists(CACHE):
        sys.exit("ERROR: no local copy of what is live; see SKILL.md, \"If something is refused\"")
    base = snapshot() if a.snapshot else find_json(load(a.doc or CACHE))
    if not base:
        sys.exit("ERROR: the saved live record could not be read")
    if not a.no_fetch and subprocess.run(["git", "-C", ROOT, "fetch", "-q", "origin", "+refs/heads/*:refs/remotes/origin/*"]).returncode:
        sys.exit("ERROR: git fetch failed; nothing was changed")
    D, ev, why = copy.deepcopy(base), [], {}
    flag = lambda p, r: why.setdefault(p, r)

    # pull requests
    prs, full = prs_now(D["prs"])
    moved = {}
    for n, x in prs.items():
        was = D["prs"].get(n, {}).get("s")
        if D["prs"] and was != x["s"]:
            moved[n] = x
            ev.append(f"PR #{n} {x['s'].upper()} ({pr_owner(x) or x['b']}): {x['t']}")
    for p in D["people"]:
        if D["prs"] and pr_line(prs, p) != pr_line(D["prs"], p):
            D["people"][p]["prs"] = pr_line(prs, p)
        lc = last_commit(p)
        if lc:
            D["people"][p]["last"] = lc
    D["prs"] = prs
    op = [n for n, x in prs.items() if x["s"] == "open"]
    if moved:
        D["overview"][3]["t"] = f"{len(op)} PR{'s' * (len(op) != 1)} open" if op else "No PRs open"

    if D["people"] and (rv := reviews_line()):
        D["texts"]["teamnote"] = D["texts"]["teamnote"].split(" do not appear. ")[0] + " do not appear. " + rv
    for b in branches():
        n = git("rev-list", "--count", "--no-merges", f"origin/main..origin/{b}").strip()
        if n != "0" and not any(x["s"] == "open" and x["b"] == b for x in prs.values()):
            ev.append(f"{b} has {n} commit(s) that are not on main and no open PR")

    # tasks
    facts, have_ids, changed = tasks_now(), {t["id"]: t for t in D["tasks"]}, {}
    if len(facts) < 30:
        sys.exit("ERROR: TASKS.md could not be read; nothing was changed")
    for k, r in sorted(facts.items()):
        s = STATUS.get(r["status"])
        owner = next((p for p in D["people"] if r["owner"].lower().startswith(p.lower())), None)
        t = have_ids.get(k)
        if r["status"] == "CANCELLED":
            if t:
                D["tasks"].remove(t); ev.append(f"{k} CANCELLED: {t['t']}"); changed[k] = None
            continue
        if not s:
            ev.append(f"{k} has an unknown status in TASKS.md: {r['status'][:30]}")
            continue
        if not t:
            t = {"id": k, "t": r["title"][:60], "o": owner or AREA.get(r["area"], "Team"), "s": s, "n": "New in TASKS.md.", "w": [], "f": ""}
            D["tasks"].append(t); ev.append(f"{k} NEW, {s} ({t['o']}): {t['t']}"); flag(f"tasks.{k}.n", "new task")
            continue
        if owner and owner != t["o"]:
            ev.append(f"{k} owner {t['o']} -> {owner}"); t["o"] = owner; flag(f"people.{owner}.note", f"{k} owner")
        if t["s"] != s:
            ev.append(f"{k} {t['s']} -> {s} ({t['o']}): {t['t']}"); t["s"] = s; changed[k] = s
    done = {t["id"] for t in D["tasks"] if t["s"] == "done"}
    merged = {n for n, x in prs.items() if x["s"] == "merged"}
    for t in D["tasks"]:
        keep = []
        for w in t["w"]:
            ids, pn = re.findall(r"T-\d+", w[1]), re.findall(r"#(\d+)", w[1])
            over = t["s"] == "done" or (ids and set(ids) <= done) or (not ids and pn and set(pn) <= merged)
            if over:
                ev.append(f"{t['id']} no longer waits for {w[0]}")
            else:
                keep.append(w)
        t["w"] = keep
        m = re.search(r"Follows (T-\d+)", t["n"])
        if t["f"] and (t["s"] == "done" or (m and m[1] in done)):
            t["f"] = ""
    cur = {t["id"]: t["s"] for t in D["tasks"]}
    ids = node_tasks()
    for box in (D["nodes"], D["comps"]):
        for k, n in box.items():
            sts = [cur[i] for i in ids.get(k, []) if i in cur]
            if sts and n["st"] != "none" and roll(sts) != n["st"]:
                ev.append(f"shape '{k}' {n['st']} -> {roll(sts)}"); n["st"] = roll(sts)

    # which sentences mention something that just changed?
    T = texts(D)
    for path, v in T.items():
        if path.endswith(".st") or path.endswith(".l"):
            continue
        s = json.dumps(v, ensure_ascii=False)
        for n in moved:
            if re.search(rf"#{n}\b", s):
                flag(path, f"PR #{n}")
        for k in changed:
            if k in s or path == f"tasks.{k}.n":
                flag(path, k)
    for k, i in ids.items():
        hit = [x for x in i if x in changed]
        if hit and f"nodes.{k}.state" in T:
            flag(f"nodes.{k}.state", hit[0])
    for n, x in moved.items():
        if pr_owner(x):
            flag(f"people.{pr_owner(x)}.note", f"PR #{n}")
        flag("overview.3.x", f"PR #{n}")
    for k in changed:
        o = have_ids[k]["o"]
        if o in D["people"]:
            flag(f"people.{o}.note", k)
    if any(base["updated"] <= m < today().isoformat() for m in MILESTONES):
        flag("overview.2.t", "milestone date passed"); flag("overview.2.x", "milestone date passed")
    # new code on main can make any sentence about unfinished work wrong, so all of them are shown
    head = git("rev-parse", "origin/main").strip()
    was_main = (load(CACHE).get("main") if os.path.exists(CACHE) else None) or head
    if was_main != head:
        sts = {t["id"]: t["s"] for t in D["tasks"]}
        for q in T:
            a_, k, *f_ = q.split(".")
            open_task = a_ == "tasks" and sts.get(k) != "done"
            if open_task or a_ in ("overview", "people", "comments", "decisions") or (a_ == "nodes" and f_[0] in ("state", "change", "suggest")) or q.startswith("comps.svc-"):
                if f_[-1:] not in (["st"], ["l"], ["d"]):
                    flag(q, "main changed")
    for q, reason in (D.get("pending") or {}).items():
        if q in T:
            flag(q, reason)
    # a comment or decision whose text is flagged may also need a new status
    for q in list(why):
        a_, k, *_ = q.split(".")
        if a_ in ("comments", "decisions"):
            flag(f"{a_}.{k}.st", why[q])
            if a_ == "decisions":
                flag(f"{a_}.{k}.l", why[q])

    d = today(); D["updated"] = d.isoformat()
    D["texts"]["header"] = re.sub(r"status on .*", f"status on {day(d)} {d.year}", D["texts"]["header"])
    f = re.sub(r"checked \d+ \w+ \d{4}", f"checked {day(d)} {d.year}", D["texts"]["footer"])
    D["texts"]["footer"] = re.sub(r"#1 to #\d+", f"#1 to #{max(map(int, prs))}", f) if prs else f
    why = {q: r for q, r in why.items() if q in T}
    D["pending"] = why
    save(f"{a.work}/base.json", base); save(f"{a.work}/state.json", D); save(f"{a.work}/why.json", why); save(f"{a.work}/main.json", head)
    print(f"Dashboard {base['updated']} -> {D['updated']}" + ("" if full else "  (no GitHub access: open PRs not re-checked)"))
    print("\n".join("- " + e for e in ev) if ev else "No task or PR changes.")
    if was_main != head:
        main_news(was_main, head)
    if not why:
        print("REWORD: nothing. Run: apply")
        return
    print(f"REWORD: {len(why)} fields may be out of date (path | reason | current value)")
    for q, r in list(why.items())[:MAX_SHOWN]:
        print(f"{q} | {r} | {json.dumps(T[q], ensure_ascii=False)}")
    if len(why) > MAX_SHOWN:
        print(f"... {len(why) - MAX_SHOWN} more will be listed again on the next run; to continue now, run prepare again with --doc W/doc.json")


def guard(D, base):
    """The structure must be exactly what it was. Returns a list of problems."""
    bad = []
    for k in ("nodes", "comps", "people", "texts"):
        if set(D[k]) != set(base[k]):
            bad.append(f"{k}: entries changed")
        for i in set(D[k]) & set(base[k]):
            if isinstance(D[k][i], dict) and set(D[k][i]) != set(base[k][i]):
                bad.append(f"{k}.{i}: fields changed")
    if set(D) != set(base):
        bad.append("top-level fields changed")
    for k in ("overview", "comments"):
        if len(D[k]) != len(base[k]):
            bad.append(f"{k}: count changed")
    for x, y in zip(D["comments"], base["comments"]):
        if any(x.get(f) != y.get(f) for f in ("g", "t", "q", "ar", "own")):
            bad.append("a mentor comment's own words changed")
    if [(d["id"], d["q"]) for d in D["decisions"]] != [(d["id"], d["q"]) for d in base["decisions"]]:
        bad.append("decisions: ids or questions changed")
    for t in D["tasks"]:
        if set(t) != {"id", "t", "o", "s", "n", "w", "f"} or t["s"] not in ST - {"none"} or not (t["o"] == "Team" or t["o"] in D["people"]):
            bad.append(f"task {t.get('id')} is malformed")
        elif not isinstance(t["w"], list) or any(len(w) != 2 or w[0] not in D["people"] for w in t["w"]):
            bad.append(f"task {t['id']}: bad waits")
    if len({t["id"] for t in D["tasks"]}) != len(D["tasks"]):
        bad.append("duplicate task")
    for n in [*D["nodes"].values(), *D["comps"].values(), *D["comments"], *D["decisions"]]:
        if n["st"] not in ST:
            bad.append(f"bad status {n['st']}")
    return bad


def ok_type(new, old):
    if isinstance(old, str):
        return isinstance(new, str) and 0 < len(new) <= 600
    return isinstance(new, list) and len(new) <= 12 and all(
        isinstance(x, str) and 0 < len(x) <= 400 or isinstance(x, list) and all(isinstance(y, str) and len(y) <= 400 for y in x) for x in new)


def apply(a):
    D, base, why = (load(f"{a.work}/{n}.json") for n in ("state", "base", "why"))
    E = load(a.edits) if a.edits else {}
    keep = E.pop("keep", [])
    T = texts(D)
    for q, v in E.items():
        if q not in why:
            sys.exit(f"REFUSED: {q} was not listed by prepare. Nothing written.")
        if not ok_type(v, T[q]):
            sys.exit(f"REFUSED: {q} must stay the same kind of value (and short). Nothing written.")
        put(D, q, v)
    D["pending"] = {q: r for q, r in why.items() if q not in E and q not in keep and keep != "all"}
    bad = guard(D, base)
    if bad:
        sys.exit("REFUSED: " + "; ".join(bad) + ". Nothing written.")
    doc = {"updated": D["updated"], "json": json.dumps(D, ensure_ascii=False, separators=(",", ":"))}
    if len(json.dumps(doc).encode()) > 240_000:
        sys.exit("REFUSED: record too large. Nothing written.")
    save(f"{a.work}/final.json", D); save(f"{a.work}/doc.json", doc)
    print(f"OK: {len(E)} reworded, {len(D['pending'])} left for next time.")
    build(a, D)


# ---------------------------------------------------------------- publishing
def page(D):
    with open(HTML, encoding="utf-8") as f:
        h = f.read()
    body = json.dumps(D, ensure_ascii=False, indent=1).replace("<", "\\u003c")
    return SNAP.sub(lambda m: m[1] + body + m[3], h)


def build(a, D):
    h = page(D)
    got = json.loads(SNAP.search(h).group(2))
    if got != D or got["updated"] != today().isoformat() or day(today()) not in got["texts"]["header"]:
        sys.exit("ERROR: the built page does not hold the checked record. Nothing to publish.")
    out = os.path.abspath(f"{a.work}/index.html")
    with open(out, "w", encoding="utf-8") as f:
        f.write(h if h.lstrip().lower().startswith("<!doctype") else "<!DOCTYPE html>\n" + h)
    c = load(CACHE) if os.path.exists(CACHE) else {}
    print(f"PUBLISH {out}  base_version: {c.get('version')}")


def commit(a):
    D = load(f"{a.work}/final.json")
    os.makedirs(os.path.dirname(CACHE), exist_ok=True)
    save(CACHE + ".tmp", {"version": a.version, "main": load(f"{a.work}/main.json"), "json": json.dumps(D, ensure_ascii=False)})
    os.replace(CACHE + ".tmp", CACHE)
    print(f"Remembered: {D['updated']}, version {a.version}.")


def embed(a):
    D = load(f"{a.work}/final.json")
    h = page(D)
    with open(HTML, "w", encoding="utf-8") as f:
        f.write(h)
    print("Snapshot in the HTML updated; nothing outside it changed.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare"); p.add_argument("work"); p.add_argument("--doc"); p.add_argument("--snapshot", action="store_true"); p.add_argument("--no-fetch", action="store_true")
    p = sub.add_parser("apply"); p.add_argument("work"); p.add_argument("edits", nargs="?")
    p = sub.add_parser("embed"); p.add_argument("work")
    p = sub.add_parser("commit"); p.add_argument("work"); p.add_argument("version")
    args = ap.parse_args()
    {"prepare": prepare, "apply": apply, "embed": embed, "commit": commit}[args.cmd](args)
