"""Release automation: commit, push, PR, wait for checks, merge.

One command does what previously required ten manual cells:

    surrogate-safety release \
        --commit-msg "test: fix xyz" \
        --pr-title "test: fix xyz" \
        --pr-body "Closes finding #N. 17/5 unchanged."

Token resolution order (highest wins): --token flag, GITHUB_TOKEN env.
Branch auto-generated from --pr-title if not given.

If a PR for the branch already exists, the push updates it — no duplicate.
If any required check fails, merge is aborted and the command exits non-zero.

Safety:
  * --dry-run validates config and prints the plan, touches nothing.
  * refuses to run if `git status` is clean (nothing to commit).
  * `--no-wait` returns immediately after PR creation (no polling).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

DEFAULT_REPO = "Sharqascc/surrogate-safety-abm"
DEFAULT_BASE = "main"


# ── helpers ──────────────────────────────────────────────────────────────

def _run(cmd: list[str], cwd: Path, check: bool = True) -> subprocess.CompletedProcess:
    r = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)
    if check and r.returncode != 0:
        sys.stderr.write(f"$ {' '.join(cmd)}\n{r.stderr}\n")
        raise SystemExit(r.returncode)
    return r


def _slugify(text: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    return s[:60] or "auto-branch"


def _api(url: str, token: str, method: str = "GET", data: dict | None = None):
    payload = json.dumps(data).encode() if data is not None else None
    req = urllib.request.Request(
        url, data=payload, method=method,
        headers={
            "Authorization": f"Bearer {token}",
            "Accept": "application/vnd.github+json",
            "Content-Type": "application/json",
            "User-Agent": "surrogate-safety-release",
        })
    return urllib.request.urlopen(req)


def _resolve_token(arg_token: str | None) -> str:
    token = arg_token or os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN")
    if not token:
        raise SystemExit(
            "error: no token. Pass --token or set GITHUB_TOKEN / GH_TOKEN env var.")
    return token


# ── main ────────────────────────────────────────────────────────────────

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="surrogate-safety release",
        description="Commit, push, PR, wait for checks, merge.",
    )
    parser.add_argument("--commit-msg", required=True)
    parser.add_argument("--pr-title", required=True)
    parser.add_argument("--pr-body", default="")
    parser.add_argument("--branch", default=None,
                        help="branch name (auto-generated from --pr-title if omitted)")
    parser.add_argument("--token", default=None,
                        help="GitHub token (default: GITHUB_TOKEN / GH_TOKEN env)")
    parser.add_argument("--repo", default=DEFAULT_REPO)
    parser.add_argument("--base", default=DEFAULT_BASE)
    parser.add_argument("--merge-method", default="squash",
                        choices=["squash", "merge", "rebase"])
    parser.add_argument("--no-wait", action="store_true",
                        help="return after PR creation; don't poll checks")
    parser.add_argument("--timeout", type=int, default=600,
                        help="seconds to wait for checks (default 600)")
    parser.add_argument("--dry-run", action="store_true",
                        help="print plan, touch nothing")
    parser.add_argument("--cwd", type=Path, default=Path.cwd())
    args = parser.parse_args(argv)

    R = args.cwd
    branch = args.branch or f"release/{_slugify(args.pr_title)}"

    # ── preflight ────────────────────────────────────────────────────────
    status = _run(["git", "status", "--porcelain"], R).stdout.strip()
    if not status:
        print("error: nothing to commit (working tree clean)", file=sys.stderr)
        return 1

    staged_preview = [l for l in status.splitlines()]
    print(f"plan:")
    print(f"  cwd        : {R}")
    print(f"  branch     : {branch}")
    print(f"  base       : {args.base}")
    print(f"  repo       : {args.repo}")
    print(f"  files      : {len(staged_preview)} changed")
    for line in staged_preview[:10]:
        print(f"      {line}")
    if len(staged_preview) > 10:
        print(f"      ... ({len(staged_preview) - 10} more)")
    print(f"  merge      : {args.merge_method}")
    print(f"  wait       : {'no' if args.no_wait else f'yes ({args.timeout}s max)'}")

    if args.dry_run:
        print("\n--dry-run: no changes made")
        return 0

    token = _resolve_token(args.token)

    # ── identity ─────────────────────────────────────────────────────────
    _run(["git", "config", "user.name", "colab-bot"], R)
    _run(["git", "config", "user.email", "colab-bot@users.noreply.github.com"], R)
    print("✓ identity configured")

    # ── remote token ─────────────────────────────────────────────────────
    url = f"https://x-access-token:{token}@github.com/{args.repo}.git"
    _run(["git", "remote", "set-url", "origin", url], R)
    print("✓ remote token embedded")

    # ── branch + commit ──────────────────────────────────────────────────
    _run(["git", "checkout", "-B", branch], R)
    _run(["git", "add", "-A"], R)
    r = _run(["git", "commit", "-m", args.commit_msg], R)
    sha = _run(["git", "rev-parse", "--short", "HEAD"], R).stdout.strip()
    print(f"✓ committed: {sha}")

    # ── push ─────────────────────────────────────────────────────────────
    r = _run(["git", "push", "-u", "origin", branch], R, check=False)
    if r.returncode != 0:
        sys.stderr.write(r.stderr + "\n")
        return 1
    print(f"✓ pushed: origin/{branch}")

    # ── PR: reuse if exists, else create ─────────────────────────────────
    pr_number: int | None = None
    try:
        with _api(
            f"https://api.github.com/repos/{args.repo}/pulls"
            f"?head={args.repo.split('/')[0]}:{branch}&state=open",
            token) as r_:
            existing = json.load(r_)
        if existing:
            pr_number = existing[0]["number"]
            print(f"✓ PR #{pr_number} already open (updating via push)")
        else:
            with _api(
                f"https://api.github.com/repos/{args.repo}/pulls",
                token, method="POST",
                data={"title": args.pr_title, "head": branch,
                      "base": args.base, "body": args.pr_body}) as r_:
                pr = json.load(r_)
            pr_number = pr["number"]
            print(f"✓ PR #{pr_number} opened: {pr['html_url']}")
    except urllib.error.HTTPError as e:
        sys.stderr.write(f"GitHub API {e.code}: {e.read().decode()[:400]}\n")
        return 1

    if args.no_wait:
        print(f"\n--no-wait: not polling checks. PR #{pr_number} awaiting review.")
        return 0

    # ── wait for checks ──────────────────────────────────────────────────
    print(f"\nwaiting for checks (max {args.timeout}s)...")
    t0 = time.time()
    while time.time() - t0 < args.timeout:
        try:
            with _api(
                f"https://api.github.com/repos/{args.repo}/commits/{branch}/check-runs",
                token) as r_:
                runs = json.load(r_)["check_runs"]
        except urllib.error.HTTPError as e:
            print(f"  poll error {e.code}, retrying...")
            time.sleep(15); continue

        completed = [c for c in runs if c["status"] == "completed"]
        all_done = len(completed) == len(runs) and runs
        for c in runs:
            line = f"  {c['name']:<25} {c['status']:<12} {c.get('conclusion') or '-'}"
            print(line)
        if all_done:
            ok = all(c["conclusion"] in ("success", "skipped", "neutral")
                     for c in runs)
            if ok:
                print("✓ all checks green")
                break
            print("✗ a check failed — aborting merge", file=sys.stderr)
            return 1
        print(f"  ... ({len(completed)}/{len(runs)} complete)")
        time.sleep(15)
    else:
        print("✗ timeout waiting for checks", file=sys.stderr)
        return 1

    # ── merge ────────────────────────────────────────────────────────────
    try:
        with _api(
            f"https://api.github.com/repos/{args.repo}/pulls/{pr_number}/merge",
            token, method="PUT",
            data={"merge_method": args.merge_method,
                  "commit_title": f"{args.pr_title} (#{pr_number})"}) as r_:
            m = json.load(r_)
        print(f"✓ merged: {m['sha'][:7]}")
    except urllib.error.HTTPError as e:
        sys.stderr.write(f"merge failed {e.code}: {e.read().decode()[:400]}\n")
        return 1

    # ── verify main clean ────────────────────────────────────────────────
    _run(["git", "fetch", "origin", "--quiet"], R)
    _run(["git", "checkout", args.base], R)
    _run(["git", "reset", "--hard", f"origin/{args.base}"], R)
    head = _run(["git", "rev-parse", "HEAD"], R).stdout.strip()[:7]
    final = _run(["git", "status", "--porcelain"], R).stdout.strip()
    print(f"✓ {args.base} at {head}, {'clean' if not final else 'DIRTY'}")
    return 0
