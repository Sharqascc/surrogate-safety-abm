# main is protected — workflow for changes

`enforce_admins` is ON. Direct pushes to `main` are rejected server-side.
Use a branch + PR.

## Standard workflow

    git checkout -b feat/<thing>
    # ... edit ...
    git add -A && git commit -m "feat: <thing>"
    git push -u origin feat/<thing>
    gh pr create --fill
    gh pr checks --watch          # wait for 4 required checks
    gh pr merge --squash --delete-branch

## Why squash only?

`required_linear_history` is ON — merge commits are rejected.
Use `--squash` or `--rebase`, never `--merge`.

## The 4 required checks (from .github/workflows/ci.yml)

- `test (py3.11)` — pytest on Python 3.11
- `test (py3.12)` — pytest on Python 3.12
- `test (py3.13)` — pytest on Python 3.13
- `build` — package build

Don't remove a check from the ruleset without deleting the corresponding job —
otherwise the rule is unsatisfiable and every push gets bypassed.

## Emergency bypass (rare — CI outage or urgent hotfix)

    gh api -X DELETE repos/Sharqascc/surrogate-safety-abm/branches/main/protection/enforce_admins
    git push
    gh api -X POST   repos/Sharqascc/surrogate-safety-abm/branches/main/protection/enforce_admins

Document the reason in the commit message. The bypass leaves no PR trail —
the commit message is your only audit record. Turn enforcement back on
immediately after.

## PR dispatch troubleshooting

Symptom: PR opened but `gh run list --branch <br>` shows no
`pull_request` run within 60s.

**Known issue (2026-12-02, unresolved):** dispatch wedge not
fixed by Actions toggle. Two consecutive PRs (#24, #25) plus
a fresh probe from origin/main all failed. Config verified
correct via 3-way check (yaml + API + history 23/24 fired).

**Workaround:** emergency bypass (top of this file) for
merges until GitHub Support resolves.

**Filing:** github.com/github/support with run IDs from
the failed probes.
