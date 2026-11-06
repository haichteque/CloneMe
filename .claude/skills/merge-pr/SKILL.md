---
name: merge-pr
description: Check a GitHub pull request (mergeability, CI checks, reviews), merge it, delete its branch and sync the local base branch. Use when the user runs /merge-pr or asks to merge a PR.
argument-hint: "[pr-number|url|branch] [--squash|--rebase|--merge]"
disable-model-invocation: true
allowed-tools: Bash(gh pr view:*), Bash(gh pr checks:*), Bash(gh pr list:*), Bash(gh pr merge:*), Bash(gh repo view:*), Bash(git status:*), Bash(git branch:*), Bash(git switch:*), Bash(git fetch:*), Bash(git pull --ff-only:*), Bash(git log:*)
---

# Merge a pull request

Merge a PR safely. Arguments (all optional): `$ARGUMENTS`

- **Which PR:** a number, URL or branch name. With none, use the PR for the current branch.
- **Strategy:** `--merge` (default; keeps every commit), `--squash` or `--rebase`.

## Steps

1. **Identify the PR:**
   ```
   gh pr view <arg> --json number,title,url,state,isDraft,baseRefName,headRefName,mergeable,mergeStateStatus,reviewDecision,commits
   ```
   If no PR is found, say so and stop.

2. **Pre-merge checks.** Stop and report if any of these fail:
   - `state` is `OPEN`. If it's already merged, say so and skip to step 5.
   - It isn't a draft. Offer `gh pr ready <n>` instead of merging.
   - `mergeable` isn't `CONFLICTING`. If it is, list the conflict and suggest rebasing or merging the base branch
     into the PR branch. Don't resolve conflicts unasked.
   - `gh pr checks <n>`: failing checks block the merge. Show which ones. Pending checks: ask whether to wait
     (`gh pr checks <n> --watch`) or stop. A repo with no checks is fine.
   - `reviewDecision`: `CHANGES_REQUESTED` blocks the merge. `REVIEW_REQUIRED` usually means branch protection
     will refuse it, so tell the user.

3. **Merge:**
   ```
   gh pr merge <n> --<strategy> --delete-branch
   ```
   - Don't pass `--admin` or otherwise bypass branch protection unless the user explicitly asks.
   - If GitHub refuses the merge, report its message verbatim.

4. **Verify:** `gh pr view <n> --json state,mergedAt,mergeCommit` should show `MERGED`.

5. **Sync locally:**
   - If the working tree is dirty, skip this step and tell the user.
   - Otherwise:
     ```
     git fetch origin
     git switch <base>
     git pull --ff-only origin <base>
     ```
   - If the fast-forward fails because the local base has commits that aren't on the remote, **don't reset**.
     Explain the divergence and let the user decide.
   - Delete the local feature branch with `git branch -d <head>`. Use lowercase `-d`, so git refuses if anything
     is unmerged.

6. **Report:** PR number and title, strategy, merge commit SHA, and that the local `<base>` is now at that commit.
