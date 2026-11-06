---
name: create-pr
description: Push the current branch and open a GitHub pull request with a generated title and description. Use when the user runs /create-pr or asks to open a PR for their work.
argument-hint: "[base-branch] [--draft] [extra context for the description]"
disable-model-invocation: true
allowed-tools: Bash(git status:*), Bash(git branch:*), Bash(git log:*), Bash(git diff:*), Bash(git rev-parse:*), Bash(git fetch:*), Bash(git push -u origin:*), Bash(git switch -c:*), Bash(gh pr create:*), Bash(gh pr list:*), Bash(gh pr view:*), Bash(gh repo view:*)
---

# Create a pull request

Open a PR for the current work. Arguments (all optional): `$ARGUMENTS`

- A first word that names a branch is the **base** (default: the repo's default branch).
- `--draft` opens it as a draft.
- Anything else is extra context to fold into the description.

## Steps

1. **Inspect state.** Run these in parallel:
   - `git status --short`
   - `git branch --show-current`
   - `gh repo view --json defaultBranchRef,nameWithOwner`
   - `gh pr list --head <current-branch> --json number,url,state`

2. **Stop early when:**
   - **A PR already exists for this branch:** show its URL and stop. Pushing again updates it.
   - **The base branch doesn't exist on the remote**, which happens in an empty repo: stop and tell the user.
     Never create the base branch on your own.

3. **Never open a PR from the base branch.** If the current branch *is* the base branch (e.g. `main`):
   1. Create a feature branch named after the work: `git switch -c <type>/<short-kebab-summary>`.
   2. Tell the user the name you picked.
   3. The local base branch keeps its commits. Mention that they may want to reset it to `origin/<base>` after the
      PR merges.

4. **Uncommitted changes.** If `git status` shows any, ask the user whether to commit them first; don't silently
   leave them out. Commit only if they say yes.

5. **Gather the change set:**
   - `git fetch origin <base>`
   - `git log --oneline origin/<base>..HEAD`
   - `git diff --stat origin/<base>...HEAD`

   Read the diffs of the most important files if the commit messages don't explain the change well enough.

6. **Push:** `git push -u origin <branch>`. Never force-push, and never push to the base branch.

7. **Write the PR:**
   - **Title:** imperative and at most 70 characters, describing the outcome (not "Update files").
   - **Body** (markdown), with these sections:
     - `## Summary`: 2–5 bullets on what changed and why.
     - `## Changes`: grouped by area, naming the key files.
     - `## Testing`: what was run and its results. Only state tests that actually ran in this session or appear
       in the commits; otherwise write "Not run".
     - `## Notes`: risks, follow-ups or breaking changes. Leave the section out if there are none.
   - End the body with the attribution line from the session's system reminder, if there is one (e.g.
     `🤖 Generated with [Claude Code](https://claude.com/claude-code)`).
   - Don't `@mention` anyone unless the user asked you to.

8. **Create it.** Pass the body through a heredoc so the formatting survives:
   ```
   gh pr create --base <base> --head <branch> --title "<title>" --body-file - [--draft] <<'EOF'
   ...body...
   EOF
   ```

9. **Report** the PR URL, its number, the base and head branches, and the commit count. Suggest `/merge-pr <number>`
   as the next step.
