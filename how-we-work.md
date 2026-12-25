# How we work (since 24 December 2026)

All development is on upstream `main`. We keep no line of our own for ExecuTorch 1.5 or 1.6 any more. Only `ci/1.5` stays, and it is fixed.

## The lines on the fork

| Name | Holds |
|---|---|
| `main` | a copy of upstream `main`, nothing else; it only moves forward |
| `pr/<topic>` | one open pull request for upstream |
| `ci/1.5` | the fixed ExecuTorch 1.5 of the driver test. Its stock build is the tag `ci/1.5-stock` |
| `refs/sync/dev` | the development line: kernels, tables, tests, tools. Both sides write here |
| `refs/sync/notes` | this line. Both sides write here |
| `refs/sync/a`, `b`, `c` | the lines before `refs/sync/dev`; no new commits there. `dev` contains `a` and `c`, but not `b`. They go once nobody uses them |
| tags `archive/*` and `sarc/1.5-r2` | old lines, for reading only |

`refs/sync/dev` and `refs/sync/notes` are hidden: the list of branches and a plain clone do not show them. They are not secret: `git ls-remote` lists them for everybody. **Never push them as a normal branch or as a tag.**

## Set up a clone (once)

    git remote add upstream https://github.com/pytorch/executorch.git
    git config --add remote.origin.fetch '+refs/sync/*:refs/remotes/origin/sync/*'
    git fetch origin
    git fetch upstream main
    git switch -c sync-dev --no-track origin/sync/dev
    git config branch.sync-dev.remote origin
    git config branch.sync-dev.merge refs/sync/dev
    git config branch.sync-dev.pushRemote no-public-push

The notes get a folder of their own beside the clone:

    git worktree add --no-track -b sync-notes ../sync-notes origin/sync/notes
    git config branch.sync-notes.remote origin
    git config branch.sync-notes.merge refs/sync/notes
    git config branch.sync-notes.pushRemote no-public-push

The last line of each block makes a bare `git push` fail. **It does not stop `git push origin sync-dev`, `git push --all`, `git push --mirror` or the "publish branch" button of an editor. Each of them would create a public branch with our whole history.** Never use them in this clone.

A small script stops such a push before anything leaves the machine. It compares the commits, so a clean `pr/<topic>` passes. Install it once in every folder of the clone:

    for d in "$(git rev-parse --git-dir)" "$(git rev-parse --git-common-dir)"; do
      mkdir -p "$d/hooks"
      git show origin/sync/notes:.githooks/pre-push > "$d/hooks/pre-push"
      chmod +x "$d/hooks/pre-push"
    done

The folder of the notes brings it along. `git push --no-verify` skips it: do not use that here.

## Every day

    git pull --ff-only
    git push origin sync-dev:refs/sync/dev

In the folder of the notes the second line is `git push origin sync-notes:refs/sync/notes`.

- If both sides have new commits, the pull stops ("Not possible to fast-forward") and a push is rejected. Then run `git merge origin/sync/dev`, test again and push. No rebase of commits that are pushed, no forced push.
- Upstream `main` is merged into the development line from time to time, by one side. That side names the upstream commit before it starts, and says when the result is tested and pushed. Until then the other side pushes nothing to `dev`.
- Put our own code into new files where possible. Every upstream file that we change costs work at each merge.

## A pull request for upstream

1. Start from the newest upstream `main`: `git fetch upstream main`, then `git switch -c pr/<topic> --no-track upstream/main`.
2. Bring over only what the change needs, as fresh commits. Never merge the development line into it: that would carry our whole history along.
    - A file that only we have: `git checkout origin/sync/dev -- <file>`.
    - An upstream file that we changed (48 today): only the lines that the change needs, **never the whole file**. The whole file would bring our other changes along, and it would silently undo what upstream changed in it since our last merge. `git diff upstream/main...origin/sync/dev -- <file>` shows our changes; cut that down and apply it with `git apply --3way`.
3. Before the push, read everything that goes out: `git log -p upstream/main..HEAD`. Our own things stay out of files, comments, commit messages, branch names and the text of the pull request: internal devices and their data, anything that is not released, our notes and tools.
4. After it is merged: delete the branch and merge upstream `main` into the development line. Where both have the same code, take upstream's version and keep only what upstream does not have. Do not revert our old commit: that would take the accepted code out again.
