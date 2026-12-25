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
| `refs/sync/a`, `b`, `c` | the lines before `refs/sync/dev`. `dev` contains `a` and `c`. They go once nobody uses them |
| tags `archive/*` and `sarc/1.5-r2` | old lines, for reading only |

`refs/sync/dev` and `refs/sync/notes` are hidden: the list of branches and a plain clone do not show them. **Never push them as a normal branch or as a tag.**

## Set up a clone (once)

    git config --add remote.origin.fetch '+refs/sync/*:refs/remotes/origin/sync/*'
    git fetch origin
    git switch -c sync-dev --no-track origin/sync/dev
    git config branch.sync-dev.remote origin
    git config branch.sync-dev.merge refs/sync/dev
    git config branch.sync-dev.pushRemote no-public-push

The last line makes a bare `git push` fail. Without it, `git push` could create a public branch. For the notes, do the same with `notes` in place of `dev`; `git worktree add` gives them a folder of their own.

## Every day

    git pull --ff-only
    git push origin HEAD:refs/sync/dev

- Pull before you push. If the other side was faster, merge. No rebase of commits that are pushed, no forced push.
- Upstream `main` is merged into the development line from time to time, by one side only. Tell the other side first.
- Put our own code into new files where possible. Every upstream file that we change costs work at each merge.

## A pull request for upstream

1. Make a new branch `pr/<topic>` from the newest upstream `main`.
2. Copy only the files that the change needs from the development line (`git checkout origin/sync/dev -- <file>`) and write fresh commits. Never merge the development line into it: that would carry our whole history along.
3. Keep our own things out of files, comments, commit messages, branch names and the text of the pull request: internal devices and their data, anything that is not released, our notes and tools.
4. After it is merged: delete the branch, merge upstream `main` into the development line, and drop our own copy there.
