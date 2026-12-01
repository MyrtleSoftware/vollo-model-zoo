---
name: stacked-prs-myrtiak
description: >-
  How stacked (dependent) pull requests land in this repo, where Myrtiak
  (Myrtle's fork of the Kodiak merge bot), not GitHub, merges PRs. Use
  alongside the gh-stack skill whenever you create, label, queue, land, or
  restack a chain of PRs; when a stacked PR shows CONFLICTING, loses its
  `ready-for-merge` label, or never merges after its parent landed; before
  running `gh stack merge`, `gh stack link`, or `gh stack unstack`; or when
  local stack branches look stale. Where it disagrees with gh-stack about
  merging, this skill wins.
---

# Stacked PRs with Myrtiak

The `gh-stack` skill covers the `gh stack` CLI. This skill covers what is
different here. Myrtiak merges PRs, not GitHub. And it rewrites a PR's
commits whenever the PR is behind `main`.

## What Myrtiak is

Myrtiak is Myrtle's fork of [Kodiak](https://kodiakhq.com), a GitHub merge
bot. The fork lives at `MyrtleSoftware/kodiak-myrtle` and runs on Myrtle's own
instance at `kodiak.myrtle.ai`, as the GitHub App `myrtiak`. Its merges,
pushes, and check runs appear as `myrtiak[bot]`. A repo opts in by adding a
`.kodiak.toml` at its root. Kodiak has no comment commands. The only controls
are labels and the branch protection on the base branch.

- **Branch protection on `main` decides what can merge.** Required approvals
  and required checks live there, not in `.kodiak.toml`. Myrtiak merges a PR
  only when GitHub says the protection is satisfied.
- **An unprotected base is ignored.** A PR whose base branch has no
  protection, such as a PR above the bottom of a stack, gets the status
  `Ignored (base branch '...' has no branch protection; ...)`. Nothing else
  happens to it until GitHub retargets it.
- **`.kodiak.toml` holds the rest:** the labels, the update method, and what
  blocks a merge. It blocks a PR whose required check was skipped, because
  GitHub counts a skipped job as passed.
- **Status is a check run.** Myrtiak reports through a check run named
  `kodiakhq: status`. A block, `cannot merge (...)`, or a configuration error
  is a failed check, a red X. `Ignored`, `enqueued`, and `merge complete`
  stay neutral, which GitHub lists as skipped.
- **A conflict drops the label.** When a labelled PR is `CONFLICTING`, Myrtiak
  comments on it and removes `ready-for-merge`. Add the label back after you
  fix the conflict.

## How a stack lands

A PR above the bottom of a stack targets its parent's branch, which has no
protection. So only the bottom PR can queue. Labelled PRs above it show the
`Ignored` status until they reach the bottom. Myrtiak works on one
PR at a time per base branch, first come, first served. Each landing:

1. If the bottom PR is behind `main`, Myrtiak has GitHub rebase it, which
   gives its commits new SHAs. It waits for the checks, then merges the PR
   with a merge commit.
2. GitHub retargets the next PR to `main`.
3. **Native stacks only:** GitHub then rebases every PR still above the merged
   one, using `--onto` the parent's old tip. These pushes appear in the timeline
   as `myrtiak[bot]`, because GitHub credits them to whoever merged the parent.
4. The new bottom PR targets `main` and sits on its tip. The retarget makes
   Myrtiak evaluate it again. If it is approved and labelled
   `ready-for-merge`, Myrtiak queues it. Unless another PR lands first,
   Myrtiak merges it without rewriting it. The cycle repeats.

Without a native stack (PRs only chained by hand-set bases), step 3 never
happens. A retargeted PR then lacks its parent's merge commit. So it is
behind `main`, and Myrtiak rebases it when it lands. The PR above it keeps
the pre-rebase copies of those commits.
GitHub computes mergeability with a 3-way merge from the old fork point. If the
child edits lines near the parent's edits, both sides seem to change the
same region, and the PR goes `CONFLICTING`. Once GitHub retargets it to
`main`, Myrtiak marks it "merge conflict", comments on it, and removes its
`ready-for-merge` label. Other PRs keep landing.

## Rules

- **Make every chain of dependent PRs a native stack.** For new work, use
  `gh stack init`, `add`, and `submit` (see gh-stack). For PRs already chained
  by base, link them by **PR number**, bottom to top:
  `gh stack link --base main 101 102 103`. `link` pushes any branch name it is
  given first, and that push fails if your local copy is stale.
- **Never use `gh stack merge` or the merge button.** Myrtiak owns merging. A
  direct stack merge bypasses the queue. It also creates one merge commit for
  the whole group, which breaks one merge commit per PR.
- **Don't unstack or "pop" the bottom PR for Myrtiak.** Myrtiak merges the
  bottom PR of a stack as it is. Unstacking only switches off the automatic
  restack.
- **Label each layer `ready-for-merge` once it is approved.** Only the bottom PR
  queues. Each one above shows `Ignored` until it reaches the bottom, then
  queues by itself.
- **Keep every layer free of merge commits.** Rebase a branch onto `main`
  instead of merging `main` into it. A merge commit blocks the PR until the
  branch is rebased.
- **Remove `ready-for-merge` to take a PR out of the queue.** Myrtiak reads no
  comments, so there is no command to queue, dequeue, or rebase a PR.
- **Use gh-stack v0.2.0 or later** (`gh extension upgrade stack`). Tracking a
  stack whose branches are spread across worktrees needs it.

Every restack force-pushes all the PRs above the merged one. When Myrtiak
merged the parent, those pushes come from `myrtiak[bot]`, and CI runs only for
the new bottom PR. The PRs above it skip CI, so one broken by the landing finds
out only when it reaches the bottom. Myrtiak's own rebase of a bottom PR is
also a `myrtiak[bot]` push, but that PR targets its stack's base, so it gets
full CI. If the parent landed any other way, such as the merge button or
`gh stack merge`, every layer gets full CI. An author's own push to any layer
gets full CI, and so does **Re-run all jobs**. **Re-run failed jobs** leaves
skipped jobs skipped. A skipped required check blocks the merge, so if the new
bottom PR shows its checks as skipped, use **Re-run all jobs**. Approvals
survive a restack whose diff is unchanged.

## Local branches go stale

Both Myrtiak's rebase and GitHub's restack rewrite branches on the remote.
Local branches, including ones checked out in other worktrees, are left
behind. Pushing a stale one would undo the restack. Before you edit a layer:

```bash
gh stack sync                    # stacks with local tracking (init/submit)
gh stack checkout <stack-number> # first, for stacks made with `link`
git log --oneline <branch>..origin/<branch> # without gh-stack: what you lack
```

## Repairing a chained stack whose child went CONFLICTING

Confirm the cause. Lines marked `-` are the parent's old commits, already on
`main` under new SHAs:

```bash
gh pr view <child> --json mergeable,mergeStateStatus
git cherry -v origin/main origin/<child>
```

Restack bottom to top in a scratch worktree, from the remote tips.
`main` moves often, so fetch again just before you start.

```bash
git rebase --onto origin/main <parent's old tip> <child's old tip>
git rebase --onto <new child> <child's old tip> <grandchild's old tip>  # etc.
```

Before pushing, check every layer:

- The commit count is unchanged.
- `git range-diff <old range> <new range>` shows only `=`.
- `git diff <old tip> <new tip>` equals exactly what `main` gained since the
  old fork point.

Then push all the branches in one go:

```bash
git push --atomic origin \
  --force-with-lease=refs/heads/<branch>:<old sha> ... \
  <new sha>:refs/heads/<branch> ...
```

Finish by `gh stack link`-ing the PRs, so the next landing restacks itself.
Then add `ready-for-merge` back to the child. Myrtiak removed it when it saw
the conflict.

To predict which layer will conflict when its parent gets rewritten, run a
3-way merge with no checkout:

```bash
git merge-tree --write-tree --name-only \
  --merge-base=<grandparent tip> <parent tip> <child tip>
```

## Inspecting stacks without local tracking

```bash
gh api "repos/MyrtleSoftware/vollo-model-zoo/stacks?pull_request=<n>"
gh api graphql -f query='{repository(owner:"MyrtleSoftware",
  name:"vollo-model-zoo"){pullRequest(number:<n>){stack{number size}}}}'
gh api repos/MyrtleSoftware/vollo-model-zoo/issues/<n>/timeline --paginate \
  --jq '.[] | [.created_at, .event, .actor.login] | @tsv'
```

Myrtiak's reason for not merging a PR is the title of its check run:

```bash
gh api "repos/MyrtleSoftware/vollo-model-zoo/commits/$(gh pr view <n> \
  --json headRefOid --jq .headRefOid)/check-runs" \
  --jq '.check_runs[] | select(.name == "kodiakhq: status") | .output.title'
```

In the timeline, look for these events:

- `added_to_stack`: the PR is in a native stack.
- `automatic_base_change_succeeded`: the PR was retargeted.
- `head_ref_force_pushed`: who rewrote the branch. `myrtiak[bot]` right after
  a retarget is GitHub's restack. `myrtiak[bot]` on a bottom PR with no
  retarget is Myrtiak's own rebase before a merge.
- `unlabeled` by `myrtiak[bot]`: Myrtiak dropped `ready-for-merge` over a
  merge conflict.

## Maintaining the gh-stack skill

`.claude/skills/gh-stack/` is vendored, unmodified, from `github/gh-stack` by
`gh skill install github/gh-stack gh-stack --agent claude-code`. Pre-commit
excludes it. Refresh it with `gh skill update gh-stack` rather than by hand.
