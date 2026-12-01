# `enhanced`

ParadaCarleton's build of Mooncake.jl: chalk-lab/Mooncake.jl `main` plus the pull requests
from this fork that `main` does not contain yet. Our projects load this branch's head.

Order (steps 1-4 each fast-forward the one before; later steps merge into the branch):

1. chalk-lab `main` at 61128b2 ("Rules for Base._unsetindex! on MemoryRef", #1352; includes #1334).
2. `forward-rule-copy` up to ac4a80f: chalk-lab/Mooncake.jl#1357, `build_frule` returns a copy of
   a cached derived rule (7ce005f, afd4f2d, and the merge of `main` in ac4a80f).
3. `world-carry-pr`: carry derived rules across world moves that invalidate nothing they depend on
   (38b262d, 88608a9, 881124d, and the formatting commit on top).
4. This file.
5. A merge of chalk-lab `main` (v0.5.65).
6. A merge of `friendly-array-input`: chalk-lab/Mooncake.jl#1366, forward mode accepts array
   tangents of another array type (1ddc8b2, 526cd8f).
7. A merge of `shared-forward-rules` (6f300598, on chalk-lab `main` b00fb6a): a derived forward
   rule without per-call state is shared rather than copied. With step 3, a cache fetch shares one
   copy rebased to the fetching world (`shared_rule_at`), made on that world's first fetch.
8. A merge of `lazy-zero-tangent-cache` (fork PR #6, f7375af): `zero_tangent` skips the aliasing
   cache for arrays of isbits elements.
9. 915bff0, on the branch directly: the `logsumexp` frule reads an isbits array (`SVector`) through
   its tangent.
10. A merge of chalk-lab `main` (v0.5.73, bed352b). It brings the `log1pexp` rule that works with
    LogExpFunctions 1.0.6, which renamed `_log1pexp_thresholds`.
11. A merge of `upsilon-undef` (fork PR #9): forward mode through `try` blocks. It keeps a
    try-entry `UpsilonNode` without a value (56ddb29), reads `Expr(:the_exception)` with a zero
    tangent (d9ce1d9), and stops Julia 1.10 irinterp folding upsilons and PhiC nodes (bcbb6c1).
12. A merge of `nested-forward` (fork PR #11, 8d82d15): nested forward mode through lazy rules.
    `_build_lazy_frule` is a forward primitive, `replacefield!` has an frule, and atomic orders skip
    tangent fields.
13. A merge of `nested-forward-ir` (fork PR #12): nested forward mode through memory copies. A
    derived forward rule runs inlined IR but keeps, in its `MistyClosure`'s `ir`, IR whose `frule!!`
    calls stay calls. An outer forward pass then meets primitives in place of raw `memmove`.

Left out: `scopedvalue-zero-derivative` (#1346, one commit 1dc9f89, closed unmerged). A zero
derivative for reading a `ScopedValue` is wrong whenever the scoped value depends on the input, so
the maintainers closed it in favour of #1348, which refuses ScopedValue access; #1348 is open and
not in `main`.

Left out: `compile-latency`, `compile-latency-c2`, `compile-latency-c2only` (153a4c3, 54867ba,
d88525a): compile-time experiments, abandoned after a 2.4x warm-solve regression.

`irv` (the fork's earlier branch) is ac4a80f, covered by step 2.
