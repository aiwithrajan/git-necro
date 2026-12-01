# Steering Rule: Git Internals & Primary Repo Integrity

1. **Direct Raw Object Decoding First**: `src/git_necro/dag_plumbing.py` MUST read `.git/objects/<2-hex>/<38-hex>` files directly using Python `zlib.decompress`—never shell out to `git show` or `git cat-file` for loose objects.
2. **Mandatory SHA-1 Verification**: Every loose object decompressed from disk MUST verify `hashlib.sha1(decompressed_bytes).hexdigest() == sha` and validate the `<type> <size>\0<body>` header and exact byte length before parsing fields.
3. **SHA-256 Guard**: Check `.git/config` for `extensions.objectformat = sha256` (case-insensitive) and raise `UnsupportedObjectFormatError` immediately.
4. **Packfile Fallback Only When Loose Missing**: Fall back to `git cat-file` (with `shell=False`) only when the loose object path does not exist on disk (e.g., packed objects under `.git/objects/pack/*.pack`).
5. **Zero Primary Working-Tree Mutations**: NEVER execute `git checkout`, `git reset`, `git clean`, or `git revert` inside the user's primary repository directory. Only read-only inspections (`rev-parse`, `cat-file`, `worktree add`, `worktree remove`, `worktree prune`, `apply --check`) and user-triggered `[P]` Apply / `[U]` Undo (`git apply` / `git apply -R`) may touch the primary repo.
6. **Deterministic First-Parent Spine**: For merge histories, follow `parents[0]` strictly to build an unambiguous $O(\log N)$ bisection spine.
