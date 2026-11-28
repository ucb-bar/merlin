# Migration branch

This branch intentionally starts without compiler code. Read README.md, MIGRATION.md, and sources.lock.json before selecting a component to migrate.

- Migrate only the requested component and its actual dependency closure. Do not bulk-import an existing tree, generated artifacts, or experiment data.
- Preserve the existing published branches and historical evidence. A missing component here does not mean the original source is obsolete or safe to delete.
- Keep shared mechanisms in Merlin, frontend conversion in model2MLIR, and target-specific code in the backend repository.
- Derive optimizations from semantics, shapes, layouts, numerical contracts, and hardware facts. Never select behavior using model names or reference outputs.
- Keep numerical policies explicit and independent verification separate from the implementation under test.
- Add tests and a small runnable example with each migrated capability. Report source checks, numerical execution, and performance measurements separately.
- Preserve source provenance and license notices when copying code.
- Use type(scope): summary commit messages. Do not add coauthor or session trailers.
- Do not push, merge, or publish unless the user authorizes it.

Workspace instructions still apply. Read external donor repositories without modifying their checkouts. On this machine, edits require task-owned worktrees and generated temporary files belong under the task's TMPDIR.
