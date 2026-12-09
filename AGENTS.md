# Merlin development

- Keep shared compiler mechanisms in Merlin, frontend conversion in model2MLIR, and target-specific lowering in the backend repository.
- Define optimizations from semantics, shapes, layouts, numerical contracts, and hardware facts. Use the same compiler paths across applications.
- Keep numerical policies explicit and compare compiler results with an independent reference.
- Include a runnable example and coverage for each migrated capability. Report source checks, numerical execution, and performance measurements separately.
- Preserve source provenance and license notices. The source lock records pinned revisions for migrated components.
- Use `type(scope): summary` for commits. Publish changes only with authorization.
