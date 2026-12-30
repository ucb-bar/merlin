Merlin tools `frontend_inspect` and `frontend_prepare` read a model2MLIR capture bundle (a directory holding a model's captured programs and their reference data).

- `frontend_inspect(bundle, out)` writes the received, validated and prepared artifacts with a `REPORT.md`; read the report first.
- `frontend_prepare(bundle, out)` writes each program's prepared MLIR, which is what a compiler consumes.
