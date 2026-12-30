"""Version history outside the workspace, and the provenance records of a version."""

import subprocess
from pathlib import Path

from merlin.oot.repository import provenance, versions


def _tree(tmp_path: Path, text: str) -> Path:
    tree = tmp_path / "tree"
    tree.mkdir(exist_ok=True)
    (tree / "a.txt").write_text(text)
    (tree / "build").mkdir(exist_ok=True)
    (tree / "build" / "big.o").write_text("object")
    return tree


def test_commits_tags_extract_and_export(tmp_path):
    git_dir = tmp_path / "oot.git"
    versions.init(git_dir)
    first = versions.commit(git_dir, _tree(tmp_path, "one"), "round 000")
    versions.tag(git_dir, versions.next_version(git_dir), "first")
    second = versions.commit(git_dir, _tree(tmp_path, "two"), "round 001")
    versions.tag(git_dir, versions.next_version(git_dir), "second")
    assert first != second and versions.versions(git_dir) == ["version-1", "version-2"]
    out = tmp_path / "out"
    assert versions.extract(git_dir, "version-1", out) == first
    assert (out / "a.txt").read_text() == "one" and not (out / "build").exists()  # build output is never committed
    versions.export(git_dir, tmp_path / "clone")
    log = subprocess.run(
        ["git", "-C", str(tmp_path / "clone"), "log", "--format=%s %an"], capture_output=True, text=True
    )
    assert log.stdout.splitlines() == ["round 001 merlin-architect", "round 000 merlin-architect"]


def test_hooks_in_the_history_never_run(tmp_path):
    git_dir = tmp_path / "oot.git"
    versions.init(git_dir)
    hook = git_dir / "hooks" / "pre-commit"
    hook.write_text(f"#!/bin/sh\ntouch {tmp_path / 'ran'}\n")
    hook.chmod(0o755)
    versions.commit(git_dir, _tree(tmp_path, "x"), "round 000")
    assert not (tmp_path / "ran").exists()


def test_a_seeded_history_continues_the_source(tmp_path):
    source = tmp_path / "run1" / "oot.git"
    versions.init(source)
    versions.commit(source, _tree(tmp_path, "seed"), "round 000")
    versions.tag(source, "version-1", "v1")
    target = tmp_path / "run2" / "oot.git"
    versions.init(target, seed=tmp_path / "run1")
    assert versions.versions(target) == ["version-1"] and versions.next_version(target) == "version-2"


def test_author_scratch_stays_out_of_new_versions_and_grades(tmp_path):
    history = tmp_path / "oot.git"
    versions.init(history)
    tree = _tree(tmp_path, "seed")
    scratch = tree / ".tmp"
    scratch.mkdir()
    (scratch / "replay.bin").write_bytes(b"diagnostic")
    versions.git(history, "add", "--force", "--", ".tmp", work_tree=tree)
    versions.git(history, "commit", "--quiet", "-m", "old snapshot", work_tree=tree)

    current = versions.commit(history, tree, "new snapshot")
    assert versions.git(history, "ls-tree", "-r", "--name-only", current) == "a.txt"
    recorded = versions.snapshot_into(tree, tmp_path / "snapshot")
    assert not (recorded / ".tmp").exists()
    assert (scratch / "replay.bin").read_bytes() == b"diagnostic"


def test_repo_info_and_record(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    (repo / "f.txt").write_text("x")
    subprocess.run(["git", "-C", str(repo), "add", "."], check=True)
    subprocess.run(
        ["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "c"], check=True
    )
    info = provenance.repo_info(repo / "f.txt")
    assert info["commit"] and info["dirty"] is False and Path(info["root"]) == repo.resolve()
    assert provenance.repo_info(tmp_path / "nowhere") is None
    (repo / "f.txt").write_text("changed")
    record = provenance.record({"agent": {"model": "m"}}, repositories={"r": repo}, inputs={"F": repo / "f.txt"})
    assert record["schema"] == provenance.SCHEMA and record["repositories"]["r"]["dirty"] is True
    assert record["inputs"]["F"]["sha256"] == provenance.digest(repo / "f.txt") and record["environment"]["python"]


def test_quantization_recipes_are_found_in_bundles(tmp_path):
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    (bundle / "recipe.json").write_text('{"schema": "m2m.quant_recipe"}')
    (bundle / "bundle.json").write_text('{"quantization": {"recipe": {"path": "recipe.json"}}}')
    (found,) = provenance.quantization_records([bundle])
    assert found["schema"] == "m2m.quant_recipe" and found["sha256"]


def test_knob_integration_preserves_independent_choices_and_refuses_conflicts(tmp_path):
    import json

    from merlin.oot.repository import hooks, knob_merge

    history = tmp_path / "history.git"
    versions.init(history)
    root = _tree(tmp_path, "compiler")
    config = root / hooks.KNOBS
    config.parent.mkdir(parents=True)

    def setting(name, default=1):
        return dict(name=name, type="int", default=default, values=[1, 2], facts=["row capacity"])

    def document(*knobs, **values):
        return json.dumps(dict(schema=hooks.KNOBS_SCHEMA, knobs=knobs, values=values))

    def save(text):
        config.write_text(text)
        return versions.commit(history, root, "snapshot")

    depth = setting("depth")
    base = document(depth)
    lead = document(depth, setting("rows"), rows=2)
    peer = document(setting("columns"), depth, columns=1)
    seed, first, second = map(save, (base, lead, peer))
    combined, reason = versions.combine(history, seed, first, second)
    assert not reason
    result = json.loads(versions.git(history, "show", f"{combined}:{hooks.KNOBS}"))
    assert result["values"] == {"rows": 2, "columns": 1}
    assert result["knobs"] == [depth, setting("rows"), setting("columns")]
    changed = document(depth, depth=2)
    for other in [document(), document(setting("depth", 2)), document(depth, depth=1),
                  document(depth, depth=3), document(depth, depth=True), document(depth, depth),
                  document(depth, missing=1), base.replace('"values": {}', '"values": {}, "values": {}')]:
        assert knob_merge.merge(base, changed, other) is None
    assert versions.combine(history, seed, save(changed), save(document())) == (
        None, "overlapping edits in " + hooks.KNOBS
    )
