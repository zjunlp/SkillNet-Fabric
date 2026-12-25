from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from pathlib import Path

import pytest

import skillfabric_experiments.skillsbench.packages as packages_module
from skillfabric_experiments.skillsbench.packages import (
    PackageIntegrityError,
    PackageResolutionError,
    ResolvedPackage,
    load_package_catalog,
    materialize_runtime_skills,
    package_tree_sha256,
    resolve_packages,
    write_closure_report,
)


def _sha256(data: bytes) -> str:
    return f"sha256:{hashlib.sha256(data).hexdigest()}"


def _tree_sha256(root: Path) -> str:
    return package_tree_sha256(root)


def _add_package(
    store: Path,
    *,
    canonical_id: str,
    name: str,
    body: bytes,
    reference: bytes = b"reference\n",
) -> dict[str, object]:
    folder_name = canonical_id.removeprefix("skill:")
    package = store / "skills" / folder_name
    package.mkdir(parents=True)
    package.chmod(0o755)
    skill_md = package / "SKILL.md"
    skill_md.write_bytes(body)
    skill_md.chmod(0o644)
    reference_md = package / "reference.md"
    reference_md.write_bytes(reference)
    reference_md.chmod(0o644)
    return {
        "canonical_id": canonical_id,
        "name": name,
        "folder_name": folder_name,
        "repository": "example/skills",
        "commit": "a" * 40,
        "source_path": f"skills/{folder_name}",
        "package_path": f"skills/{folder_name}",
        "skill_path": f"skills/{folder_name}/SKILL.md",
        "skill_md_sha256": _sha256(body),
        "package_sha256": _tree_sha256(package),
    }


def _write_catalog(store: Path, records: list[dict[str, object]]) -> None:
    store.mkdir(parents=True, exist_ok=True)
    formal_records = [
        {
            "canonical_id": record["canonical_id"],
            "name": record["name"],
            "folder_name": record["folder_name"],
            "repository": record["repository"],
            "commit": record["commit"],
            "source_path": record["source_path"],
            "relative_local_path": record["package_path"],
            "skill_md_sha256": record["skill_md_sha256"],
            "tree_sha256": record["package_sha256"],
        }
        for record in records
    ]
    (store / "catalog.jsonl").write_text(
        "".join(json.dumps(record, sort_keys=True) + "\n" for record in formal_records),
        encoding="utf-8",
    )


def _store(tmp_path: Path) -> tuple[Path, list[dict[str, object]]]:
    store = tmp_path / "store"
    first = _add_package(
        store,
        canonical_id="skill:shared-1111111111111111",
        name="shared",
        body=b"---\nname: shared\n---\nfirst\n",
    )
    second = _add_package(
        store,
        canonical_id="skill:shared-2222222222222222",
        name="shared",
        body=b"---\nname: shared\n---\nsecond\n",
    )
    records = [first, second]
    _write_catalog(store, records)
    return store, records


def test_catalog_rejects_duplicate_canonical_ids(tmp_path: Path) -> None:
    store, records = _store(tmp_path)
    _write_catalog(store, [records[0], records[0]])

    with pytest.raises(ValueError, match="duplicate canonical ID"):
        load_package_catalog(store)


def test_catalog_rejects_store_that_is_a_regular_file(tmp_path: Path) -> None:
    store = tmp_path / "store"
    store.write_text("not a package store\n", encoding="utf-8")

    with pytest.raises(PackageIntegrityError, match=r"store.*directory"):
        load_package_catalog(store)


def test_catalog_rejects_catalog_path_that_is_a_directory(tmp_path: Path) -> None:
    store = tmp_path / "store"
    store.mkdir()
    (store / "catalog.jsonl").mkdir()

    with pytest.raises(PackageIntegrityError, match=r"catalog.*regular file"):
        load_package_catalog(store)


@pytest.mark.parametrize("missing", ["store", "catalog"])
def test_catalog_preserves_true_missing_path_outcomes(tmp_path: Path, missing: str) -> None:
    store = tmp_path / "store"
    if missing == "catalog":
        store.mkdir()

    with pytest.raises(FileNotFoundError):
        load_package_catalog(store)


def test_catalog_rejects_noncanonical_id_with_skill_prefix(tmp_path: Path) -> None:
    store = tmp_path / "packages"
    record = _add_package(
        store,
        canonical_id="skill:missing-suffix",
        name="invalid",
        body=b"invalid package\n",
    )
    _write_catalog(store, [record])

    with pytest.raises(ValueError, match="canonical Skill ID"):
        load_package_catalog(store)


def test_catalog_rejects_legacy_packages_jsonl(tmp_path: Path) -> None:
    store = tmp_path / "packages"
    record = _add_package(
        store,
        canonical_id="skill:local-1111111111111111",
        name="local",
        body=b"local package\n",
    )
    legacy = {
        "canonical_id": record["canonical_id"],
        "name": record["name"],
        "folder_name": record["folder_name"],
        "package_path": record["package_path"],
        "skill_path": record["skill_path"],
        "skill_md_sha256": record["skill_md_sha256"],
        "package_sha256": record["package_sha256"],
    }
    store.joinpath("packages.jsonl").write_text(json.dumps(legacy) + "\n")

    with pytest.raises(FileNotFoundError, match=r"catalog\.jsonl"):
        load_package_catalog(store)


def test_catalog_rejects_parent_of_canonical_package_store(tmp_path: Path) -> None:
    corpus_root = tmp_path / "SkillCorpus"
    store = corpus_root / "packages"
    record = _add_package(
        store,
        canonical_id="skill:local-1111111111111111",
        name="local",
        body=b"local package\n",
    )
    formal_record = {
        "canonical_id": record["canonical_id"],
        "repository": "example/skills",
        "commit": "a" * 40,
        "source_path": "skills/local",
        "relative_local_path": record["package_path"],
        "skill_md_sha256": record["skill_md_sha256"],
        "tree_sha256": record["package_sha256"],
    }
    store.joinpath("catalog.jsonl").write_text(
        json.dumps(formal_record) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(FileNotFoundError, match=r"catalog\.jsonl"):
        load_package_catalog(corpus_root)


@pytest.mark.parametrize(
    ("canonical_name", "catalog_name"),
    [
        ("shared", "different"),
        ("cafe\u0301", "caf\u00e9"),
    ],
    ids=["different", "unicode-normalization"],
)
def test_formal_catalog_rejects_name_that_differs_from_canonical_id(
    tmp_path: Path,
    canonical_name: str,
    catalog_name: str,
) -> None:
    store = tmp_path / "packages"
    record = _add_package(
        store,
        canonical_id=f"skill:{canonical_name}-1111111111111111",
        name=catalog_name,
        body=b"formal package\n",
    )
    _write_catalog(store, [record])

    with pytest.raises(ValueError, match=r"name.*canonical"):
        load_package_catalog(store)


@pytest.mark.parametrize("name", ["alpha-beta", "\u6280\u80fd", "cafe\u0301"])
def test_formal_catalog_preserves_exact_valid_canonical_name(
    tmp_path: Path,
    name: str,
) -> None:
    store = tmp_path / "packages"
    record = _add_package(
        store,
        canonical_id=f"skill:{name}-1111111111111111",
        name=name,
        body=b"formal package\n",
    )
    _write_catalog(store, [record])

    catalog = load_package_catalog(store)

    assert catalog.records[0].name == name


def test_formal_catalog_requires_exact_provenance_fields(tmp_path: Path) -> None:
    store = tmp_path / "packages"
    record = _add_package(
        store,
        canonical_id="skill:local-1111111111111111",
        name="local",
        body=b"local package\n",
    )
    invalid = {
        "canonical_id": record["canonical_id"],
        "repository": "example/skills",
        "source_path": "skills/local",
        "relative_local_path": record["package_path"],
        "skill_md_sha256": record["skill_md_sha256"],
        "tree_sha256": record["package_sha256"],
    }
    store.joinpath("catalog.jsonl").write_text(json.dumps(invalid) + "\n")

    with pytest.raises(ValueError, match="formal package catalog"):
        load_package_catalog(store)


@pytest.mark.parametrize("canonical_id", ["skill:.", "skill:..", "skill:nested/name"])
def test_catalog_rejects_unsafe_runtime_folder_names(
    tmp_path: Path,
    canonical_id: str,
) -> None:
    store = tmp_path / "packages"
    package = store / "skills" / "safe-placeholder"
    package.mkdir(parents=True)
    package.chmod(0o755)
    skill_md = package / "SKILL.md"
    skill_md.write_text("---\nname: unsafe\n---\n", encoding="utf-8")
    skill_md.chmod(0o644)
    record = {
        "canonical_id": canonical_id,
        "repository": "example/skills",
        "commit": "a" * 40,
        "source_path": "skills/unsafe",
        "relative_local_path": "skills/safe-placeholder",
        "skill_md_sha256": _sha256(skill_md.read_bytes()),
        "tree_sha256": _tree_sha256(package),
    }
    store.joinpath("catalog.jsonl").write_text(json.dumps(record) + "\n")

    with pytest.raises(ValueError, match="runtime folder"):
        load_package_catalog(store)


def test_formal_catalog_path_must_match_canonical_runtime_folder(tmp_path: Path) -> None:
    store = tmp_path / "packages"
    package = store / "skills" / "different-folder"
    package.mkdir(parents=True)
    package.chmod(0o755)
    skill_md = package / "SKILL.md"
    skill_md.write_text("---\nname: expected\n---\n", encoding="utf-8")
    skill_md.chmod(0o644)
    record = {
        "canonical_id": "skill:expected-1111111111111111",
        "repository": "example/skills",
        "commit": "a" * 40,
        "source_path": "skills/expected",
        "relative_local_path": "skills/different-folder",
        "skill_md_sha256": _sha256(skill_md.read_bytes()),
        "tree_sha256": _tree_sha256(package),
    }
    store.joinpath("catalog.jsonl").write_text(json.dumps(record) + "\n")

    with pytest.raises(ValueError, match="canonical runtime folder"):
        load_package_catalog(store)


def test_resolution_uses_exact_canonical_id_even_when_names_match(tmp_path: Path) -> None:
    store, records = _store(tmp_path)
    canonical_id = str(records[1]["canonical_id"])

    resolved = resolve_packages(
        store,
        [canonical_id],
        {canonical_id: str(records[1]["skill_md_sha256"])},
    )

    assert len(resolved) == 1
    assert resolved[0].canonical_id == canonical_id
    assert resolved[0].path.name == str(records[1]["folder_name"])
    with pytest.raises(PackageResolutionError, match="canonical ID"):
        resolve_packages(store, ["shared"], {"shared": str(records[1]["skill_md_sha256"])})


def test_resolution_rejects_malformed_canonical_id_before_lookup(tmp_path: Path) -> None:
    store, _records = _store(tmp_path)

    with pytest.raises(PackageResolutionError, match="invalid package canonical ID"):
        resolve_packages(store, ["skill:missing-suffix"], {})


@pytest.mark.parametrize("target", ["parent", "package", "file"])
def test_resolution_rejects_any_symlink(tmp_path: Path, target: str) -> None:
    store, records = _store(tmp_path)
    record = records[0]
    package = store / str(record["package_path"])
    if target == "parent":
        skills = store / "skills"
        real_skills = store / "real-skills"
        skills.rename(real_skills)
        skills.symlink_to(real_skills, target_is_directory=True)
    elif target == "package":
        real = package.with_name("real-package")
        package.rename(real)
        package.symlink_to(real, target_is_directory=True)
    else:
        (package / "reference.md").unlink()
        (package / "reference.md").symlink_to(package / "SKILL.md")

    canonical_id = str(record["canonical_id"])
    with pytest.raises(PackageIntegrityError, match="symlink"):
        resolve_packages(
            store,
            [canonical_id],
            {canonical_id: str(record["skill_md_sha256"])},
        )


def test_catalog_rejects_path_escape(tmp_path: Path) -> None:
    store, records = _store(tmp_path)
    records[0]["package_path"] = "../outside"
    _write_catalog(store, records)

    with pytest.raises(ValueError, match="relative path"):
        load_package_catalog(store)


def test_resolution_rejects_missing_package(tmp_path: Path) -> None:
    store, records = _store(tmp_path)
    record = records[0]
    package = store / str(record["package_path"])
    for child in package.iterdir():
        child.unlink()
    package.rmdir()
    canonical_id = str(record["canonical_id"])

    with pytest.raises(PackageResolutionError, match="missing package"):
        resolve_packages(
            store,
            [canonical_id],
            {canonical_id: str(record["skill_md_sha256"])},
        )


def test_batch_resolution_rejects_package_path_that_is_a_regular_file(
    tmp_path: Path,
) -> None:
    store, records = _store(tmp_path)
    record = records[0]
    package = store / str(record["package_path"])
    for child in package.iterdir():
        child.unlink()
    package.rmdir()
    package.write_text("not a package directory\n", encoding="utf-8")
    canonical_id = str(record["canonical_id"])

    with pytest.raises(PackageIntegrityError, match=r"package.*directory"):
        packages_module.resolve_package_batch(
            store,
            [canonical_id],
            {canonical_id: str(record["skill_md_sha256"])},
        )


def test_batch_resolution_rejects_skill_md_that_is_a_directory(tmp_path: Path) -> None:
    store, records = _store(tmp_path)
    record = records[0]
    skill_md = store / str(record["skill_path"])
    skill_md.unlink()
    skill_md.mkdir()
    canonical_id = str(record["canonical_id"])

    with pytest.raises(PackageIntegrityError, match=r"SKILL\.md.*regular file"):
        packages_module.resolve_package_batch(
            store,
            [canonical_id],
            {canonical_id: str(record["skill_md_sha256"])},
        )


@pytest.mark.parametrize("missing", ["package", "skill"])
def test_batch_resolution_preserves_true_missing_path_outcomes(
    tmp_path: Path,
    missing: str,
) -> None:
    store, records = _store(tmp_path)
    record = records[0]
    package = store / str(record["package_path"])
    if missing == "package":
        for child in package.iterdir():
            child.unlink()
        package.rmdir()
    else:
        (store / str(record["skill_path"])).unlink()
    canonical_id = str(record["canonical_id"])

    result = packages_module.resolve_package_batch(
        store,
        [canonical_id],
        {canonical_id: str(record["skill_md_sha256"])},
    )

    assert result.resolved == ()
    assert result.unresolved_canonical_ids == (canonical_id,)


def test_resolution_rejects_skill_md_digest_mismatch(tmp_path: Path) -> None:
    store, records = _store(tmp_path)
    record = records[0]
    (store / str(record["skill_path"])).write_text("mutated\n", encoding="utf-8")
    canonical_id = str(record["canonical_id"])

    with pytest.raises(PackageIntegrityError, match=r"SKILL\.md digest mismatch"):
        resolve_packages(
            store,
            [canonical_id],
            {canonical_id: str(record["skill_md_sha256"])},
        )


def test_resolution_rejects_full_tree_digest_mismatch(tmp_path: Path) -> None:
    store, records = _store(tmp_path)
    record = records[0]
    package = store / str(record["package_path"])
    (package / "reference.md").write_text("mutated reference\n", encoding="utf-8")
    canonical_id = str(record["canonical_id"])

    with pytest.raises(PackageIntegrityError, match="package tree digest mismatch"):
        resolve_packages(
            store,
            [canonical_id],
            {canonical_id: str(record["skill_md_sha256"])},
        )


def test_batch_resolution_partitions_resolved_and_unresolved_ids(tmp_path: Path) -> None:
    store, records = _store(tmp_path)
    catalog = load_package_catalog(store)
    missing = records[1]
    (store / str(missing["package_path"])).rename(store / "removed-package")
    canonical_ids = tuple(str(record["canonical_id"]) for record in records)

    result = packages_module.resolve_package_batch(
        catalog,
        canonical_ids,
        {str(record["canonical_id"]): str(record["skill_md_sha256"]) for record in records},
    )

    assert tuple(package.canonical_id for package in result.resolved) == (canonical_ids[0],)
    assert result.unresolved_canonical_ids == (canonical_ids[1],)


def test_batch_resolution_never_downgrades_integrity_failure(tmp_path: Path) -> None:
    store, records = _store(tmp_path)
    record = records[0]
    (store / str(record["skill_path"])).write_text("mutated\n", encoding="utf-8")
    canonical_id = str(record["canonical_id"])

    with pytest.raises(PackageIntegrityError, match=r"SKILL\.md digest mismatch"):
        packages_module.resolve_package_batch(
            store,
            [canonical_id],
            {canonical_id: str(record["skill_md_sha256"])},
        )


@pytest.mark.parametrize(
    ("helper_name", "failure_message"),
    [
        ("_tree_file_digest", "cannot read package tree file"),
        ("_tree_directory_snapshot", "cannot inspect package tree directory"),
    ],
    ids=["read", "scandir"],
)
def test_batch_resolution_never_downgrades_tree_hashing_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    helper_name: str,
    failure_message: str,
) -> None:
    store, records = _store(tmp_path)
    record = records[0]
    canonical_id = str(record["canonical_id"])

    def fail_tree_hash(*_args: object) -> None:
        raise PackageResolutionError(failure_message)

    monkeypatch.setattr(packages_module, helper_name, fail_tree_hash)

    with pytest.raises(
        PackageIntegrityError,
        match=rf"package tree validation failed.*{canonical_id}",
    ) as error:
        packages_module.resolve_package_batch(
            store,
            [canonical_id],
            {canonical_id: str(record["skill_md_sha256"])},
        )

    assert isinstance(error.value.__cause__, PackageResolutionError)
    assert failure_message in str(error.value.__cause__)


def test_batch_resolution_wraps_skill_md_read_error_as_integrity(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store, records = _store(tmp_path)
    record = records[0]
    skill_md = store / str(record["skill_path"])
    canonical_id = str(record["canonical_id"])
    original_read_bytes = Path.read_bytes

    def fail_selected_skill_read(path: Path) -> bytes:
        if path == skill_md:
            raise OSError("injected SKILL.md read failure")
        return original_read_bytes(path)

    monkeypatch.setattr(Path, "read_bytes", fail_selected_skill_read)

    with pytest.raises(
        PackageIntegrityError,
        match=rf"cannot read package SKILL\.md.*{canonical_id}",
    ) as error:
        packages_module.resolve_package_batch(
            store,
            [canonical_id],
            {canonical_id: str(record["skill_md_sha256"])},
        )

    assert isinstance(error.value.__cause__, OSError)


def test_batch_resolution_catalog_snapshots_do_not_scale_with_ids(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store, records = _store(tmp_path)
    catalog = load_package_catalog(store)
    original_snapshot = packages_module._read_catalog_snapshot
    snapshot_calls: list[Path] = []

    def counted_snapshot(path: Path):
        snapshot_calls.append(path)
        return original_snapshot(path)

    monkeypatch.setattr(packages_module, "_read_catalog_snapshot", counted_snapshot)
    canonical_ids = tuple(str(record["canonical_id"]) for record in records)

    result = packages_module.resolve_package_batch(
        catalog,
        canonical_ids,
        {str(record["canonical_id"]): str(record["skill_md_sha256"]) for record in records},
    )

    assert tuple(package.canonical_id for package in result.resolved) == canonical_ids
    assert result.unresolved_canonical_ids == ()
    assert len(snapshot_calls) == 2


def test_batch_resolution_exit_catalog_drift_overrides_resolution_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store, records = _store(tmp_path)
    catalog = load_package_catalog(store)
    catalog_path = store / "catalog.jsonl"
    canonical_id = str(records[0]["canonical_id"])

    def drift_catalog_then_fail(_package: Path) -> str:
        catalog_path.write_bytes(catalog_path.read_bytes() + b"\n")
        raise PackageResolutionError("package disappeared during resolution")

    monkeypatch.setattr(packages_module, "package_tree_sha256", drift_catalog_then_fail)

    with pytest.raises(PackageIntegrityError, match=r"catalog.*changed"):
        packages_module.resolve_package_batch(
            catalog,
            [canonical_id],
            {canonical_id: str(records[0]["skill_md_sha256"])},
        )


def test_tree_digest_uses_versioned_domain_and_root_record(tmp_path: Path) -> None:
    package = tmp_path / "package"
    package.mkdir(mode=0o755)
    package.chmod(0o755)

    expected_payload = b"skillsbench-package-tree-v1\0" + b"root\0" + b"040755\0" + b".\0"

    assert package_tree_sha256(package) == _sha256(expected_payload)


def test_tree_digest_preserves_missing_root_resolution_error(tmp_path: Path) -> None:
    with pytest.raises(PackageResolutionError, match="package tree is missing") as error:
        package_tree_sha256(tmp_path / "missing-package")

    assert type(error.value) is PackageResolutionError


def test_tree_digest_binds_regular_file_executable_mode(tmp_path: Path) -> None:
    package = tmp_path / "package"
    package.mkdir(mode=0o755)
    package.chmod(0o755)
    skill = package / "SKILL.md"
    skill.write_text("skill\n", encoding="utf-8")
    skill.chmod(0o644)
    baseline = package_tree_sha256(package)

    skill.chmod(0o755)

    assert package_tree_sha256(package) != baseline


@pytest.mark.parametrize("target", ["root", "child", "file"])
def test_tree_digest_rejects_noncanonical_modes(tmp_path: Path, target: str) -> None:
    package = tmp_path / "package"
    child = package / "references"
    child.mkdir(parents=True, mode=0o755)
    package.chmod(0o755)
    child.chmod(0o755)
    reference = child / "guide.md"
    reference.write_text("guide\n", encoding="utf-8")
    reference.chmod(0o644)
    changed = {
        "root": package,
        "child": child,
        "file": reference,
    }[target]
    changed.chmod(0o700 if target != "file" else 0o744)

    with pytest.raises(PackageIntegrityError, match="non-canonical mode"):
        package_tree_sha256(package)


def test_tree_digest_binds_empty_directories(tmp_path: Path) -> None:
    package = tmp_path / "package"
    package.mkdir(mode=0o755)
    package.chmod(0o755)
    baseline = package_tree_sha256(package)
    empty = package / "empty"
    empty.mkdir(mode=0o755)
    empty.chmod(0o755)

    with_empty = package_tree_sha256(package)
    empty.rmdir()

    assert with_empty != baseline
    assert package_tree_sha256(package) == baseline


def test_tree_digest_keeps_root_snapshot_when_path_is_replaced_by_symlink(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    package = tmp_path / "package"
    package.mkdir(mode=0o755)
    package.chmod(0o755)
    skill = package / "SKILL.md"
    skill.write_text("original\n", encoding="utf-8")
    skill.chmod(0o644)
    baseline = package_tree_sha256(package)

    attacker = tmp_path / "attacker"
    attacker.mkdir(mode=0o755)
    attacker.chmod(0o755)
    attacker_skill = attacker / "SKILL.md"
    attacker_skill.write_text("attacker\n", encoding="utf-8")
    attacker_skill.chmod(0o644)
    detached = tmp_path / "detached-package"
    swapped = False

    def swap_root_once() -> None:
        nonlocal swapped
        if swapped:
            return
        swapped = True
        package.rename(detached)
        package.symlink_to(attacker, target_is_directory=True)

    original_lstat = packages_module._tree_lstat
    original_open = packages_module.os.open

    def racing_lstat(path: Path) -> int:
        mode = original_lstat(path)
        if path == package:
            swap_root_once()
        return mode

    def racing_open(
        path: str | bytes | Path,
        flags: int,
        mode: int = 0o777,
        *,
        dir_fd: int | None = None,
    ) -> int:
        descriptor = original_open(path, flags, mode, dir_fd=dir_fd)
        if dir_fd is None and Path(path) == package:
            swap_root_once()
        return descriptor

    monkeypatch.setattr(packages_module, "_tree_lstat", racing_lstat)
    monkeypatch.setattr(packages_module.os, "open", racing_open)

    with pytest.raises(PackageIntegrityError, match="root changed"):
        package_tree_sha256(package)

    assert swapped is True
    assert package.is_symlink()
    assert package_tree_sha256(detached) == baseline


def test_resolution_rejects_package_root_replaced_after_tree_digest(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store, records = _store(tmp_path)
    record = records[0]
    canonical_id = str(record["canonical_id"])
    package = store / str(record["package_path"])
    detached = store / "detached-package"
    attacker = tmp_path / "outside-store"
    attacker.mkdir(mode=0o755)
    attacker.chmod(0o755)
    attacker_skill = attacker / "SKILL.md"
    attacker_skill.write_text("outside\n", encoding="utf-8")
    attacker_skill.chmod(0o644)
    original_digest = packages_module.package_tree_sha256

    def swap_after_digest(root: str | Path) -> str:
        digest = original_digest(root)
        if Path(root) == package:
            package.rename(detached)
            package.symlink_to(attacker, target_is_directory=True)
        return digest

    monkeypatch.setattr(packages_module, "package_tree_sha256", swap_after_digest)

    with pytest.raises(PackageIntegrityError, match=r"symlink|escapes"):
        resolve_packages(
            store,
            [canonical_id],
            {canonical_id: str(record["skill_md_sha256"])},
        )


@pytest.mark.parametrize("drift", ["add", "delete", "replace-inode"])
def test_tree_digest_rejects_directory_entry_snapshot_drift(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    drift: str,
) -> None:
    package = tmp_path / "package"
    package.mkdir(mode=0o755)
    package.chmod(0o755)
    skill = package / "SKILL.md"
    skill.write_text("stable\n", encoding="utf-8")
    skill.chmod(0o644)
    detached = package / "detached-SKILL.md"
    original_digest = packages_module._tree_file_digest
    changed = False

    def drift_after_read(descriptor: int, path: Path) -> bytes:
        nonlocal changed
        digest = original_digest(descriptor, path)
        if changed or path != skill:
            return digest
        changed = True
        if drift == "add":
            added = package / "added.md"
            added.write_text("added\n", encoding="utf-8")
            added.chmod(0o644)
        elif drift == "delete":
            skill.unlink()
        else:
            skill.rename(detached)
            skill.write_text("stable\n", encoding="utf-8")
            skill.chmod(0o644)
        return digest

    monkeypatch.setattr(packages_module, "_tree_file_digest", drift_after_read)

    with pytest.raises(PackageIntegrityError, match="directory changed"):
        package_tree_sha256(package)

    assert changed is True


def test_tree_digest_rejects_child_directory_replaced_by_symlink(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    package = tmp_path / "package"
    child = package / "references"
    child.mkdir(parents=True, mode=0o755)
    package.chmod(0o755)
    child.chmod(0o755)
    reference = child / "guide.md"
    reference.write_text("guide\n", encoding="utf-8")
    reference.chmod(0o644)
    detached = package / "detached-references"
    attacker = tmp_path / "outside"
    attacker.mkdir(mode=0o755)
    attacker.chmod(0o755)
    original_digest = packages_module._tree_file_digest

    def swap_child_after_read(descriptor: int, path: Path) -> bytes:
        digest = original_digest(descriptor, path)
        if path == reference:
            child.rename(detached)
            child.symlink_to(attacker, target_is_directory=True)
        return digest

    monkeypatch.setattr(packages_module, "_tree_file_digest", swap_child_after_read)

    with pytest.raises(PackageIntegrityError, match="directory changed"):
        package_tree_sha256(package)


def test_tree_digest_rejects_root_metadata_drift_during_read(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    package = tmp_path / "package"
    package.mkdir(mode=0o755)
    package.chmod(0o755)
    skill = package / "SKILL.md"
    skill.write_text("stable\n", encoding="utf-8")
    skill.chmod(0o644)
    original_digest = packages_module._tree_file_digest

    def change_root_mode(descriptor: int, path: Path) -> bytes:
        digest = original_digest(descriptor, path)
        package.chmod(0o700)
        return digest

    monkeypatch.setattr(packages_module, "_tree_file_digest", change_root_mode)

    with pytest.raises(PackageIntegrityError, match="root changed"):
        package_tree_sha256(package)


def test_resolution_rejects_catalog_store_root_replaced_by_symlink(tmp_path: Path) -> None:
    store, records = _store(tmp_path)
    catalog = load_package_catalog(store)
    moved_store = tmp_path / "moved-store"
    store.rename(moved_store)
    store.symlink_to(moved_store, target_is_directory=True)
    canonical_id = str(records[0]["canonical_id"])

    with pytest.raises(PackageIntegrityError, match="store root"):
        resolve_packages(
            catalog,
            [canonical_id],
            {canonical_id: str(records[0]["skill_md_sha256"])},
        )


@pytest.mark.parametrize("drift", ["bytes", "inode"])
def test_resolution_rejects_loaded_catalog_drift(tmp_path: Path, drift: str) -> None:
    store, records = _store(tmp_path)
    catalog = load_package_catalog(store)
    catalog_path = store / "catalog.jsonl"
    original = catalog_path.read_bytes()
    if drift == "bytes":
        catalog_path.write_bytes(original + b"\n")
    else:
        replacement = store / "replacement-catalog.jsonl"
        replacement.write_bytes(original)
        replacement.replace(catalog_path)
    canonical_id = str(records[0]["canonical_id"])

    with pytest.raises(PackageIntegrityError, match=r"catalog.*changed"):
        resolve_packages(
            catalog,
            [canonical_id],
            {canonical_id: str(records[0]["skill_md_sha256"])},
        )


def test_resolution_rejects_catalog_content_drift_with_stable_identity(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store, records = _store(tmp_path)
    catalog = load_package_catalog(store)
    catalog_path = store / "catalog.jsonl"
    original = catalog_path.read_bytes()
    changed = original.replace(b"example/skills", b"example/skillz", 1)
    assert changed != original and len(changed) == len(original)
    original_stat_identity = packages_module._tree_stat_identity
    loaded_identity = original_stat_identity(catalog_path.stat())

    def stable_catalog_identity(value) -> tuple[int, int, int, int, int, int, int]:
        identity = original_stat_identity(value)
        if identity[:2] == loaded_identity[:2]:
            return loaded_identity
        return identity

    monkeypatch.setattr(packages_module, "_tree_stat_identity", stable_catalog_identity)
    catalog_path.write_bytes(changed)
    canonical_id = str(records[0]["canonical_id"])

    with pytest.raises(PackageIntegrityError, match=r"catalog.*changed"):
        resolve_packages(
            catalog,
            [canonical_id],
            {canonical_id: str(records[0]["skill_md_sha256"])},
        )


@pytest.mark.parametrize(
    "drift",
    ["file-mode", "root-mode", "child-mode", "add-empty", "remove-empty"],
)
def test_resolution_rejects_catalog_tree_metadata_drift(
    tmp_path: Path,
    drift: str,
) -> None:
    store = tmp_path / "store"
    record = _add_package(
        store,
        canonical_id="skill:drift-1111111111111111",
        name="drift",
        body=b"drift\n",
    )
    package = store / str(record["package_path"])
    child = package / "empty"
    if drift in {"child-mode", "remove-empty"}:
        child.mkdir(mode=0o755)
        child.chmod(0o755)
        record["package_sha256"] = package_tree_sha256(package)
    _write_catalog(store, [record])

    if drift == "file-mode":
        (package / "reference.md").chmod(0o755)
    elif drift == "root-mode":
        package.chmod(0o700)
    elif drift == "child-mode":
        child.chmod(0o700)
    elif drift == "add-empty":
        child.mkdir(mode=0o755)
        child.chmod(0o755)
    else:
        child.rmdir()

    with pytest.raises(PackageIntegrityError, match=r"mode|tree digest mismatch"):
        resolve_packages(
            store,
            [str(record["canonical_id"])],
            {str(record["canonical_id"]): str(record["skill_md_sha256"])},
        )


def test_resolution_rejects_graph_content_digest_mismatch(tmp_path: Path) -> None:
    store, records = _store(tmp_path)
    canonical_id = str(records[0]["canonical_id"])

    with pytest.raises(PackageIntegrityError, match="graph content digest mismatch"):
        resolve_packages(store, [canonical_id], {canonical_id: "0" * 64})


def test_resolution_without_external_digest_uses_catalog_skill_digest(
    tmp_path: Path,
) -> None:
    store, records = _store(tmp_path)
    canonical_id = str(records[0]["canonical_id"])

    resolved = resolve_packages(store, [canonical_id], {})

    assert resolved[0].skill_md_sha256 == records[0]["skill_md_sha256"]


def test_closure_cannot_freeze_until_every_requested_package_resolves(tmp_path: Path) -> None:
    output = tmp_path / "run"
    canonical_ids = ["skill:present-1111111111111111", "skill:missing-2222222222222222"]

    waiting = write_closure_report(
        output,
        canonical_ids,
        [],
        canonical_ids,
    )
    still_waiting = write_closure_report(
        output,
        canonical_ids,
        [],
        canonical_ids,
    )

    assert waiting["status"] == "awaiting_materialization"
    assert waiting["frozen"] is False
    assert still_waiting == waiting
    assert not (output / "package_closure.json").exists()
    assert json.loads((output / "closure_report.json").read_text())["status"] == (
        "awaiting_materialization"
    )


def test_closure_rejects_noncanonical_id_before_writing(tmp_path: Path) -> None:
    output = tmp_path / "run"

    with pytest.raises(ValueError, match="canonical Skill ID"):
        write_closure_report(
            output,
            ["skill:missing-suffix"],
            [],
            ["skill:missing-suffix"],
        )

    assert not output.exists()


@pytest.mark.parametrize("surrogate", ["\ud800", "\udfff"], ids=["high", "low"])
def test_closure_rejects_unpaired_surrogate_before_writing(
    tmp_path: Path,
    surrogate: str,
) -> None:
    output = tmp_path / "run"
    canonical_id = f"skill:{surrogate}-1111111111111111"

    with pytest.raises(ValueError, match="canonical Skill ID"):
        write_closure_report(
            output,
            [canonical_id],
            [],
            [canonical_id],
        )

    assert not output.exists()


def test_closure_rejects_forged_resolved_package_before_writing(tmp_path: Path) -> None:
    store, records = _store(tmp_path)
    canonical_id = str(records[0]["canonical_id"])
    package = resolve_packages(
        store,
        [canonical_id],
        {canonical_id: str(records[0]["skill_md_sha256"])},
    )[0]
    forged = replace(package, folder_name="different-1111111111111111")
    output = tmp_path / "run"

    with pytest.raises(ValueError, match="runtime folder"):
        write_closure_report(
            output,
            [canonical_id],
            [forged],
            [],
        )

    assert not output.exists()


@pytest.mark.parametrize(
    ("changes", "error"),
    [
        ({"name": ""}, "name"),
        ({"name": " padded "}, "name"),
        ({"name": "\ud800"}, "name"),
        ({"name": "different"}, "name"),
        ({"repository": None}, "repository"),
        ({"repository": " example/skills "}, "repository"),
        ({"repository": "\udfff"}, "repository"),
        ({"commit": "A" * 40}, "commit"),
        ({"commit": "a" * 39}, "commit"),
        ({"source_path": "../skills/shared"}, "source_path"),
        ({"source_path": "skills/./shared"}, "source_path"),
        ({"source_path": 7}, "source_path"),
        ({"package_path": "skills/different-1111111111111111"}, "relative_local_path"),
        ({"package_path": "../shared-1111111111111111"}, "relative_local_path"),
        ({"skill_md_sha256": "0" * 64}, "skill_md_sha256"),
        ({"skill_md_sha256": "sha256:" + "A" * 64}, "skill_md_sha256"),
        ({"package_sha256": "sha256:" + "g" * 64}, "tree_sha256"),
        ({"package_sha256": None}, "tree_sha256"),
    ],
    ids=[
        "empty-name",
        "untrimmed-name",
        "non-utf8-name",
        "canonical-name-mismatch",
        "missing-repository",
        "untrimmed-repository",
        "non-utf8-repository",
        "uppercase-commit",
        "short-commit",
        "escaping-source-path",
        "unnormalized-source-path",
        "non-string-source-path",
        "wrong-local-folder",
        "escaping-local-path",
        "unprefixed-skill-digest",
        "uppercase-skill-digest",
        "non-hex-tree-digest",
        "non-string-tree-digest",
    ],
)
def test_closure_rejects_each_forged_serialized_field_before_writing(
    tmp_path: Path,
    changes: dict[str, object],
    error: str,
) -> None:
    store, records = _store(tmp_path)
    canonical_id = str(records[0]["canonical_id"])
    package = resolve_packages(
        store,
        [canonical_id],
        {canonical_id: str(records[0]["skill_md_sha256"])},
    )[0]
    forged = replace(package, **changes)
    output = tmp_path / "run"

    with pytest.raises(ValueError, match=error):
        write_closure_report(output, [canonical_id], [forged], [])

    assert not output.exists()


@pytest.mark.parametrize("mutation", ["missing", "extra"])
def test_closure_record_validator_requires_exact_schema(mutation: str) -> None:
    record: dict[str, object] = {
        "canonical_id": "skill:shared-1111111111111111",
        "folder_name": "shared-1111111111111111",
        "name": "shared",
        "repository": "example/skills",
        "commit": "a" * 40,
        "source_path": "skills/shared",
        "relative_local_path": "skills/shared-1111111111111111",
        "skill_md_sha256": "sha256:" + "b" * 64,
        "tree_sha256": "sha256:" + "c" * 64,
    }
    if mutation == "missing":
        del record["repository"]
    else:
        record["unexpected"] = "value"

    with pytest.raises(ValueError, match="schema"):
        packages_module.validate_closure_package_record(record)


def test_frozen_package_closure_is_immutable(tmp_path: Path) -> None:
    store, records = _store(tmp_path)
    canonical_id = str(records[0]["canonical_id"])
    resolved = resolve_packages(
        store,
        [canonical_id],
        {canonical_id: str(records[0]["skill_md_sha256"])},
    )
    output = tmp_path / "run"

    report = write_closure_report(
        output,
        [canonical_id],
        resolved,
        [],
    )
    closure_bytes = (output / "package_closure.json").read_bytes()
    same = write_closure_report(
        output,
        [canonical_id],
        resolved,
        [],
    )

    assert report["status"] == "resolved"
    assert same == report
    assert (output / "package_closure.json").stat().st_mode & 0o777 == 0o444
    assert (output / "package_closure.json").read_bytes() == closure_bytes
    with pytest.raises(PackageResolutionError, match="immutable"):
        write_closure_report(
            output,
            [canonical_id, "skill:different-3333333333333333"],
            resolved,
            ["skill:different-3333333333333333"],
        )


def test_materialization_uses_verified_runtime_directory_names(tmp_path: Path) -> None:
    store, records = _store(tmp_path)
    requested = [str(records[1]["canonical_id"]), str(records[0]["canonical_id"])]
    resolved = resolve_packages(
        store,
        requested,
        {str(record["canonical_id"]): str(record["skill_md_sha256"]) for record in records},
    )
    runtime_root = tmp_path / "workspace" / "runtime-skills"

    artifact = materialize_runtime_skills(runtime_root, resolved)

    assert artifact.runtime_names == tuple(
        str(record["folder_name"]) for record in reversed(records)
    )
    assert sorted(path.name for path in runtime_root.iterdir()) == sorted(artifact.runtime_names)
    for item in resolved:
        assert _tree_sha256(runtime_root / item.folder_name) == item.package_sha256


def test_materialization_preserves_complete_tree_digest_and_modes(tmp_path: Path) -> None:
    store = tmp_path / "store"
    record = _add_package(
        store,
        canonical_id="skill:copy-1111111111111111",
        name="copy",
        body=b"copy\n",
    )
    source = store / str(record["package_path"])
    executable = source / "run.sh"
    executable.write_text("#!/bin/sh\n", encoding="utf-8")
    executable.chmod(0o755)
    empty = source / "empty"
    empty.mkdir(mode=0o755)
    empty.chmod(0o755)
    record["package_sha256"] = package_tree_sha256(source)
    _write_catalog(store, [record])
    canonical_id = str(record["canonical_id"])
    resolved = resolve_packages(
        store,
        [canonical_id],
        {canonical_id: str(record["skill_md_sha256"])},
    )

    runtime = materialize_runtime_skills(tmp_path / "runtime-skills", resolved)
    destination = runtime.root / str(record["folder_name"])

    assert package_tree_sha256(destination) == package_tree_sha256(source)
    assert destination.stat().st_mode & 0o7777 == 0o755
    assert (destination / "empty").stat().st_mode & 0o7777 == 0o755
    assert (destination / "SKILL.md").stat().st_mode & 0o7777 == 0o644
    assert (destination / "run.sh").stat().st_mode & 0o7777 == 0o755


@pytest.mark.parametrize("drift", ["file-mode", "empty-directory"])
def test_materialization_rejects_source_drift_before_creating_output_parent(
    tmp_path: Path,
    drift: str,
) -> None:
    store, records = _store(tmp_path)
    record = records[0]
    canonical_id = str(record["canonical_id"])
    resolved = resolve_packages(
        store,
        [canonical_id],
        {canonical_id: str(record["skill_md_sha256"])},
    )
    package = store / str(record["package_path"])
    if drift == "file-mode":
        (package / "reference.md").chmod(0o755)
    else:
        (package / "late-empty").mkdir(mode=0o755)
        (package / "late-empty").chmod(0o755)
    runtime_root = tmp_path / "uncreated" / "workspace" / "runtime-skills"

    with pytest.raises(PackageIntegrityError, match="before materialization"):
        materialize_runtime_skills(runtime_root, resolved)

    assert not runtime_root.parent.exists()


@pytest.mark.parametrize("forgery", ["canonical-id", "folder-name"])
def test_materialization_rejects_forged_resolved_package_before_writing(
    tmp_path: Path,
    forgery: str,
) -> None:
    store, records = _store(tmp_path)
    canonical_id = str(records[0]["canonical_id"])
    package: ResolvedPackage = resolve_packages(
        store,
        [canonical_id],
        {canonical_id: str(records[0]["skill_md_sha256"])},
    )[0]
    forged = (
        replace(package, canonical_id="skill:missing-suffix", folder_name="missing-suffix")
        if forgery == "canonical-id"
        else replace(package, folder_name="different-1111111111111111")
    )
    runtime_root = tmp_path / "output" / "runtime-skills"

    with pytest.raises(ValueError, match=r"canonical Skill ID|runtime folder"):
        materialize_runtime_skills(runtime_root, [forged])

    assert not runtime_root.parent.exists()
