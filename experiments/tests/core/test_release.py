import hashlib
import io
import json
import os
import tarfile
from types import SimpleNamespace

import pytest
import zstandard

from skillfabric_experiments import release
from skillfabric_experiments.core.workspace import separate_paths


def archive(tmp_path, name, kind=tarfile.REGTYPE):
    data = io.BytesIO()
    with tarfile.open(fileobj=data, mode="w") as output:
        entry = tarfile.TarInfo(name)
        entry.type = kind
        entry.size = 1
        entry.mode = 0o755
        output.addfile(entry, io.BytesIO(b"x"))
    path = tmp_path / "package.tar.zst"
    path.write_bytes(zstandard.ZstdCompressor().compress(data.getvalue()))
    return path


ENTRY = {"members": ["data/a"], "file_count": 1, "expanded_bytes": 1}


@pytest.mark.parametrize("name", ["../a", "/data/a", "data/b", "data/a/../../file"])
def test_unsafe_paths(tmp_path, name):
    with pytest.raises(ValueError):
        release.extract(archive(tmp_path, name), tmp_path, ENTRY)


def test_reject_links_and_duplicates(tmp_path):
    with pytest.raises(ValueError):
        release.extract(archive(tmp_path, "data/a", tarfile.SYMTYPE), tmp_path, ENTRY)
    path = archive(tmp_path, "data/a/script")
    release.extract(path, tmp_path, ENTRY)
    assert (tmp_path / "data/a/script").stat().st_mode & 0o100
    with pytest.raises(FileExistsError):
        release.extract(path, tmp_path, ENTRY)


def test_install_preserves_runtime_permissions_under_custom_umask(tmp_path):
    data = io.BytesIO()
    with tarfile.open(fileobj=data, mode="w") as output:
        directory = tarfile.TarInfo("data/a")
        directory.type = tarfile.DIRTYPE
        directory.mode = 0o755
        output.addfile(directory)
        regular = tarfile.TarInfo("data/a/SKILL.md")
        regular.size = 1
        regular.mode = 0o644
        output.addfile(regular, io.BytesIO(b"x"))
    path = tmp_path / "package.tar.zst"
    path.write_bytes(zstandard.ZstdCompressor().compress(data.getvalue()))
    mask = os.umask(0o002)
    try:
        release.extract(path, tmp_path, ENTRY)
    finally:
        os.umask(mask)
    assert (tmp_path / "data/a").stat().st_mode & 0o777 == 0o755
    assert (tmp_path / "data/a/SKILL.md").stat().st_mode & 0o777 == 0o644


@pytest.mark.parametrize("requested", ["main", "paper"])
def test_atomic_download(tmp_path, monkeypatch, requested):
    manifest = tmp_path / "manifest.json"
    readme = tmp_path / "README.md"
    readme.write_text("paper")
    path = archive(tmp_path, "data/a/script")
    files = {"data/manifest.json": manifest, readme.name: readme, path.name: path}

    def metadata(file):
        return {
            "path": file.name,
            "sha256": hashlib.sha256(file.read_bytes()).hexdigest(),
            "size": file.stat().st_size,
        }

    spec = {
        "readme": metadata(readme),
        "archives": [dict(ENTRY, **metadata(path))],
        "file_count": 2,
    }
    commit = "a" * 40

    def dataset_info(repo_id, *, revision):
        assert repo_id == release.DEFAULT_REPO_ID
        assert revision == requested
        return SimpleNamespace(sha=commit)

    def fetch(*, repo_id, repo_type, filename, revision, force_download=False):
        assert (repo_id, repo_type, revision) == (release.DEFAULT_REPO_ID, "dataset", commit)
        if force_download:
            assert filename == path.name
        return files[filename]

    monkeypatch.setattr("huggingface_hub.HfApi", lambda: SimpleNamespace(dataset_info=dataset_info))
    monkeypatch.setattr("huggingface_hub.hf_hub_download", fetch)
    target = tmp_path / "result"
    spec["archives"][0]["file_count"] = 2
    manifest.write_text(json.dumps(spec))
    with pytest.raises(ValueError, match="Incomplete"):
        release.download(target, revision=requested)
    assert not target.exists()
    spec["archives"][0]["file_count"] = 1
    manifest.write_text(json.dumps(spec))
    result = release.download(target, revision=requested)
    assert result == {"revision": commit, "archives": 1, "files": 2}
    assert (target / "data/a/script").read_bytes() == b"x"
    with pytest.raises(FileExistsError):
        release.download(target, revision=requested)
    with pytest.raises(ValueError):
        separate_paths(target, target / "output")
    path.write_bytes(b"x" * path.stat().st_size)
    with pytest.raises(ValueError, match="checksum"):
        release.download(tmp_path / "bad", revision=requested)
