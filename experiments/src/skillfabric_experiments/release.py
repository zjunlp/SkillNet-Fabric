"""Download, validate and extract the AAAI-27 archives."""

from __future__ import annotations

import shutil
import tarfile
from functools import partial
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory

import zstandard

from skillfabric_experiments.core.artifacts import file_sha256_hex, read_json_object
from skillfabric_experiments.core.locking import FileLock

DEFAULT_REPO_ID = "zjunlp/SkillNet-Fabric"


def extract(archive: Path, target: Path, entry: dict) -> None:
    """Stream only the declared members into a private staging directory."""
    roots = {PurePosixPath(p) for p in entry["members"]}
    count = size = 0
    with (
        archive.open("rb") as source,
        zstandard.ZstdDecompressor().stream_reader(source) as data,
        tarfile.open(fileobj=data, mode="r|") as tar,
    ):
        for item in tar:
            name = PurePosixPath(item.name)
            if name.is_absolute() or ".." in name.parts or not name.parts:
                raise ValueError(f"Unsafe archive path: {name}")
            if not any(name.is_relative_to(root) for root in roots):
                raise ValueError(f"Unexpected archive member: {name}")
            path = target / name
            if item.isdir():
                path.mkdir(parents=True, exist_ok=True)
                path.chmod(0o755)
                continue
            if not item.isfile():
                raise ValueError(f"Unexpected archive entry type: {name}")
            count += 1
            size += item.size
            if count > entry["file_count"] or size > entry["expanded_bytes"]:
                raise ValueError(f"Archive exceeds manifest: {archive}")
            path.parent.mkdir(parents=True, exist_ok=True)
            with tar.extractfile(item) as stream, path.open("xb") as output:
                shutil.copyfileobj(stream, output)
            # The runtime package digest includes mode bits, independent of umask.
            path.chmod(0o755 if item.mode & 0o111 else 0o644)
    if (count, size) != (entry["file_count"], entry["expanded_bytes"]):
        raise ValueError(f"Incomplete archive: {archive}")


def download(destination: Path, *, revision: str) -> dict:
    from huggingface_hub import HfApi, hf_hub_download

    with FileLock(destination.with_name(f".{destination.name}.lock")):
        if destination.exists() and any(destination.iterdir()):
            raise FileExistsError(f"Use an empty download destination: {destination}")

        # Resolve once so a branch update cannot mix files from different releases.
        commit = HfApi().dataset_info(DEFAULT_REPO_ID, revision=revision).sha
        if not commit:
            raise ValueError(f"Missing commit for {DEFAULT_REPO_ID} at {revision}")
        fetch = partial(
            hf_hub_download, repo_id=DEFAULT_REPO_ID, repo_type="dataset", revision=commit
        )
        manifest = read_json_object(
            Path(fetch(filename="data/manifest.json")).resolve(), label="HF release"
        )

        def checked_file(entry: dict) -> Path:
            name = entry["path"]
            for retry in (False, True):
                path = Path(fetch(filename=name, force_download=retry)).resolve()
                if (
                    path.stat().st_size == entry["size"]
                    and file_sha256_hex(path) == entry["sha256"]
                ):
                    return path
            raise ValueError(f"Download checksum mismatch: {name}")

        with TemporaryDirectory(dir=destination.parent) as tmp:
            stage = Path(tmp) / "release"
            stage.mkdir()
            stage.chmod(0o755)
            readme = manifest["readme"]
            if readme["path"] != "README.md":
                raise ValueError(f"Unexpected dataset README path: {readme['path']}")
            shutil.copyfile(checked_file(readme), stage / "README.md")
            (stage / "README.md").chmod(0o644)
            for entry in manifest["archives"]:
                extract(checked_file(entry), stage, entry)
            stage.replace(destination)
    return {
        "revision": commit,
        "archives": len(manifest["archives"]),
        "files": manifest["file_count"],
    }
