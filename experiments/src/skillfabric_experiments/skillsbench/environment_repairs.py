"""Pin setuptools in the Dockerfiles for the two SeisBench tasks."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

from skillfabric_experiments.core.artifacts import bytes_sha256

REPAIR_MANIFEST_NAME = ".skillfabric-environment-repair.json"
_REPAIR_ID = "skillsbench-seisbench-setuptools-v1"


@dataclass(frozen=True, slots=True)
class EnvironmentRepair:
    task_id: str
    official_task_digest: str
    relative_path: PurePosixPath
    original_sha256: str
    original_fragment: bytes
    replacement_fragment: bytes

    def patched_bytes(self, original: bytes) -> bytes:
        if bytes_sha256(original) != self.original_sha256:
            raise ValueError(f"environment repair source changed for {self.task_id}")
        if original.count(self.original_fragment) != 1:
            raise ValueError(f"environment repair anchor changed for {self.task_id}")
        return original.replace(self.original_fragment, self.replacement_fragment, 1)

    def manifest(self, patched: bytes) -> dict[str, Any]:
        return {
            "schema_version": 1,
            "repair_id": _REPAIR_ID,
            "task_id": self.task_id,
            "official_task_digest": self.official_task_digest,
            "modifications": [
                {
                    "path": self.relative_path.as_posix(),
                    "original_sha256": self.original_sha256,
                    "patched_sha256": bytes_sha256(patched),
                }
            ],
        }


_REPAIRS = {
    "earthquake-phase-association": EnvironmentRepair(
        task_id="earthquake-phase-association",
        official_task_digest=(
            "sha256:a4bd363999e8b59b55bfe545f31aef3d6aec8b770a0fa63aa92a2b032de2210a"
        ),
        relative_path=PurePosixPath("environment/Dockerfile"),
        original_sha256=("sha256:220bc6346414a75c269237d5f2a6e1e24da5e0f11e610f1d1221bc143dcec8cf"),
        original_fragment=(b'RUN pip install --no-cache-dir \\\n    "pandas==2.2.3" \\\n'),
        replacement_fragment=(
            b"RUN pip install --no-cache-dir \\\n"
            b"    setuptools==80.9.0 \\\n"
            b'    "pandas==2.2.3" \\\n'
        ),
    ),
    "seismic-phase-picking": EnvironmentRepair(
        task_id="seismic-phase-picking",
        official_task_digest=(
            "sha256:7f906f01a7f5217ca67ccb15fd53725375b97bd774c8980fe96f7ce6fc7c3118"
        ),
        relative_path=PurePosixPath("environment/Dockerfile"),
        original_sha256=("sha256:f0c9b9e2e30e43c8eee2d95f0d12cea86ab38bd96f6ab44748e17859d41373a6"),
        original_fragment=b"RUN pip install --no-cache-dir seisbench==0.10.2 && \\\n",
        replacement_fragment=(
            b"RUN pip install --no-cache-dir \\\n"
            b"    setuptools==80.9.0 \\\n"
            b"    seisbench==0.10.2 && \\\n"
        ),
    ),
}


def environment_repair(task_id: str, official_task_digest: str) -> EnvironmentRepair | None:
    repair = _REPAIRS.get(task_id)
    if repair is None:
        return None
    if official_task_digest != repair.official_task_digest:
        raise ValueError(f"environment repair task digest changed for {task_id}")
    return repair


def apply_environment_repair(
    task_root: Path,
    *,
    task_id: str,
    official_task_digest: str,
) -> dict[str, Any] | None:
    repair = environment_repair(task_id, official_task_digest)
    if repair is None:
        return None
    target = task_root / Path(*repair.relative_path.parts)
    patched = repair.patched_bytes(target.read_bytes())
    target.write_bytes(patched)
    manifest = repair.manifest(patched)
    (task_root / REPAIR_MANIFEST_NAME).write_bytes(_manifest_bytes(manifest))
    return manifest


def effective_environment_file_hashes(
    task_root: Path,
    *,
    task_id: str,
    official_task_digest: str,
) -> dict[str, str]:
    repair = environment_repair(task_id, official_task_digest)
    file_hashes: dict[str, str] = {}
    patched: bytes | None = None
    for path in sorted(task_root.rglob("*")):
        if path.is_symlink() or not path.is_file():
            continue
        relative = path.relative_to(task_root).as_posix()
        contents = path.read_bytes()
        if repair is not None and relative == repair.relative_path.as_posix():
            contents = repair.patched_bytes(contents)
            patched = contents
        file_hashes[relative] = bytes_sha256(contents)
    if repair is not None:
        if patched is None:
            raise ValueError(f"environment repair target is missing for {task_id}")
        manifest = repair.manifest(patched)
        file_hashes[REPAIR_MANIFEST_NAME] = bytes_sha256(_manifest_bytes(manifest))
    return file_hashes


def _manifest_bytes(manifest: dict[str, Any]) -> bytes:
    return (
        json.dumps(manifest, ensure_ascii=True, sort_keys=True, separators=(",", ":")) + "\n"
    ).encode("utf-8")
