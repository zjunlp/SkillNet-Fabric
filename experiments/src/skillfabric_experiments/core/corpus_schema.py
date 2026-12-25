"""Canonical package and placement record fields shared by corpus consumers."""

PACKAGE_RECORD_FIELDS = frozenset(
    {
        "bytes",
        "canonical_id",
        "description",
        "file_count",
        "folder_name",
        "name",
        "name_repair",
        "package_path",
        "package_sha256",
        "placement_count",
        "skill_md_sha256",
        "skill_path",
        "source_folder_names",
        "source_name",
        "source_paths",
    }
)
PLACEMENT_RECORD_FIELDS = frozenset(
    {
        "bytes",
        "canonical_id",
        "file_count",
        "folder_name",
        "package_path",
        "package_sha256",
        "skill_md_sha256",
        "skill_path",
        "source_folder_name",
        "source_path",
        "task_id",
    }
)

__all__ = ["PACKAGE_RECORD_FIELDS", "PLACEMENT_RECORD_FIELDS"]
