from __future__ import annotations

import errno
import importlib
import json
import os
from pathlib import Path

import pytest

from skillfabric_experiments.skillrouter.models import (
    AttemptRecord,
    CapabilityReport,
    MethodMetadata,
    TerminalResult,
)


def _terminal_result() -> TerminalResult:
    return TerminalResult(
        run_id="run-01",
        trace_id="run-01-task-1",
        task_id="task-1",
        method_metadata=MethodMetadata(
            method="skillfabric",
            model="gpt-5.6-terra",
            reasoning_effort="medium",
        ),
        capability=CapabilityReport(capable=True),
        budget=5,
        status="completed_empty",
        raw_items=(),
        native_items=(),
        graph_skill_ids=(),
        prediction_ids=(),
        invalid_items=(),
        selected_count=0,
        attempts=(AttemptRecord(attempt=1, status="completed", duration_seconds=0.25),),
        latency=0.25,
        usage={"input_tokens": 3},
        cost=None,
    )


def test_atomic_write_json_is_deterministic_utf8_and_newline_terminated(
    tmp_path: Path,
) -> None:
    artifacts = importlib.import_module("skillfabric_experiments.skillrouter.artifacts")
    target = tmp_path / "result.json"

    artifacts.atomic_write_json(target, {"z": "雪", "a": [2, 1]})

    assert target.read_bytes() == b'{"a":[2,1],"z":"\xe9\x9b\xaa"}\n'


def test_atomic_write_json_preserves_target_and_cleans_temp_on_replace_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    artifacts = importlib.import_module("skillfabric_experiments.skillrouter.artifacts")
    target = tmp_path / "result.json"
    target.write_bytes(b"old\n")

    def fail_replace(
        source: str | os.PathLike[str],
        destination: str | os.PathLike[str],
        **directory_fds: int,
    ) -> None:
        del source, destination, directory_fds
        raise OSError("replace failed")

    monkeypatch.setattr(os, "replace", fail_replace)

    with pytest.raises(OSError, match="replace failed"):
        artifacts.atomic_write_json(target, {"new": True})

    assert target.read_bytes() == b"old\n"
    assert tuple(tmp_path.iterdir()) == (target,)


def test_atomic_write_jsonl_replaces_complete_file_instead_of_appending(
    tmp_path: Path,
) -> None:
    artifacts = importlib.import_module("skillfabric_experiments.skillrouter.artifacts")
    target = tmp_path / "results.jsonl"
    target.write_text('{"old":true}\n', encoding="utf-8")

    artifacts.atomic_write_jsonl(target, ({"z": 2, "a": "雪"}, {"second": True}))

    assert target.read_bytes() == (b'{"a":"\xe9\x9b\xaa","z":2}\n{"second":true}\n')


def test_atomic_write_json_rejects_symlink_target(tmp_path: Path) -> None:
    artifacts = importlib.import_module("skillfabric_experiments.skillrouter.artifacts")
    external = tmp_path / "external.json"
    external.write_text('{"safe":true}\n', encoding="utf-8")
    target = tmp_path / "result.json"
    target.symlink_to(external)

    with pytest.raises(ValueError, match="symlink"):
        artifacts.atomic_write_json(target, {"secret": True})

    assert target.is_symlink()
    assert external.read_text(encoding="utf-8") == '{"safe":true}\n'


def test_atomic_write_json_rejects_symlink_parent(tmp_path: Path) -> None:
    artifacts = importlib.import_module("skillfabric_experiments.skillrouter.artifacts")
    external = tmp_path / "external"
    external.mkdir()
    linked_parent = tmp_path / "linked"
    linked_parent.symlink_to(external, target_is_directory=True)

    with pytest.raises(ValueError, match="symlink"):
        artifacts.atomic_write_json(linked_parent / "result.json", {"secret": True})

    assert not (external / "result.json").exists()


def test_atomic_write_json_pins_parent_directory_during_path_swap(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    artifacts = importlib.import_module("skillfabric_experiments.skillrouter.artifacts")
    parent = tmp_path / "pinned-parent"
    external = tmp_path / "external"
    moved_parent = tmp_path / "moved-parent"
    parent.mkdir()
    external.mkdir()
    target = parent / "result.json"
    external_target = external / target.name
    target.write_bytes(b'{"old":true}\n')
    external_target.write_bytes(b'{"external":true}\n')
    external_before = external_target.read_bytes()
    real_open = os.open
    swapped = False

    def swap_parent() -> None:
        nonlocal swapped
        parent.rename(moved_parent)
        parent.symlink_to(external, target_is_directory=True)
        swapped = True

    def racing_open(
        path: str | os.PathLike[str],
        flags: int,
        mode: int = 0o777,
        *,
        dir_fd: int | None = None,
    ) -> int:
        if not swapped and dir_fd is not None and os.fspath(path) == parent.name:
            descriptor = real_open(path, flags, mode, dir_fd=dir_fd)
            swap_parent()
            return descriptor
        if not swapped and dir_fd is None and Path(path).parent == parent:
            swap_parent()
        return real_open(path, flags, mode, dir_fd=dir_fd)

    monkeypatch.setattr(artifacts.os, "open", racing_open)

    artifacts.atomic_write_json(target, {"new": True})

    assert swapped
    assert (moved_parent / target.name).read_bytes() == b'{"new":true}\n'
    assert external_target.read_bytes() == external_before


def test_atomic_write_json_rejects_non_regular_target(tmp_path: Path) -> None:
    artifacts = importlib.import_module("skillfabric_experiments.skillrouter.artifacts")
    target = tmp_path / "result.json"
    target.mkdir()

    with pytest.raises(ValueError, match="regular file"):
        artifacts.atomic_write_json(target, {"value": True})

    assert tuple(tmp_path.iterdir()) == (target,)


def test_load_terminal_result_round_trips_and_checks_expected_fields(tmp_path: Path) -> None:
    artifacts = importlib.import_module("skillfabric_experiments.skillrouter.artifacts")
    expected = _terminal_result()
    target = tmp_path / "terminal.json"
    artifacts.atomic_write_json(target, expected.to_dict())

    loaded = artifacts.load_terminal_result(
        target,
        expected_task_id="task-1",
        expected_method="skillfabric",
        expected_budget=5,
        expected_run_id="run-01",
    )

    assert loaded == expected


@pytest.mark.parametrize(
    ("expectation", "match"),
    [
        ({"expected_task_id": "other-task"}, "task_id"),
        ({"expected_method": "other-method"}, "method"),
        ({"expected_budget": 10}, "budget"),
        ({"expected_run_id": "run-02"}, "run_id"),
    ],
)
def test_load_terminal_result_raises_on_expected_field_mismatch(
    tmp_path: Path,
    expectation: dict[str, object],
    match: str,
) -> None:
    artifacts = importlib.import_module("skillfabric_experiments.skillrouter.artifacts")
    target = tmp_path / "terminal.json"
    artifacts.atomic_write_json(target, _terminal_result().to_dict())

    with pytest.raises(ValueError, match=match):
        artifacts.load_terminal_result(target, **expectation)


def test_load_terminal_result_rejects_symlink_target(tmp_path: Path) -> None:
    artifacts = importlib.import_module("skillfabric_experiments.skillrouter.artifacts")
    external = tmp_path / "external.json"
    artifacts.atomic_write_json(external, _terminal_result().to_dict())
    target = tmp_path / "terminal.json"
    target.symlink_to(external)

    with pytest.raises(ValueError, match="symlink"):
        artifacts.load_terminal_result(target)


def test_load_terminal_result_rejects_symlink_parent(tmp_path: Path) -> None:
    artifacts = importlib.import_module("skillfabric_experiments.skillrouter.artifacts")
    external = tmp_path / "external"
    external.mkdir()
    artifacts.atomic_write_json(external / "terminal.json", _terminal_result().to_dict())
    linked_parent = tmp_path / "linked"
    linked_parent.symlink_to(external, target_is_directory=True)

    with pytest.raises(ValueError, match="symlink"):
        artifacts.load_terminal_result(linked_parent / "terminal.json")


def test_load_terminal_result_pins_parent_directory_during_path_swap(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    artifacts = importlib.import_module("skillfabric_experiments.skillrouter.artifacts")
    parent = tmp_path / "pinned-parent"
    external = tmp_path / "external"
    moved_parent = tmp_path / "moved-parent"
    parent.mkdir()
    external.mkdir()
    target = parent / "terminal.json"
    external_target = external / target.name
    artifacts.atomic_write_json(target, _terminal_result().to_dict())
    external_payload = _terminal_result().to_dict()
    external_payload.update(task_id="external-task", trace_id="run-01-external-task")
    artifacts.atomic_write_json(external_target, external_payload)
    external_before = external_target.read_bytes()
    real_open = os.open
    swapped = False

    def swap_parent() -> None:
        nonlocal swapped
        parent.rename(moved_parent)
        parent.symlink_to(external, target_is_directory=True)
        swapped = True

    def racing_open(
        path: str | os.PathLike[str],
        flags: int,
        mode: int = 0o777,
        *,
        dir_fd: int | None = None,
    ) -> int:
        if not swapped and dir_fd is not None and os.fspath(path) == parent.name:
            descriptor = real_open(path, flags, mode, dir_fd=dir_fd)
            swap_parent()
            return descriptor
        if not swapped and dir_fd is None and Path(path) == target:
            swap_parent()
        return real_open(path, flags, mode, dir_fd=dir_fd)

    monkeypatch.setattr(artifacts.os, "open", racing_open)

    loaded = artifacts.load_terminal_result(target, expected_task_id="task-1")

    assert swapped
    assert loaded == _terminal_result()
    assert external_target.read_bytes() == external_before


def test_load_terminal_result_uses_nofollow_and_rejects_special_files(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    artifacts = importlib.import_module("skillfabric_experiments.skillrouter.artifacts")
    valid = tmp_path / "terminal.json"
    artifacts.atomic_write_json(valid, _terminal_result().to_dict())
    real_open = os.open
    observed_flags: list[int] = []

    def tracked_open(
        path: str | os.PathLike[str],
        flags: int,
        mode: int = 0o777,
        *,
        dir_fd: int | None = None,
    ) -> int:
        observed_flags.append(flags)
        if os.fspath(path) == "result.fifo":
            assert flags & os.O_NONBLOCK
        return real_open(path, flags, mode, dir_fd=dir_fd)

    monkeypatch.setattr(artifacts.os, "open", tracked_open)

    assert artifacts.load_terminal_result(valid) == _terminal_result()
    assert observed_flags
    assert observed_flags[-1] & os.O_NOFOLLOW
    assert observed_flags[-1] & os.O_NONBLOCK

    directory = tmp_path / "directory"
    directory.mkdir()
    fifo = tmp_path / "result.fifo"
    os.mkfifo(fifo)
    for special in (directory, fifo):
        with pytest.raises(ValueError, match="regular file"):
            artifacts.load_terminal_result(special)

    socket_path = tmp_path / "result.sock"

    def reject_socket(
        path: str | os.PathLike[str],
        flags: int,
        mode: int = 0o777,
        *,
        dir_fd: int | None = None,
    ) -> int:
        if os.fspath(path) == socket_path.name:
            raise OSError(errno.ENXIO, "socket nodes are not readable files")
        return tracked_open(path, flags, mode, dir_fd=dir_fd)

    monkeypatch.setattr(artifacts.os, "open", reject_socket)
    with pytest.raises(ValueError, match="regular file"):
        artifacts.load_terminal_result(socket_path)


def test_probe_terminal_result_returns_none_for_missing_checkpoint(tmp_path: Path) -> None:
    artifacts = importlib.import_module("skillfabric_experiments.skillrouter.artifacts")
    target = tmp_path / "missing.json"

    assert artifacts.probe_terminal_result(target, expected_task_id="task-1") is None
    with pytest.raises(FileNotFoundError):
        artifacts.load_terminal_result(target, expected_task_id="task-1")


def test_probe_terminal_result_returns_none_for_corrupt_checkpoint(tmp_path: Path) -> None:
    artifacts = importlib.import_module("skillfabric_experiments.skillrouter.artifacts")
    target = tmp_path / "corrupt.json"
    target.write_text('{"run_id":"run-01","run_id":"run-02"}\n', encoding="utf-8")

    assert artifacts.probe_terminal_result(target) is None
    with pytest.raises(ValueError, match="duplicate JSON key"):
        artifacts.load_terminal_result(target)


def test_sanitize_text_redacts_tokens_env_clues_and_machine_roots(tmp_path: Path) -> None:
    artifacts = importlib.import_module("skillfabric_experiments.skillrouter.artifacts")
    workspace = tmp_path / "private-workspace"
    codex_home = Path.home() / ".codex"
    message = (
        "OPENAI_API_KEY=plain-secret "
        "token sk-project-secret Authorization: Bearer header.payload.signature "
        f"workspace={workspace}/route.json codex={codex_home}/config.toml"
    )

    sanitized = artifacts.sanitize_text(message, roots=(workspace,))

    for secret in (
        "plain-secret",
        "sk-project-secret",
        "header.payload.signature",
        str(workspace),
        str(codex_home),
    ):
        assert secret not in sanitized
    assert "[REDACTED]" in sanitized
    assert "[REDACTED_PATH]" in sanitized


def test_sanitize_credentials_consumes_full_values_and_camel_case_keys() -> None:
    artifacts = importlib.import_module("skillfabric_experiments.skillrouter.artifacts")
    message = (
        "Authorization: Basic dXNlcjpwYXNzd29yZA== "
        "Authorization: Bearer header.payload.signature "
        'password="correct horse battery staple" '
        "clientSecret='private value with spaces'"
    )

    sanitized = artifacts.sanitize_text(message)

    for secret_fragment in (
        "Basic",
        "dXNlcjpwYXNzd29yZA==",
        "Bearer",
        "header.payload.signature",
        "correct horse battery staple",
        "private value with spaces",
    ):
        assert secret_fragment not in sanitized
    assert sanitized == " ".join(
        (
            "Authorization=[REDACTED]",
            "Authorization=[REDACTED]",
            "password=[REDACTED]",
            "clientSecret=[REDACTED]",
        )
    )
    assert artifacts.sanitize_json(
        {"accessToken": "token tail", "clientSecret": "secret tail"}
    ) == {"accessToken": "[REDACTED]", "clientSecret": "[REDACTED]"}


def test_sanitize_text_redacts_uninjected_absolute_and_dotenv_paths() -> None:
    artifacts = importlib.import_module("skillfabric_experiments.skillrouter.artifacts")
    message = (
        "posix=/var/lib/private/result.json "
        r"windows=C:\Users\alice\private\result.json "
        "dotenv=config/.env.local "
        "url=https://example.com/a/b "
        "formula=hits / min(k, gold_count) "
        "ids=skill:router-a-1111111111111111,pool/router-a"
    )

    sanitized = artifacts.sanitize_text(message)

    assert "/var/lib/private/result.json" not in sanitized
    assert r"C:\Users\alice\private\result.json" not in sanitized
    assert "config/.env.local" not in sanitized
    assert sanitized.count("[REDACTED_PATH]") == 3
    assert "https://example.com/a/b" in sanitized
    assert "hits / min(k, gold_count)" in sanitized
    assert "skill:router-a-1111111111111111,pool/router-a" in sanitized


def test_sanitize_text_redacts_colon_paths_and_file_uris_but_preserves_https() -> None:
    artifacts = importlib.import_module("skillfabric_experiments.skillrouter.artifacts")

    colon_path = artifacts.sanitize_text("path:/var/lib/private/result.json")
    file_uri = artifacts.sanitize_text("file:///var/lib/private/result.json")
    https_url = artifacts.sanitize_text("https://example.com/a")

    assert colon_path == "path:[REDACTED_PATH]"
    assert file_uri == "[REDACTED_PATH]"
    assert https_url == "https://example.com/a"


def test_sanitize_json_recursively_redacts_sensitive_keys_and_deep_copies(
    tmp_path: Path,
) -> None:
    artifacts = importlib.import_module("skillfabric_experiments.skillrouter.artifacts")
    workspace = tmp_path / "private-workspace"
    payload = {
        "authorization": "Bearer top-secret",
        "nested": [
            {
                "api_key": "sk-child-secret",
                "note": f"artifact at {workspace}/result.json",
            }
        ],
        "public": {"items": [1, True, None]},
    }

    sanitized = artifacts.sanitize_json(payload, roots=(workspace,))
    payload["nested"][0]["note"] = "mutated"  # type: ignore[index]

    assert sanitized == {
        "authorization": "[REDACTED]",
        "nested": [
            {
                "api_key": "[REDACTED]",
                "note": "artifact at [REDACTED_PATH]/result.json",
            }
        ],
        "public": {"items": [1, True, None]},
    }
    json.dumps(sanitized, allow_nan=False)


def test_append_log_line_sanitizes_before_utf8_append(tmp_path: Path) -> None:
    artifacts = importlib.import_module("skillfabric_experiments.skillrouter.artifacts")
    workspace = tmp_path / "private-workspace"
    target = tmp_path / "run.log"

    artifacts.append_log_line(
        target,
        f"OPENAI_API_KEY=secret API_TOKEN=sk-private path={workspace}/route.json\nnext",
        roots=(workspace,),
    )

    content = target.read_text(encoding="utf-8")
    assert content.endswith("\n")
    assert len(content.splitlines()) == 1
    assert "sk-private" not in content
    assert "OPENAI_API_KEY=[REDACTED]" in content
    assert str(workspace) not in content
    assert "[REDACTED]" in content
    assert "[REDACTED_PATH]/route.json" in content


def test_append_log_line_rejects_symlink_target(tmp_path: Path) -> None:
    target = tmp_path / "target.log"
    target.write_text("", encoding="utf-8")
    link = tmp_path / "run.log"
    link.symlink_to(target)

    artifacts = importlib.import_module("skillfabric_experiments.skillrouter.artifacts")
    with pytest.raises(ValueError, match="symlink"):
        artifacts.append_log_line(link, "message")


def test_append_log_line_rejects_symlink_parent(tmp_path: Path) -> None:
    real = tmp_path / "real"
    real.mkdir()
    linked = tmp_path / "linked"
    linked.symlink_to(real, target_is_directory=True)

    artifacts = importlib.import_module("skillfabric_experiments.skillrouter.artifacts")
    with pytest.raises(ValueError, match="symlink"):
        artifacts.append_log_line(linked / "run.log", "message")


def test_append_log_line_creates_private_log_directory(tmp_path: Path) -> None:
    artifacts = importlib.import_module("skillfabric_experiments.skillrouter.artifacts")
    target = tmp_path / "logs" / "run.log"
    artifacts.append_log_line(target, "started")
    assert target.parent.stat().st_mode & 0o077 == 0
    assert target.stat().st_mode & 0o077 == 0


def test_append_log_line_pins_parent_directory_during_path_swap(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    artifacts = importlib.import_module("skillfabric_experiments.skillrouter.artifacts")
    parent = tmp_path / "pinned-parent"
    external = tmp_path / "external"
    moved_parent = tmp_path / "moved-parent"
    parent.mkdir()
    external.mkdir()
    target = parent / "run.log"
    external_target = external / target.name
    target.write_bytes(b"original\n")
    external_target.write_bytes(b"external\n")
    external_before = external_target.read_bytes()
    real_open = os.open
    swapped = False

    def swap_parent() -> None:
        nonlocal swapped
        parent.rename(moved_parent)
        parent.symlink_to(external, target_is_directory=True)
        swapped = True

    def racing_open(
        path: str | os.PathLike[str],
        flags: int,
        mode: int = 0o777,
        *,
        dir_fd: int | None = None,
    ) -> int:
        if not swapped and dir_fd is not None and os.fspath(path) == parent.name:
            descriptor = real_open(path, flags, mode, dir_fd=dir_fd)
            swap_parent()
            return descriptor
        if not swapped and dir_fd is None and Path(path) == target:
            swap_parent()
        return real_open(path, flags, mode, dir_fd=dir_fd)

    monkeypatch.setattr(artifacts.os, "open", racing_open)

    artifacts.append_log_line(target, "new line")

    assert swapped
    assert (moved_parent / target.name).read_bytes() == b"original\nnew line\n"
    assert external_target.read_bytes() == external_before
