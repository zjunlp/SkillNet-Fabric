import pytest

_HOST_RUNTIME_VARIABLES = (
    "ANTHROPIC_API_KEY",
    "ANTHROPIC_AUTH_TOKEN",
    "ANTHROPIC_BASE_URL",
    "ANTHROPIC_MODEL",
    "API_KEY",
    "BASE_URL",
    "BENCHFLOW_DOTENV_PATH",
    "CODEX_ACCESS_TOKEN",
    "CODEX_API_KEY",
    "CODEX_HOME",
    "CODEX_SQLITE_HOME",
    "EMBEDDING_API_KEY",
    "EMBEDDING_BASE_URL",
    "EMBEDDING_BATCH_SIZE",
    "EMBEDDING_CONCURRENCY",
    "EMBEDDING_DIMENSION",
    "EMBEDDING_MAX_RETRIES",
    "EMBEDDING_MODEL",
    "EMBEDDING_TIMEOUT",
    "HTTPS_PROXY",
    "HTTP_PROXY",
    "MODEL",
    "MODEL_PROVIDER",
    "NO_PROXY",
    "OPENAI_API_BASE",
    "OPENAI_API_KEY",
    "OPENAI_BASE_URL",
    "OPENROUTER_API_KEY",
    "SKILLFABRIC_LLM_API_BASE",
    "SKILLFABRIC_LLM_API_KEY",
    "SKILLFABRIC_LLM_MODEL",
    "SKILLFABRIC_LLM_REASONING_EFFORT",
)


@pytest.fixture(autouse=True)
def isolate_host_runtime_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep tests independent from developer credentials and runtime endpoints."""

    for name in _HOST_RUNTIME_VARIABLES:
        monkeypatch.delenv(name, raising=False)
