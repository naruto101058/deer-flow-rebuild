import os

import pytest

from scripts import chat


class StopBeforeModel(Exception):
    pass


@pytest.fixture
def observed_env(tmp_path, monkeypatch):
    project = tmp_path / "project"
    script_path = project / "backend" / "scripts" / "chat.py"
    script_path.parent.mkdir(parents=True)
    (project / ".env").write_text(
        "DEEPSEEK_API_KEY=file-test-key\n",
        encoding="utf-8",
    )

    monkeypatch.setattr(chat, "__file__", str(script_path))
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    monkeypatch.delenv("PYTHON_DOTENV_DISABLED", raising=False)
    monkeypatch.setattr(
        chat.AppConfig, "from_file", staticmethod(lambda path: object())
    )

    observed = {}

    def stop_factory(name, *, app_config):
        observed["key"] = os.getenv("DEEPSEEK_API_KEY")
        raise StopBeforeModel

    monkeypatch.setattr(chat, "create_chat_model", stop_factory)
    return observed


def test_cli_loads_project_env_before_factory(observed_env, tmp_path, monkeypatch):
    other_directory = tmp_path / "elsewhere"
    other_directory.mkdir()
    monkeypatch.chdir(other_directory)

    with pytest.raises(StopBeforeModel):
        chat.main(["--prompt", "hello"])

    assert observed_env["key"] == "file-test-key"


def test_cli_preserves_process_env(observed_env, monkeypatch):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "process-test-key")

    with pytest.raises(StopBeforeModel):
        chat.main(["--prompt", "hello"])

    assert observed_env["key"] == "process-test-key"


def test_cli_help_does_not_load_env(observed_env):
    with pytest.raises(SystemExit) as exc_info:
        chat.main(["--help"])

    assert exc_info.value.code == 0
    assert os.getenv("DEEPSEEK_API_KEY") is None
    assert observed_env == {}