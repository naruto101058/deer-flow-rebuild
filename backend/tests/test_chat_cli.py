import pytest

from scripts.chat import main


def test_chat_help(capsys):
    with pytest.raises(SystemExit) as exc_info:
        main(["--help"])

    assert exc_info.value.code == 0
    output = capsys.readouterr().out
    assert "--config" in output
    assert "--model" in output
    assert "--prompt" in output


def test_chat_requires_prompt(capsys):
    with pytest.raises(SystemExit) as exc_info:
        main([])

    assert exc_info.value.code == 2
    assert "--prompt" in capsys.readouterr().err