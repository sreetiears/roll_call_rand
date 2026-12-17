"""CLI 入口集成测试。"""

from pathlib import Path

import pytest

from roll_call_rand.cli import main

SAMPLE_ROSTER = str(Path(__file__).resolve().parents[1] / "data" / "sample_roster.json")


def test_cli_list_strategies(capsys: pytest.CaptureFixture[str]) -> None:
    exit_code = main(["--list-strategies"])
    captured = capsys.readouterr()

    assert exit_code == 0
    assert "uniform" in captured.out


def test_cli_draw_with_seed_and_explain(capsys: pytest.CaptureFixture[str]) -> None:
    exit_code = main(
        [
            "--roster",
            SAMPLE_ROSTER,
            "--count",
            "2",
            "--seed",
            "42",
            "--at",
            "2026-12-17T19:30:00",
            "--explain",
        ]
    )
    captured = capsys.readouterr()

    assert exit_code == 0
    assert "本次抽中 2 人" in captured.out
    assert "权重评估明细:" in captured.out
    assert "uniform=1.000" in captured.out


def test_cli_unknown_strategy_returns_error(capsys: pytest.CaptureFixture[str]) -> None:
    exit_code = main(["--roster", SAMPLE_ROSTER, "--strategies", "nonexistent"])
    captured = capsys.readouterr()

    assert exit_code == 1
    assert "错误:" in captured.err


def test_cli_serve_mutually_exclusive_with_list_strategies(
    capsys: pytest.CaptureFixture[str],
) -> None:
    exit_code = main(["--serve", "--list-strategies"])
    captured = capsys.readouterr()

    assert exit_code == 1
    assert "错误:" in captured.err


@pytest.mark.parametrize("bad_port", ["-1", "65536", "99999"])
def test_cli_serve_rejects_invalid_port(
    bad_port: str,
    capsys: pytest.CaptureFixture[str],
) -> None:
    exit_code = main(["--serve", "--roster", SAMPLE_ROSTER, "--port", bad_port])
    captured = capsys.readouterr()

    assert exit_code == 1
    assert "错误:" in captured.err


def test_cli_serve_fail_fast_on_missing_roster(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    called = False

    def fake_serve(*args: object, **kwargs: object) -> None:
        nonlocal called
        called = True

    monkeypatch.setattr("roll_call_rand.web.serve", fake_serve)
    missing = tmp_path / "does_not_exist.json"
    exit_code = main(["--serve", "--roster", str(missing)])
    captured = capsys.readouterr()

    assert exit_code == 1
    assert "错误:" in captured.err
    assert called is False


def test_cli_serve_invokes_web_serve_and_handles_keyboard_interrupt(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recorded: dict[str, object] = {}

    def fake_serve(
        repository: object,
        registry: object = None,
        *,
        host: str = "127.0.0.1",
        port: int = 8000,
        quiet: bool = False,
    ) -> None:
        recorded["repository"] = repository
        recorded["registry"] = registry
        recorded["host"] = host
        recorded["port"] = port
        recorded["quiet"] = quiet

    monkeypatch.setattr("roll_call_rand.web.serve", fake_serve)
    exit_code = main(
        ["--serve", "--roster", SAMPLE_ROSTER, "--host", "127.0.0.1", "--port", "8765"]
    )

    assert exit_code == 0
    assert recorded["host"] == "127.0.0.1"
    assert recorded["port"] == 8765
    assert getattr(recorded["repository"], "path", None) == Path(SAMPLE_ROSTER)
    assert recorded["registry"] is not None

    def interrupting_serve(*args: object, **kwargs: object) -> None:
        raise KeyboardInterrupt

    monkeypatch.setattr("roll_call_rand.web.serve", interrupting_serve)
    assert main(["--serve", "--roster", SAMPLE_ROSTER, "--port", "0"]) == 0


def test_cli_serve_defaults_and_non_loopback_warning(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    calls: list[tuple[str, int]] = []

    class _FakeServer:
        def __init__(self, host: str, port: int) -> None:
            self.server_address = (host, port)

        def serve_forever(self) -> None:
            return None

        def server_close(self) -> None:
            return None

    def fake_create_server(
        repository: object,
        registry: object = None,
        *,
        host: str = "127.0.0.1",
        port: int = 8000,
        quiet: bool = False,
    ) -> _FakeServer:
        calls.append((host, port))
        return _FakeServer(host, port)

    monkeypatch.setattr("roll_call_rand.web.create_server", fake_create_server)

    assert main(["--serve", "--roster", SAMPLE_ROSTER]) == 0
    captured_default = capsys.readouterr()
    assert calls[-1] == ("127.0.0.1", 8000)
    assert "警告" not in captured_default.err

    assert main(["--serve", "--roster", SAMPLE_ROSTER, "--host", "0.0.0.0"]) == 0
    captured_lan = capsys.readouterr()
    assert calls[-1] == ("0.0.0.0", 8000)
    assert captured_lan.err.count("警告") == 1
    assert "0.0.0.0" in captured_lan.err


def test_cli_serve_null_member_roster_returns_one(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    called = False

    def fake_serve(*args: object, **kwargs: object) -> None:
        nonlocal called
        called = True

    monkeypatch.setattr("roll_call_rand.web.serve", fake_serve)
    null_roster = tmp_path / "null_member.json"
    null_roster.write_text('{"members": [null]}', encoding="utf-8")

    exit_code = main(["--serve", "--roster", str(null_roster)])
    captured = capsys.readouterr()

    assert exit_code == 1
    assert "错误:" in captured.err
    assert called is False


def test_cli_serve_port_in_use_oserror_returns_one(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    def failing_serve(*args: object, **kwargs: object) -> None:
        raise OSError("Address already in use")

    monkeypatch.setattr("roll_call_rand.web.serve", failing_serve)
    exit_code = main(["--serve", "--roster", SAMPLE_ROSTER, "--port", "8000"])
    captured = capsys.readouterr()

    assert exit_code == 1
    assert "错误:" in captured.err
    assert "Address already in use" in captured.err
