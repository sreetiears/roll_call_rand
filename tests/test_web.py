"""Web 点名服务与 HTTP API 集成测试。"""

from __future__ import annotations

import json
import re
import socket
import threading
import urllib.error
import urllib.request
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from http.client import HTTPConnection
from http.server import ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

from roll_call_rand.models import Member, RollCallContext, WeightContribution
from roll_call_rand.storage import JsonMemberRepository, MemberRepository
from roll_call_rand.strategies import StrategyRegistry, WeightStrategy, build_default_registry
from roll_call_rand.web import create_server

SAMPLE_ROSTER = Path(__file__).resolve().parents[1] / "data" / "sample_roster.json"
EXPECTED_CSP = (
    "default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; "
    "connect-src 'self'; frame-ancestors 'none'; base-uri 'none'"
)


@contextmanager
def _running_server(
    repository: MemberRepository,
    registry: StrategyRegistry | None = None,
) -> Iterator[tuple[str, ThreadingHTTPServer, threading.Thread]]:
    server = create_server(repository, registry, host="127.0.0.1", port=0, quiet=True)
    thread = threading.Thread(
        target=server.serve_forever,
        kwargs={"poll_interval": 0.05},
        daemon=True,
    )
    thread.start()
    host, port = server.server_address[:2]
    base_url = f"http://{host}:{port}"
    try:
        yield base_url, server, thread
    finally:
        server.shutdown()
        thread.join(timeout=5)
        server.server_close()


def test_homepage_and_index_html_return_single_file_html_with_security_headers() -> None:
    repo = JsonMemberRepository(SAMPLE_ROSTER)
    with _running_server(repo) as (base_url, server, _thread):
        assert isinstance(server, ThreadingHTTPServer)

        for path in ("/", "/index.html"):
            with urllib.request.urlopen(f"{base_url}{path}", timeout=5) as resp:
                body = resp.read().decode("utf-8")
                assert resp.status == 200
                assert resp.headers.get("Content-Type") == "text/html; charset=utf-8"
                assert resp.headers.get("Cache-Control") == "no-store"
                assert resp.headers.get("X-Content-Type-Options") == "nosniff"
                assert resp.headers.get("X-Frame-Options") == "DENY"
                assert resp.headers.get("Content-Security-Policy") == EXPECTED_CSP
                assert "<!DOCTYPE html>" in body
                assert "http://" not in body
                assert "https://" not in body


def test_server_shutdown_closes_thread_and_releases_port() -> None:
    repo = JsonMemberRepository(SAMPLE_ROSTER)
    with _running_server(repo) as (_base_url, server, thread):
        host, port = server.server_address[:2]
        conn = HTTPConnection(host, port, timeout=5)
        try:
            conn.request("GET", "/")
            resp = conn.getresponse()
            resp.read()
            assert resp.status == 200
        finally:
            conn.close()

    assert not thread.is_alive()
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.bind((host, port))


def _request_json(
    base_url: str,
    path: str,
    *,
    method: str = "GET",
    body: bytes | None = None,
    headers: dict[str, str] | None = None,
) -> tuple[int, dict[str, str], dict[str, Any]]:
    req = urllib.request.Request(
        f"{base_url}{path}",
        data=body,
        headers=headers or {},
        method=method,
    )
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            status = resp.status
            resp_headers = {k.lower(): v for k, v in resp.headers.items()}
            payload = json.loads(resp.read().decode("utf-8"))
            return status, resp_headers, payload
    except urllib.error.HTTPError as err:
        status = err.code
        resp_headers = {k.lower(): v for k, v in err.headers.items()}
        payload = json.loads(err.read().decode("utf-8"))
        return status, resp_headers, payload


class _CustomDemoStrategy(WeightStrategy):
    """仅用于测试自定义注册策略返回的示例策略。"""

    @property
    def name(self) -> str:
        return "demo_boost"

    @property
    def description(self) -> str:
        return "演示自定义加权策略"

    def evaluate(self, member: Member, context: RollCallContext) -> WeightContribution:
        return WeightContribution(strategy_name=self.name, factor=2.0, reason="演示加权")


def test_get_strategies_returns_default_and_custom_registry() -> None:
    repo = JsonMemberRepository(SAMPLE_ROSTER)
    registry = build_default_registry()
    registry.register("demo_boost", _CustomDemoStrategy)

    with _running_server(repo, registry) as (base_url, _server, _thread):
        status, headers, payload = _request_json(base_url, "/api/strategies")

        assert status == 200
        assert headers["content-type"] == "application/json; charset=utf-8"
        assert headers["cache-control"] == "no-store"
        assert headers["x-content-type-options"] == "nosniff"
        assert headers["x-frame-options"] == "DENY"
        assert payload == {
            "strategies": [
                {"name": "demo_boost", "description": "演示自定义加权策略"},
                {"name": "uniform", "description": "均等权重基准策略（所有成员权重系数为 1.0）"},
            ]
        }


def test_get_roster_returns_members_groups_and_hot_reloads(tmp_path: Path) -> None:
    roster_file = tmp_path / "secret_dir" / "roster.json"
    repo = JsonMemberRepository(roster_file)
    repo.save_members(
        [
            Member(member_id="2026001", name="林小满", group="开发组", tags=("Python",)),
            Member(member_id="2026002", name="周雨桐", group="运营组"),
            Member(member_id="2026003", name="陈思远", group="开发组"),
            Member(member_id="2026004", name="无分组", group=""),
        ]
    )

    with _running_server(repo) as (base_url, _server, _thread):
        status, headers, payload = _request_json(base_url, "/api/roster")
        assert status == 200
        assert headers["content-type"] == "application/json; charset=utf-8"
        assert payload["total"] == 4
        assert payload["groups"] == ["开发组", "运营组"]
        assert len(payload["members"]) == 4
        assert payload["members"][0]["name"] == "林小满"
        assert payload["members"][0]["tags"] == ["Python"]
        assert "secret_dir" not in json.dumps(payload, ensure_ascii=False)

        # 实时更新磁盘上的名单文件，无需重启服务即可反映新成员
        repo.save_members([Member(member_id="2026099", name="新成员", group="设计组")])
        status2, _headers2, payload2 = _request_json(base_url, "/api/roster")
        assert status2 == 200
        assert payload2["total"] == 1
        assert payload2["groups"] == ["设计组"]
        assert payload2["members"][0]["member_id"] == "2026099"


def test_get_roster_load_failure_returns_500_without_leaking_path(tmp_path: Path) -> None:
    broken_file = tmp_path / "private_sensitive_folder" / "broken_roster.json"
    broken_file.parent.mkdir(parents=True, exist_ok=True)
    broken_file.write_text("{not-valid-json", encoding="utf-8")
    repo = JsonMemberRepository(broken_file)

    with _running_server(repo) as (base_url, _server, _thread):
        status, headers, payload = _request_json(base_url, "/api/roster")
        assert status == 500
        assert headers["content-type"] == "application/json; charset=utf-8"
        assert headers["cache-control"] == "no-store"
        assert payload == {
            "error": "名单加载失败，请检查名单文件格式与权限",
            "code": "roster_load_error",
        }
        serialized = json.dumps(payload, ensure_ascii=False)
        assert "private_sensitive_folder" not in serialized
        assert "broken_roster.json" not in serialized


def _post_json(
    base_url: str,
    path: str,
    data: dict[str, Any],
) -> tuple[int, dict[str, str], dict[str, Any]]:
    raw = json.dumps(data, ensure_ascii=False).encode("utf-8")
    return _request_json(
        base_url,
        path,
        method="POST",
        body=raw,
        headers={
            "Content-Type": "application/json; charset=utf-8",
            "Content-Length": str(len(raw)),
        },
    )


class _ScoreWeightStrategy(WeightStrategy):
    """直接以 activity_score 作为权重的测试策略（0 分表示排除）。"""

    @property
    def name(self) -> str:
        return "score"

    @property
    def description(self) -> str:
        return "按活跃度线性加权"

    def evaluate(self, member: Member, context: RollCallContext) -> WeightContribution:
        return WeightContribution(
            strategy_name=self.name,
            factor=member.activity_score,
            reason=f"活跃度={member.activity_score}",
        )


class _GroupFilterTestStrategy(WeightStrategy):
    """消费 RollCallContext.target_group 的测试策略。"""

    @property
    def name(self) -> str:
        return "group"

    @property
    def description(self) -> str:
        return "仅保留目标分组成员"

    def evaluate(self, member: Member, context: RollCallContext) -> WeightContribution:
        if not context.target_group:
            return WeightContribution(strategy_name=self.name, factor=1.0, reason="未指定分组")
        if member.group == context.target_group:
            return WeightContribution(strategy_name=self.name, factor=1.0, reason="匹配目标分组")
        return WeightContribution(strategy_name=self.name, factor=0.0, reason="非目标分组")


def test_post_draw_reproducible_without_replacement_and_schema() -> None:
    repo = JsonMemberRepository(SAMPLE_ROSTER)
    with _running_server(repo) as (base_url, _server, _thread):
        req_body = {
            "strategies": ["uniform"],
            "count": 3,
            "seed": 2026,
            "at": "2026-12-17T19:30:00",
        }
        status_a, headers_a, res_a = _post_json(base_url, "/api/draw", req_body)
        status_b, _headers_b, res_b = _post_json(base_url, "/api/draw", req_body)

        assert status_a == 200
        assert status_b == 200
        assert headers_a["content-type"] == "application/json; charset=utf-8"
        assert headers_a["cache-control"] == "no-store"

        selected_ids_a = [item["member"]["member_id"] for item in res_a["selected"]]
        selected_ids_b = [item["member"]["member_id"] for item in res_b["selected"]]
        assert selected_ids_a == selected_ids_b
        assert len(set(selected_ids_a)) == 3

        assert res_a["context"] == {
            "now": "2026-12-17T19:30:00",
            "count": 3,
            "seed": 2026,
            "target_group": None,
            "strategies": ["uniform"],
        }
        assert res_a["total_weight"] == pytest.approx(8.0)
        assert res_a["eligible_count"] == 8
        assert len(res_a["candidates"]) == 8
        assert sum(item["probability"] for item in res_a["candidates"]) == pytest.approx(1.0)
        assert sum(1 for item in res_a["candidates"] if item["selected"]) == 3
        for item in res_a["selected"]:
            assert item["selected"] is True
            assert item["breakdown"] == [
                {"strategy_name": "uniform", "factor": 1.0, "reason": "基础均等权重"}
            ]


def test_post_draw_custom_weighted_zero_exclusion_and_descending_tie_order(tmp_path: Path) -> None:
    repo = JsonMemberRepository(tmp_path / "roster.json")
    repo.save_members(
        [
            Member(member_id="1", name="甲", group="A", activity_score=2.0),
            Member(member_id="2", name="乙", group="A", activity_score=0.0),
            Member(member_id="3", name="丙", group="B", activity_score=6.0),
            Member(member_id="4", name="丁", group="B", activity_score=2.0),
        ]
    )
    registry = build_default_registry()
    registry.register("score", _ScoreWeightStrategy)

    with _running_server(repo, registry) as (base_url, _server, _thread):
        status, _headers, payload = _post_json(
            base_url,
            "/api/draw",
            {"strategies": ["score"], "count": 2, "seed": 42},
        )

        assert status == 200
        assert payload["total_weight"] == pytest.approx(10.0)
        assert payload["eligible_count"] == 3

        # 按 final_weight 降序，同权（甲=2.0, 丁=2.0）保持原名单先后顺序
        ordered_ids = [item["member"]["member_id"] for item in payload["candidates"]]
        assert ordered_ids == ["3", "1", "4", "2"]

        by_id = {item["member"]["member_id"]: item for item in payload["candidates"]}
        assert by_id["3"]["probability"] == pytest.approx(0.6)
        assert by_id["1"]["probability"] == pytest.approx(0.2)
        assert by_id["4"]["probability"] == pytest.approx(0.2)
        assert by_id["2"]["probability"] == pytest.approx(0.0)
        assert by_id["2"]["selected"] is False
        assert by_id["3"]["breakdown"] == [
            {"strategy_name": "score", "factor": 6.0, "reason": "活跃度=6.0"}
        ]
        selected_ids = {item["member"]["member_id"] for item in payload["selected"]}
        assert "2" not in selected_ids
        assert len(selected_ids) == 2


def test_post_draw_passes_target_group_without_secretly_filtering(tmp_path: Path) -> None:
    repo = JsonMemberRepository(tmp_path / "roster.json")
    repo.save_members(
        [
            Member(member_id="1", name="开发一", group="开发组"),
            Member(member_id="2", name="运营一", group="运营组"),
            Member(member_id="3", name="设计一", group="设计组"),
        ]
    )
    registry = build_default_registry()
    registry.register("group", _GroupFilterTestStrategy)

    with _running_server(repo, registry) as (base_url, _server, _thread):
        # 仅选 uniform 时，target_group 仅透传到 context，web.py 不私自过滤
        status_u, _h1, res_u = _post_json(
            base_url,
            "/api/draw",
            {"strategies": ["uniform"], "count": 3, "target_group": "开发组", "seed": 1},
        )
        assert status_u == 200
        assert res_u["context"]["target_group"] == "开发组"
        assert res_u["eligible_count"] == 3
        assert len(res_u["selected"]) == 3

        # 启用 group 策略后，由策略层消费 target_group 实现过滤
        status_g, _h2, res_g = _post_json(
            base_url,
            "/api/draw",
            {"strategies": ["group"], "count": 1, "target_group": "开发组", "seed": 1},
        )
        assert status_g == 200
        assert res_g["context"]["target_group"] == "开发组"
        assert res_g["eligible_count"] == 1
        assert [item["member"]["member_id"] for item in res_g["selected"]] == ["1"]


def _raw_http_request(
    host: str,
    port: int,
    method: str,
    path: str,
    *,
    body: bytes | None = None,
    headers: dict[str, str] | Sequence[tuple[str, str]] | None = None,
    skip_host: bool = False,
) -> tuple[int, dict[str, str], dict[str, Any]]:
    conn = HTTPConnection(host, port, timeout=5)
    try:
        conn.putrequest(method, path, skip_host=skip_host)
        header_items = headers.items() if isinstance(headers, dict) else (headers or ())
        for key, value in header_items:
            conn.putheader(key, value)
        conn.endheaders()
        if body is not None:
            conn.send(body)
        resp = conn.getresponse()
        resp_headers = {k.lower(): v for k, v in resp.getheaders()}
        payload = json.loads(resp.read().decode("utf-8"))
        return resp.status, resp_headers, payload
    finally:
        conn.close()


def _raw_socket_exchange(
    host: str,
    port: int,
    raw_request: bytes,
    *,
    shutdown_write: bool = False,
) -> bytes:
    with socket.create_connection((host, port), timeout=5) as sock:
        sock.settimeout(5)
        sock.sendall(raw_request)
        if shutdown_write:
            sock.shutdown(socket.SHUT_WR)
        chunks: list[bytes] = []
        while True:
            chunk = sock.recv(4096)
            if not chunk:
                break
            chunks.append(chunk)
        return b"".join(chunks)


def test_post_draw_content_length_411_413_and_invalid_header() -> None:
    repo = JsonMemberRepository(SAMPLE_ROSTER)
    with _running_server(repo) as (_base_url, server, _thread):
        host, port = server.server_address[:2]

        # 缺失 Content-Length -> 411
        status_411, _h1, body_411 = _raw_http_request(host, port, "POST", "/api/draw")
        assert status_411 == 411
        assert body_411["code"] == "length_required"

        # 超过 65536 字节 -> 413
        status_413, _h2, body_413 = _raw_http_request(
            host,
            port,
            "POST",
            "/api/draw",
            headers={"Content-Length": "65537"},
        )
        assert status_413 == 413
        assert body_413["code"] == "payload_too_large"

        # 非法 Content-Length -> 400
        status_bad_len, _h3, body_bad_len = _raw_http_request(
            host,
            port,
            "POST",
            "/api/draw",
            headers={"Content-Length": "abc"},
        )
        assert status_bad_len == 400
        assert body_bad_len["code"] == "invalid_request"

        status_neg_len, _h4, body_neg_len = _raw_http_request(
            host,
            port,
            "POST",
            "/api/draw",
            headers={"Content-Length": "-1"},
        )
        assert status_neg_len == 400
        assert body_neg_len["code"] == "invalid_request"


@pytest.mark.parametrize(
    ("raw_body", "expected_code"),
    [
        (b"\xff\xfe", "invalid_request"),  # 非法 UTF-8
        (b"{bad json", "invalid_request"),  # 畸形 JSON
        (b'["not", "object"]', "invalid_request"),  # 非 JSON 对象
        (b'{"count": NaN}', "invalid_request"),  # NaN 拒绝
        (b'{"count": Infinity}', "invalid_request"),  # Inf 拒绝
        (b'{"count": true}', "invalid_request"),  # bool 伪装 int
        (b'{"seed": false}', "invalid_request"),  # bool 伪装 int
        (b'{"count": 0}', "invalid_request"),  # count < 1
        (b'{"count": -3}', "invalid_request"),  # count < 1
        (b'{"strategies": []}', "invalid_request"),  # 空策略数组
        (b'{"strategies": [123]}', "invalid_request"),  # 非字符串策略名
        (b'{"strategies": ["   "]}', "invalid_request"),  # 空白策略名
        (b'{"at": "2026/99/99"}', "invalid_request"),  # 非 ISO at
        (b'{"target_group": 123}', "invalid_request"),  # 非字符串分组
        (b'{"strategies": ["unknown_xyz"]}', "unknown_strategy"),  # 未知策略
    ],
)
def test_post_draw_validation_and_unknown_strategy_return_400(
    raw_body: bytes,
    expected_code: str,
) -> None:
    repo = JsonMemberRepository(SAMPLE_ROSTER)
    with _running_server(repo) as (base_url, _server, _thread):
        status, _headers, payload = _request_json(
            base_url,
            "/api/draw",
            method="POST",
            body=raw_body,
            headers={
                "Content-Type": "application/json; charset=utf-8",
                "Content-Length": str(len(raw_body)),
            },
        )
        assert status == 400
        assert payload["code"] == expected_code
        assert isinstance(payload["error"], str) and payload["error"]


def test_post_draw_business_errors_return_422_and_roster_error_returns_500(
    tmp_path: Path,
) -> None:
    roster_file = tmp_path / "secret_area" / "roster.json"
    repo = JsonMemberRepository(roster_file)
    repo.save_members(
        [
            Member(member_id="1", name="甲", activity_score=0.0),
            Member(member_id="2", name="乙", activity_score=0.0),
        ]
    )
    registry = build_default_registry()
    registry.register("score", _ScoreWeightStrategy)

    with _running_server(repo, registry) as (base_url, _server, _thread):
        # 全部零权重 -> 422 no_eligible_candidate
        status_zero, _h1, body_zero = _post_json(
            base_url,
            "/api/draw",
            {"strategies": ["score"], "count": 1},
        )
        assert status_zero == 422
        assert body_zero["code"] == "no_eligible_candidate"

        # 有效候选不足 -> 422 insufficient_candidates
        status_insuff, _h2, body_insuff = _post_json(
            base_url,
            "/api/draw",
            {"strategies": ["uniform"], "count": 5},
        )
        assert status_insuff == 422
        assert body_insuff["code"] == "insufficient_candidates"

        # 抽样时名单损坏 -> 500 且不泄路径
        roster_file.write_text("broken!", encoding="utf-8")
        status_500, _h3, body_500 = _post_json(
            base_url,
            "/api/draw",
            {"strategies": ["uniform"], "count": 1},
        )
        assert status_500 == 500
        assert body_500["code"] == "roster_load_error"
        assert "secret_area" not in json.dumps(body_500, ensure_ascii=False)


def test_unknown_paths_return_404_and_unsupported_methods_return_405_with_allow() -> None:
    repo = JsonMemberRepository(SAMPLE_ROSTER)
    with _running_server(repo) as (base_url, _server, _thread):
        # 未知路径 -> 404
        status_404_get, _h1, body_404_get = _request_json(base_url, "/api/does-not-exist")
        assert status_404_get == 404
        assert body_404_get["code"] == "not_found"

        status_404_post, _h2, body_404_post = _post_json(base_url, "/api/does-not-exist", {})
        assert status_404_post == 404
        assert body_404_post["code"] == "not_found"

        # 已知路径 + 不支持方法 -> 405 且带 Allow 头
        status_405_get_draw, h_draw, body_draw = _request_json(base_url, "/api/draw")
        assert status_405_get_draw == 405
        assert body_draw["code"] == "method_not_allowed"
        assert h_draw["allow"] == "POST"

        status_405_post_roster, h_roster, body_roster = _post_json(base_url, "/api/roster", {})
        assert status_405_post_roster == 405
        assert body_roster["code"] == "method_not_allowed"
        assert h_roster["allow"] == "GET"

        status_405_del_strat, h_strat, body_strat = _request_json(
            base_url,
            "/api/strategies",
            method="DELETE",
        )
        assert status_405_del_strat == 405
        assert body_strat["code"] == "method_not_allowed"
        assert h_strat["allow"] == "GET"


def test_homepage_contains_frosted_glass_ui_a11y_and_safe_dom_contract() -> None:
    repo = JsonMemberRepository(SAMPLE_ROSTER)
    with _running_server(repo) as (base_url, _server, _thread):
        with urllib.request.urlopen(f"{base_url}/", timeout=5) as resp:
            html = resp.read().decode("utf-8")

        assert "innerHTML" not in html
        assert "outerHTML" not in html
        assert "onclick=" not in html
        assert "http://" not in html
        assert "https://" not in html
        assert "backdrop-filter" in html
        assert re.search(r"prefers-reduced-motion\s*:\s*no-preference", html)
        assert re.search(r"prefers-reduced-transparency\s*:\s*reduce", html)
        assert re.search(r"forced-colors\s*:\s*active", html)
        assert "首轮权重占比" in html
        assert 'aria-live="polite"' in html
        assert 'role="alert"' in html
        assert "/api/strategies" in html
        assert "/api/roster" in html
        assert "/api/draw" in html


def test_head_requests_send_zero_wire_body_for_known_and_unknown_paths() -> None:
    repo = JsonMemberRepository(SAMPLE_ROSTER)
    with _running_server(repo) as (_base_url, server, _thread):
        host, port = server.server_address[:2]
        for path, expected_status in (("/", b"405"), ("/api/missing", b"404")):
            raw_req = (
                f"HEAD {path} HTTP/1.1\r\nHost: {host}:{port}\r\nConnection: close\r\n\r\n"
            ).encode("ascii")
            raw_resp = _raw_socket_exchange(host, port, raw_req)
            head_part, sep, body_part = raw_resp.partition(b"\r\n\r\n")
            assert sep == b"\r\n\r\n"
            assert expected_status in head_part.splitlines()[0]
            assert body_part == b""


def test_post_draw_strict_http_framing_headers_and_body_edge_cases() -> None:
    repo = JsonMemberRepository(SAMPLE_ROSTER)
    with _running_server(repo) as (_base_url, server, _thread):
        host, port = server.server_address[:2]

        # 空对象 {} 使用默认参数成功
        st_default, _h0, body_default = _raw_http_request(
            host,
            port,
            "POST",
            "/api/draw",
            body=b"{}",
            headers={"Content-Type": "application/json", "Content-Length": "2"},
        )
        assert st_default == 200
        assert body_default["context"]["count"] == 1
        assert body_default["context"]["strategies"] == ["uniform"]

        # Content-Length: 0 空正文 -> 400
        st_empty, _h1, body_empty = _raw_http_request(
            host,
            port,
            "POST",
            "/api/draw",
            body=b"",
            headers={"Content-Type": "application/json", "Content-Length": "0"},
        )
        assert st_empty == 400
        assert body_empty["code"] == "invalid_request"

        # 仅 Transfer-Encoding: chunked -> 411/400
        st_te, _h2, body_te = _raw_http_request(
            host,
            port,
            "POST",
            "/api/draw",
            headers=[("Transfer-Encoding", "chunked")],
        )
        assert st_te in (400, 411)
        assert body_te["code"] in ("invalid_request", "length_required")

        # Transfer-Encoding 与 Content-Length 并存 -> 400
        st_both, _h3, body_both = _raw_http_request(
            host,
            port,
            "POST",
            "/api/draw",
            body=b"{}",
            headers=[("Transfer-Encoding", "chunked"), ("Content-Length", "2")],
        )
        assert st_both == 400
        assert body_both["code"] == "invalid_request"

        # 重复冲突 Content-Length -> 400
        st_dup, _h4, body_dup = _raw_http_request(
            host,
            port,
            "POST",
            "/api/draw",
            body=b"{}",
            headers=[("Content-Length", "2"), ("Content-Length", "4")],
        )
        assert st_dup == 400
        assert body_dup["code"] == "invalid_request"

        # 非标准数字格式 "+2" 与 "1_0" -> 400
        for bad_len in ("+2", "1_0"):
            st_bad, _hb, body_bad = _raw_http_request(
                host,
                port,
                "POST",
                "/api/draw",
                body=b"{}",
                headers=[("Content-Length", bad_len)],
            )
            assert st_bad == 400
            assert body_bad["code"] == "invalid_request"

        # 提前 EOF（声明 20 字节只发 2 字节并关闭写端）-> 400
        eof_req = (
            f"POST /api/draw HTTP/1.1\r\n"
            f"Host: {host}:{port}\r\n"
            "Content-Type: application/json\r\n"
            f"Content-Length: 20\r\n"
            f"Connection: close\r\n\r\n"
            "{}"
        ).encode("ascii")
        raw_eof = _raw_socket_exchange(host, port, eof_req, shutdown_write=True)
        head_eof, _sep, body_eof = raw_eof.partition(b"\r\n\r\n")
        assert b"400" in head_eof.splitlines()[0]
        assert json.loads(body_eof.decode("utf-8"))["code"] == "invalid_request"


def test_post_draw_rejects_deep_json_and_lone_surrogate_with_400() -> None:
    repo = JsonMemberRepository(SAMPLE_ROSTER)
    with _running_server(repo) as (base_url, _server, _thread):
        deep = (b'{"a":' * 3000) + b"1" + (b"}" * 3000)
        st_deep, _h1, body_deep = _request_json(
            base_url,
            "/api/draw",
            method="POST",
            body=deep,
            headers={
                "Content-Type": "application/json",
                "Content-Length": str(len(deep)),
            },
        )
        assert st_deep == 400
        assert body_deep["code"] == "invalid_request"

        surrogate = b'{"target_group": "\\ud800"}'
        st_sur, _h2, body_sur = _request_json(
            base_url,
            "/api/draw",
            method="POST",
            body=surrogate,
            headers={
                "Content-Type": "application/json",
                "Content-Length": str(len(surrogate)),
            },
        )
        assert st_sur == 400
        assert body_sur["code"] == "invalid_request"


def test_security_boundaries_host_origin_and_content_type() -> None:
    repo = JsonMemberRepository(SAMPLE_ROSTER)
    with _running_server(repo) as (_base_url, server, _thread):
        host, port = server.server_address[:2]

        # 非法 Host 头（防 DNS Rebinding）-> 403
        st_host, _h1, body_host = _raw_http_request(
            host,
            port,
            "GET",
            "/api/roster",
            headers=[("Host", "evil.example.com")],
            skip_host=True,
        )
        assert st_host == 403
        assert body_host["code"] == "forbidden"

        # 重复 Host 头 -> 403
        st_dup_host, _h1b, body_dup_host = _raw_http_request(
            host,
            port,
            "GET",
            "/api/roster",
            headers=[("Host", f"{host}:{port}"), ("Host", f"{host}:{port}")],
            skip_host=True,
        )
        assert st_dup_host == 403
        assert body_dup_host["code"] == "forbidden"

        # 跨源 Origin -> 403
        st_origin, _h2, body_origin = _raw_http_request(
            host,
            port,
            "POST",
            "/api/draw",
            body=b"{}",
            headers=[
                ("Content-Type", "application/json"),
                ("Content-Length", "2"),
                ("Origin", "http://evil.example.com"),
            ],
        )
        assert st_origin == 403
        assert body_origin["code"] == "forbidden"

        # 不同回环端口 Origin -> 403
        other_port = port + 1 if port < 65535 else port - 1
        st_other_port, _h2b, body_other_port = _raw_http_request(
            host,
            port,
            "POST",
            "/api/draw",
            body=b"{}",
            headers=[
                ("Content-Type", "application/json"),
                ("Content-Length", "2"),
                ("Origin", f"http://{host}:{other_port}"),
            ],
        )
        assert st_other_port == 403
        assert body_other_port["code"] == "forbidden"

        # 重复 Origin 头 -> 403
        st_dup_origin, _h2c, body_dup_origin = _raw_http_request(
            host,
            port,
            "POST",
            "/api/draw",
            body=b"{}",
            headers=[
                ("Content-Type", "application/json"),
                ("Content-Length", "2"),
                ("Origin", f"http://{host}:{port}"),
                ("Origin", f"http://{host}:{port}"),
            ],
        )
        assert st_dup_origin == 403
        assert body_dup_origin["code"] == "forbidden"

        # 显式端口 :0 不应被误归为默认端口 80（Host 省略端口 + Origin 显式 :0 -> 403）
        st_zero_port, _h2d, body_zero_port = _raw_http_request(
            host,
            port,
            "POST",
            "/api/draw",
            body=b"{}",
            headers=[
                ("Host", host),
                ("Content-Type", "application/json"),
                ("Content-Length", "2"),
                ("Origin", f"http://{host}:0"),
            ],
            skip_host=True,
        )
        assert st_zero_port == 403
        assert body_zero_port["code"] == "forbidden"

        # 同源 Origin -> 200
        st_same, _h3, _body_same = _raw_http_request(
            host,
            port,
            "POST",
            "/api/draw",
            body=b"{}",
            headers=[
                ("Content-Type", "application/json"),
                ("Content-Length", "2"),
                ("Origin", f"http://{host}:{port}"),
            ],
        )
        assert st_same == 200

        # 非 JSON / 缺失 / 重复 Content-Type -> 415
        for bad_ct_headers in (
            [("Content-Type", "text/plain"), ("Content-Length", "2")],
            [("Content-Length", "2")],
            [
                ("Content-Type", "application/json"),
                ("Content-Type", "application/json"),
                ("Content-Length", "2"),
            ],
        ):
            st_ct, _h4, body_ct = _raw_http_request(
                host,
                port,
                "POST",
                "/api/draw",
                body=b"{}",
                headers=bad_ct_headers,
            )
            assert st_ct == 415
            assert body_ct["code"] == "unsupported_media_type"


class _BrokenValueErrorStrategy(WeightStrategy):
    """运行时返回非法负权重以触发引擎 ValueError 的故障策略。"""

    @property
    def name(self) -> str:
        return "broken_strategy"

    def evaluate(self, member: Member, context: RollCallContext) -> WeightContribution:
        return WeightContribution(strategy_name=self.name, factor=-1.0, reason="非法负值")


def test_strategy_runtime_value_error_and_null_member_roster_return_sanitized_500(
    tmp_path: Path,
) -> None:
    repo = JsonMemberRepository(SAMPLE_ROSTER)
    registry = build_default_registry()
    registry.register("broken_strategy", _BrokenValueErrorStrategy, description="测试故障策略")

    with _running_server(repo, registry) as (base_url, _server, _thread):
        status_err, _h1, body_err = _post_json(
            base_url,
            "/api/draw",
            {"strategies": ["broken_strategy"], "count": 1},
        )
        assert status_err == 500
        assert body_err["code"] == "internal_error"
        assert "broken_strategy" not in body_err["error"]

    # 异常名单 {"members": [null]}（触发 json_repo AttributeError）-> 脱敏 500
    null_roster = tmp_path / "private_dir_null" / "null_member.json"
    null_roster.parent.mkdir(parents=True, exist_ok=True)
    null_roster.write_text('{"members": [null]}', encoding="utf-8")
    null_repo = JsonMemberRepository(null_roster)

    with _running_server(null_repo) as (base_url, _server, _thread):
        st_get, _h2, body_get = _request_json(base_url, "/api/roster")
        assert st_get == 500
        assert body_get["code"] == "roster_load_error"
        assert "private_dir_null" not in json.dumps(body_get, ensure_ascii=False)

        st_post, _h3, body_post = _post_json(base_url, "/api/draw", {})
        assert st_post == 500
        assert body_post["code"] == "roster_load_error"
        assert "private_dir_null" not in json.dumps(body_post, ensure_ascii=False)
