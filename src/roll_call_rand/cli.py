"""命令行入口与输出格式化。"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path

from roll_call_rand import web
from roll_call_rand.engine import RollCallEngine
from roll_call_rand.exceptions import RollCallError
from roll_call_rand.models import RollCallContext, RollCallResult
from roll_call_rand.storage import JsonMemberRepository
from roll_call_rand.strategies import build_default_registry


def build_parser() -> argparse.ArgumentParser:
    """构建命令行参数解析器。"""
    parser = argparse.ArgumentParser(
        prog="roll-call",
        description="社团新生加权随机点名工具（支持多策略乘法权重组合）",
    )
    parser.add_argument(
        "-r",
        "--roster",
        default="data/sample_roster.json",
        help="成员名单 JSON 文件路径（默认: data/sample_roster.json）",
    )
    parser.add_argument(
        "-n",
        "--count",
        type=int,
        default=1,
        help="本次抽取人数（默认: 1）",
    )
    parser.add_argument(
        "-s",
        "--strategies",
        default="uniform",
        help="启用的权重策略列表，多个策略用英文逗号分隔（默认: uniform）",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="可选随机种子，传入相同整数可复现点名结果",
    )
    parser.add_argument(
        "--at",
        dest="at_time",
        default=None,
        help="指定点名基准时间（ISO 8601 格式，例如 2026-12-17T19:30:00，默认取当前时间）",
    )
    parser.add_argument(
        "-g",
        "--group",
        dest="target_group",
        default=None,
        help="可选目标分组名称（供分组过滤等策略使用）",
    )
    parser.add_argument(
        "--explain",
        action="store_true",
        help="展示每位候选人的最终权重与各策略明细",
    )
    parser.add_argument(
        "--list-strategies",
        action="store_true",
        help="列出当前已注册的所有权重策略并退出",
    )
    parser.add_argument(
        "--serve",
        action="store_true",
        help="启动本地零依赖 Web 点名服务",
    )
    parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="Web 服务监听主机地址（默认: 127.0.0.1）",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8000,
        help="Web 服务监听端口（默认: 8000，范围 0~65535）",
    )
    return parser


def _parse_strategy_names(raw: str) -> list[str]:
    names = [part.strip() for part in raw.split(",") if part.strip()]
    if not names:
        raise ValueError("--strategies 至少需要指定一个策略名称")
    return names


def format_result(result: RollCallResult, *, explain: bool = False) -> str:
    """将点名结果格式化为适合终端阅读的中文文本。"""
    lines: list[str] = [
        f"点名时间: {result.context.now.isoformat(timespec='seconds')}",
        f"本次抽中 {len(result.selected)} 人:",
    ]
    for index, candidate in enumerate(result.selected, start=1):
        member = candidate.member
        group_label = f" [{member.group}]" if member.group else ""
        lines.append(
            f"  {index}. {member.name} ({member.member_id}){group_label}"
            f" — 最终权重: {candidate.final_weight:.4f}"
        )

    if explain:
        lines.append("")
        lines.append("权重评估明细:")
        for candidate in result.candidates:
            member = candidate.member
            parts = [
                f"{item.strategy_name}={item.factor:.3f}"
                + (f"({item.reason})" if item.reason else "")
                for item in candidate.breakdown
            ]
            detail = ", ".join(parts) if parts else "无策略明细"
            lines.append(
                f"  - {member.name} ({member.member_id}): "
                f"final={candidate.final_weight:.4f} <- [{detail}]"
            )

    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI 主函数，返回进程退出码（0 表示成功，1 表示发生业务或参数错误）。"""
    parser = build_parser()
    args = parser.parse_args(argv)
    registry = build_default_registry()

    if args.serve and args.list_strategies:
        print("错误: --serve 与 --list-strategies 不能同时使用", file=sys.stderr)
        return 1

    if args.list_strategies:
        print("当前可用权重策略:")
        for name, desc in registry.list_strategies():
            suffix = f" — {desc}" if desc else ""
            print(f"  * {name}{suffix}")
        return 0

    if args.serve:
        if not 0 <= args.port <= 65535:
            print(f"错误: --port 必须在 0~65535 之间，当前为: {args.port}", file=sys.stderr)
            return 1
        try:
            repo = JsonMemberRepository(Path(args.roster))
            # shortcut: json_repo.py 不在本次改动范围内，兜底其处理 null 成员时的 AttributeError
            try:
                repo.load_members()
            except AttributeError as exc:
                raise ValueError("成员名单格式非法，请检查 JSON 内容") from exc
            web.serve(repo, registry, host=args.host, port=args.port)
        except KeyboardInterrupt:
            return 0
        except (RollCallError, ValueError, OSError) as exc:
            print(f"错误: {exc}", file=sys.stderr)
            return 1
        return 0

    try:
        strategy_names = _parse_strategy_names(args.strategies)
        strategies = registry.create_many(strategy_names)
        now = datetime.fromisoformat(args.at_time) if args.at_time else datetime.now()
        context = RollCallContext(
            now=now,
            count=args.count,
            seed=args.seed,
            target_group=args.target_group,
        )
        repo = JsonMemberRepository(Path(args.roster))
        members = repo.load_members()
        engine = RollCallEngine(strategies=strategies)
        result = engine.draw(members, context)
    except (RollCallError, ValueError) as exc:
        print(f"错误: {exc}", file=sys.stderr)
        return 1

    print(format_result(result, explain=args.explain))
    return 0
