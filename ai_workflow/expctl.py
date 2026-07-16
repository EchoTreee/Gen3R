#!/usr/bin/env python3
"""Lightweight experiment workflow helper for Codex + executor agents."""

from __future__ import annotations

import argparse
import datetime as dt
import fnmatch
import json
import re
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
EXP_ROOT = ROOT / "experiments"
TEMPLATE_ROOT = ROOT / "ai_workflow" / "templates"

VALID_EXP_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")
DEFAULT_TAIL_LINES = 200
DEFAULT_DIFF_LIMIT = 120_000
CODE_PATHSPECS = [".", ":(exclude)experiments/**", ":(exclude)ai_workflow/**"]


def die(message: str, code: int = 1) -> None:
    print(f"error: {message}", file=sys.stderr)
    raise SystemExit(code)


def now() -> str:
    return dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat()


def read_text(path: Path, default: str = "") -> str:
    if not path.exists():
        return default
    return path.read_text(encoding="utf-8")


def write_text(path: Path, content: str, overwrite: bool = False) -> None:
    if path.exists() and not overwrite:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def run_git(args: list[str]) -> str:
    proc = subprocess.run(
        ["git", *args],
        cwd=ROOT,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        check=False,
    )
    return proc.stdout


def exp_dir(name: str) -> Path:
    if not VALID_EXP_NAME.match(name):
        die("experiment name must use letters, numbers, dot, underscore, or dash")
    return EXP_ROOT / name


def require_exp(name: str) -> Path:
    exp = exp_dir(name)
    if not exp.exists():
        die(f"experiment does not exist: {exp}")
    return exp


def path_rel(path: Path) -> str:
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def template(name: str) -> str:
    path = TEMPLATE_ROOT / name
    if not path.exists():
        die(f"missing template: {path}")
    return path.read_text(encoding="utf-8")


def load_state(exp: Path) -> dict:
    state_path = exp / "state.json"
    if not state_path.exists():
        return {}
    try:
        return json.loads(state_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        die(f"invalid state file: {state_path}: {exc}")


def save_state(exp: Path, state: dict) -> None:
    state["updated_at"] = now()
    write_text(exp / "state.json", json.dumps(state, indent=2, sort_keys=True) + "\n", overwrite=True)


def cmd_new(args: argparse.Namespace) -> None:
    exp = exp_dir(args.name)
    if exp.exists() and any(exp.iterdir()):
        die(f"experiment already exists and is not empty: {exp}")

    for subdir in ["artifacts", "logs", "metrics"]:
        (exp / subdir).mkdir(parents=True, exist_ok=True)

    created = now()
    state = {
        "name": args.name,
        "status": "created",
        "created_at": created,
        "updated_at": created,
        "decision": None,
        "planner": "codex",
        "executor": "deepseek-claude-code",
        "reviewer": "codex",
    }

    write_text(exp / "idea.md", f"# Idea: {args.name}\n\nDescribe the research idea, baseline, expected metric, and constraints here.\n")
    write_text(exp / "task.md", template("codex_task_template.md").replace("{{EXP_NAME}}", args.name))
    write_text(exp / "ds_report.md", template("ds_report_template.md").replace("{{EXP_NAME}}", args.name))
    write_text(exp / "codex_review.md", "# Codex Review\n\nPending.\n")
    write_text(exp / "next_task.md", "# Next Task\n\nPending Codex review.\n")
    save_state(exp, state)

    print(f"created {path_rel(exp)}")
    print("next: fill idea.md, then ask Codex to replace task.md with an executable task")


def cmd_make_ds_prompt(args: argparse.Namespace) -> None:
    exp = require_exp(args.name)
    task = read_text(exp / "task.md")
    if not task.strip():
        die(f"task.md is empty: {exp / 'task.md'}")

    prompt = template("ds_executor_prompt.md")
    prompt = prompt.replace("{{EXP_NAME}}", args.name)
    prompt = prompt.replace("{{TASK_MD}}", task.rstrip())
    prompt = prompt.replace("{{DS_REPORT_PATH}}", path_rel(exp / "ds_report.md"))
    prompt = prompt.replace("{{LOG_DIR}}", path_rel(exp / "logs"))
    prompt = prompt.replace("{{METRICS_DIR}}", path_rel(exp / "metrics"))
    write_text(exp / "ds_prompt.md", prompt.rstrip() + "\n", overwrite=True)

    state = load_state(exp)
    state["status"] = "dispatched"
    save_state(exp, state)

    print(f"wrote {path_rel(exp / 'ds_prompt.md')}")
    print("next: give ds_prompt.md to DS + Claude Code")


def cmd_collect(args: argparse.Namespace) -> None:
    exp = require_exp(args.name)
    artifacts = exp / "artifacts"
    artifacts.mkdir(parents=True, exist_ok=True)

    write_text(artifacts / "git_status.txt", run_git(["status", "--short"]), overwrite=True)
    write_text(artifacts / "diff.stat", run_git(["diff", "--stat", "--", *CODE_PATHSPECS]), overwrite=True)
    write_text(artifacts / "diff.patch", run_git(["diff", "--", *CODE_PATHSPECS]), overwrite=True)

    all_changed = changed_files(include_workflow=True)
    changed = changed_files(include_workflow=False)
    write_text(artifacts / "all_changed_files.txt", "\n".join(all_changed) + ("\n" if all_changed else ""), overwrite=True)
    write_text(artifacts / "changed_files.txt", "\n".join(changed) + ("\n" if changed else ""), overwrite=True)

    scope = build_scope_check(exp, changed)
    write_text(artifacts / "scope_check.txt", scope, overwrite=True)

    state = load_state(exp)
    state["status"] = "collected"
    state["changed_files"] = changed
    save_state(exp, state)

    print(f"collected artifacts in {path_rel(artifacts)}")
    print(scope.rstrip())


def cmd_make_review_pack(args: argparse.Namespace) -> None:
    exp = require_exp(args.name)
    review_prompt = template("codex_review_prompt.md").replace("{{EXP_NAME}}", args.name)
    parts = [
        review_prompt.rstrip(),
        section("Task", read_text(exp / "task.md", "MISSING task.md")),
        section("DS Report", read_text(exp / "ds_report.md", "MISSING ds_report.md")),
        section("Scope Check", read_text(exp / "artifacts" / "scope_check.txt", "MISSING scope_check.txt")),
        section("Git Diff Stat", read_text(exp / "artifacts" / "diff.stat", "MISSING diff.stat")),
        section("Changed Files", read_text(exp / "artifacts" / "changed_files.txt", "MISSING changed_files.txt")),
        section("Metrics", collect_dir_text(exp / "metrics")),
        section("Log Tails", collect_log_tails(exp / "logs", args.tail_lines)),
        section("Git Diff Patch", limited(read_text(exp / "artifacts" / "diff.patch", "MISSING diff.patch"), args.diff_limit)),
    ]
    write_text(exp / "codex_review_input.md", "\n\n".join(parts).rstrip() + "\n", overwrite=True)

    state = load_state(exp)
    state["status"] = "ready_for_review"
    save_state(exp, state)

    print(f"wrote {path_rel(exp / 'codex_review_input.md')}")
    print("next: ask Codex to review codex_review_input.md and write codex_review.md")


def cmd_status(args: argparse.Namespace) -> None:
    EXP_ROOT.mkdir(parents=True, exist_ok=True)
    exps = sorted(p for p in EXP_ROOT.iterdir() if p.is_dir())
    if not exps:
        print("no experiments")
        return
    for exp in exps:
        state = load_state(exp)
        status = state.get("status", "unknown")
        decision = state.get("decision") or "-"
        updated = state.get("updated_at", "-")
        print(f"{exp.name:32} {status:18} decision={decision:16} updated={updated}")


def changed_files(include_workflow: bool) -> list[str]:
    if include_workflow:
        commands = [
            ["diff", "--name-only"],
            ["diff", "--cached", "--name-only"],
            ["ls-files", "--others", "--exclude-standard"],
        ]
    else:
        commands = [
            ["diff", "--name-only", "--", *CODE_PATHSPECS],
            ["diff", "--cached", "--name-only", "--", *CODE_PATHSPECS],
            ["ls-files", "--others", "--exclude-standard"],
        ]

    seen: set[str] = set()
    ordered: list[str] = []
    for command in commands:
        for line in run_git(command).splitlines():
            item = line.strip()
            if not include_workflow and is_workflow_file(item):
                continue
            if item and item not in seen:
                seen.add(item)
                ordered.append(item)
    return ordered


def is_workflow_file(path: str) -> bool:
    return path.startswith("experiments/") or path.startswith("ai_workflow/")


def parse_file_list(markdown: str, headings: list[str]) -> list[str]:
    capture = False
    values: list[str] = []
    heading_names = [h.lower() for h in headings]
    for raw in markdown.splitlines():
        line = raw.strip()
        if line.startswith("#"):
            normalized = line.lstrip("#").strip().lower().rstrip(":")
            capture = any(name in normalized for name in heading_names)
            continue
        if not capture or not line:
            continue
        if line.startswith(("-", "*")):
            item = line[1:].strip()
        elif re.match(r"^\d+[.)]\s+", line):
            item = re.sub(r"^\d+[.)]\s+", "", line).strip()
        else:
            continue
        item = item.strip("` ")
        if item and not item.lower().startswith(("none", "n/a", "tbd")):
            values.append(item)
    return values


def build_scope_check(exp: Path, changed: list[str]) -> str:
    task = read_text(exp / "task.md")
    allowed = parse_file_list(task, ["allowed files", "allowed paths", "scope"])
    forbidden = parse_file_list(task, ["forbidden files", "forbidden paths", "do not modify"])

    lines = ["# Scope Check", ""]
    lines.append(f"Changed code files: {len(changed)}")
    for item in changed:
        lines.append(f"- {item}")
    lines.append("")

    if allowed:
        outside = [item for item in changed if not matches_any(item, allowed)]
        if outside:
            lines.append("[WARN] Changed files outside allowed scope:")
            lines.extend(f"- {item}" for item in outside)
        else:
            lines.append("[OK] All changed files match the allowed scope.")
    else:
        lines.append("[INFO] No allowed-file list found in task.md.")
    lines.append("")

    if forbidden:
        violations = [item for item in changed if matches_any(item, forbidden)]
        if violations:
            lines.append("[WARN] Changed files match forbidden scope:")
            lines.extend(f"- {item}" for item in violations)
        else:
            lines.append("[OK] No changed files match the forbidden scope.")
    else:
        lines.append("[INFO] No forbidden-file list found in task.md.")
    lines.append("")

    lines.append("[OK] ds_report.md exists." if (exp / "ds_report.md").exists() else "[WARN] Missing ds_report.md.")
    lines.append("[OK] metrics directory has files." if any((exp / "metrics").glob("*")) else "[WARN] metrics directory is empty.")
    lines.append("[OK] logs directory has files." if any((exp / "logs").glob("*")) else "[WARN] logs directory is empty.")
    return "\n".join(lines) + "\n"


def matches_any(path: str, patterns: list[str]) -> bool:
    normalized = path.strip().strip("/")
    for pattern in patterns:
        pat = pattern.strip().strip("/")
        if not pat:
            continue
        if pat.endswith("/"):
            pat = pat[:-1]
        if normalized == pat or normalized.startswith(pat + "/"):
            return True
        if any(ch in pat for ch in "*?[]") and fnmatch.fnmatch(normalized, pat):
            return True
    return False


def section(title: str, content: str) -> str:
    return f"## {title}\n\n{content.rstrip() if content else 'EMPTY'}"


def limited(content: str, limit: int) -> str:
    if len(content) <= limit:
        return content
    omitted = len(content) - limit
    return f"{content[:limit]}\n\n[TRUNCATED: omitted {omitted} characters. Open artifacts/diff.patch for the full diff.]\n"


def collect_dir_text(path: Path) -> str:
    if not path.exists():
        return "MISSING"
    files = sorted(p for p in path.iterdir() if p.is_file())
    if not files:
        return "EMPTY"
    return "\n\n".join(f"### {file.name}\n\n{read_text(file).rstrip()}" for file in files)


def collect_log_tails(path: Path, tail_lines: int) -> str:
    if not path.exists():
        return "MISSING"
    files = sorted(p for p in path.iterdir() if p.is_file())
    if not files:
        return "EMPTY"
    return "\n\n".join(f"### {file.name}\n\n{tail(read_text(file), tail_lines)}" for file in files)


def tail(content: str, lines: int) -> str:
    split = content.splitlines()
    clipped = split[-lines:]
    prefix = f"[Showing last {len(clipped)} of {len(split)} lines]\n" if len(split) > len(clipped) else ""
    return prefix + "\n".join(clipped)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Manage file-based Codex + executor experiments.")
    sub = parser.add_subparsers(dest="command", required=True)

    p_new = sub.add_parser("new", help="create a new experiment directory")
    p_new.add_argument("name")
    p_new.set_defaults(func=cmd_new)

    p_prompt = sub.add_parser("make-ds-prompt", help="generate executor prompt from task.md")
    p_prompt.add_argument("name")
    p_prompt.set_defaults(func=cmd_make_ds_prompt)

    p_collect = sub.add_parser("collect", help="collect git diff, status, and scope checks")
    p_collect.add_argument("name")
    p_collect.set_defaults(func=cmd_collect)

    p_review = sub.add_parser("make-review-pack", help="generate codex_review_input.md")
    p_review.add_argument("name")
    p_review.add_argument("--tail-lines", type=int, default=DEFAULT_TAIL_LINES)
    p_review.add_argument("--diff-limit", type=int, default=DEFAULT_DIFF_LIMIT)
    p_review.set_defaults(func=cmd_make_review_pack)

    p_status = sub.add_parser("status", help="list experiments and states")
    p_status.set_defaults(func=cmd_status)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    args.func(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
