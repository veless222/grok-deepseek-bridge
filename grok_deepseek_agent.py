#!/usr/bin/env python3
"""Grok → GitHub → DeepSeek project agent.

Grok (GitHub-only access) opens an issue with the ``grok:run`` label (or calls
``workflow_dispatch``). The self-hosted GitHub runner calls this script, which:

1. validates the allowlisted project and allowed paths;
2. builds a bounded, redacted repository context;
3. asks DeepSeek for a JSON response containing a unified diff;
4. validates the diff (no secrets/CI/binary/out-of-scope paths);
5. applies it, runs the project's trusted test command;
6. creates a branch + pull request and comments on the issue.

The script never touches ``main`` directly and never executes commands from the
issue body. Test commands come only from ``config/grok_projects.yaml``.
"""
from __future__ import annotations

import argparse
import fnmatch
import json
import os
import re
import shlex
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
DEFAULT_CONFIG = ROOT / "config" / "grok_projects.yaml"
FORBIDDEN_PREFIXES = (
    ".github/",
    ".git/",
    ".env",
    "secrets",
    "data/agent_runs/",
    "logs/",
    "node_modules/",
    ".venv/",
    "site-packages/",
)
FORBIDDEN_SUFFIXES = (".pem", ".key", ".p12", ".pfx", ".crt", ".sqlite", ".db")
MAX_CONTEXT_CHARS = 60_000
MAX_FILE_EXCERPT = 8_000
MAX_FILES_IN_CONTEXT = 12


class AgentError(RuntimeError):
    """A safe, user-facing failure."""


def _run(cmd: list[str], *, cwd: Path, input_text: str | None = None, timeout: int = 120) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        cmd,
        cwd=str(cwd),
        input=input_text,
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )


def git(repo: Path, *args: str, input_text: str | None = None, check: bool = True) -> str:
    proc = _run(["git", *args], cwd=repo, input_text=input_text)
    if check and proc.returncode != 0:
        raise AgentError(f"git {' '.join(args)}: {proc.stderr.strip()[-1000:]}")
    return proc.stdout


def load_config(path: Path) -> dict[str, Any]:
    try:
        import yaml
    except ImportError as exc:  # pragma: no cover - runner installs pyyaml
        raise AgentError("pyyaml is required") from exc
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not data.get("projects"):
        raise AgentError(f"invalid project config: {path}")
    return data


def select_project(config: dict[str, Any], name: str) -> dict[str, Any]:
    projects = config.get("projects") or {}
    if name not in projects:
        raise AgentError(f"unknown project '{name}'; allowed: {', '.join(sorted(projects))}")
    project = dict(projects[name])
    project["name"] = name
    if not project.get("paths"):
        raise AgentError(f"project '{name}' has no allowed paths")
    return project


def normalize_rel(path: str) -> str:
    rel = path.replace("\\", "/").strip()
    while rel.startswith("./"):
        rel = rel[2:]
    rel = rel.lstrip("/")
    if not rel or rel == ".":
        raise AgentError("empty path")
    if ".." in Path(rel).parts:
        raise AgentError(f"path traversal is not allowed: {path}")
    return rel


def is_forbidden(rel: str) -> bool:
    if any(rel == p.rstrip("/") or rel.startswith(p) for p in FORBIDDEN_PREFIXES):
        return True
    if rel.endswith(FORBIDDEN_SUFFIXES):
        return True
    return any(seg in {"..", ".git", "node_modules", ".venv"} for seg in Path(rel).parts)


def path_allowed(rel: str, allowed_patterns: list[str]) -> bool:
    raw = (rel or "").replace("\\", "/").strip()
    if raw.startswith(("/", "~")) or re.match(r"^[A-Za-z]:/", raw):
        return False
    try:
        rel = normalize_rel(rel)
    except AgentError:
        return False
    if is_forbidden(rel):
        return False
    for raw in allowed_patterns:
        pattern = raw.replace("\\", "/").strip().strip("/")
        if not pattern:
            continue
        if any(ch in pattern for ch in "*?[]"):
            if fnmatch.fnmatch(rel, pattern) or fnmatch.fnmatch(rel, pattern + "/*"):
                return True
        else:
            if rel == pattern or rel.startswith(pattern + "/") or rel.startswith(pattern):
                return True
    return False


def patch_paths(patch: str) -> list[str]:
    paths: list[str] = []
    for match in re.finditer(r"^diff --git a/(\S+) b/(\S+)$", patch, re.MULTILINE):
        for raw in (match.group(1), match.group(2)):
            if raw != "/dev/null":
                paths.append(normalize_rel(raw))
    return sorted(set(paths))


def validate_patch(patch: str, project: dict[str, Any], *, repo: Path | None = None) -> list[str]:
    if not patch.strip():
        raise AgentError("model returned an empty patch")
    raw = patch.encode("utf-8")
    max_bytes = int(project.get("max_patch_bytes", 300_000))
    if len(raw) > max_bytes:
        raise AgentError(f"patch is too large: {len(raw)} > {max_bytes} bytes")
    if "GIT binary patch" in patch or "Binary files" in patch:
        raise AgentError("binary patches are not allowed")
    if "deleted file mode" in patch:
        raise AgentError("file deletions are not allowed")
    paths = patch_paths(patch)
    if not paths:
        raise AgentError("patch contains no file diffs")
    max_files = int(project.get("max_files", 10))
    if len(paths) > max_files:
        raise AgentError(f"patch touches too many files: {len(paths)} > {max_files}")
    for rel in paths:
        if not path_allowed(rel, project["paths"]):
            raise AgentError(f"path is outside project allowlist: {rel}")
    if repo is not None:
        proc = _run(["git", "apply", "--recount", "--check", "--whitespace=nowarn", "-"], cwd=repo, input_text=patch)
        if proc.returncode != 0:
            raise AgentError(f"patch does not apply: {proc.stderr.strip()[-1200:]}")
    return paths


def redact(text: str) -> str:
    text = re.sub(r"sk-[A-Za-z0-9_-]{10,}", "[REDACTED_DEEPSEEK_KEY]", text)
    text = re.sub(r"gh[pousr]_[A-Za-z0-9_]{10,}", "[REDACTED_GITHUB_TOKEN]", text)
    text = re.sub(r"(?i)(api[_-]?key|secret|token)\s*[:=]\s*\S+", r"\1=[REDACTED]", text)
    return text


def parse_issue_form(body: str) -> dict[str, str]:
    body = re.sub(r"<!--.*?-->", "", body or "", flags=re.DOTALL)
    sections: dict[str, str] = {}
    current: str | None = None
    buf: list[str] = []
    heading = re.compile(r"^###\s+(.+?)\s*$")
    for line in body.splitlines():
        m = heading.match(line)
        if m:
            if current is not None:
                sections[current] = "\n".join(buf).strip()
            current = m.group(1).strip().lower()
            buf = []
        elif current is not None:
            buf.append(line)
    if current is not None:
        sections[current] = "\n".join(buf).strip()
    result: dict[str, str] = {}
    for key, value in sections.items():
        value = value.strip()
        if key in {"проект", "project"}:
            result["project"] = value
        elif key in {"задача", "task"}:
            result["task"] = value
        elif key in {"режим", "mode"}:
            result["mode"] = value
        elif key in {"base ref", "base_ref", "базовая ветка"}:
            result["base_ref"] = value
        elif key in {"критерии приёмки", "acceptance", "acceptance criteria"}:
            result["acceptance"] = value
        elif key in {"ограничения", "constraints"}:
            result["constraints"] = value
    return result


def _list_files(repo: Path, project: dict[str, Any], limit: int = 500) -> list[str]:
    out = git(repo, "ls-files")
    files = [line for line in out.splitlines() if line.strip()]
    allowed = [f for f in files if path_allowed(f, project["paths"])]
    allowed.sort()
    return allowed[:limit]


def build_context(repo: Path, project: dict[str, Any], max_chars: int = MAX_CONTEXT_CHARS) -> str:
    files = _list_files(repo, project)
    tree = "\n".join(files[:200])
    parts = [
        f"PROJECT: {project['name']} — {project.get('description', '')}",
        "ALLOWED PATHS:\n" + "\n".join(f"- {p}" for p in project["paths"]),
        "PROJECT TREE (first 200 allowed files):\n" + tree,
        "RECENT COMMITS:\n" + git(repo, "log", "-5", "--oneline", check=False),
    ]
    chosen: list[str] = []
    for rel in files:
        low = rel.lower()
        if low.startswith(("docs/", "readme", "integrations/")) or "/test" in low or low.endswith("readme.md"):
            chosen.append(rel)
    chosen = chosen[:MAX_FILES_IN_CONTEXT]
    for rel in files:
        if len(chosen) >= MAX_FILES_IN_CONTEXT:
            break
        if rel not in chosen and not rel.endswith((".png", ".jpg", ".webp", ".zip", ".pdf")):
            chosen.append(rel)
    for rel in chosen:
        path = repo / rel
        if not path.is_file() or path.is_symlink():
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        text = redact(text)
        parts.append(f"\n--- FILE: {rel} ---\n{text[:MAX_FILE_EXCERPT]}")
    result = "\n".join(parts)
    return result[:max_chars]


def build_messages(project: dict[str, Any], task: str, context: str, acceptance: str = "") -> list[dict[str, str]]:
    system = (
        "Ты — DeepSeek-инженер проекта Nordicore. Верни ТОЛЬКО валидный JSON без markdown:\n"
        '{"summary": "краткое описание", "patch": "unified diff", "tests": "какие тесты запускались"}\n'
        "Правила: патч в формате git diff (diff --git a/... b/...); только пути из ALLOWED PATHS; "
        "не трогай .github, .env, secrets, binary, удаления файлов; не добавляй секреты; "
        "не меняй больше max_files файлов; патч должен применяться к текущему HEAD. "
        "Если задачу нельзя выполнить безопасно — верни patch пустой строкой и объясни в summary."
    )
    user = (
        f"ЗАДАЧА:\n{task}\n\n"
        f"КРИТЕРИИ ПРИЁМКИ:\n{acceptance or 'не заданы'}\n\n"
        f"КОНТЕКСТ РЕПОЗИТОРИЯ:\n{context}"
    )
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def call_deepseek(messages: list[dict[str, str]], *, model: str, api_key: str, base_url: str) -> str:
    try:
        from openai import OpenAI
    except ImportError as exc:  # pragma: no cover
        raise AgentError("openai package is required (pip install openai)") from exc
    if not api_key:
        raise AgentError("DEEPSEEK_API_KEY is not set")
    client = OpenAI(api_key=api_key, base_url=base_url, timeout=120.0)
    kwargs: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": 0.1,
        "max_tokens": 8000,
    }
    try:
        resp = client.chat.completions.create(response_format={"type": "json_object"}, **kwargs)
    except Exception:
        resp = client.chat.completions.create(**kwargs)
    content = resp.choices[0].message.content or ""
    return content


def parse_model_response(content: str) -> dict[str, Any]:
    text = content.strip()
    if text.startswith("```"):
        text = re.sub(r"^```[a-zA-Z]*\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        start, end = text.find("{"), text.rfind("}")
        if start < 0 or end <= start:
            raise AgentError("DeepSeek response is not JSON") from exc
        data = json.loads(text[start : end + 1])
    if not isinstance(data, dict):
        raise AgentError("DeepSeek response must be a JSON object")
    patch = data.get("patch")
    if not isinstance(patch, str):
        raise AgentError("DeepSeek response has no string 'patch'")
    return {"summary": str(data.get("summary", "")), "patch": patch, "tests": str(data.get("tests", ""))}


def repo_is_clean(repo: Path) -> bool:
    return not git(repo, "status", "--porcelain").strip()


def changed_paths(repo: Path) -> list[str]:
    out = git(repo, "status", "--porcelain=v1", "-z")
    paths: list[str] = []
    for entry in out.split("\0"):
        if len(entry) < 4:
            continue
        raw = entry[3:]
        if " -> " in raw:
            raw = raw.split(" -> ", 1)[1]
        paths.append(raw)
    return sorted(set(paths))


def apply_and_test(repo: Path, patch: str, project: dict[str, Any], *, timeout: int = 900) -> tuple[bool, str]:
    expected = set(patch_paths(patch))
    proc = _run(["git", "apply", "--recount", "--check", "--whitespace=nowarn", "-"], cwd=repo, input_text=patch)
    if proc.returncode != 0:
        return False, f"patch check failed: {proc.stderr.strip()[-1200:]}"
    proc = _run(["git", "apply", "--recount", "--whitespace=nowarn", "-"], cwd=repo, input_text=patch)
    if proc.returncode != 0:
        return False, f"patch apply failed: {proc.stderr.strip()[-1200:]}"
    changed = changed_paths(repo)
    for rel in changed:
        if not path_allowed(rel, project["paths"]):
            _rollback(repo)
            return False, f"patch produced out-of-scope path: {rel}"
    unexpected = set(changed) - expected
    if unexpected:
        _rollback(repo)
        return False, f"tests/worktree produced unexpected changes: {sorted(unexpected)}"
    test_cmd = (project.get("test_command") or "").strip()
    if not test_cmd:
        return True, "no test command configured"
    try:
        proc = subprocess.run(
            test_cmd,
            shell=True,
            cwd=str(repo),
            capture_output=True,
            text=True,
            timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        _rollback(repo)
        return False, f"tests timed out after {timeout}s"
    if proc.returncode != 0:
        _rollback(repo)
        return False, f"tests failed (rc={proc.returncode}): {(proc.stdout + proc.stderr).strip()[-2000:]}"
    return True, "tests passed"


def _rollback(repo: Path) -> None:
    _run(["git", "reset", "--hard", "HEAD"], cwd=repo)
    _run(["git", "clean", "-fdq"], cwd=repo)


def branch_name(issue: str | None, project: str) -> str:
    stamp = time.strftime("%Y%m%d-%H%M%S")
    suffix = f"issue-{issue}-{stamp}" if issue and issue.isdigit() else stamp
    return f"grok/{suffix}-{project}"[:70]


def commit_and_push(repo: Path, branch: str, title: str, paths: list[str]) -> None:
    git(repo, "checkout", "-b", branch)
    git(repo, "add", "--", *paths)
    git(repo, "commit", "-m", title)
    proc = _run(["git", "push", "-u", "origin", branch], cwd=repo)
    if proc.returncode != 0:
        raise AgentError(f"git push failed: {proc.stderr.strip()[-1000:]}")


def github_request(method: str, path: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
    token = os.getenv("GROK_GITHUB_TOKEN") or os.getenv("GITHUB_TOKEN") or os.getenv("GH_TOKEN")
    repo = os.getenv("GITHUB_REPOSITORY", "")
    if not token or not repo:
        raise AgentError("GITHUB_TOKEN/GITHUB_REPOSITORY is required for PR/comment")
    url = f"https://api.github.com/repos/{repo}{path}"
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(
        url,
        data=data,
        method=method,
        headers={
            "Authorization": f"Bearer {token}",
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
            "Content-Type": "application/json",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            return json.loads(resp.read().decode())
    except urllib.error.HTTPError as exc:
        raise AgentError(f"GitHub API {method} {path}: {exc.code} {exc.read().decode()[:500]}") from exc


def create_pr(title: str, body: str, head: str, base: str) -> str:
    data = github_request("POST", "/pulls", {"title": title, "body": body, "head": head, "base": base})
    return str(data.get("html_url", ""))


def comment_issue(issue: str, body: str) -> None:
    if issue and issue.isdigit():
        github_request("POST", f"/issues/{issue}/comments", {"body": body})


def resolve_task(args: argparse.Namespace) -> tuple[dict[str, str], str, str, str]:
    parsed: dict[str, str] = {}
    if args.issue_body_file:
        body = Path(args.issue_body_file).read_text(encoding="utf-8")
        parsed = parse_issue_form(body)
    project = args.project or parsed.get("project", "")
    task = args.task or parsed.get("task", "")
    if not task and args.issue_body_file:
        task = parsed.get("task", "")
    acceptance = args.acceptance or parsed.get("acceptance", "")
    return parsed, project, task, acceptance


def actor_is_allowed(actor: str, issue_author: str, config: dict[str, Any]) -> bool:
    env_allow = [x.strip() for x in os.getenv("GROK_ALLOWED_ACTORS", "").split(",") if x.strip()]
    allow = set(env_allow or (config.get("allowed_actors") or []))
    if not allow:
        return False
    return actor in allow or (issue_author and issue_author in allow)


def run(args: argparse.Namespace) -> dict[str, Any]:
    config = load_config(Path(args.config))
    parsed, project_name, task, acceptance = resolve_task(args)
    if not project_name:
        raise AgentError("project is required (issue form field or --project)")
    if not task.strip():
        raise AgentError("task is required")
    if not actor_is_allowed(args.actor, args.issue_author, config):
        raise AgentError(f"actor '{args.actor}' / author '{args.issue_author}' is not allowlisted")
    project = select_project(config, project_name)
    repo = Path(git(Path.cwd(), "rev-parse", "--show-toplevel").strip())
    if not repo_is_clean(repo):
        raise AgentError("repository is dirty; commit/stash changes before running the agent")
    if not args.dry_run and not (os.getenv("DEEPSEEK_API_KEY") or "").strip() and not args.response_file:
        raise AgentError("DEEPSEEK_API_KEY is not set")
    context = build_context(repo, project)
    messages = build_messages(project, task, context, acceptance)
    data = None
    paths: list[str] = []
    attempts = 1 if args.response_file else 2
    for attempt in range(attempts):
        if args.response_file:
            content = Path(args.response_file).read_text(encoding="utf-8")
        else:
            content = call_deepseek(
                messages,
                model=args.model or config.get("default_model", "deepseek-chat"),
                api_key=os.getenv("DEEPSEEK_API_KEY", ""),
                base_url=os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com/v1"),
            )
        data = parse_model_response(content)
        try:
            paths = validate_patch(data["patch"], project, repo=repo)
            break
        except AgentError as exc:
            if attempt + 1 >= attempts:
                raise
            messages = messages + [
                {"role": "assistant", "content": content[:4000]},
                {
                    "role": "user",
                    "content": f"Патч отклонён валидатором: {exc}. Верни ИСПРАВЛЕННЫЙ JSON с корректным unified diff, строго по ALLOWED PATHS и без лишних строк.",
                },
            ]
    summary = data["summary"].strip() or "(без summary)"
    report = {
        "ok": True,
        "project": project_name,
        "files": paths,
        "summary": summary,
        "tests": data["tests"],
        "dry_run": bool(args.dry_run),
    }
    if args.dry_run:
        report["patch"] = data["patch"]
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return report
    branch = branch_name(args.issue, project_name)
    title = args.title or f"grok(deepseek): {summary[:120]}"
    try:
        commit_and_push_checked(repo, branch, title, data["patch"], project)
        run_ok, detail = True, "committed after patch validation"
        report["branch"] = branch
        pr_url = ""
        if os.getenv("GITHUB_TOKEN") and os.getenv("GITHUB_REPOSITORY"):
            pr_body = (
                f"## Grok → DeepSeek\n\n{summary}\n\n"
                f"**Project:** `{project_name}`\n\n"
                f"**Tests:** {data['tests'] or 'project test command'}"
            )
            if args.issue:
                pr_body += f"\n\nCloses #{args.issue}"
            pr_url = create_pr(title, pr_body, branch, args.base_ref)
            report["pr_url"] = pr_url
            comment_issue(args.issue, f"DeepSeek подготовил PR: {pr_url}\n\n{summary}")
        report["detail"] = detail
    except Exception:
        raise
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return report


def commit_and_push_checked(repo: Path, branch: str, title: str, patch: str, project: dict[str, Any]) -> None:
    ok, detail = apply_and_test(repo, patch, project)
    if not ok:
        _rollback(repo)
        raise AgentError(detail)
    commit_and_push(repo, branch, title, patch_paths(patch))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Grok → DeepSeek GitHub project agent")
    ap.add_argument("--project", default="")
    ap.add_argument("--task", default="")
    ap.add_argument("--task-file", default="")
    ap.add_argument("--issue-body-file", default="")
    ap.add_argument("--acceptance", default="")
    ap.add_argument("--issue", default="")
    ap.add_argument("--actor", default=os.getenv("GITHUB_ACTOR", ""))
    ap.add_argument("--issue-author", default="")
    ap.add_argument("--base-ref", default="main")
    ap.add_argument("--mode", default="patch", choices=["patch", "dry_run"])
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--config", default=str(DEFAULT_CONFIG))
    ap.add_argument("--model", default="")
    ap.add_argument("--response-file", default="")
    ap.add_argument("--title", default="")
    args = ap.parse_args(argv)
    if args.mode == "dry_run":
        args.dry_run = True
    if args.task_file:
        args.task = Path(args.task_file).read_text(encoding="utf-8")
    try:
        run(args)
        return 0
    except AgentError as exc:
        print(json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False), file=sys.stderr)
        return 2
    except Exception as exc:  # pragma: no cover - unexpected
        print(json.dumps({"ok": False, "error": f"{type(exc).__name__}: {exc}"}, ensure_ascii=False), file=sys.stderr)
        return 3


if __name__ == "__main__":
    raise SystemExit(main())
