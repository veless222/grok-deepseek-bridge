"""Tests for the Grok → GitHub → DeepSeek bridge (no network, no API key)."""
from __future__ import annotations

import importlib.util
import json
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = ROOT / "grok_deepseek_agent.py"


def load_module():
    spec = importlib.util.spec_from_file_location("grok_deepseek_agent", MODULE_PATH)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


agent = load_module()


def git(repo: Path, *args: str) -> None:
    subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True, text=True)


@pytest.fixture()
def project() -> dict:
    return {
        "name": "demo",
        "paths": ["src", "tests"],
        "test_command": "",
        "max_files": 3,
        "max_patch_bytes": 10_000,
    }


def test_parse_issue_form() -> None:
    body = """### Проект

lang_lab

### Задача

Добавить тест.

### Режим

patch

### Base ref

main

### Критерии приёмки

pytest tests/lang_lab
"""
    parsed = agent.parse_issue_form(body)
    assert parsed["project"] == "lang_lab"
    assert parsed["task"] == "Добавить тест."
    assert parsed["mode"] == "patch"
    assert parsed["base_ref"] == "main"
    assert "pytest" in parsed["acceptance"]


def test_path_allowed(project: dict) -> None:
    assert agent.path_allowed("src/app.py", project["paths"])
    assert agent.path_allowed("tests/test_app.py", project["paths"])
    assert not agent.path_allowed(".github/workflows/x.yml", project["paths"])
    assert not agent.path_allowed(".env", project["paths"])
    assert not agent.path_allowed("src/../.env", project["paths"])
    assert not agent.path_allowed("/etc/passwd", project["paths"])


def test_parse_model_response_fenced() -> None:
    content = '```json\n{"summary": "ok", "patch": "diff --git a/src/a.py b/src/a.py", "tests": "pytest"}\n```'
    data = agent.parse_model_response(content)
    assert data["summary"] == "ok"
    assert data["patch"].startswith("diff --git")


def test_validate_patch_rejects_forbidden(tmp_path: Path, project: dict) -> None:
    bad = """diff --git a/.github/workflows/ci.yml b/.github/workflows/ci.yml
--- a/.github/workflows/ci.yml
+++ b/.github/workflows/ci.yml
@@ -1 +1 @@
-a
+b
"""
    with pytest.raises(agent.AgentError, match="outside project allowlist"):
        agent.validate_patch(bad, project)


def test_validate_patch_rejects_delete(tmp_path: Path, project: dict) -> None:
    bad = """diff --git a/src/a.py b/src/a.py
deleted file mode 100644
--- a/src/a.py
+++ /dev/null
@@ -1 +0,0 @@
-x
"""
    with pytest.raises(agent.AgentError, match="deletions"):
        agent.validate_patch(bad, project)


def test_validate_patch_applies(tmp_path: Path, project: dict) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    git(repo, "init", "-q")
    git(repo, "config", "user.email", "test@example.com")
    git(repo, "config", "user.name", "Test")
    (repo / "src").mkdir()
    (repo / "src" / "a.py").write_text("old\n", encoding="utf-8")
    git(repo, "add", ".")
    git(repo, "commit", "-qm", "init")
    patch = """diff --git a/src/a.py b/src/a.py
--- a/src/a.py
+++ b/src/a.py
@@ -1 +1 @@
-old
+new
"""
    paths = agent.validate_patch(patch, project, repo=repo)
    assert paths == ["src/a.py"]


def test_build_context_redacts_secret(tmp_path: Path, project: dict) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    git(repo, "init", "-q")
    git(repo, "config", "user.email", "test@example.com")
    git(repo, "config", "user.name", "Test")
    (repo / "src").mkdir()
    (repo / "src" / "a.py").write_text('TOKEN = "sk-abcdefghijklmnop"\n', encoding="utf-8")
    (repo / "README.md").write_text("demo\n", encoding="utf-8")
    git(repo, "add", ".")
    git(repo, "commit", "-qm", "init")
    context = agent.build_context(repo, project)
    assert "src/a.py" in context
    assert "sk-abcdefghijklmnop" not in context
    assert "[REDACTED" in context


def test_actor_allowlist(monkeypatch: pytest.MonkeyPatch) -> None:
    config = {"allowed_actors": ["owner"]}
    monkeypatch.setenv("GROK_ALLOWED_ACTORS", "grok-bot,owner")
    assert agent.actor_is_allowed("grok-bot", "", config)
    assert agent.actor_is_allowed("someone", "owner", config)
    assert not agent.actor_is_allowed("stranger", "stranger", config)


def test_dry_run_with_response_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    git(repo, "init", "-q")
    git(repo, "config", "user.email", "test@example.com")
    git(repo, "config", "user.name", "Test")
    (repo / "src").mkdir()
    (repo / "src" / "a.py").write_text("old\n", encoding="utf-8")
    git(repo, "add", ".")
    git(repo, "commit", "-qm", "init")
    cfg = tmp_path / "projects.yaml"
    cfg.write_text(
        """version: 1
default_model: deepseek-chat
allowed_actors: [tester]
projects:
  demo:
    paths: [src]
    test_command: ""
    max_files: 3
    max_patch_bytes: 10000
""",
        encoding="utf-8",
    )
    response = tmp_path / "response.json"
    response.write_text(
        json.dumps(
            {
                "summary": "update value",
                "patch": """diff --git a/src/a.py b/src/a.py
--- a/src/a.py
+++ b/src/a.py
@@ -1 +1 @@
-old
+new
""",
                "tests": "none",
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.chdir(repo)
    monkeypatch.setenv("GROK_ALLOWED_ACTORS", "tester")
    rc = agent.main(
        [
            "--project", "demo",
            "--task", "change old to new",
            "--dry-run",
            "--config", str(cfg),
            "--response-file", str(response),
            "--actor", "tester",
        ]
    )
    out = capsys.readouterr().out
    assert rc == 0
    payload = json.loads(out)
    assert payload["ok"] is True
    assert payload["files"] == ["src/a.py"]
