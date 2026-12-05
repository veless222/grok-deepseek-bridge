# Grok → GitHub → DeepSeek bridge

**Grok имеет доступ только к GitHub.** Этот мост позволяет ему запускать DeepSeek-агента
на выбранном проекте: issue с меткой `grok:run` → self-hosted GitHub Actions →
DeepSeek → проверка патча → тесты → ветка и Pull Request.

Главный принцип: **main не меняется напрямую**, секреты не попадают в prompt,
патч ограничен allowlist путей, а тесты проекта должны быть зелёными.

```mermaid
flowchart LR
  G[Grok] -->|issue + grok:run| I[GitHub issue]
  I --> W[Actions workflow]
  W --> R[self-hosted runner]
  R --> A[grok_deepseek_agent.py]
  A --> D[DeepSeek API]
  A --> V[path/patch validation]
  V --> T[project tests]
  T -->|green| P[branch + PR]
  P --> H[human review]
```


📄 [PDF-обзор](docs/bridge-overview.pdf)

## Почему GitHub

У Grok нет SSH/сервера/внутренних API. GitHub issue и Actions — легальная точка входа.
Runner живёт рядом с кодом; DeepSeek вызывается только из runner.

## Быстрый старт

```bash
python -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt
pytest -q
```

Dry-run без реального API:

```bash
python grok_deepseek_agent.py \
  --project demo --task "add a doc" --dry-run \
  --response-file tests/fixtures/response.json
```

С реальным API:

```bash
export DEEPSEEK_API_KEY=...
python grok_deepseek_agent.py --project demo --task "..." --dry-run
```

## Как подключить

1. Скопируйте `examples/issue-template.yml` в `.github/ISSUE_TEMPLATE/`.
2. Скопируйте `examples/workflow.yml` в `.github/workflows/`.
3. Создайте labels `grok:run`.
4. Secrets: `DEEPSEEK_API_KEY`; PAT `GROK_GITHUB_TOKEN` (Pull requests + Issues write),
   потому что org-политика может запрещать `GITHUB_TOKEN` создавать PR.
5. Переменная `GROK_ALLOWED_ACTORS` — логины Grok-бота и владельца.
6. Настройте `config/grok_projects.yaml` под свой проект.

## Безопасность

- Только allowlisted пути и проекты; `.github`, `.env`, secrets, binary, deletions запрещены.
- `git apply --check` + `--recount`; при ошибке — один retry.
- Тестовая команда берётся из конфига, **не** из issue.
- Секреты не выводятся в prompt/логи; контекст редактируется.
- PR обязателен; main не пушится.
- Коммит содержит только пути из патча; лишние изменения откатываются.

## Проверено

- unit-тесты: **9 passed**;
- end-to-end на приватном стенде: issue → DeepSeek → тесты → PR → комментарий;
- dry-run и patch-режимы.

## Ограничения

- DeepSeek предлагает патч, но не заменяет ревью;
- контекст ограничен; задача должна быть локальной;
- один runner — задачи последовательные.

## Лицензия

MIT.
