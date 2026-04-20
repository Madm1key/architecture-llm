# Chronicles of Terranova RAG Bot

RAG-бот для ответов на вопросы по вселенной Chronicles of Terranova.
Использует ChromaDB + `all-MiniLM-L6-v2` для retrieval и Ollama `qwen3.5:2b` для генерации.

## Требования

- Python >= 3.11
- [uv](https://docs.astral.sh/uv/)
- Ollama с моделью `qwen3.5:2b` — локально или через Docker (см. ниже)

---

## Запуск Ollama

### Через Docker Compose (рекомендуется)

```bash
docker compose up -d
```

Контейнер `ollama-init` автоматически скачает модель `qwen3.5:2b` после того, как Ollama станет healthy.
API будет доступно на `http://localhost:11434`.

Остановка:

```bash
docker compose down
```

---

## Установка и запуск

### С uv (рекомендуется)

```bash
uv sync --extra dev   # установить зависимости
uv run build-index    # построить векторный индекс из knowledge_base/
uv run pytest         # запустить интеграционные тесты
uv run run-bot        # запустить консольный REPL
uv run run-demo       # запустить 10 демо-диалогов (5 успешных + 5 «I don't know»)
```

### С pip

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
build-index    # построить векторный индекс из knowledge_base/
pytest         # запустить интеграционные тесты
run-bot        # запустить консольный REPL
run-demo       # запустить 10 демо-диалогов (5 успешных + 5 «I don't know»)
```
