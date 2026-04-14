## Установка и запуск

**Требования:** Python >=3.11

### С uv (рекомендуется)

**Требования:** [uv](https://docs.astral.sh/uv/)

```bash
# Установить зависимости
uv sync --extra dev

# Запустить индексирование
uv run build-index

# Запустить тесты
uv run pytest
```

### С pip

```bash
# Создать и активировать виртуальное окружение
python -m venv .venv
source .venv/bin/activate

# Установить зависимости
pip install -e ".[dev]"

# Запустить индексирование
build-index

# Запустить тесты
pytest
```
