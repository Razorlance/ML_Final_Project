# Досказать правило: Подземелье Лунного Колокола

Сервис анализирует вопрос по тексту правил настольной игры и возвращает однозначный ответ (`answered`), пробел (`gap`) или две трактовки (`ambiguous`). Qwen3.5‑9B работает локально через `llama-server`. Результаты оценки и выпусков: [паспорт проекта](project_passport.md), [отчёт о проверках](artifacts/local-verification.md).

## Установка и запуск

Проверенная конфигурация: macOS с Apple Silicon, Homebrew и Docker через Colima. Веса занимают 5,7 ГБ. Для демо не нужны серверы MLflow и Airflow или ключ API. После клонирования все команды выполняются из корня проекта.

### 1. Установка зависимостей

```sh
git clone https://github.com/Razorlance/ML_Final_Project.git
cd ML_Final_Project
brew install python@3.11 llama.cpp
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements-dev.txt -r requirements-mlflow.txt
mkdir -p models .runtime
```

### 2. Запуск модели

```sh
curl -fL -o models/Qwen3.5-9B-Q4_K_M.gguf https://huggingface.co/unsloth/Qwen3.5-9B-GGUF/resolve/3885219b6810b007914f3a7950a8d1b469d598a5/Qwen3.5-9B-Q4_K_M.gguf

llama-server -m models/Qwen3.5-9B-Q4_K_M.gguf --alias qwen35-9b-think \
  --host 127.0.0.1 --port 8083 -ngl 99 -t 6 -c 8192 -np 1 --no-ui \
  --reasoning on --reasoning-format deepseek --reasoning-budget 1500
```

Модель остаётся запущенной в первом терминале. Источник и SHA-256 весов указаны в [`modelspec-qwen35.json`](modelspec-qwen35.json).

### 3. Подготовка манифеста

Во втором терминале создаётся манифест `preview-p7` для демо без регистрации выпуска.

```sh
export MODEL_BASE_URL=http://127.0.0.1:8083
.venv/bin/python -m pipeline prepare --work-dir .runtime/demo --release-version preview-p7 \
  --prompt p7 --model-id qwen35-9b-think --weights models/Qwen3.5-9B-Q4_K_M.gguf \
  --runtime "$(llama-server --version 2>&1)" \
  --model-metadata modelspec-qwen35.json --max-tokens 2200 --threads 6

.venv/bin/python -c 'import json; from pathlib import Path; print(json.dumps(json.loads(Path(".runtime/demo/snapshot.json").read_text())["identity"]["manifest"]))' > .runtime/demo/manifest.json
```

### 4. Сборка и запуск Docker

`Dockerfile` собирает образ FastAPI. Модель остаётся на хосте, манифест подключается только для чтения. Если Docker ещё не настроен, для Colima достаточно:

```sh
brew install docker colima
colima start --vm-type vz --cpu 2 --memory 3
```

Сборка и запуск:

```sh
docker build -t "lunar-bell:$(git rev-parse --short HEAD)" .
docker run --rm --add-host host.lima.internal:host-gateway -p 127.0.0.1:8000:8000 \
  -e MODEL_BASE_URL=http://host.lima.internal:8083 \
  -e RELEASE_MANIFEST=/release/manifest.json \
  -v "$PWD/.runtime/demo/manifest.json:/release/manifest.json:ro" \
  "lunar-bell:$(git rev-parse --short HEAD)"
```

Для Docker Desktop адрес модели: `http://host.docker.internal:8083`, без `--add-host`. Без Docker вместо команд выше:

```sh
MODEL_BASE_URL=http://127.0.0.1:8083 RELEASE_MANIFEST=.runtime/demo/manifest.json \
  .venv/bin/uvicorn app.main:create_app \
  --factory --host 127.0.0.1 --port 8000 --no-access-log
```

### 5. Проверка API

В отдельном терминале:

```sh
curl -fsS http://127.0.0.1:8000/health
curl -fsS -H 'Content-Type: application/json' \
  --data-binary @rules/demo-help-after.json http://127.0.0.1:8000/ask
```

Ожидаемые результаты: `ready` и `answered` с ответом `+2`. Если `/health` возвращает `503`, сначала проверяется доступность модели на порту `8083` и правильность `MODEL_BASE_URL` для выбранного способа запуска.

[Swagger UI](http://127.0.0.1:8000/docs) → `POST /ask` → **Try it out** → JSON из таблицы в **Request body** → **Execute**. Время ответа на проверенной машине: около 35–40 секунд.

| Запрос | Ожидаемый результат |
| --- | --- |
| [Один союзник и бросок 10](rules/demo-assisted-seal.json) | `answered`: итог 12, печать открывается |
| [Два союзника до правки](rules/demo-help-before.json) | `gap`: не сказано, складываются ли бонусы |
| [Тот же вопрос после правки](rules/demo-help-after.json) | `answered`: применяется только `+2` |
| [Носитель Колокола на мосту](rules/demo-bridge.json) | `ambiguous`: два исхода в зависимости от того, считается ли перенос перемещением |

В запросах про двух союзников меняется только § 3. Готовность API: [`/health`](http://127.0.0.1:8000/health). Активная версия: [`/version`](http://127.0.0.1:8000/version).

## Проверки и выпуск

Тесты и повторная оценка сохранённых ответов работают без запуска модели:

```sh
.venv/bin/python -m pytest -q
.venv/bin/python -m pipeline validate --eval eval/final-v1.jsonl \
  --predictions artifacts/selected-evaluation.json
```

Эти команды и сборку Docker выполняет [GitHub Actions](https://github.com/Razorlance/ML_Final_Project/actions/runs/50688331381). Повторная оценка сохранённых ответов не публикует выпуск.

Для выпуска нужна запущенная модель. MLflow запускается в отдельном терминале:

```sh
.venv/bin/mlflow server --host 127.0.0.1 --port 5050 --workers 1 \
  --backend-store-uri sqlite:///.runtime/mlflow.db --artifacts-destination .runtime/mlartifacts
```

Airflow устанавливается в отдельное окружение:

```sh
python3.11 -m venv .venv-airflow
.venv-airflow/bin/python -m pip install -r dags/requirements.txt
export AIRFLOW_HOME="$PWD/.runtime/airflow"
export AIRFLOW__CORE__DAGS_FOLDER="$PWD/dags"
export AIRFLOW__CORE__LOAD_EXAMPLES=False
export PIPELINE_PYTHON="$PWD/.venv/bin/python"
export PIPELINE_ARTIFACT_DIR="$PWD/.runtime/pipeline"
.venv-airflow/bin/airflow db migrate
```

[Команды запуска DAG для `r1` и `r2`](artifacts/local-verification.md#выпуск-из-чистого-клона) выполняются в том же терминале. Публикация требует чистого рабочего дерева Git. При изменении хеша предсказаний нужна новая [смысловая оценка](eval/rubric.md). Манифесты сохраняются в `.runtime/pipeline/releases/`.

## Запуск выпуска и откат

После публикации `r2` контейнер запускается по шагу 4 с файлом `.runtime/pipeline/releases/r2/manifest.json` вместо `.runtime/demo/manifest.json`. `/version` показывает `r2`. Для отката контейнер останавливается и запускается с манифестом `r1` на том же образе. После отката `/version` показывает `r1`, а проверки из шага 5 дают те же результаты.
