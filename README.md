# Досказать правило: Подземелье Лунного Колокола

Помощник для автора настольной ролевой игры. На входе вопрос и конкретная редакция правил. На выходе однозначный ответ (`answered`), недостающее правило (`gap`) или две трактовки и развязывающее их уточнение (`ambiguous`). Сервис не достраивает механику за автора. Отдельный интерфейс не нужен: демо доступно в Swagger UI на `/docs`.

Путь А из задания: локальная LLM. FastAPI проверяет вход, отправляет его в `llama-server` и проверяет структуру ответа и ссылки. Pipeline `prepare → evaluate → validate → publish` берёт фиксированные входы, записывает результаты в MLflow и экспортирует манифест только после автоматической и смысловой проверки. Airflow запускает те же шаги. Веса и рабочие данные не входят в образ приложения.

Выпуски `r1` и `r2` на Qwen3.5‑9B с промптом `p7` прошли 12/14 автоматически, 12/14 по смысловой рубрике и 5/5 критических. Airflow зарегистрировал обе версии в локальном MLflow Registry из чистого клона. Все четыре демонстрационных сценария прошли в Docker; откат `r2 → r1` проверен живым запросом. Результаты и ограничения: [паспорт](project_passport.md), [отчёт локальной проверки](artifacts/local-verification.md).

## Окружение

Нужны Python 3.11, `llama-server`, несколько гигабайт свободной памяти и диска. На macOS `llama.cpp` можно установить через Homebrew. GPU, ключ и подписка не нужны. MLflow и Airflow можно запускать по очереди. Airflow ставится в отдельное окружение, не смешивайте его зависимости с MLflow.

```sh
python3.11 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements-dev.txt -r requirements-mlflow.txt
python -m pytest -q
mkdir -p models .runtime
curl -fL -o models/Qwen3-4B-Instruct-2507-Q4_K_M.gguf https://huggingface.co/unsloth/Qwen3-4B-Instruct-2507-GGUF/resolve/a06e946bb6b655725eafa393f4a9745d460374c9/Qwen3-4B-Instruct-2507-Q4_K_M.gguf
llama-server -m models/Qwen3-4B-Instruct-2507-Q4_K_M.gguf --alias qwen3-4b-2507-q4km --host 127.0.0.1 --port 8081 -ngl 0 -t 4 -c 8192 -np 1 --no-ui
```

Ревизия весов закреплена в URL; лицензию Apache-2.0 см. в карточке [исходной модели](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507). В отдельном терминале запустите MLflow:

```sh
. .venv/bin/activate
mlflow server --host 127.0.0.1 --port 5050 --workers 1 --backend-store-uri sqlite:///.runtime/mlflow.db --artifacts-destination .runtime/mlartifacts
```

## Оценка и выпуск

Для повторения проверенного выпуска Qwen3.5‑9B на Apple Silicon понадобятся дополнительные 5,7 ГБ на диске и память под модель. Веса и хеш указаны в [`modelspec-qwen35.json`](modelspec-qwen35.json). CPU-путь выше воспроизводит исходные эксперименты, но не проходит порог выпуска.

```sh
curl -fL -o models/Qwen3.5-9B-Q4_K_M.gguf https://huggingface.co/unsloth/Qwen3.5-9B-GGUF/resolve/3885219b6810b007914f3a7950a8d1b469d598a5/Qwen3.5-9B-Q4_K_M.gguf
llama-server -m models/Qwen3.5-9B-Q4_K_M.gguf --alias qwen35-9b-think \
  --host 127.0.0.1 --port 8083 -ngl 99 -c 8192 -np 1 --no-ui \
  --reasoning on --reasoning-format deepseek --reasoning-budget 1500
```

В отдельном терминале, при запущенном MLflow:

```sh
export MODEL_BASE_URL=http://127.0.0.1:8083
export MLFLOW_TRACKING_URI=http://127.0.0.1:5050
python -m pipeline prepare --work-dir .runtime/q35-repeat --release-version q35-repeat \
  --prompt p7 --model-id qwen35-9b-think --weights models/Qwen3.5-9B-Q4_K_M.gguf \
  --runtime 'llama.cpp 1.2.0 Metal reasoning-on budget-1500' \
  --model-metadata modelspec-qwen35.json --max-tokens 2200 --threads 6
python -m pipeline evaluate --work-dir .runtime/q35-repeat
python -m pipeline validate --work-dir .runtime/q35-repeat --rubric artifacts/q35-p7-rubric.json
```

В новом терминале активируйте `.venv` и задайте настройки. `.env.example` описывает доступные переменные; приложение не загружает `.env` автоматически.

```sh
export MODEL_BASE_URL=http://127.0.0.1:8081
export MLFLOW_TRACKING_URI=http://127.0.0.1:5050
for variant in p0 p2 p3; do
  python -m pipeline prepare --work-dir ".runtime/$variant" --release-version "$variant" --prompt "$variant" --model-id qwen3-4b-2507-q4km --weights models/Qwen3-4B-Instruct-2507-Q4_K_M.gguf --runtime "$(llama-server --version 2>&1)" --model-metadata modelspec.json
  python -m pipeline evaluate --work-dir ".runtime/$variant"
done
python -m pipeline compare --baseline-run BASELINE_RUN_ID --candidate-run CANDIDATE_RUN_ID
```

В `evaluation.json` есть ответы и детализация автоматической проверки. `validate` возвращает `1`, если порог не достигнут. Сохранённая рубрика `p7` применима только при совпадении хеша ответов. Если хеш отличается, воспользуйтесь `preview` для получения `rubric-template.json`, оцените ответы фактического прогона по [рубрике](eval/rubric.md) и свяжите оценки с его `predictions_sha256`. Для публикации нужен чистый Git checkout, совпадающий с подготовленным снимком.

```sh
python -m pipeline publish --work-dir .runtime/q35-repeat --rubric artifacts/q35-p7-rubric.json --release-dir .runtime/pipeline/releases
```

Выход примера: `.runtime/pipeline/releases/q35-repeat/manifest.json`. Версия Registry и run ID видны через `/version`. Повтор с теми же входами не заменяет уже экспортированный выпуск. Ниже для запуска и отката используются `r2` и `r1`, созданные отдельными прогонами Airflow.

## Airflow

```sh
python3.11 -m venv .venv-airflow
.venv-airflow/bin/pip install -r dags/requirements.txt
export AIRFLOW_HOME="$PWD/.runtime/airflow"
export AIRFLOW__CORE__DAGS_FOLDER="$PWD/dags"
export AIRFLOW__CORE__LOAD_EXAMPLES=False
export PIPELINE_PYTHON="$PWD/.venv/bin/python"
export PIPELINE_ARTIFACT_DIR="$PWD/.runtime/pipeline"
.venv-airflow/bin/airflow db migrate
.venv-airflow/bin/airflow tasks list lunar_bell_release --tree
.venv-airflow/bin/airflow dags test lunar_bell_release 2026-01-01 --conf '{"release_version":"regression","prompt":"regression","model_id":"qwen3-4b-2507-q4km","weights":"models/Qwen3-4B-Instruct-2507-Q4_K_M.gguf","model_metadata":"modelspec.json","runtime":"1.2.0"}'
```

Для проверки успешной ветки подставьте прошедший оценку промпт, соответствующие параметры и абсолютный путь к заполненной `rubric`. Для повтора измените дату тестового запуска и оставьте остальные входы прежними. При провале `validate` задача `publish` не запускается, нового манифеста нет. При действительных одинаковых входах повтор может создать ещё один MLflow run, но не перепубликует тот же выпуск.

## API и Docker

```sh
export MODEL_BASE_URL=http://127.0.0.1:8083
export RELEASE_MANIFEST=.runtime/pipeline/releases/r2/manifest.json
uvicorn app.main:create_app --factory --host 127.0.0.1 --port 8000 --no-access-log --log-level info
```

```sh
curl -fsS http://127.0.0.1:8000/health
curl -fsS http://127.0.0.1:8000/version
for scenario in assisted-seal help-before help-after bridge; do
  curl -fsS -H 'Content-Type: application/json' --data-binary "@rules/demo-$scenario.json" http://127.0.0.1:8000/ask
done
```

В `help-before` и `help-after` вопрос одинаковый, меняется только § 3. Ожидания: `gap` с вопросом о накоплении, затем `answered` с ответом `+2`. Мост должен дать `ambiguous` с двумя исходами. `422` означает неверный ввод или превышение контекста, `413` слишком большое тело, `502` невалидный вывод, `503` недоступность или занятость модели, `504` таймаут. Номер запроса есть в `X-Request-ID`.

```sh
docker build -t "lunar-bell:$(git rev-parse --short HEAD)" .
docker run --rm -p 127.0.0.1:8000:8000 \
  -e MODEL_BASE_URL=http://host.docker.internal:8083 \
  -e RELEASE_MANIFEST=/release/manifest.json \
  -v "$PWD/.runtime/pipeline/releases/r2:/release:ro" \
  "lunar-bell:$(git rev-parse --short HEAD)"
```

Для отката остановите `r2` и запустите ту же команду с каталогом `.runtime/pipeline/releases/r1`. Проверьте `/version` (`r1`, Registry `1`), `/health` и `demo-help-after.json` (`answered`, `+2`). Для повторения проверенного DAG используйте команду из [отчёта выпуска](artifacts/local-verification.md).

Docker Desktop: модель должна быть доступна на указанном адресе из контейнера. Если подключение к loopback не поддерживается вашей конфигурацией, используйте изолированную сеть с отдельным `llama-server` без публикации его порта. В Colima замените адрес на `http://host.lima.internal:8083` и передайте `--add-host host.lima.internal:host-gateway` в `docker run`. Этот вариант проверен на macOS. Убедитесь, что модель не слушает LAN. Не запускайте контейнер и локальный Uvicorn одновременно на одном порту.

До выпуска можно проверить только интеграцию в режиме предпросмотра. Следующая команда экспортирует технический манифест из подготовленного снимка, но не обходит gate и не регистрирует выпуск:

```sh
jq '.identity.manifest + {release_version:"preview-p2"}' .runtime/p2/snapshot.json > .runtime/preview-manifest.json
```

При запуске подставьте `.runtime/preview-manifest.json` в `RELEASE_MANIFEST` или примонтируйте файл как `/release/manifest.json`. HTTP 200 сам по себе не означает, что вывод о правиле верный.

## Диагностика

GitHub Actions запускает pytest, offline gate и Docker build без скачивания весов. Офлайн gate проверяет механику оценки и блокировку, но не заменяет живой прогон. В логах приложения ищите `request_id`, HTTP-статус, версию, задержку и размеры входа/выхода в байтах. Сырой ввод и ответ не логируются. Для `503` проверьте `/health` модели и её alias; для `502` проверьте зафиксированную связку модели, версии рантайма и схемы. При `504` сначала проверьте нагрузку CPU и параллелизм, а не порог качества.

`backend_spans` показывает длительность и статус очереди, вызова модели и проверки ответа. Сопоставьте трассу с ответом по `request_id` или `X-Request-ID`. В трассу не попадают текст вопроса, правил, промпта, ответа или скрытых рассуждений. Workflow сохраняет результаты тестов, хеш eval и доказательство сборки и сетево-изолированного smoke; установка зависимостей и холодная сборка требуют сети.

Реакция на ухудшение: повторить контрольные случаи. Любой критический провал или результат ниже 12/14 требует расследования и при подтверждении отката. Операционный сигнал: больше 5% `5xx` на последних 20 валидных запросах. Не считать корректные `gap` и `ambiguous` ошибками. Сохранять для разбора только синтетические примеры, без персональных данных. Схема и ограничение контекста не доказывают смысловую правильность и не гарантируют устойчивость к произвольным посторонним инструкциям.
