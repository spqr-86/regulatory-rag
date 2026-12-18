# Деплой Regulatory RAG Public Beta в Yandex Cloud (Serverless Containers)

Пошаговая инструкция запуска контейнера `public_api.py` в режиме scale-to-zero (0 ₽/мес при простое).

## 0. Предварительная проверка ProxyAPI (5 живых вопросов)

1. В кабинете `proxyapi.ru` создать ключ с жёстким лимитом `500–1 000 ₽` и белым списком моделей (`openai/text-embedding-3-small`, актуальная DeepSeek + `openai/gpt-4o-mini`).
2. Заполнить локальный `.env.serverless` на базе `.env.serverless.example` и прогнать 5 вопросов.

## 1. Сборка предвычисленных артефактов снимка (один раз на снимок)

```bash
.venv/bin/python scripts/build_serverless_artifacts.py \
  --snapshot-dir chroma_db.snapshots/build-x7y10jem
```

Создаёт в папке снимка:
- `bm25_prebuilt.json.gz` (~2.5 МБ, ускоряет старт `documents` с ~45 с до ~0.5 с)
- `bm25_catalogs_prebuilt.json.gz` (~0.9 МБ, ускоряет старт `catalogs` с ~42 с до ~0.5 с)
- `corpus_centroid.npy` (~156 КБ, доменный гейт без скана SQLite)

## 2. Локальная сборка и замер RAM / холодного старта

```bash
docker build -f Dockerfile.serverless -t regulatory-rag-beta .
docker run --rm -p 8080:8080 --memory=4g --env-file .env.serverless regulatory-rag-beta
```

Проверить:
- `curl -i http://127.0.0.1:8080/health/ready`
- открыть `http://127.0.0.1:8080/` (проверить примеры, модалку «Какие 26 НПА в базе?», живой запрос, `docker stats` на пик RAM).

## 3. Деплой в Yandex Cloud через `yc` CLI

1. **Container Registry:**
   ```bash
   yc container registry create --name regrag-beta
   yc container registry configure-docker
   docker tag regulatory-rag-beta cr.yandex/<REGISTRY_ID>/regulatory-rag-beta:v1
   docker push cr.yandex/<REGISTRY_ID>/regulatory-rag-beta:v1
   ```
2. **YDB Serverless:** создать БД (Free Tier) — таблицы `daily_budget` и `daily_feedback` создаются приложением автоматически при первом старте (нужна роль `ydb.editor` у сервисного аккаунта контейнера).
3. **Lockbox:** сохранить секреты `PROXYAPI_API_KEY`, `PUBLIC_INVITE_CODE`, `PUBLIC_FEEDBACK_SIGNING_KEY`, `TG_BOT_TOKEN`, `TG_ADMIN_CHAT_ID` и выдать сервисному аккаунту роль `lockbox.payloadViewer`.
4. **Serverless Container:**
   ```bash
   yc serverless container create --name regrag-beta
   yc serverless container revision deploy \
     --container-name regrag-beta \
     --image cr.yandex/<REGISTRY_ID>/regulatory-rag-beta:v1 \
     --cores 2 \
     --memory 4G \
     --concurrency 3 \
     --execution-timeout 90s \
     --service-account-id <SERVICE_ACCOUNT_ID> \
     --environment EMBEDDING_PROVIDER=openai,EMBEDDING_MODEL_NAME=text-embedding-3-small,EMBEDDING_BASE_URL=https://api.proxyapi.ru/openai/v1,EMBEDDING_API_KEY_ENV=PROXYAPI_API_KEY,SIMPLE_LLM_PROVIDER=openrouter,SIMPLE_MODEL_NAME=deepseek/deepseek-v4.1-flash,COMPLEX_LLM_PROVIDER=openrouter,COMPLEX_MODEL_NAME=deepseek/deepseek-v4.1-flash,LLM_BASE_URL=https://api.proxyapi.ru/openrouter/v1,LLM_API_KEY_ENV=PROXYAPI_API_KEY,FALLBACK_LLM_PROVIDER=openrouter,FALLBACK_MODEL_NAME=openai/gpt-4o-mini,PUBLIC_REQUIRE_YDB=true,YDB_METADATA_CREDENTIALS=1,YDB_ENDPOINT=<YDB_ENDPOINT>,YDB_DATABASE=<YDB_DATABASE> \
     --secret id=<SECRET_ID>,key=PROXYAPI_API_KEY,environment-variable=PROXYAPI_API_KEY \
     --secret id=<SECRET_ID>,key=PUBLIC_INVITE_CODE,environment-variable=PUBLIC_INVITE_CODE \
     --secret id=<SECRET_ID>,key=PUBLIC_FEEDBACK_SIGNING_KEY,environment-variable=PUBLIC_FEEDBACK_SIGNING_KEY \
     --secret id=<SECRET_ID>,key=TG_BOT_TOKEN,environment-variable=TG_BOT_TOKEN \
     --secret id=<SECRET_ID>,key=TG_ADMIN_CHAT_ID,environment-variable=TG_ADMIN_CHAT_ID
   ```
   > Совет по расходам и холодному старту: при росте трафика можно вынести `static/public/*` в Yandex Object Storage (интеграция `object_storage` в API Gateway), чтобы `index.html` и 5 готовых примеров открывались мгновенно ещё до пробуждения контейнера.
5. **API Gateway:** подставить `<CONTAINER_ID>` и `<SERVICE_ACCOUNT_ID>` в `deploy/yandex/api-gateway.yaml` и создать шлюз:
   ```bash
   yc serverless api-gateway create \
     --name regrag-beta-gw \
     --spec deploy/yandex/api-gateway.yaml
   ```
