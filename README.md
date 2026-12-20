# hse_mlops

Проект по курсу «ML/DL Ops» магистерской программы НИУ ВШЭ «Аналитика больших данных».

## Задача

Предсказать цену за ночь для объявлений Inside Airbnb в Лондоне. Это регрессия: на входе характеристики жилья и района, на выходе цена.

## Данные

Источник: `s3://mlops26-course-bucket/prepared/listings.csv`.

В выгрузке 20 151 строка и 13 колонок. Целевая переменная - `price`. Признаки описывают вместимость, число спален и кроватей, минимальный срок бронирования, координаты, район, тип жилья и тип комнаты.

В таблице несколько снимков и повторные `listing_id`: одно объявление встречается несколько раз. Поэтому split лучше делать по `listing_id` или по `snapshot_date`, иначе одно и то же объявление попадёт и в train, и в test.

## Запуск

Нужен Python 3.11.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt -r requirements-dev.txt
python -m pip install -r requirements-notebooks.txt
```

С `uv`:

```bash
uv venv --python 3.11 .venv
source .venv/bin/activate
uv pip install -r requirements.txt -r requirements-dev.txt
```

Jupyter:

```bash
python -m jupyter lab
```

## Переменные окружения

```bash
cp .env.example .env
```

В `.env` заполняются `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, `S3_ENDPOINT_URL`, `AWS_DEFAULT_REGION`, `S3_BUCKET` и `S3_KEY`. Файл добавлен в `.gitignore`.

## Обучение

`01_training.ipynb` читает `prepared/listings.csv` из S3 через `boto3`. Запуск после создания `.env`:

```bash
source .venv/bin/activate
python -m jupyter lab
```

Ноутбук выполняется сверху вниз. Внутри:

- проверка пропусков и распределения `price`;
- `GroupShuffleSplit` по `listing_id`, чтобы снимки одного объявления не попадали в обе части;
- `ColumnTransformer` с медианой и масштабированием для числовых признаков, отдельной категорией и one-hot для категориальных;
- Ridge и константный ориентир, метрики MAE, RMSE и R2 на test.

## Pipeline

`02_pipeline.ipynb` собирает preprocessing и Ridge в `sklearn.pipeline.Pipeline` с `ColumnTransformer`, обучает его на train и сохраняет в `artifacts/model.pkl`. Затем Pipeline загружается из файла и проверяется, что предсказания совпадают.

Тот же Pipeline обучает скрипт:

```bash
python -m ml_project.train
```

Скрипт читает S3, делит данные по `listing_id`, печатает метрики в JSON и пишет `artifacts/model.pkl`. Каталог `artifacts/` в Git не попадает.

## Docker

Обучение и API:

```bash
docker compose up --build
```

Сервис `train` запускает `python -m ml_project.train` и пишет модель в `/artifacts`. Этот каталог подключён к именованному volume `model-data`, поэтому `model.pkl` остаётся после завершения контейнера. Параметры S3 и ключи передаются через `.env`; в образ и `compose.yaml` они не попадают.

Сервис `api` стартует только после успешного завершения `train`, читает модель из того же volume и слушает порт 8000. Модель загружается при старте, обучение внутри API не выполняется.

Запрос:

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H 'Content-Type: application/json' \
  -d '{
    "latitude": 51.5111,
    "longitude": -0.19825,
    "accommodates": 2,
    "bathrooms": 1,
    "bedrooms": 1,
    "beds": 1,
    "minimum_nights": 2,
    "neighbourhood_cleansed": "Kensington and Chelsea",
    "property_type": "Entire rental unit",
    "room_type": "Entire home/apt"
  }'
```

Ответ:

```json
{"prediction": 292.69, "model_version": "listing-price-1"}
```

Остановить контейнеры, при необходимости удалить volume:

```bash
docker compose down
docker compose down -v
```

## MLflow

`03_mlflow.ipynb` обучает Ridge с разными `alpha` и логирует в MLflow параметры, MAE, RMSE, R2 и Pipeline как артефакт запуска. Запуски хранятся локально в `mlflow.db` и `mlruns/`, в Git они не попадают. Сравнение выводится в ноутбуке через `mlflow.search_runs()`.

Интерфейс:

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000
```

## Тесты

```bash
source .venv/bin/activate
python -m pytest -q
```

Тесты используют небольшой DataFrame и временный `model.pkl`. S3, Docker и полное обучение им не нужны: чтение S3 подменяется фейковым клиентом, Pipeline обучается на нескольких строках.

## CI

`.github/workflows/tests.yml` запускает `python -m pytest -q` на `push` и `pull_request`. Workflow ставит Python 3.11 и зависимости из `requirements.txt` и `requirements-dev.txt`. Docker, S3-ключи и MLflow-сервер не требуются.

## Дополнительное задание

`04_model_comparison.ipynb` сравнивает Ridge и RandomForest на одном test. Проверяется гипотеза о равенстве MAE, 95% интервалы строятся парным cluster bootstrap по `listing_id` на 2 000 выборках. RandomForest лучше по MAE: разница -17.39, ДИ [-24.63, -9.65], p-value 0.002. При этом он обучается примерно в 70 раз дольше и занимает больше 100 МБ против 0.01 МБ у Ridge, поэтому основной моделью остаётся Ridge. Ограничения анализа описаны в ноутбуке.

## Streamlit

```bash
source .venv/bin/activate
python -m streamlit run app.py
```

На странице загружается CSV с колонкой `prediction`. Пока файл не загружен, показываются две демонстрационные выборки: базовая и новая. Дашборд выводит число объектов, статистики и средние цены, сравнивает распределения на общей гистограмме и box plot, при наличии `accommodates` и `room_type` показывает диаграмму рассеяния и среднюю цену по типу жилья. Обучение модели и обращение к API не требуются.

## Структура

```text
.
|-- .github/workflows/tests.yml
|-- app.py
|-- 01_training.ipynb
|-- 02_pipeline.ipynb
|-- 03_mlflow.ipynb
|-- 04_model_comparison.ipynb
|-- tests/
|   |-- conftest.py
|   |-- test_api.py
|   |-- test_data.py
|   `-- test_pipeline.py
|-- ml_project/
|   |-- __init__.py
|   |-- api.py
|   |-- data.py
|   |-- model.py
|   `-- train.py
|-- Dockerfile.train
|-- Dockerfile.api
|-- compose.yaml
|-- requirements.txt
|-- requirements-dev.txt
|-- requirements-notebooks.txt
|-- pytest.ini
|-- .env.example
`-- README.md
```
