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

## Структура

```text
.
|-- 01_training.ipynb
|-- 02_pipeline.ipynb
|-- 03_mlflow.ipynb
|-- ml_project/
|-- tests/
|-- Dockerfile.train
|-- Dockerfile.api
|-- compose.yaml
|-- app.py
|-- requirements.txt
|-- requirements-dev.txt
|-- requirements-notebooks.txt
`-- .github/workflows/tests.yml
```
