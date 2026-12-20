"""Streamlit-дашборд с распределением предсказаний цены."""

import io

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st


def generate_demo(seed: int, rows: int, shift: float) -> pd.DataFrame:
    """Создаёт демонстрационную выборку предсказаний без обращения к API."""
    rng = np.random.default_rng(seed)
    room_types = ["Entire home/apt", "Private room", "Shared room", "Hotel room"]
    neighbourhoods = [
        "Westminster",
        "Kensington and Chelsea",
        "Camden",
        "Southwark",
        "Hackney",
    ]
    accommodates = rng.integers(1, 9, size=rows)
    room_type = rng.choice(room_types, size=rows, p=[0.68, 0.29, 0.015, 0.015])
    neighbourhood = rng.choice(neighbourhoods, size=rows)
    room_factor = np.select(
        [room_type == "Entire home/apt", room_type == "Private room", room_type == "Shared room"],
        [1.0, 0.55, 0.35],
        default=1.1,
    )
    noise = rng.normal(1.0, 0.2, size=rows).clip(0.5, 2.0)
    prediction = (45 + 28 * accommodates) * room_factor * noise * shift

    return pd.DataFrame({
        "listing_id": [f"demo-{seed}-{index}" for index in range(rows)],
        "neighbourhood_cleansed": neighbourhood,
        "room_type": room_type,
        "accommodates": accommodates,
        "prediction": np.round(prediction, 2),
    })


def parse_predictions(raw: bytes) -> pd.DataFrame:
    """Читает CSV с колонкой prediction и проверяет значения."""
    try:
        frame = pd.read_csv(io.BytesIO(raw))
    except (ValueError, UnicodeError, pd.errors.ParserError) as error:
        raise ValueError(f"Не удалось прочитать CSV: {error}") from error

    if frame.empty:
        raise ValueError("В таблице нет строк.")
    if "prediction" not in frame.columns:
        raise ValueError("Нужна колонка prediction.")

    frame["prediction"] = pd.to_numeric(frame["prediction"], errors="coerce")
    if frame["prediction"].isna().any():
        raise ValueError("В prediction есть пустые или нечисловые значения.")
    if (frame["prediction"] < 0).any():
        raise ValueError("Предсказанная цена не может быть отрицательной.")
    return frame


def make_price_bins(
    baseline: pd.DataFrame,
    current: pd.DataFrame,
    bins: int = 12,
) -> pd.DataFrame:
    """Считает частоты предсказаний по общим интервалам для двух выборок."""
    values = pd.concat([baseline["prediction"], current["prediction"]])
    low, high = float(values.min()), float(values.max())
    if low == high:
        edges = np.array([low - 1, high + 1])
    else:
        edges = np.linspace(low, high, bins + 1)
    labels = [f"{edges[index]:.0f}-{edges[index + 1]:.0f}" for index in range(len(edges) - 1)]

    def counts(frame: pd.DataFrame) -> pd.Series:
        return pd.cut(
            frame["prediction"],
            bins=edges,
            labels=labels,
            include_lowest=True,
        ).value_counts().reindex(labels, fill_value=0)

    return pd.DataFrame({
        "Базовая": counts(baseline).to_numpy(),
        "Новая": counts(current).to_numpy(),
    }, index=labels)


st.set_page_config(page_title="Прогноз цены за ночь", layout="wide")
st.title("Предсказания цены за ночь")
st.caption("Сравнение базовой и новой выборок по распределению предсказаний.")

uploaded = st.sidebar.file_uploader(
    "CSV с предсказаниями",
    type=["csv"],
    help="Нужна колонка prediction. Остальные колонки используются для графиков.",
)

baseline = generate_demo(seed=42, rows=300, shift=1.0)
if uploaded is None:
    current = generate_demo(seed=7, rows=180, shift=1.18)
    source = "демонстрационная новая выборка"
    st.sidebar.info("Загрузите CSV, чтобы заменить новую выборку своими данными.")
else:
    try:
        current = parse_predictions(uploaded.getvalue())
    except ValueError as error:
        st.sidebar.error(str(error))
        st.stop()
    source = f"файл {uploaded.name}"

baseline_mean = baseline["prediction"].mean()
current_mean = current["prediction"].mean()

kpi = st.columns(4)
kpi[0].metric("Объектов: базовая", len(baseline))
kpi[1].metric("Объектов: новая", len(current))
kpi[2].metric(
    "Средняя цена: новая",
    f"{current_mean:.0f}",
    delta=f"{current_mean - baseline_mean:+.0f} к базовой",
    delta_color="off",
)
kpi[3].metric("Медиана: новая", f"{current['prediction'].median():.0f}")

st.subheader("Статистики предсказаний")
statistics = pd.DataFrame({
    "Базовая": baseline["prediction"].describe(),
    "Новая": current["prediction"].describe(),
}).rename(index={
    "count": "объектов",
    "mean": "среднее",
    "std": "ст. отклонение",
    "min": "минимум",
    "25%": "25%",
    "50%": "медиана",
    "75%": "75%",
    "max": "максимум",
})
st.dataframe(statistics.round(2))

st.subheader("Распределение предсказаний")
st.bar_chart(make_price_bins(baseline, current))
st.caption("Число объявлений в интервалах цены, общие интервалы для обеих выборок.")

st.subheader("Разброс предсказаний")
figure, axis = plt.subplots(figsize=(7, 2.5))
axis.boxplot(
    [baseline["prediction"], current["prediction"]],
    tick_labels=["Базовая", "Новая"],
)
axis.set_xlabel("Цена за ночь")
figure.tight_layout()
st.pyplot(figure)
plt.close(figure)

if {"accommodates", "room_type"}.issubset(current.columns):
    st.subheader("Цена и вместимость")
    st.scatter_chart(current, x="accommodates", y="prediction", color="room_type")

if "room_type" in baseline.columns and "room_type" in current.columns:
    st.subheader("Средняя цена по типу жилья")
    by_room_type = pd.DataFrame({
        "Базовая": baseline.groupby("room_type")["prediction"].mean(),
        "Новая": current.groupby("room_type")["prediction"].mean(),
    }).round(1)
    st.bar_chart(by_room_type)

st.subheader(f"Новая выборка: {source}")
st.dataframe(current.head(50))
st.download_button(
    "Скачать новую выборку CSV",
    current.to_csv(index=False).encode("utf-8"),
    file_name="predictions.csv",
    mime="text/csv",
)
