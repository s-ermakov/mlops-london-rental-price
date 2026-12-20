from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st


EXAMPLES = Path(__file__).resolve().parent / "examples"
COLORS = ["#3574CE", "#E36B30"]


def number(value, digits=2):
    return f"{value:,.{digits}f}".replace(",", " ").replace(".", ",")


def read_predictions(file):
    try:
        df = pd.read_csv(file, encoding="utf-8-sig", dtype=str, skip_blank_lines=False)
    except FileNotFoundError:
        raise ValueError("Файл примера не найден. Загрузите свой CSV.")
    except pd.errors.EmptyDataError:
        raise ValueError("В файле нет данных.")
    except (UnicodeDecodeError, pd.errors.ParserError):
        raise ValueError("Проверьте формат CSV и кодировку UTF-8.")

    df.columns = df.columns.str.strip()
    if "prediction" not in df.columns:
        raise ValueError("В таблице нужен столбец prediction.")
    if df.empty:
        raise ValueError("Под заголовком нет строк с прогнозами.")
    if not isinstance(df.index, pd.RangeIndex) or not df.columns.is_unique:
        raise ValueError("Проверьте заголовки и разделители в CSV.")

    values = pd.to_numeric(df["prediction"], errors="coerce")
    invalid = (~np.isfinite(values)).sum()
    if invalid:
        raise ValueError(f"В prediction есть пропуски или неверные значения. Строк с ошибками: {invalid}.")
    return values.astype(float)


def show_metrics(samples):
    # Под каждым показателем новой выборки выводим изменение и исходное значение.
    base, current = samples[0], samples[-1]
    metrics = [("Объявления", "count"), ("Среднее", "mean"), ("Медиана", "median"),
               ("Минимум", "min"), ("Максимум", "max")]

    for column, (label, method) in zip(st.columns(5), metrics):
        value = current.agg(method)
        digits = 0 if method == "count" else 2
        delta = previous = None
        if len(samples) == 2:
            old = base.agg(method)
            change = round(float(value - old), digits)
            delta = ("+" if change > 0 else "") + number(change or 0, digits)
            previous = "было " + number(old, digits)
        column.metric(label, number(value, digits), delta, delta_description=previous,
                      delta_color="off", delta_arrow="off", border=True)


def histogram(samples, names, limits):
    # Общие интервалы позволяют сравнивать выборки разного размера.
    edges = np.linspace(*limits, 21)
    centers = (edges[:-1] + edges[1:]) / 2
    labels = [f"{number(a)} – {number(b)}" for a, b in zip(edges[:-1], edges[1:])]
    fig = go.Figure()
    for values, name, color in zip(samples, names, COLORS):
        counts, _ = np.histogram(values, bins=edges)
        shares = 100 * counts / len(values)
        fig.add_bar(x=centers, y=shares, name=name, marker_color=color, text=labels,
                    textposition="none", customdata=counts,
                    hovertemplate="%{text}<br>%{y:.2f}% · объявлений: %{customdata}<extra>%{fullData.name}</extra>")
    fig.update_layout(barmode="group", bargap=0.16, bargroupgap=0.05, hovermode="x unified")
    fig.update_yaxes(ticksuffix="%", rangemode="tozero")
    return fig


def boxplot(samples, names):
    fig = go.Figure()
    for values, name, color in zip(samples, names, COLORS):
        fig.add_box(x=values, name=name, orientation="h", quartilemethod="linear",
                    boxpoints="outliers", marker_size=4, line_color=color,
                    width=0.35, hoverinfo="skip")
        fig.add_annotation(x=values.median(), y=name, text=number(values.median()),
                           showarrow=False, yshift=40, font_color=color, font_size=14)
    fig.update_yaxes(autorange="reversed", showgrid=False)
    return fig


def show_chart(fig, limits):
    fig.update_xaxes(title="Прогноз стоимости аренды", range=limits, nticks=7)
    fig.update_layout(height=310, margin=dict(l=5, r=12, t=15, b=5),
                      separators=", ", showlegend=False)
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})


def main():
    st.set_page_config(page_title="Аренда жилья в Лондоне", layout="wide")
    st.html("""<style>
        .stMainBlockContainer {max-width: 1440px; padding-top: 3.8rem;}
        h1 {font-size: clamp(1.6rem, 3vw, 2.2rem) !important;}
    </style>""")

    left, right = st.columns([2.4, 1], vertical_alignment="center")
    left.title("Прогноз стоимости аренды в Лондоне", anchor=False)
    mode = right.segmented_control("Источник данных", ["Примеры", "Загрузить CSV"],
                                   default="Примеры", required=True,
                                   label_visibility="collapsed")

    if mode == "Примеры":
        names = ["Июнь 2026", "Сентябрь 2026"]
        files = [EXAMPLES / "predictions_june.csv", EXAMPLES / "predictions_september.csv"]
    else:
        st.caption("Выберите один CSV со столбцом prediction или два для сравнения. Дробные числа записывайте с точкой.")
        names = ["Базовая выборка", "Новая выборка"]
        files = [col.file_uploader(name, type="csv") for col, name in zip(st.columns(2), names)]

    samples, titles = [], []
    for name, file in zip(names, files):
        if file is not None:
            try:
                samples.append(read_predictions(file))
                titles.append(name)
            except ValueError as error:
                st.error(f"{name}. {error}")
                st.stop()
    if not samples:
        st.stop()

    if mode == "Примеры":
        st.subheader("Сентябрь 2026 по сравнению с июнем 2026", anchor=False)
    else:
        st.subheader("Новая выборка по сравнению с базовой" if len(samples) == 2 else titles[0],
                     anchor=False)
    show_metrics(samples)

    left, right = st.columns([2.4, 1], vertical_alignment="center")
    left.html("".join(f'<span style="color:{color}">●</span> {name}&emsp;&emsp;'
                      for color, name in zip(COLORS, titles)))
    full = right.toggle("Весь диапазон цен")

    # Масштаб влияет только на графики. Статистики рассчитаны по всем строкам.
    low = min(0, min(s.min() for s in samples))
    # Округление вверх сохраняет все прогнозы в небольших выборках.
    high = max(s.max() if full else s.quantile(0.99, interpolation="higher") for s in samples)
    hidden = [int((s > high).sum()) for s in samples]
    if high == low:
        high = low + 1
    padding = (high - low) * 0.02
    limits = [low - padding, high if any(hidden) else high + padding]

    left, right = st.columns([1.5, 1], border=True)
    with left:
        st.subheader("Распределение прогнозов", anchor=False)
        show_chart(histogram(samples, titles, [low, high]), limits)
        st.caption("Высота столбца показывает долю объявлений в ценовом интервале.")
    with right:
        st.subheader("Диаграмма размаха", anchor=False)
        show_chart(boxplot(samples, titles), limits)
        st.caption("Прямоугольник охватывает центральные 50% прогнозов. Вертикальная линия внутри него показывает медиану.")

    if any(hidden):
        details = ", ".join(f"{n} ({k})" for n, k in zip(titles, hidden))
        st.caption(f"На графиках скрыты прогнозы выше {number(high)} · {details}. "
                   "В показателях учтены все объявления.")


if __name__ == "__main__":
    main()
