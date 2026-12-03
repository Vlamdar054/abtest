"""Інтерфейс: показує відповіді з results/analysis.json. Нічого не рахує.

Запуск (з папки проєкту): streamlit run app.py   (спершу python core.py)
"""
import json
import re
from pathlib import Path

import streamlit as st

# Шлях будується від розташування app.py, тому працює незалежно від папки, з якої запущено
REPORT = Path(__file__).resolve().parent / "results" / "analysis.json"

# Символи, які Markdown інакше сприймає як розмітку (наприклад, _ робить курсив)
MD_SPECIAL = re.compile(r"([\\`*_$#~|<>.\-])")


def md_safe(text):
    """Екранує Markdown, щоб, наприклад, «retention_1 і retention_7» не стали курсивом."""
    return MD_SPECIAL.sub(r"\\\1", text)


st.set_page_config(page_title="Cookie Cats: A/B-тест", layout="centered")
st.title("Cookie Cats: A/B-тест")

if not REPORT.exists():
    st.warning("Спочатку запустіть: python core.py")
    st.stop()

try:
    doc = json.loads(REPORT.read_text(encoding="utf-8"))
except (OSError, json.JSONDecodeError):
    # core.py може якраз записувати файл, тоді показуємо повідомлення, а не падаємо
    st.error("Не вдалося прочитати results/analysis.json. Запустіть python core.py ще раз.")
    st.stop()

answers = doc.get("answers") if isinstance(doc, dict) else None
if not isinstance(answers, list):
    st.error("У results/analysis.json немає списку answers. Запустіть python core.py ще раз.")
    st.stop()

st.subheader("Відповіді на питання")
for line in answers:
    st.markdown(md_safe(str(line)))

