"""Інтерфейс: показує відповіді з results/analysis.json. Нічого не рахує.

Запуск: streamlit run app.py   (спершу python core.py)
"""
import json
from pathlib import Path

import streamlit as st

REPORT = Path("results/analysis.json")

st.set_page_config(page_title="Cookie Cats: A/B-тест", layout="centered")
st.title("Cookie Cats: A/B-тест")

if not REPORT.exists():
    st.warning("Спочатку запустіть: python core.py")
    st.stop()

doc = json.loads(REPORT.read_text(encoding="utf-8"))

st.subheader("Відповіді на питання")
for line in doc["answers"]:
    st.write(line)
