"""Almaty Air Alert — a small mobile-style app on top of the CSS 330 project.

Run:  python -m streamlit run app/app.py
Pages (bottom bar): Tomorrow · 3-day outlook · Map · History · Settings
* Tomorrow  — tomorrow's daily PM2.5 from the gradient-boosting model, live weather + CAMS from Open-Meteo.
* 3 days    — tomorrow plus a recursive 2–3-day outlook (less certain, wider ranges).
* Map       — the four Central Asian capitals from the project's cleaned data.
* History   — the honest walk-forward forecasts (never trained on the future) for any past day.
* Settings  — language, alert threshold, recent PM2.5 and weather inputs.
"""
import sys
from datetime import date, timedelta
from pathlib import Path

import altair as alt
import joblib
import numpy as np
import pandas as pd
import requests
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]

# Pressing ▶ "Run Python File" in VS Code (or `python app/app.py`) starts plain Python, not Streamlit:
# relaunch through Streamlit from the project folder so .streamlit/config.toml (theme) is picked up.
if __name__ == "__main__" and not st.runtime.exists():
    import subprocess
    sys.exit(subprocess.call([sys.executable, "-m", "streamlit", "run", str(Path(__file__).resolve()), *sys.argv[1:]],
                             cwd=ROOT))

sys.path.insert(0, str(ROOT / "src"))
from forecast_features import calendar_features, is_heating  # noqa: E402

st.set_page_config(page_title="Almaty Air Alert", page_icon="☁️", layout="centered",
                   initial_sidebar_state="collapsed")

# ------------------------------------------------------------------ look & feel
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
html, body, .stApp, p, label, input, textarea, h1, h2, h3,
[data-testid="stMarkdownContainer"] {font-family:Inter,-apple-system,BlinkMacSystemFont,'Segoe UI',sans-serif;}
.stApp {background:#f4f7f8; color:#172b35;}
header[data-testid="stHeader"] {background:transparent;}
.block-container {max-width:820px; padding:2rem 1.4rem 3rem;}
[data-testid="stToolbar"], [data-testid="stDecoration"] {display:none;}
.app-header {display:flex; align-items:center; justify-content:space-between; gap:16px; margin:0 0 20px;}
.brand {font-size:13px; font-weight:800; letter-spacing:1.8px; color:#218b83;}
.app-title {font-size:28px; line-height:1.15; font-weight:800; color:#18313a; margin-top:4px;}
.city-pill {background:#e4f3f1; color:#247c75; border-radius:999px; padding:9px 14px; font-size:13px; font-weight:700; white-space:nowrap;}
.section-title {font-size:23px; line-height:1.2; font-weight:800; color:#18313a; margin:8px 0 5px;}
.section-note {font-size:13px; color:#71838a; margin-bottom:16px;}
.hero-card {background:linear-gradient(135deg,#ffffff 0%,#edf8f6 100%); border:1px solid #e1eeec; border-radius:24px; padding:25px 28px; box-shadow:0 8px 24px rgba(26,66,72,.06); margin:14px 0 14px;}
.eyebrow {font-size:11px; letter-spacing:1.1px; font-weight:800; color:#668087; text-transform:uppercase;}
.hero-row {display:flex; justify-content:space-between; align-items:center; gap:20px; margin-top:10px;}
.pm-number {font-size:76px; line-height:1; letter-spacing:-4px; font-weight:800; color:#17343b;}
.pm-unit {font-size:16px; letter-spacing:0; font-weight:600; color:#71838a;}
.level-pill {display:inline-block; margin-top:12px; padding:7px 13px; border-radius:999px; font-size:13px; font-weight:800;}
.hero-side {max-width:220px; text-align:right; color:#60767d; font-size:13px; line-height:1.5;}
.hero-foot {border-top:1px solid #deebe8; margin-top:18px; padding-top:13px; color:#60767d; font-size:13px;}
.metric-card {background:#fff; border:1px solid #e7edef; border-radius:18px; padding:16px; min-height:104px; box-shadow:0 4px 14px rgba(26,66,72,.035);}
.metric-label {font-size:12px; color:#73858b; font-weight:600; margin-bottom:8px;}
.metric-value {font-size:25px; font-weight:800; color:#18313a; line-height:1.1;}
.metric-help {font-size:11px; color:#91a0a5; margin-top:6px;}
.advice-card {background:#fff; border:1px solid #e7edef; border-left:4px solid #36a69c; border-radius:16px; padding:15px 18px; margin:14px 0 10px; color:#38545b; font-size:14px; line-height:1.55;}
.advice-title {font-size:12px; font-weight:800; color:#218b83; text-transform:uppercase; letter-spacing:.6px; margin-bottom:5px;}
.forecast-card {background:#fff; border:1px solid #e7edef; border-radius:17px; padding:15px 17px; margin:9px 0;}
.forecast-day {font-size:14px; font-weight:700; color:#24414a;}
.forecast-date {font-size:12px; color:#829197; margin-top:3px;}
.forecast-value {font-size:25px; font-weight:800; color:#18313a; text-align:right;}
.forecast-unit {font-size:11px; font-weight:600; color:#829197;}
.forecast-meta {font-size:12px; color:#71838a; margin-top:8px;}
.source-note {font-size:11px; color:#8a999e; margin-top:14px;}
[data-testid="stSegmentedControl"] {background:#e9eff0; border-radius:14px; padding:4px;}
[data-testid="stSegmentedControl"] button {border-radius:10px !important; font-weight:600 !important;}
[data-testid="stExpander"] details {border:1px solid #e4ebed; border-radius:14px; background:#fff;}
[data-testid="stMetric"] {background:#fff; border:1px solid #e7edef; padding:14px; border-radius:16px;}
[data-testid="stMetricLabel"] {color:#71838a;}
[data-testid="stMetricValue"] {color:#18313a;}
.stButton button {border-radius:12px; font-weight:700;}
@media (max-width:600px) {
  .block-container {padding:1.2rem .85rem 2rem;}
  .app-title {font-size:23px;}
  .hero-card {padding:20px 18px;}
  .pm-number {font-size:60px;}
  .hero-side {max-width:135px; font-size:12px;}
  [data-testid="stSegmentedControl"] button {font-size:11px !important; padding-left:5px !important; padding-right:5px !important;}
}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)

# ------------------------------------------------------------------ constants
CAT_KEYS = ["good", "moderate", "usg", "unhealthy"]
CAT_UPPER = [9.0, 35.4, 55.4, 1e9]                          # US EPA 24-h PM2.5 breakpoints (2024)
CAT_COLOR = ["#5cc58a", "#f6bf3c", "#f39462", "#e8615b"]
CAT_TINT = ["#e3f6ea", "#fff3d1", "#ffe6d8", "#fde2e0"]
CAT_TEXT = ["#2f7a4f", "#8a6100", "#9a4a1f", "#a3322c"]
T = {
    "Қазақша": {
        "nav": ["Ертең", "3 күн", "Карта", "Тарих", "Баптау"], "city": "Алматы",
        "cats": ["Жақсы", "Орташа", "Сезімталдарға зиянды", "Зиянды"],
        "range": "80% ықтимал аралық", "chance": "Ескерту", "temp": "Температура", "wind": "Жел",
        "who": "ДДҰ нормасынан {x}× жоғары", "cams": "CAMS моделі {v} µg/m³ көрсетеді",
        "out_t": "3 күндік болжам", "out_n": "Ертеңгі болжам ең сенімді; 2–3-күн — шамамен (аралық кеңірек).",
        "map_t": "Орталық Азия астаналары", "map_n": "АҚШ елшіліктерінің бірдей датчиктері, 2023-09 – 2025-03.",
        "metrics": ["Жылыту маусымы", "Барлық күндер", "Қауіпті күндер %"], "scale": "AQI шкаласы",
        "hist_t": "Модель көрмеген күндер", "hist_n": "Әр ай тек өткен деректерге үйретілген модельмен болжанды.",
        "pick": "Күнді таңдаңыз", "obs": "Факт", "ours": "Біздің болжам", "outcome": "Нәтиже",
        "caught": "Ұсталған қауіпті күндер", "right": "Дұрыс ескертулер", "cams_c": "CAMS ұстаған",
        "set_t": "Баптау", "lang": "Тіл", "thr": "Ескерту шегі (µg/m³)",
        "recent": "Соңғы күндердегі PM2.5 (тәуліктік орташа)",
        "recent_n": "Бастапқы мәндер — CAMS бағасы, өлшем емес. IQAir/AirKaz мәндерін жазсаңыз, болжам дәлірек.",
        "today": "Бүгін", "yday": "Кеше", "d2": "2 күн бұрын", "w7": "Соңғы 7 күн орташа",
        "adv": "Қосымша: бүгінгі шың және кешкі деңгей", "peak": "Бүгінгі ең жоғары сағат", "eve": "18:00–23:00 орташа",
        "wx": "Ертеңгі ауа райы (өзгертуге болады)", "reset": "Болжамнан қайта толтыру",
        "days": ["Дүйсенбі", "Сейсенбі", "Сәрсенбі", "Бейсенбі", "Жұма", "Сенбі", "Жексенбі"],
        "months": ["қаңтар", "ақпан", "наурыз", "сәуір", "мамыр", "маусым", "шілде", "тамыз", "қыркүйек", "қазан", "қараша", "желтоқсан"],
        "tmr": "Ертең", "offline": "Желіде болжам жоқ — қыстың әдеттегі мәндері қолданылды.",
        "advice": ["Ауа таза. Далада еркін серуендеуге болады.",
                   "Ауа қолайлы. Өте сезімтал адамдар далада ұзақ ауыр жүктемеден аулақ болсын.",
                   "Сезімтал топтарға зиянды: балалар, қарттар, демікпесі барлар далада аз болсын, терезені жабық ұстаңыз.",
                   "Барлығына зиянды: далада спортпен айналыспаңыз, N95/FFP2 маска киіңіз, ауа тазартқыш қолданыңыз."]},
    "Русский": {
        "nav": ["Завтра", "3 дня", "Карта", "История", "Настройки"], "city": "Алматы",
        "cats": ["Хорошо", "Умеренно", "Вредно для чувствительных", "Вредно"],
        "range": "80% вероятный диапазон", "chance": "Тревога", "temp": "Температура", "wind": "Ветер",
        "who": "в {x}× выше нормы ВОЗ", "cams": "модель CAMS показывает {v} µg/m³",
        "out_t": "Прогноз на 3 дня", "out_n": "Для второго и третьего дня неопределённость выше.",
        "map_t": "Сравнение городов", "map_n": "Средние значения PM2.5 по сопоставимому периоду.",
        "metrics": ["Зимой", "За весь период", "Дни выше порога, %"], "scale": "Уровень PM2.5",
        "hist_t": "Проверка прогноза", "hist_n": "Сравните прогноз модели с фактическими данными и CAMS.",
        "pick": "Дата", "obs": "Факт", "ours": "Модель", "outcome": "Итог",
        "caught": "Найдено опасных дней", "right": "Точность тревог", "cams_c": "CAMS: найдено",
        "set_t": "Настройки", "lang": "Язык", "thr": "Порог тревоги (µg/m³)",
        "recent": "Последние значения PM2.5",
        "recent_n": "По умолчанию используются оценки CAMS, а не показания датчика.",
        "today": "Сегодня", "yday": "Вчера", "d2": "2 дня назад", "w7": "Среднее за 7 дней",
        "adv": "Дополнительно: пик и вечерний уровень сегодня", "peak": "Максимальный час сегодня", "eve": "Среднее 18:00–23:00",
        "wx": "Погода на завтра (можно изменить)", "reset": "Заполнить из прогноза",
        "days": ["Понедельник", "Вторник", "Среда", "Четверг", "Пятница", "Суббота", "Воскресенье"],
        "months": ["января", "февраля", "марта", "апреля", "мая", "июня", "июля", "августа", "сентября", "октября", "ноября", "декабря"],
        "tmr": "Завтра", "offline": "Нет связи с сервисом прогноза. Используются резервные значения.",
        "advice": ["Воздух чистый. Можно спокойно гулять.",
                   "Воздух приемлемый. Особо чувствительным лучше сократить долгие нагрузки на улице.",
                   "Вредно для чувствительных: детям, пожилым, астматикам меньше быть на улице, окна держите закрытыми.",
                   "Вредно для всех: избегайте спорта на улице, надевайте маску N95/FFP2, включите очиститель воздуха."]},
    "English": {
        "nav": ["Tomorrow", "3 days", "Map", "History", "Settings"], "city": "Almaty",
        "cats": ["Good", "Moderate", "Unhealthy for sensitive", "Unhealthy"],
        "range": "80% likely range", "chance": "Alert", "temp": "Temperature", "wind": "Wind",
        "who": "{x}× the WHO guideline", "cams": "the CAMS model says {v} µg/m³",
        "out_t": "3-day outlook", "out_n": "Tomorrow is the most reliable; days 2–3 are approximate (wider ranges).",
        "map_t": "Central Asian capitals", "map_n": "Identical U.S. Embassy monitors, 2023-09 – 2025-03.",
        "metrics": ["Heating season", "All days", "Alert days %"], "scale": "AQI scale",
        "hist_t": "Days the model never saw", "hist_n": "Each month was predicted by a model trained only on the past.",
        "pick": "Pick a day", "obs": "Observed", "ours": "Our forecast", "outcome": "Outcome",
        "caught": "Alert days caught", "right": "Warnings right", "cams_c": "Caught by CAMS",
        "set_t": "Settings", "lang": "Language", "thr": "Alert threshold (µg/m³)",
        "recent": "Recent PM2.5 (daily mean)",
        "recent_n": "Defaults are CAMS estimates, not measurements. Enter IQAir/AirKaz values for a better forecast.",
        "today": "Today", "yday": "Yesterday", "d2": "2 days ago", "w7": "Last 7-day average",
        "adv": "Advanced: today's peak and evening level", "peak": "Highest hour today", "eve": "Mean 18:00–23:00",
        "wx": "Tomorrow's weather (editable)", "reset": "Refill from forecast",
        "days": ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"],
        "months": ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"],
        "tmr": "Tomorrow", "offline": "No live forecast — typical winter values are used.",
        "advice": ["Air is clean. Enjoy the outdoors.",
                   "Acceptable air. Unusually sensitive people should limit long outdoor exertion.",
                   "Unhealthy for sensitive groups: children, the elderly and people with asthma should limit time outdoors; keep windows closed.",
                   "Unhealthy for everyone: avoid outdoor exercise, wear an N95/FFP2 mask, use an air purifier."]},
}
# Short interface copy for all supported languages. Technical details stay in the About section.
T["Русский"].update({
    "app_title": "Качество воздуха в Алматы", "city": "Алматы", "map_t": "Сравнение городов", "forecast_tomorrow": "Прогноз на завтра", "outlook_note": "Чем дальше дата, тем выше неопределённость.", "limited_outlook": "Нет погодных данных для следующих дней. Показан доступный прогноз.", "metric_select": "Показатель", "advanced_pm": "Пиковое и вечернее значение", "alert_unit": "% дней", "wind_unit": "м/с", "city_column": "Город", "value_column": "Значение", "pm_axis": "PM2.5, µg/m³", "date_tooltip": "Дата",
    "expected_range": "Ожидаемый диапазон", "who_line": "Рекомендация ВОЗ: 15 µg/m³ за 24 часа.",
    "alert_probability": "Вероятность тревоги", "threshold_short": "Порог", "temp_tomorrow": "Температура",
    "wind_avg": "Ветер", "wind_avg_help": "Средняя скорость", "advice_title": "Что делать",
    "source_note": "Прогноз модели на основе истории PM2.5, погоды и CAMS. Это оценка, а не показание измерительной станции.",
    "outlook_note": "Чем дальше дата, тем выше неопределённость.", "limited_outlook": "Нет погодных данных для следующих дней. Показан доступный прогноз.", "cities_note": "Данные за общий период наблюдений.",
    "metric_labels": ["Среднее зимой", "Среднее за период", "Дни выше порога, %"],
    "bishkek_note": "Для Бишкека доступно меньше валидных дней из-за ошибок в исходных данных; сравнивайте осторожно.",
    "actual_label": "Фактическое", "model_label": "Прогноз модели", "cams_label": "CAMS",
    "match_alert": "Предупреждение совпало с фактическим уровнем.",
    "match_no_alert": "Модель верно не выдала предупреждение.",
    "false_alarm": "Модель предупредила, но фактический уровень был ниже порога.",
    "missed_alert": "Модель пропустила день выше порога.", "no_history": "Для выбранной даты нет данных.",
    "quality_title": "Качество предупреждений на тестовом периоде",
    "quality_found": "Найдено опасных дней", "quality_precision": "Точность тревог", "quality_cams": "CAMS: найдено",
    "settings_pm": "Последние значения PM2.5", "pm_note": "По умолчанию используются оценки CAMS, а не показания датчика.",
    "peak_hour": "Максимум за час", "evening_mean": "Среднее вечером", "weather_inputs": "Погодные данные для прогноза",
    "reset_values": "Сбросить значения к данным прогноза", "about_app": "О приложении и данных",
    "model_line": "Модель: Gradient Boosting · обучающих дней: {n}.",
    "training_period": "Период обучения: {start} — {end}.",
    "sources_line": "Источники: OpenAQ, Open-Meteo ERA5 и CAMS.",
    "disclaimer": "Прогноз является оценкой модели и не заменяет официальные измерения качества воздуха.",
    "weather_labels": {"temp_mean": "Температура, °C", "temp_min": "Минимальная температура, °C", "wind_mean": "Ветер, м/с",
        "blh_mean": "Высота перемешивания, м", "rh_mean": "Влажность, %", "cloud_mean": "Облачность, %",
        "precip_sum": "Осадки, мм", "snow_sum": "Снег, см", "pressure_mean": "Давление, hPa", "cams_pm25": "CAMS PM2.5, µg/m³"},
})
T["Қазақша"].update({
    "app_title": "Алматыдағы ауа сапасы", "city": "Алматы", "map_t": "Қалаларды салыстыру", "forecast_tomorrow": "Ертеңгі болжам", "outlook_note": "Күн алыстаған сайын болжамның белгісіздігі артады.", "limited_outlook": "Келесі күндерге ауа райы деректері жоқ. Қолжетімді болжам көрсетілді.", "metric_select": "Көрсеткіш", "advanced_pm": "Шың және кешкі мәндер", "alert_unit": "% күн", "wind_unit": "м/с", "city_column": "Қала", "value_column": "Мәні", "pm_axis": "PM2.5, µg/m³", "date_tooltip": "Күн",
    "expected_range": "Болжам аралығы", "who_line": "ДДҰ ұсынымы: 24 сағатқа 15 µg/m³.",
    "alert_probability": "Ескерту ықтималдығы", "threshold_short": "Шек", "temp_tomorrow": "Температура",
    "wind_avg": "Жел", "wind_avg_help": "Орташа жылдамдық", "advice_title": "Не істеу керек",
    "source_note": "Болжам PM2.5 тарихына, ауа райына және CAMS деректеріне негізделген. Бұл өлшеу емес, модель бағасы.",
    "outlook_note": "Күн алыстаған сайын болжамның белгісіздігі артады.", "limited_outlook": "Келесі күндерге ауа райы деректері жоқ. Қолжетімді болжам көрсетілді.", "cities_note": "Ортақ бақылау кезеңінің деректері.",
    "metric_labels": ["Қыстағы орташа", "Кезең бойынша орташа", "Шектен жоғары күндер, %"],
    "bishkek_note": "Бішкек бойынша бастапқы деректердегі ақауларға байланысты жарамды күндер аз; салыстыруда ескеріңіз.",
    "actual_label": "Нақты мән", "model_label": "Модель болжамы", "cams_label": "CAMS",
    "match_alert": "Ескерту нақты деңгеймен сәйкес келді.", "match_no_alert": "Модель ескерту бермей, дұрыс шешім қабылдады.",
    "false_alarm": "Модель ескерту берді, бірақ нақты деңгей шектен төмен болды.", "missed_alert": "Модель шектен асқан күнді байқамады.",
    "no_history": "Таңдалған күнге дерек жоқ.", "quality_title": "Тест кезеңіндегі ескертулер сапасы",
    "quality_found": "Қауіпті күндер анықталды", "quality_precision": "Ескертудің дәлдігі", "quality_cams": "CAMS анықтаған",
    "settings_pm": "PM2.5 соңғы мәндері", "pm_note": "Әдепкіде датчик өлшемі емес, CAMS бағалары қолданылады.",
    "peak_hour": "Сағаттық максимум", "evening_mean": "Кешкі орташа", "weather_inputs": "Болжамға арналған ауа райы деректері",
    "reset_values": "Болжам деректеріне қайтару", "about_app": "Қосымша және деректер туралы",
    "model_line": "Модель: Gradient Boosting · оқыту күндері: {n}.",
    "training_period": "Оқыту кезеңі: {start} — {end}.", "sources_line": "Дереккөздер: OpenAQ, Open-Meteo ERA5 және CAMS.",
    "disclaimer": "Болжам — модель бағасы, ресми ауа сапасы өлшемдерін алмастырмайды.",
    "weather_labels": {"temp_mean": "Температура, °C", "temp_min": "Ең төмен температура, °C", "wind_mean": "Жел, м/с",
        "blh_mean": "Араластыру биіктігі, м", "rh_mean": "Ылғалдылық, %", "cloud_mean": "Бұлттылық, %",
        "precip_sum": "Жауын-шашын, мм", "snow_sum": "Қар, см", "pressure_mean": "Қысым, hPa", "cams_pm25": "CAMS PM2.5, µg/m³"},
})
T["English"].update({
    "app_title": "Air quality in Almaty", "city": "Almaty", "map_t": "City comparison", "forecast_tomorrow": "Tomorrow's forecast", "outlook_note": "Uncertainty increases for later days.", "limited_outlook": "Weather data for later days is unavailable. Showing the available forecast.", "metric_select": "Metric", "advanced_pm": "Peak and evening values", "alert_unit": "% of days", "wind_unit": "m/s", "city_column": "City", "value_column": "Value", "pm_axis": "PM2.5, µg/m³", "date_tooltip": "Date",
    "expected_range": "Expected range", "who_line": "WHO guideline: 15 µg/m³ over 24 hours.",
    "alert_probability": "Alert probability", "threshold_short": "Threshold", "temp_tomorrow": "Temperature",
    "wind_avg": "Wind", "wind_avg_help": "Average speed", "advice_title": "What to do",
    "source_note": "Model forecast based on PM2.5 history, weather and CAMS. This is an estimate, not a monitor reading.",
    "outlook_note": "Uncertainty increases for later days.", "limited_outlook": "Weather data for later days is unavailable. Showing the available forecast.", "cities_note": "Data from the shared observation period.",
    "metric_labels": ["Winter average", "Period average", "Days above threshold, %"],
    "bishkek_note": "Bishkek has fewer valid days because of source-data issues; compare with caution.",
    "actual_label": "Observed", "model_label": "Model forecast", "cams_label": "CAMS",
    "match_alert": "The warning matched the observed level.", "match_no_alert": "The model correctly did not issue a warning.",
    "false_alarm": "The model warned, but the observed level stayed below the threshold.", "missed_alert": "The model missed a day above the threshold.",
    "no_history": "No data for the selected date.", "quality_title": "Warning performance on the test period",
    "quality_found": "Alert days detected", "quality_precision": "Warning precision", "quality_cams": "CAMS detected",
    "settings_pm": "Recent PM2.5 values", "pm_note": "Defaults use CAMS estimates, not monitor readings.",
    "peak_hour": "Hourly maximum", "evening_mean": "Evening average", "weather_inputs": "Weather inputs for the forecast",
    "reset_values": "Reset to forecast data", "about_app": "About the app and data",
    "model_line": "Model: Gradient Boosting · training days: {n}.",
    "training_period": "Training period: {start} — {end}.", "sources_line": "Sources: OpenAQ, Open-Meteo ERA5 and CAMS.",
    "disclaimer": "The forecast is a model estimate and does not replace official air-quality measurements.",
    "weather_labels": {"temp_mean": "Temperature, °C", "temp_min": "Minimum temperature, °C", "wind_mean": "Wind, m/s",
        "blh_mean": "Mixing height, m", "rh_mean": "Humidity, %", "cloud_mean": "Cloud cover, %",
        "precip_sum": "Precipitation, mm", "snow_sum": "Snow, cm", "pressure_mean": "Pressure, hPa", "cams_pm25": "CAMS PM2.5, µg/m³"},
})

FALLBACK = {"temp_mean": -5.0, "temp_min": -9.0, "wind_mean": 1.2, "blh_mean": 120.0, "rh_mean": 75.0,
            "precip_sum": 0.0, "snow_sum": 0.0, "pressure_mean": 928.0, "cloud_mean": 60.0, "cams_pm25": 30.0}
CITY_KZ = {"Almaty": "Алматы", "Bishkek": "Бішкек", "Tashkent": "Ташкент", "Dushanbe": "Душанбе"}


def cat_index(v: float) -> int:
    return next(i for i, u in enumerate(CAT_UPPER) if v <= u)


def fmt_day(d: date, L: dict) -> str:
    return f"{L['days'][d.weekday()]}, {d.day} {L['months'][d.month - 1]}"


# ------------------------------------------------------------------ data
@st.cache_resource
def load_bundle():
    return joblib.load(ROOT / "app" / "model.joblib")


@st.cache_data
def load_walk_forward():
    return pd.read_csv(ROOT / "dashboard" / "data" / "forecast_almaty.csv", parse_dates=["date_local"]).dropna(subset=["actual", "gbm"])


@st.cache_data
def city_stats():
    d = pd.read_csv(ROOT / "data" / "processed" / "daily_clean.csv", parse_dates=["date_local"])
    d = d[d["in_common_window"] & d["pm25_mean"].notna()]
    return pd.DataFrame({
        "heating": d[d["heating_season"]].groupby("city")["pm25_mean"].mean(),
        "all": d.groupby("city")["pm25_mean"].mean(),
        "alert": d.groupby("city")["alert_day"].mean() * 100,
    }).round(0)


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_live(lat: float, lon: float) -> pd.DataFrame:
    hourly = ["temperature_2m", "relative_humidity_2m", "precipitation", "snowfall", "surface_pressure",
              "cloud_cover", "wind_speed_10m", "boundary_layer_height"]
    w = pd.DataFrame(requests.get("https://api.open-meteo.com/v1/forecast", timeout=20, params={
        "latitude": lat, "longitude": lon, "hourly": ",".join(hourly), "past_days": 1, "forecast_days": 5,
        "timezone": "Asia/Almaty"}).json()["hourly"])
    w["date"] = pd.to_datetime(w["time"]).dt.date
    wd = w.groupby("date").agg(temp_mean=("temperature_2m", "mean"), temp_min=("temperature_2m", "min"),
                               rh_mean=("relative_humidity_2m", "mean"), precip_sum=("precipitation", "sum"),
                               snow_sum=("snowfall", "sum"), pressure_mean=("surface_pressure", "mean"),
                               cloud_mean=("cloud_cover", "mean"), wind_mean=("wind_speed_10m", "mean"),
                               blh_mean=("boundary_layer_height", "mean"))
    wd["wind_mean"] = wd["wind_mean"] / 3.6
    c = pd.DataFrame(requests.get("https://air-quality-api.open-meteo.com/v1/air-quality", timeout=20, params={
        "latitude": lat, "longitude": lon, "hourly": "pm2_5", "past_days": 7, "forecast_days": 5,
        "timezone": "Asia/Almaty"}).json()["hourly"])
    c["date"] = pd.to_datetime(c["time"]).dt.date
    return wd.join(c.groupby("date")["pm2_5"].mean().rename("cams_pm25"), how="outer").round(2)


def weather_for(live: pd.DataFrame, d: date) -> dict:
    row = live.loc[d].to_dict() if (live is not None and d in live.index) else {}
    return {k: (float(row[k]) if pd.notna(row.get(k, np.nan)) else v) for k, v in FALLBACK.items()}


bundle = load_bundle()
wf = load_walk_forward()
today = date.today()
tomorrow = today + timedelta(days=1)
try:
    live = fetch_live(bundle["station"]["lat"], bundle["station"]["lon"])
    online = True
except Exception:
    live, online = None, False


def cams_on(d: date, default: float) -> float:
    if live is None or d not in live.index or pd.isna(live.loc[d, "cams_pm25"]):
        return default
    return float(round(live.loc[d, "cams_pm25"], 1))


# ------------------------------------------------------------------ persistent settings (survive page switches)
def defaults_from_forecast() -> dict:
    heat = "heating" if is_heating([tomorrow])[0] else "non_heating"
    r = bundle["ratios"]
    p0, p1, p2 = cams_on(today, 30.0), cams_on(today - timedelta(days=1), 30.0), cams_on(today - timedelta(days=2), 30.0)
    last7 = [cams_on(today - timedelta(days=k), np.nan) for k in range(7)]
    tw = weather_for(live, tomorrow)
    out = {"pm0": p0, "pm1": p1, "pm2": p2, "pm7": float(round(np.nanmean([p0, p1, p2] + last7[3:]), 1)),
           "pmax": round(p0 * r["max_to_mean"][heat], 1), "peve": round(p0 * r["evening_to_mean"][heat], 1)}
    out.update({f"w_{k}": round(v, 2) for k, v in tw.items()})
    return out


if "init" not in st.session_state:
    st.session_state.update(defaults_from_forecast())
    st.session_state.update({"init": True, "lang": "Русский", "thr": 35.5, "nav": "tomorrow", "last_nav": "tomorrow"})


def keep(label, mkey, widget, **kw):
    """Widget whose value is mirrored in session_state[mkey], so it survives page switches."""
    wkey = "ui_" + mkey
    if wkey not in st.session_state:
        st.session_state[wkey] = st.session_state[mkey]
    widget(label, key=wkey, on_change=lambda: st.session_state.__setitem__(mkey, st.session_state[wkey]), **kw)


L = T[st.session_state.lang]
S = st.session_state


# ------------------------------------------------------------------ forecasting
def predict_days(n: int = 3) -> list:
    r = bundle["ratios"]
    hist = [S.pm2, S.pm1, S.pm0]
    preds = []
    prev = weather_for(live, today)
    out = []
    for k in range(1, n + 1):
        d = today + timedelta(days=k)
        if k == 1:
            w = {key: S[f"w_{key}"] for key in FALLBACK}
            pmax, peve, mean7 = S.pmax, S.peve, S.pm7
        else:
            if live is None or d not in live.index:
                break
            w = weather_for(live, d)
            heat = "heating" if is_heating([d])[0] else "non_heating"
            pmax, peve = hist[-1] * r["max_to_mean"][heat], hist[-1] * r["evening_to_mean"][heat]
            mean7 = (S.pm7 * (8 - k) + sum(preds)) / 7      # oldest days replaced by our own predictions
        row = {"pm_lag1": hist[-1], "pm_lag2": hist[-2], "pm_mean3": float(np.mean(hist[-3:])), "pm_mean7": mean7,
               "pm_max_lag1": pmax, "pm_evening_lag1": peve, **{k2: w[k2] for k2 in FALLBACK},
               "temp_change": w["temp_mean"] - prev["temp_mean"], "pressure_change": w["pressure_mean"] - prev["pressure_mean"],
               **calendar_features([d]).iloc[0].to_dict()}
        pred = float(np.expm1(bundle["model"].predict(pd.DataFrame([row])[bundle["features"]]))[0])
        res = np.array(bundle["residuals"]["heating" if is_heating([d])[0] else "non_heating"]) * np.sqrt(k)
        lo, hi = pred * np.exp(np.quantile(res, [0.1, 0.9]))
        out.append({"date": d, "pred": pred, "lo": lo, "hi": hi, "p_alert": float(np.mean(pred * np.exp(res) >= S.thr)),
                    "temp": w["temp_mean"], "wind": w["wind_mean"], "cams": w["cams_pm25"]})
        preds.append(pred)
        hist.append(pred)
        prev = w
    return out


days = predict_days(3)

# ------------------------------------------------------------------ app header + simple navigation
st.markdown(
    '<div class="app-header"><div><div class="brand">ALMATY AIR</div>'
    f'<div class="app-title">{L["app_title"]}</div></div>'
    f'<div class="city-pill">📍 {L["city"]}</div></div>',
    unsafe_allow_html=True,
)
NAV = ["tomorrow", "outlook", "map", "history", "settings"]
NAV_LABELS = L["nav"]
st.segmented_control(
    "Раздел", NAV, key="nav", label_visibility="collapsed",
    format_func=lambda value: NAV_LABELS[NAV.index(value)],
)
page = S.nav or "tomorrow"

# ================================================================== pages
if page == "tomorrow":
    f = days[0]
    i = cat_index(f["pred"])
    if not online:
        st.info(L["offline"])
    st.markdown(
        f'<div class="hero-card">'
        f'<div class="eyebrow">{L["forecast_tomorrow"]} · {fmt_day(f["date"], L)}</div>'
        f'<div class="hero-row"><div>'
        f'<div class="pm-number">{f["pred"]:.0f}<span class="pm-unit"> µg/m³</span></div>'
        f'<div class="level-pill" style="background:{CAT_TINT[i]};color:{CAT_TEXT[i]}">{L["cats"][i]}</div>'
        f'</div><div class="hero-side">{L["expected_range"]}<br><b>{f["lo"]:.0f}–{f["hi"]:.0f} µg/m³</b></div></div>'
        f'<div class="hero-foot">{L["who_line"]}</div>'
        f'</div>',
        unsafe_allow_html=True,
    )
    metric_cols = st.columns(3)
    metric_items = [
        (L["alert_probability"], f'{f["p_alert"]:.0%}', f'{L["threshold_short"]}: {S.thr:.1f} µg/m³'),
        (L["temp_tomorrow"], f'{f["temp"]:.0f}°', L["forecast_tomorrow"]),
        (L["wind_avg"], f'{f["wind"]:.1f} м/с', L["wind_avg_help"]),
    ]
    for col, (label, value, help_text) in zip(metric_cols, metric_items):
        with col:
            st.markdown(
                f'<div class="metric-card"><div class="metric-label">{label}</div>'
                f'<div class="metric-value">{value}</div><div class="metric-help">{help_text}</div></div>',
                unsafe_allow_html=True,
            )
    st.markdown(
        f'<div class="advice-card"><div class="advice-title">{L["advice_title"]}</div>{L["advice"][i]}</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        f'<div class="source-note">{L["source_note"]}</div>',
        unsafe_allow_html=True,
    )

elif page == "outlook":
    st.markdown(f'<div class="section-title">{L["out_t"]}</div>', unsafe_allow_html=True)
    st.markdown(f'<div class="section-note">{L["outlook_note"]}</div>', unsafe_allow_html=True)
    if len(days) < 3:
        st.info(L["limited_outlook"])
    for d in days:
        i = cat_index(d["pred"])
        day_name = L["days"][d["date"].weekday()]
        month_name = L["months"][d["date"].month - 1]
        st.markdown(
            f'<div class="forecast-card"><div style="display:flex;justify-content:space-between;align-items:center;gap:12px">'
            f'<div><div class="forecast-day">{day_name}</div><div class="forecast-date">{d["date"].day} {month_name}</div>'
            f'<div class="forecast-meta">{L["cats"][i]} · {L["chance"]} {d["p_alert"]:.0%}</div></div>'
            f'<div><div class="forecast-value">{d["pred"]:.0f} <span class="forecast-unit">µg/m³</span></div>'
            f'<div class="forecast-date" style="text-align:right">{d["lo"]:.0f}–{d["hi"]:.0f} µg/m³</div></div>'
            f'</div><div class="forecast-meta">{L["temp"]} {d["temp"]:.0f}° · {L["wind"]} {d["wind"]:.1f} {L["wind_unit"]}</div></div>',
            unsafe_allow_html=True,
        )
    

elif page == "map":
    st.markdown(f'<div class="section-title">{L["map_t"]}</div>', unsafe_allow_html=True)
    st.markdown(f'<div class="section-note">{L["cities_note"]}</div>', unsafe_allow_html=True)
    METRICS = ["heating", "all", "alert"]
    metric_labels = L["metric_labels"]
    selected_metric = st.segmented_control(
        L["metric_select"], METRICS, default="heating", key="map_metric",
        label_visibility="collapsed", format_func=lambda value: metric_labels[METRICS.index(value)],
    ) or "heating"
    cs = city_stats()
    rows = []
    for city in ["Almaty", "Bishkek", "Tashkent", "Dushanbe"]:
        value = float(cs.loc[city, selected_metric])
        rows.append({L["city_column"]: CITY_KZ[city] if S.lang != "English" else city, L["value_column"]: value})
    chart_data = pd.DataFrame(rows)
    unit = L["alert_unit"] if selected_metric == "alert" else "µg/m³"
    chart = alt.Chart(chart_data).mark_bar(cornerRadiusEnd=7, color="#36a69c").encode(
        x=alt.X(f"{L['value_column']}:Q", title=unit, axis=alt.Axis(gridColor="#e8eff0")),
        y=alt.Y(f"{L['city_column']}:N", sort="-x", title=None),
        tooltip=[alt.Tooltip(f"{L['city_column']}:N"), alt.Tooltip(f"{L['value_column']}:Q", format=".1f")],
    ).properties(height=220, background="transparent")
    st.altair_chart(chart.configure_view(stroke=None), use_container_width=True)
    st.dataframe(chart_data, hide_index=True, use_container_width=True)
    st.caption(L["bishkek_note"])

elif page == "history":
    st.markdown(f'<div class="section-title">{L["hist_t"]}</div>', unsafe_allow_html=True)
    st.markdown(f'<div class="section-note">{L["hist_n"]}</div>', unsafe_allow_html=True)
    dmin, dmax = wf["date_local"].min().date(), wf["date_local"].max().date()
    default_day = min(max(date(2025, 1, 14), dmin), dmax)
    day = st.date_input(L["pick"], default_day, min_value=dmin, max_value=dmax, key="hist_day")
    sel = wf[wf["date_local"].dt.date == day]
    if not sel.empty:
        r0 = sel.iloc[0]
        cols = st.columns(3)
        for col, label, value in zip(cols, [L["actual_label"], L["model_label"], L["cams_label"]],
                                     [r0["actual"], r0["gbm"], r0["cams"]]):
            with col:
                st.metric(label, f'{value:.0f} µg/m³')
        actual_alert, model_alert = r0["actual"] >= S.thr, r0["gbm"] >= S.thr
        if actual_alert == model_alert:
            st.success(L["match_alert"] if actual_alert else L["match_no_alert"])
        elif model_alert:
            st.warning(L["false_alarm"])
        else:
            st.error(L["missed_alert"])
    else:
        st.info(L["no_history"])

    win = wf[(wf["date_local"] >= pd.Timestamp(day) - pd.Timedelta(days=21)) &
             (wf["date_local"] <= pd.Timestamp(day) + pd.Timedelta(days=21))]
    long = win.melt(id_vars="date_local", value_vars=["actual", "gbm", "cams"], var_name="s", value_name="v")
    names = {"actual": L["obs"], "gbm": L["ours"], "cams": "CAMS"}
    long["s"] = long["s"].map(names)
    chart = (alt.Chart(long).mark_line(strokeWidth=2.5).encode(
        x=alt.X("date_local:T", title=None, axis=alt.Axis(format="%d %b", labelColor="#71838a", grid=False)),
        y=alt.Y("v:Q", title=L["pm_axis"], axis=alt.Axis(labelColor="#71838a", gridColor="#e8eff0")),
        color=alt.Color("s:N", scale=alt.Scale(domain=[L["obs"], L["ours"], "CAMS"],
                                                range=["#e39a55", "#249b91", "#aab7bb"]),
                        legend=alt.Legend(orient="top", title=None)),
        tooltip=[alt.Tooltip("date_local:T", title=L["date_tooltip"]), "s:N", alt.Tooltip("v:Q", format=".1f")],
    ) + alt.Chart(pd.DataFrame({"y": [S.thr]})).mark_rule(strokeDash=[5, 4], color="#d66a61").encode(y="y:Q")
      + alt.Chart(pd.DataFrame({"d": [pd.Timestamp(day)]})).mark_rule(color="#d4a63a", strokeWidth=2).encode(x="d:T"))
    st.altair_chart(chart.properties(height=270, background="transparent").configure_view(stroke=None),
                    use_container_width=True)

    at, ap, ac = wf["actual"] >= S.thr, wf["gbm"] >= S.thr, wf["cams"] >= S.thr
    st.markdown(f"**{L['quality_title']}**")
    quality_cols = st.columns(3)
    quality_values = [
        (L["quality_found"], (at & ap).sum() / max(at.sum(), 1)),
        (L["quality_precision"], (at & ap).sum() / max(ap.sum(), 1)),
        (L["quality_cams"], (at & ac).sum() / max(at.sum(), 1)),
    ]
    for col, (label, value) in zip(quality_cols, quality_values):
        with col:
            st.metric(label, f"{value:.0%}")

else:  # settings
    st.markdown(f'<div class="section-title">{L["set_t"]}</div>', unsafe_allow_html=True)
    with st.container(border=True):
        keep(L["lang"], "lang", st.radio, options=list(T), horizontal=True)
        keep(L["thr"], "thr", st.slider, min_value=25.0, max_value=55.5, step=0.5)

    with st.expander(L["settings_pm"]):
        st.caption(L["pm_note"])
        pm_cols = st.columns(2)
        for col, (lab, key) in zip(pm_cols, [(L["today"], "pm0"), (L["yday"], "pm1"),
                                             (L["d2"], "pm2"), (L["w7"], "pm7")]):
            with col:
                keep(lab, key, st.number_input, min_value=0.0, max_value=500.0, step=1.0)
        st.caption(L["advanced_pm"])
        a, b = st.columns(2)
        with a:
            keep(L["peak_hour"], "pmax", st.number_input, min_value=0.0, max_value=1000.0, step=1.0)
        with b:
            keep(L["evening_mean"], "peve", st.number_input, min_value=0.0, max_value=1000.0, step=1.0)

    with st.expander(L["weather_inputs"]):
        weather_labels = L["weather_labels"]
        weather_cols = st.columns(2)
        for n, (key, label) in enumerate(weather_labels.items()):
            with weather_cols[n % 2]:
                keep(label, f"w_{key}", st.number_input, step=0.1)

    def refill():
        fresh = defaults_from_forecast()
        S.update(fresh)
        for key in fresh:
            S.pop("ui_" + key, None)

    st.button(L["reset_values"], on_click=refill, icon=":material/refresh:")
    with st.expander(L["about_app"]):
        st.write(L["model_line"].format(n=bundle["n_train_days"]))
        st.write(L["training_period"].format(start=bundle["trained_on"][0], end=bundle["trained_on"][1]))
        st.write(L["sources_line"])
        st.caption(L["disclaimer"])

