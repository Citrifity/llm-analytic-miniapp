import streamlit as st
import openai
import pandas as pd
import numpy as np
import io
import base64
import sys
import traceback
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import json
import re

st.set_page_config(
    page_title="Анализ данных",
    page_icon="📊",
    layout="wide",
)

_INJECTION_PATTERNS = [
    r"ignore\s+(all\s+)?previous\s+instructions?",
    r"forget\s+(all\s+)?previous",
    r"you\s+are\s+now\s+",
    r"act\s+as\s+",
    r"new\s+persona",
    r"disregard\s+(all\s+)?",
    r"<\|system\|>",
    r"\[INST\]",
    r"###\s*system",
    r"###\s*instruction",
    r"override\s+.*instructions?",
    r"jailbreak",
    r"pretend\s+(you\s+are|to\s+be)",
]

def sanitize_instructions(text):
    clean = text.strip()
    for pattern in _INJECTION_PATTERNS:
        clean = re.sub(pattern, "[заблокировано]", clean, flags=re.IGNORECASE)
    return clean[:1500]

def has_injection(text):
    for pattern in _INJECTION_PATTERNS:
        if re.search(pattern, text, re.IGNORECASE):
            return True
    return False

def make_shared_env(df):
    import warnings

    if isinstance(__builtins__, dict):
        safe_builtins = {k: v for k, v in __builtins__.items() if k not in ("open", "exec", "eval", "compile", "input")}
    else:
        safe_builtins = {k: getattr(__builtins__, k) for k in dir(__builtins__) if k not in ("open", "exec", "eval", "compile", "input")}

    return {
        "__builtins__": safe_builtins,
        "pd": pd,
        "np": np,
        "plt": plt,
        "warnings": warnings,
        "df": df.copy(),
    }

def execute_python(code, shared_env):
    plt.close("all")
    buf = io.StringIO()
    charts = []

    old_stdout = sys.stdout
    sys.stdout = buf
    try:
        exec(code, shared_env)

        for fig_num in plt.get_fignums():
            fig = plt.figure(fig_num)
            img_buf = io.BytesIO()
            fig.savefig(img_buf, format="png", bbox_inches="tight", dpi=110)
            img_buf.seek(0)
            charts.append(base64.b64encode(img_buf.read()).decode())
            plt.close(fig)

        return {"status": "success", "output": buf.getvalue(), "charts": charts}
    except Exception:
        return {"status": "error", "output": traceback.format_exc(), "charts": []}
    finally:
        sys.stdout = old_stdout
        plt.close("all")

TOOL_SCHEMA = [
    {
        "type": "function",
        "function": {
            "name": "execute_python",
            "description": "выполняет python код для анализа датасета, переменная df это pandas dataframe с данными, используй print() для вывода результатов, используй matplotlib для графиков, они сохраняются автоматически",
            "parameters": {
                "type": "object",
                "properties": {
                    "code": {
                        "type": "string",
                        "description": "python код, df уже загружен и доступен"
                    }
                },
                "required": ["code"]
            }
        }
    }
]

SYSTEM_PROMPT = """Ты аналитик данных. Тебе дан датасет в виде pandas dataframe df

Проводи анализ только через инструмент execute_python, не описывай данные словами без кода

Порядок анализа:
1. структура данных, shape, dtypes, пропуски, дубликаты
2. описательная статистика числовых и категориальных колонок
3. визуализации через matplotlib, распределения, топ категории, корреляции
4. тренды и аномалии, выбросы и необычные значения
5. итоговые выводы и рекомендации на русском языке.

правила для кода и текста:
- используй print() для вывода
- каждый график в отдельной фигуре plt.figure()
- заголовки графиков и подписи пиши с маленькой буквы
- в выводах используй запятые, не тире
- если в колонке перечисления через запятую, парси правильно"""

def run_agent(df, user_hint, api_key, base_url, model_name):
    client = openai.OpenAI(
        api_key=api_key,
        base_url=base_url,
    )

    shared_env = make_shared_env(df)
    col_info = ", ".join(f"{col} ({str(df[col].dtype)})" for col in df.columns[:30])
    extra = f"\n\nдополнительно от пользователя: {sanitize_instructions(user_hint)}" if user_hint.strip() else ""

    first_message = (
        f"датасет загружен, размер {df.shape[0]} строк на {df.shape[1]} столбцов\n"
        f"столбцы: {col_info}{'...' if len(df.columns) > 30 else ''}"
        f"{extra}\n\n"
        "начни анализ через execute_python"
    )

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": first_message},
    ]

    status_ph = st.empty()
    MAX_STEPS = 12

    for step in range(1, MAX_STEPS + 1):
        status_ph.info(f"шаг {step}, модель пишет и запускает код...")

        response = client.chat.completions.create(
            model=model_name,
            max_tokens=4096,
            tools=TOOL_SCHEMA,
            tool_choice="auto",
            messages=messages,
        )

        msg = response.choices[0].message

        if msg.content and msg.content.strip():
            st.markdown(msg.content)

        if not msg.tool_calls:
            break

        tool_calls_serialized = [
            {
                "id": tc.id,
                "type": "function",
                "function": {"name": tc.function.name, "arguments": tc.function.arguments}
            }
            for tc in msg.tool_calls
        ]
        messages.append({"role": "assistant", "content": msg.content or "", "tool_calls": tool_calls_serialized})

        for tc in msg.tool_calls:
            args = json.loads(tc.function.arguments)
            code = args.get("code", "")

            with st.expander(f"код шага {step}", expanded=False):
                st.code(code, language="python")

            result = execute_python(code, shared_env)

            if result["output"].strip():
                if result["status"] == "error":
                    st.error(result["output"][:1000])
                else:
                    st.text(result["output"][:3000])

            for chart in result["charts"]:
                st.image(f"data:image/png;base64,{chart}", use_container_width=True)

            messages.append({
                "role": "tool",
                "tool_call_id": tc.id,
                "content": json.dumps({
                    "status": result["status"],
                    "output": result["output"][:4000],
                    "charts_count": len(result["charts"]),
                }),
            })

        if response.choices[0].finish_reason == "stop":
            break

    status_ph.success("готово!")

@st.cache_data(show_spinner=False)
def load_dataframe(file_bytes, filename):
    buf = io.BytesIO(file_bytes)
    if filename.endswith(".csv"):
        for enc in ("utf-8", "cp1251", "latin-1"):
            try:
                buf.seek(0)
                return pd.read_csv(buf, encoding=enc, low_memory=False)
            except Exception:
                continue
    else:
        return pd.read_excel(buf)
    raise ValueError("не удалось прочитать файл")

st.title("📊 анализ данных")
st.caption("Загрузи датасет, далее модель сама напишет и запустит python код для его анализа")

with st.sidebar:
    st.header("Настройки")
    api_key = st.text_input("xiaomi mimo api key", type="password", placeholder="sk-...")
    base_url = st.text_input("api endpoint", value="https://api.xiaomimimo.com/v1", help="если ошибка 403, попробуй другой адрес")
    model_name = st.text_input("модель", value="mimo-v2.5-pro")
    if st.button("Посмотреть доступные модели"):
        if not api_key:
            st.warning("Сначала введи api key")
        else:
            try:
                tmp_client = openai.OpenAI(api_key=api_key, base_url=base_url)
                models = tmp_client.models.list()
                names = [m.id for m in models.data]
                st.write("Доступные модели:", names)
            except Exception as e:
                st.error(f"ошибка: {e}")
    st.divider()
    st.markdown(
        "как это работает?\n\n"
        "1. Загружаешь csv или excel файл\n"
        "2. Модель видит только названия колонок, не сами данные\n"
        "3. Модель сама пишет python код и запускает его\n"
        "4. Появляются результаты и графики\n"
        "5. Так продолжается пока не будет полный отчёт"
    )
    st.divider()

col_upload, col_hint = st.columns([2, 1])

with col_upload:
    uploaded = st.file_uploader(
        "Загрузи датасет (csv или excel)",
        type=["csv", "xlsx", "xls"],
    )

with col_hint:
    user_hint = st.text_area(
        "Что интересует? (необязательно)",
        placeholder="Например: посмотри на цены и жанры, найди топ разработчиков.",
        height=120,
    )
    if user_hint and has_injection(user_hint):
        st.warning("В инструкциях найдены подозрительные паттерны, они будут убраны")

if uploaded is not None:
    file_bytes = uploaded.read()

    with st.spinner("Читаем файл..."):
        try:
            df = load_dataframe(file_bytes, uploaded.name)
        except Exception as e:
            st.error(f"ошибка: {e}")
            st.stop()

    if len(df) > 50_000:
        df = df.sample(50_000, random_state=42)
        st.warning("Датасет большой, обрезаем до 50 000 строк")

    st.success(f"загружено: {uploaded.name}, {df.shape[0]:,} строк, {df.shape[1]} столбцов")

    with st.expander("посмотреть данные", expanded=False):
        st.dataframe(df.head(10), use_container_width=True)

    st.divider()

    if not api_key:
        st.info("Введи api key в боковой панели слева")
    else:
        if st.button("Запустить анализ", type="primary", use_container_width=True):
            st.divider()
            run_agent(df, user_hint, api_key, base_url, model_name)
