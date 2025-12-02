from dotenv import load_dotenv
import os
import streamlit as st
import google.genai as genai
from google.genai import types
import json
from pathlib import Path
from datetime import datetime

# 0. НАЛАШТУВАННЯ LLM ТА БЕЗПЕКИ
# Дослідницький словник моделей (для порівняльного аналізу)
LLM_MODELS = {
    "Gemini 2.5 Flash (Швидкий/Базовий)": 'gemini-2.5-flash',
    "Gemini 2.5 Pro (Потужний/Дослідницький)": 'gemini-2.5-pro',
}

# Завантажуємо змінні середовища з файлу .env
load_dotenv() 
API_KEY = os.getenv("GEMINI_API_KEY")

# Ініціалізація клієнта Gemini
try:
    if not API_KEY:
        st.error("Помилка: Не знайдено GEMINI_API_KEY. Будь ласка, перевірте файл .env.")
        st.stop()
    client = genai.Client(api_key=API_KEY)
except Exception as e:
    st.error(f"Помилка ініціалізації Gemini: {e}")
    st.stop()

# ФУНКЦІЇ ЗБЕРЕЖЕННЯ / ЗАВАНТАЖЕННЯ ДАНИХ (Persistence)

DATA_FILE = Path("patient_data.json")

def load_data():
    """Завантажує дані стану з JSON-файлу."""
    if DATA_FILE.exists():
        try:
            with open(DATA_FILE, 'r', encoding='utf-8') as f:
                data = json.load(f)
                return data
        except json.JSONDecodeError:
            # Скидаємо файл, якщо він пошкоджений
            return {}
    return {}

def save_data(data):
    """Зберігає дані стану у JSON-файл."""
    try:
        # Для JSON-серіалізації: pain_history було видалено
        data_to_save = {
            'data_collected': data.get('data_collected'),
            'rehab_plan': data.get('rehab_plan'),
            'patient_data': data.get('patient_data'),
            'correction_output': data.get('correction_output'),
            'last_classification': data.get('last_classification'),
            # 'pain_history' більше не зберігається
        }
        # ensure_ascii=False дозволяє коректно зберігати кирилицю
        with open(DATA_FILE, 'w', encoding='utf-8') as f:
            json.dump(data_to_save, f, indent=4, ensure_ascii=False)
        st.sidebar.success("Дані успішно збережено!")
    except Exception as e:
        st.sidebar.error(f"Помилка при збереженні даних: {e}")

def reset_profile():
    """Скидає стан Streamlit та видаляє файл даних."""
    st.session_state['data_collected'] = False
    st.session_state['rehab_plan'] = None
    st.session_state['patient_data'] = {}
    st.session_state['correction_output'] = None
    st.session_state['last_classification'] = None
    
    # Видаляємо файл даних
    if DATA_FILE.exists():
        try:
            os.remove(DATA_FILE)
        except OSError as e:
            st.error(f"Помилка видалення файлу даних: {e}")
    
    st.rerun() 

# ФУНКЦІЇ LLM-АГЕНТІВ (МОДУЛЬ 2 та 3)
# МОДУЛЬ 2: ГЕНЕРАТОР ПЛАНУ
def generate_rehab_plan(patient_data, model_name):
    """Генерує детальний тижневий план реабілітації."""
    
    # SYSTEM PROMPT: Визначає роль агента та жорсткі правила формату (ТАБЛИЦЯ)
    system_prompt = f"""
Ви — висококваліфікований **кінезіотерапевт (Kinesis AI)**. 
Ваша мета — генерувати безпечний, реалістичний та індивідуальний план реабілітації на 7 днів.

**Обов'язкові правила та обмеження:**
1. **Тон:** Використовуйте заохочувальний, позитивний та професійний тон.
2. **Діагнози:** Категорично заборонено ставити медичні діагнози.
3. **Мова:** Українська.
4. **ЖОРСТКИЙ ФОРМАТ ВИВОДУ:** Весь план повинен бути представлений як **ОДНА Markdown-таблиця**. 
   - **Обов'язкові Стовпці:** "День", "Вправа", "Підходи", "Повторення/Час", "Інструкції та Безпека".
   - **Правило формату:** Уникайте перенесення рядків всередині комірок, щоб забезпечити чистий Markdown.
5. **Вступний текст:** Розпочніть відповідь з короткого вступного абзацу (1-2 речення) перед самою таблицею.
"""
    user_prompt = f"""
Створіть тижневий план вправ, використовуючи надані дані:
- **Ім'я пацієнта:** {patient_data['name']}
- **Діагноз/Травма:** {patient_data['diagnosis']}
- **Стадія реабілітації:** {patient_data['stage']}
- **Рівень болю (1-10):** {patient_data['pain']}
- **Ціль на тиждень:** {patient_data['goal']}

Враховуючи рівень болю {patient_data['pain']}/10, забезпечте низьку інтенсивність. Надайте план у форматі чистої Markdown-таблиці.
"""
    
    try:
        with st.spinner(f" Реабілітолог Kinesis AI ({model_name}) формує план..."):
            config = types.GenerateContentConfig(
                system_instruction=system_prompt,
                temperature=0.7
            )
            response = client.models.generate_content(
                model=model_name,
                contents=[user_prompt],
                config=config,
            )
            return response.text
    except Exception as e:
        st.error(f"Помилка при зверненні до Gemini API: {e}")
        st.warning(f"Спробуйте змінити модель у режимі дослідника. Модель {model_name} могла бути недоступна.")
        return None

# МОДУЛЬ 3: КОНСУЛЬТАНТ-КОРЕКТОР
def correct_rehab_plan(patient_data, current_plan, user_feedback, model_name):
    """Генерує коригуючу рекомендацію та поради на основі фідбеку пацієнта."""
    
    # SYSTEM PROMPT для Коректора: Аналіз + ТІЛЬКИ Поради + КЛАСИФІКАЦІЯ
    system_prompt = f"""
Ви — висококваліфікований **AI-коректор (Kinesis AI)**. 
Ваша мета — проаналізувати звіт пацієнта та надати чітку, безпечну, індивідуальну рекомендацію.

**ОБОВ'ЯЗКОВИЙ ПЕРШИЙ РЯДОК (КЛАСИФІКАЦІЯ):**
На основі фідбеку пацієнта, ви повинні **В ПЕРШОМУ РЯДКУ ВИВОДУ** класифікувати загальний настрій / стан пацієнта на одну з трьох категорій:
- **КЛАСИФІКАЦІЯ: ПОЗИТИВНИЙ** (якщо звіт про успіх, покращення, відсутність болю)
- **КЛАСИФІКАЦІЯ: НЕГАТИВНИЙ** (якщо звіт про сильний біль, погіршення, неможливість виконання)
- **КЛАСИФІКАЦІЯ: НЕЙТРАЛЬНИЙ** (якщо звіт звичайний, без суттєвих змін)
Саме в такому форматі.

**Правила виводу:**
1. **Формат:** Вся відповідь має бути у форматі Markdown-списку та абзаців.
2. **Аналіз:** Розпочніть з короткого аналізу ситуації.
3. **Чіткі Дії (Корекція):** Надайте конкретні вказівки, наприклад:
   - "Сьогодні обов'язково забезпечте спокій, без вправ."
   - "Наступні 3 дні замість вправи 'Х' виконуйте 'Y'."
   - "Знизьте кількість повторень на 30%."
   - "Якщо біль не проходить, негайно зверніться до лікаря."
4. **Не генерувати Таблицю:** КАТЕГОРИЧНО ЗАБОРОНЕНО генерувати нові, повні 7-денні таблиці. Ви надаєте лише поради та корекції до поточного плану.
"""
    user_prompt = f"""
Проаналізуйте наступну ситуацію та надайте корекцію:

**ПОЧАТКОВІ ДАНІ ПАЦІЄНТА:**
Діагноз: {patient_data['diagnosis']}
Стадія: {patient_data['stage']}
Рівень болю на початку: {patient_data['pain']}/10

**ПОТОЧНИЙ ПЛАН (який виконувався):**
{current_plan}

**ЩОДЕННИЙ ЗВІТ ПАЦІЄНТА (ФІДБЕК):**
{user_feedback}

Сформулюйте аналіз, чітку дію та поради на майбутнє у форматі конструктивної відповіді.
"""
    
    try:
        with st.spinner(f" Ваш реабілітолог аналізує фідбек та формує корекцію ({model_name})..."):
            config = types.GenerateContentConfig(
                system_instruction=system_prompt,
                temperature=0.6
            )
            response = client.models.generate_content(
                model=model_name,
                contents=[user_prompt],
                config=config,
            )
            return response.text
    except Exception as e:
        st.error(f"Помилка при корекції плану через Gemini API: {e}")
        st.warning(f"Спробуйте змінити модель у режимі дослідника. Модель {model_name} могла бути недоступна.")
        return None

def process_llm_correction(llm_output):
    """Виділяє класифікацію з LLM-відповіді."""
    classification = "НЕЙТРАЛЬНА" # Default
    content = llm_output

    if llm_output:
        lines = llm_output.split('\n')
        first_line = lines[0].strip()
        
        if first_line.startswith("КЛАСИФІКАЦІЯ:"):
            classification = first_line.replace("КЛАСИФІКАЦІЯ:", "").strip().upper()
            content = '\n'.join(lines[1:]).strip() # Решта тексту
    
    return classification, content

# 4. STREAMLIT ІНТЕРФЕЙС (МОДУЛЬ 1)

# Завантажуємо попередньо збережені дані
saved_data = load_data()

# Ініціалізація session_state, використовуючи збережені дані
if 'data_collected' not in st.session_state:
    st.session_state['data_collected'] = saved_data.get('data_collected', False)
if 'rehab_plan' not in st.session_state:
    st.session_state['rehab_plan'] = saved_data.get('rehab_plan', None)
if 'patient_data' not in st.session_state:
    st.session_state['patient_data'] = saved_data.get('patient_data', {})
if 'correction_output' not in st.session_state:
    st.session_state['correction_output'] = saved_data.get('correction_output', None)
if 'last_classification' not in st.session_state:
    st.session_state['last_classification'] = saved_data.get('last_classification', None)
if 'pain_history' not in st.session_state:
    st.session_state['pain_history'] = saved_data.get('pain_history', {})


# --- CUSTOM CSS ДЛЯ ТЕМНОЇ ТЕМИ ---
st.markdown(
    """
    <style>
    .stApp {
        background-color: #0E1117; 
        color: #FAFAFA;
    }
    /* Стилізація заголовків та тексту */
    h1, h2, h3, h4, .stText, .stMarkdown {
        color: #FAFAFA;
        font-family: sans-serif;
    }
    /* Стилізація полів вводу Streamlit (нативних) */

        background-color: #0E1117 !important; 
        border-color: #34495E !important; 
        color: #FAFAFA !important;
    }
    /* Стилізація кнопок */
    .stButton > button {
        background-color: #3498DB; 
        color: white;
        border-radius: 0.25rem; 
        padding: 0.5rem 1rem;
        font-weight: bold;
    }
    /* Забезпечення однакового розміру та вирівнювання для ВСІХ полів вводу */
    .stTextInput input, .stTextArea textarea {
        font-size: 1rem;
        font-family: sans-serif;
        text-align: left; 
    }
    </style>
    """, unsafe_allow_html=True
)
# --- КІНЕЦЬ CUSTOM CSS ---


st.set_page_config(
    layout="wide",
    page_title="Kinesis AI: Інтелектуальний Планувальник Реабілітації"
)

st.title("Kinesis AI: Адаптивний Реабілітаційний Агент")
st.markdown("---")

# --- БІЧНА ПАНЕЛЬ (SIDEBAR) ---
st.sidebar.title("Керування Профілем")
st.sidebar.markdown("---")
if st.sidebar.button("Скинути Профіль та Дані", help="Очистити всі збережені дані та почати з початку."):
    reset_profile()
st.sidebar.markdown("---")

# --- РЕЖИМ ДОСЛІДНИКА (СЕКЦІЯ ЛИШЕ ДЛЯ РОЗРОБНИК) ---
st.sidebar.title("Режим Дослідника (Developer Mode)")
research_mode = st.sidebar.checkbox("Увімкнути Вибір Моделі")

selected_model_key = list(LLM_MODELS.keys())[0] # Модель за замовчуванням
if research_mode:
    selected_model_key = st.sidebar.selectbox(
        "Оберіть Модель для Тестування:", 
        list(LLM_MODELS.keys()),
        key="model_selector"
    )
    st.sidebar.markdown(f"**Поточний LLM:** `{LLM_MODELS[selected_model_key]}`")

# Визначення фінальної назви моделі
FINAL_MODEL_NAME = LLM_MODELS[selected_model_key]


# --- ФОРМА ВВОДУ (МОДУЛЬ 1) ---
st.header("📋 Введення Початкових Даних")

# Заготовки для default values
diagnosis_default = st.session_state['patient_data'].get('diagnosis', 'Детальний опис травми або діагноз...')
goal_default = st.session_state['patient_data'].get('goal', 'Збільшити амплітуду руху та знизити больові відчуття.')

with st.form("patient_data_form"):
    
    st.subheader("1. Основна інформація")
    
    # 1. Ім'я пацієнта
    patient_name = st.text_input("Ім'я пацієнта (Обов'язково):", 
                                value=st.session_state['patient_data'].get('name', ''), 
                                key="name_input")
    
    # 2. Діагноз/Опис Травми (st.text_area)
    st.markdown("**Детальний Діагноз / Опис Травми:**")
    injury_diagnosis = st.text_area("Введіть детальний Діагноз / Опис Травми:", 
                                    help="Вкажіть точний діагноз, якщо відомий, та ділянку тіла.",
                                    value=diagnosis_default,
                                    key="diagnosis_input")


    # 3. Стадія реабілітації
    rehab_stage = st.selectbox(
        "Стадія реабілітації:",
        ["Гостра (тільки початок)", "Підгостра (перші тижні)", "Відновна (основний етап)"],
        index=["Гостра (тільки початок)", "Підгостра (перші тижні)", "Відновна (основний етап)"].index(st.session_state['patient_data'].get('stage', 'Гостра (тільки початок)')),
        key="stage_input"
    )

    st.subheader("2. Поточний стан та цілі")

    # 4. Рівень болю
    pain_level = st.slider(
        "Поточний Рівень Болю (за шкалою від 0 до 10):", 
        min_value=0, 
        max_value=10, 
        step=1, 
        value=st.session_state['patient_data'].get('pain', 3),
        key="pain_input"
    )

    # 5. Ціль на Тиждень (st.text_input)
    st.markdown("**Чітка Ціль на Цей Тиждень:**")
    weekly_goal = st.text_input(
        "Введіть Чітку Ціль на Цей Тиждень:", 
        value=goal_default,
        key="goal_input"
    )
    
    submit_button = st.form_submit_button("ЗБЕРЕГТИ ДАНІ та СФОРМУВАТИ ПЛАН")


# --- ЛОГІКА ОБРОБКИ ФОРМИ ТА ВИКЛИК GEMINI АГЕНТА (МОДУЛЬ 2) ---
if submit_button:
    
    if not patient_name or not injury_diagnosis:
        st.error("Будь ласка, введіть Ім'я пацієнта та Діагноз для продовження.")
        st.session_state['data_collected'] = False
    else:
        # Збереження всіх даних у st.session_state
        st.session_state['patient_data'] = {
            'name': patient_name,
            'diagnosis': injury_diagnosis,
            'stage': rehab_stage,
            'pain': pain_level,
            'goal': weekly_goal 
        }
        st.session_state['data_collected'] = True
        st.session_state['correction_output'] = None # Скидаємо корекцію при генерації нового плану
        st.session_state['last_classification'] = None # Скидаємо класифікацію
        
        # Виклик LLM-агента для генерації плану
        generated_plan = generate_rehab_plan(st.session_state['patient_data'], FINAL_MODEL_NAME)
        
        if generated_plan:
            st.session_state['rehab_plan'] = generated_plan
            st.success("✅ План реабілітації успішно сформовано агентом Kinesis AI!")
            # ЗБЕРІГАННЯ ДАНИХ ПІСЛЯ УСПІШНОЇ ГЕНЕРАЦІЇ
            save_data(st.session_state)


# 5. ВІДОБРАЖЕННЯ РЕЗУЛЬТАТІВ та ФІДБЕК (МОДУЛЬ 3)
if st.session_state['data_collected']:
    st.markdown("---")
    st.header(f"📝 Індивідуальний План для {st.session_state['patient_data']['name']}")
    
    # Виводимо деталі пацієнта
    col1, col2, col3 = st.columns(3)
    with col1: st.metric("Стадія", st.session_state['patient_data']['stage'])
    with col2: st.metric("Базовий рівень болю", st.session_state['patient_data']['pain'])
    with col3: st.metric("Ціль на тиждень", st.session_state['patient_data']['goal'])
    st.info(f"Діагноз: {st.session_state['patient_data']['diagnosis']}")
    
    # --- ВИВІД ЗГЕНЕРОВАНОГО ПЛАНУ (МОДУЛЬ 2) ---
    if st.session_state['rehab_plan']:
        st.subheader("Поточний Тижневий План Реабілітації:")
        
        # Експорт Плану (Markdown)
        st.download_button(
            label="📤 Завантажити План (Markdown)",
            data=st.session_state['rehab_plan'],
            file_name=f"Rehab_Plan_{st.session_state['patient_data']['name']}_{datetime.now().strftime('%Y%m%d')}.md",
            mime="text/markdown",
            help="Зберегти поточний тижневий план реабілітації у файл Markdown."
        )
        
        st.markdown(st.session_state['rehab_plan']) # Виводимо поточну версію (або оригінал, або скориговану)
        
        st.markdown("---")
        st.header("🔄 Корекція та Адаптація")
        
        # --- ФОРМА ФІДБЕКУ (МОДУЛЬ 3: ІНТЕРФЕЙС) ---
        with st.form("feedback_form"):
            user_feedback = st.text_area(
                "Щоденний звіт пацієнта:",
                value="Введіть звіт про виконання плану...",
                key="feedback_input"
            )

            correct_button = st.form_submit_button("Надіслати звіт та отримати корекцію на сьогодні")
            
            if correct_button:
                
                if user_feedback and user_feedback != "Введіть звіт про виконання плану..." and st.session_state['rehab_plan']:
                    # 1. Виклик LLM-агента для корекції
                    raw_correction_output = correct_rehab_plan(
                        st.session_state['patient_data'], 
                        st.session_state['rehab_plan'], 
                        user_feedback,
                        FINAL_MODEL_NAME # Передаємо обрану модель
                    )
                    
                    if raw_correction_output:
                        # 2. Обробка виводу для виділення класифікації
                        classification, clean_output = process_llm_correction(raw_correction_output)
                        
                        # 3. Збереження історії болю та фідбеку
                        # Логіка історії болю видалена, зберігаємо лише класифікацію
                        
                        # 4. Зберігаємо чистий вивід та оновлюємо дані
                        st.session_state['correction_output'] = clean_output
                        st.session_state['last_classification'] = classification
                        save_data(st.session_state)
                        st.success("✅ Аналіз та рекомендації успішно застосовані!")
                            
                else:
                    st.warning("Будь ласка, введіть звіт та переконайтеся, що початковий план згенеровано.")
                    
        # --- ВІДОБРАЖЕННЯ РЕЗУЛЬТАТІВ (МОДУЛЬ 3: ВІДОБРАЖЕННЯ) ---
        if st.session_state['correction_output']:
            
            # 1. Відображення класифікації настрою
            classification = st.session_state.get('last_classification', 'НЕЙТРАЛЬНА')
            if classification == 'ПОЗИТИВНИЙ':
                st.success(f"😊 Настрій пацієнта: **{classification}**", icon="📈")
            elif classification == 'НЕГАТИВНИЙ':
                st.error(f"😢 Настрій пацієнта: **{classification}**", icon="🚨")
            else:
                st.info(f"😐 Настрій пацієнта: **{classification}**", icon="🔔")

            # 2. Відображення корекції
            st.subheader("💡 Рекомендація та Аналіз від Консультанта Kinesis AI:")
            st.markdown(st.session_state['correction_output'])