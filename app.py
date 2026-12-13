import os
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="SomnoAI | Uyku Bozukluğu Risk Analizi",
    page_icon="🌙",
    layout="wide",
)

MODEL_PATH = "artifacts/sleep_disorder_model.joblib"


@st.cache_resource
def load_model():
    if not os.path.exists(MODEL_PATH):
        import train
        train.train_and_evaluate()
    return joblib.load(MODEL_PATH)


model = load_model()

st.title("🌙 SomnoAI: Uyku Bozukluğu Risk Tespiti ve Yaşam Tarzı Analizi")
st.markdown(
    "Bu uygulama, yaşam tarzı ve kardiyovasküler göstergeleri **Random Forest** modeli ile analiz ederek "
    "**İnsomni (Uykusuzluk)** ve **Uyku Apnesi** riskini değerlendirir."
)
st.divider()

col_left, col_right = st.columns([1.15, 1], gap="large")

with col_left:
    st.subheader("📋 Bireysel Sağlık ve Yaşam Tarzı Bilgileri")
    c1, c2 = st.columns(2)
    with c1:
        gender = st.selectbox("Cinsiyet", ["Male", "Female"], format_func=lambda x: "Erkek" if x == "Male" else "Kadın")
        age = st.slider("Yaş", 18, 80, 38)
        occupation = st.selectbox(
            "Meslek Grubu",
            ["Software Engineer", "Doctor", "Sales Representative", "Teacher", "Nurse", "Engineer", "Accountant", "Lawyer"],
        )
        bmi_category = st.selectbox(
            "BMI Kategorisi",
            ["Normal", "Overweight", "Obese"],
            format_func=lambda x: {"Normal": "Normal Kilolu", "Overweight": "Fazla Kilolu", "Obese": "Obez"}[x],
        )
    with c2:
        sleep_duration = st.slider("Günlük Uyku Süresi (Saat)", 4.0, 10.0, 6.8, step=0.1)
        quality_of_sleep = st.slider("Öznel Uyku Kalitesi (1-10)", 1, 10, 6)
        stress_level = st.slider("Günlük Stres Seviyesi (1-10)", 1, 10, 6)
        physical_activity = st.slider("Fiziksel Aktivite (Dk/Gün)", 10, 120, 45)

    c3, c4, c5 = st.columns(3)
    with c3:
        systolic_bp = st.number_input("Büyük Tansiyon", 90, 190, 124)
    with c4:
        diastolic_bp = st.number_input("Küçük Tansiyon", 55, 120, 82)
    with c5:
        heart_rate = st.number_input("Dinlenme Nabzı", 45, 130, 72)

    daily_steps = st.slider("Günlük Adım Sayısı", 1500, 15000, 6500, step=250)

with col_right:
    st.subheader("📊 Model Tahmini ve Risk Değerlendirmesi")
    pulse_pressure = systolic_bp - diastolic_bp
    stress_sleep_ratio = round(stress_level / max(sleep_duration, 0.1), 3)

    input_df = pd.DataFrame(
        [
            {
                "Gender": gender,
                "Age": age,
                "Occupation": occupation,
                "Sleep Duration": sleep_duration,
                "Quality of Sleep": quality_of_sleep,
                "Physical Activity Level": physical_activity,
                "Stress Level": stress_level,
                "BMI Category": bmi_category,
                "Systolic BP": systolic_bp,
                "Diastolic BP": diastolic_bp,
                "Heart Rate": heart_rate,
                "Daily Steps": daily_steps,
                "Pulse Pressure": pulse_pressure,
                "Stress_Sleep_Ratio": stress_sleep_ratio,
            }
        ]
    )

    prediction = model.predict(input_df)[0]
    probabilities = model.predict_proba(input_df)[0]
    prob_map = dict(zip(model.classes_, probabilities))

    labels_tr = {
        "None": "Sağlıklı Uyku Profili (Bozukluk Saptanmadı)",
        "Insomnia": "İnsomni (Uykusuzluk) Riski",
        "Sleep Apnea": "Uyku Apnesi Riski",
    }

    if prediction == "None":
        st.success(f"**Tahmin Sonucu:** {labels_tr[prediction]}")
    elif prediction == "Insomnia":
        st.warning(f"**Tahmin Sonucu:** {labels_tr[prediction]}")
    else:
        st.error(f"**Tahmin Sonucu:** {labels_tr[prediction]}")

    prob_df = pd.DataFrame(
        {
            "Durum": ["Sağlıklı (None)", "İnsomni", "Uyku Apnesi"],
            "Olasılık (%)": [
                round(float(prob_map.get("None", 0.0)) * 100, 1),
                round(float(prob_map.get("Insomnia", 0.0)) * 100, 1),
                round(float(prob_map.get("Sleep Apnea", 0.0)) * 100, 1),
            ],
        }
    ).set_index("Durum")

    st.bar_chart(prob_df, height=240)
