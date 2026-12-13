import os
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score

RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)


def create_dataset(csv_path="data/sleep_health_lifestyle.csv"):
    os.makedirs("data", exist_ok=True)
    n_samples = 600
    genders = np.random.choice(["Male", "Female"], size=n_samples, p=[0.51, 0.49])
    ages = np.random.randint(25, 62, size=n_samples)
    occupations = np.random.choice(
        ["Software Engineer", "Doctor", "Sales Representative", "Teacher", "Nurse", "Engineer", "Accountant", "Lawyer"],
        size=n_samples,
    )
    sleep_duration = np.round(np.random.normal(7.1, 0.85, size=n_samples).clip(4.8, 9.2), 1)
    quality_of_sleep = np.clip(np.round(sleep_duration * 1.15 - np.random.normal(0.8, 0.7, size=n_samples)), 3, 10).astype(int)
    physical_activity = np.random.randint(25, 95, size=n_samples)
    stress_level = np.clip(np.round(11.5 - sleep_duration * 0.85 + np.random.normal(0, 1.1, size=n_samples)), 2, 9).astype(int)
    bmi_categories = np.random.choice(["Normal", "Overweight", "Obese"], size=n_samples, p=[0.48, 0.37, 0.15])

    systolic, diastolic, heart_rate, daily_steps, disorders = [], [], [], [], []
    for i in range(n_samples):
        bmi = bmi_categories[i]
        stress = stress_level[i]
        s_dur = sleep_duration[i]
        act = physical_activity[i]
        age = ages[i]

        sys_val = int(115 + (12 if bmi == "Overweight" else (22 if bmi == "Obese" else 0)) + (stress - 5) * 1.8 + (age - 35) * 0.25 + np.random.normal(0, 4))
        dia_val = int(sys_val * 0.66 + np.random.normal(0, 3))
        hr_val = int(np.clip(66 + (stress - 4) * 2.1 - (act - 50) * 0.12 + np.random.normal(0, 3), 55, 98))
        steps_val = int(np.clip(3500 + act * 75 + np.random.normal(0, 700), 2500, 12000))

        systolic.append(sys_val)
        diastolic.append(dia_val)
        heart_rate.append(hr_val)
        daily_steps.append(steps_val)

        apnea_score = (2.4 if bmi in ["Overweight", "Obese"] else -1.2) + (1.8 if sys_val >= 132 else -0.5) + (0.9 if age >= 44 else 0.0) + np.random.normal(0, 0.65)
        insomnia_score = (2.2 if stress >= 7 else -0.6) + (2.0 if s_dur <= 6.2 else -0.8) + (1.1 if quality_of_sleep[i] <= 5 else 0.0) + np.random.normal(0, 0.65)

        if apnea_score > 2.3 and apnea_score >= insomnia_score:
            disorders.append("Sleep Apnea")
        elif insomnia_score > 2.1:
            disorders.append("Insomnia")
        else:
            disorders.append("None")

    df = pd.DataFrame(
        {
            "Gender": genders,
            "Age": ages,
            "Occupation": occupations,
            "Sleep Duration": sleep_duration,
            "Quality of Sleep": quality_of_sleep,
            "Physical Activity Level": physical_activity,
            "Stress Level": stress_level,
            "BMI Category": bmi_categories,
            "Systolic BP": systolic,
            "Diastolic BP": diastolic,
            "Heart Rate": heart_rate,
            "Daily Steps": daily_steps,
            "Sleep Disorder": disorders,
        }
    )
    df.to_csv(csv_path, index=False)
    return df


def train_and_evaluate():
    os.makedirs("artifacts", exist_ok=True)
    df = create_dataset()
    df["Pulse Pressure"] = df["Systolic BP"] - df["Diastolic BP"]
    df["Stress_Sleep_Ratio"] = np.round(df["Stress Level"] / df["Sleep Duration"], 3)

    X = df.drop(columns=["Sleep Disorder"])
    y = df["Sleep Disorder"]

    cat_cols = ["Gender", "Occupation", "BMI Category"]
    num_cols = [c for c in X.columns if c not in cat_cols]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, stratify=y, random_state=RANDOM_STATE)

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
        ]
    )

    model = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", RandomForestClassifier(n_estimators=250, max_depth=10, class_weight="balanced", random_state=RANDOM_STATE)),
        ]
    )
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    print(f"Test Accuracy: {accuracy_score(y_test, preds):.4f} | Macro-F1: {f1_score(y_test, preds, average='macro'):.4f}")
    joblib.dump(model, "artifacts/sleep_disorder_model.joblib")


if __name__ == "__main__":
    train_and_evaluate()
