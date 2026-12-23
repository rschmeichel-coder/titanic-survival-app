"""Titanic Survival App: built with the same structure as the class example.

Run:     streamlit run main.py
Deploy:  push (main.py, models/, data/, requirements.txt) to GitHub,
         then share.streamlit.io -> Create app -> entry point main.py.
The model is trained by scripts/train_model.py; this app only loads it.
"""
from pathlib import Path

import joblib
import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(page_title="Titanic Survival App", page_icon="🚢",
                   layout="wide")

st.title("Titanic Survival App 🚢")
st.write("Explore the Titanic dataset, then predict whether a passenger "
         "**survived** or **did not survive**.")
st.markdown("Data: *Titanic - Machine Learning from Disaster* (Kaggle, `train.csv`)")

# ---- 1. Data & EDA ---------------------------------------------------

HERE = Path(__file__).parent


@st.cache_data
def load_data():
    return pd.read_csv(HERE / "data" / "train.csv")


df = load_data()
st.dataframe(df, hide_index=True, height=250)

col1, col2, col3 = st.columns(3)
col1.metric("Passengers", len(df))
col2.metric("Survival rate", f"{df['Survived'].mean():.1%}")
col3.metric("Missing values", int(df.isna().sum().sum()))

tab_sex, tab_pclass, tab_predict = st.tabs(
    ["Survival by Sex", "Survival by Pclass", "Predict survival"]
)


def explain(why, what, so_what):
    st.info(f"**WHY this chart?** {why}\n\n"
            f"**WHAT it shows:** {what}\n\n"
            f"**SO WHAT?** {so_what}")


with tab_sex:
    sex_rate = (df.groupby("Sex", as_index=False)["Survived"]
                  .mean()
                  .assign(rate=lambda d: d["Survived"] * 100))
    st.plotly_chart(
        px.bar(sex_rate, x="Sex", y="rate", color="Sex",
               text=sex_rate["rate"].map("{:.1f}%".format),
               labels={"rate": "Survival rate (%)"},
               range_y=[0, 100]),
        use_container_width=True,
    )
    female_r = sex_rate.loc[sex_rate["Sex"] == "female", "rate"].iloc[0]
    male_r = sex_rate.loc[sex_rate["Sex"] == "male", "rate"].iloc[0]
    explain(
        why="Check whether sex strongly affects survival.",
        what=f"Female survival rate is {female_r:.1f}%, while male is only {male_r:.1f}%.",
        so_what="Sex is one of the strongest predictors in the model.",
    )

with tab_pclass:
    pclass_rate = (df.groupby("Pclass", as_index=False)["Survived"]
                     .mean()
                     .assign(rate=lambda d: d["Survived"] * 100,
                             Pclass=lambda d: d["Pclass"].astype(str)))
    st.plotly_chart(
        px.bar(pclass_rate, x="Pclass", y="rate", color="Pclass",
               text=pclass_rate["rate"].map("{:.1f}%".format),
               labels={"Pclass": "Passenger Class", "rate": "Survival rate (%)"},
               range_y=[0, 100]),
        use_container_width=True,
    )
    c1_r = pclass_rate.loc[pclass_rate["Pclass"] == "1", "rate"].iloc[0]
    c3_r = pclass_rate.loc[pclass_rate["Pclass"] == "3", "rate"].iloc[0]
    explain(
        why="Compare survival across ticket classes.",
        what=f"Class 1 survived at {c1_r:.1f}%, compared to {c3_r:.1f}% in Class 3.",
        so_what="Socio-economic status (Pclass) matters a lot for prediction.",
    )

# ---- 2. Load model & Predict -----------------------------------------

MODELS = HERE / "models"
if not (MODELS / "titanic.joblib").exists():
    st.error("No model file in models/. Run `python scripts/train_model.py` first.")
    st.stop()


@st.cache_resource
def load_model():
    return joblib.load(MODELS / "titanic.joblib")


model = load_model()


def prepare(values, fitted_model):
    """Same steps as scripts/train_model.py: get_dummies, same columns."""
    X = pd.get_dummies(pd.DataFrame([values]), columns=["Sex", "Embarked"], dtype=int)
    return X.reindex(columns=fitted_model.feature_names_in_, fill_value=0)


with tab_predict:
    with st.form("titanic_form"):
        left, right = st.columns(2)
        pclass = left.selectbox("Passenger Class (Pclass)", [1, 2, 3], index=None)
        sex = right.selectbox("Sex", ["female", "male"], index=None)
        age = left.number_input("Age (years)", min_value=0.0, max_value=120.0, value=None)
        sibsp = right.number_input("SibSp (siblings/spouses aboard)", min_value=0, step=1, value=None)
        parch = left.number_input("Parch (parents/children aboard)", min_value=0, step=1, value=None)
        fare = right.number_input("Fare (£ GBP)", min_value=0.0, value=None)
        embarked = left.selectbox(
            "Embarked (port of embarkation)",
            ["C", "Q", "S"],
            index=None,
            format_func=lambda x: {"C": "C - Cherbourg", "Q": "Q - Queenstown", "S": "S - Southampton"}[x],
        )
        submitted = st.form_submit_button("Predict survival")

    values = {
        "Pclass": pclass,
        "Sex": sex,
        "Age": age,
        "SibSp": sibsp,
        "Parch": parch,
        "Fare": fare,
        "Embarked": embarked,
    }
    ready = submitted and None not in values.values()
    if submitted and not ready:
        st.error("Please fill in every field.")

    if ready:
        X_new = prepare(values, model)
        pred = model.predict(X_new)[0]
        proba = model.predict_proba(X_new)[0][1]
        if pred == 1:
            st.success(f"Survived (chance of survival: {proba:.1%})")
            st.info("Based on historical Titanic data, this passenger profile is more likely to survive.")
        else:
            st.success(f"Did not survive (chance of survival: {proba:.1%})")
            st.info("Based on historical Titanic data, this passenger profile has a lower chance of survival.")