

import pandas as pd
import numpy as np
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.ensemble import RandomForestClassifier


st.title("🎓 Student Performance Prediction App")


uploaded_file = st.file_uploader("Upload exams.csv file", type=["csv"])
if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)

    # Fix column name issues
    df.columns = df.columns.str.strip()

    st.write("### Dataset Preview", df.head())

    label_enc = LabelEncoder()
    for col in df.columns:
        if df[col].dtype == "object":
            df[col] = label_enc.fit_transform(df[col])

    # Compute average score safely
    df["average_score"] = df[["math score", "reading score", "writing score"]].mean(axis=1)
    df["performance"] = np.where(df["average_score"] >= 50, 1, 0)


    
    X = df.drop(["performance", "average_score"], axis=1)
    y = df["performance"]


    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, random_state=42
    )

    
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)

    
    y_pred = model.predict(X_test)
    st.subheader("📊 Model Evaluation")
    st.write("Accuracy:", accuracy_score(y_test, y_pred))
    st.text("Classification Report:\n" + classification_report(y_test, y_pred))

    
    fig, ax = plt.subplots()
    sns.heatmap(confusion_matrix(y_test, y_pred), annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax)
    ax.set_title("Confusion Matrix")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    st.pyplot(fig)

    
    feat_imp = pd.Series(model.feature_importances_, index=X.columns)
    fig, ax = plt.subplots()
    feat_imp.nlargest(10).plot(kind="barh", color="green", ax=ax)
    ax.set_title("Top 10 Important Features")
    ax.set_xlabel("Importance Score")
    st.pyplot(fig)

    

    st.subheader("🧑‍🎓 Predict Performance for a New Student")

    col1, col2 = st.columns(2)
    with col1:
        gender = st.selectbox("Gender", ["female", "male"])
        lunch = st.selectbox("Lunch", ["standard", "free/reduced"])
        prep = st.selectbox("Test Preparation Course", ["none", "completed"])
    with col2:
        parent_edu = st.selectbox("Parental Education", [
            "some high school", "high school", "some college", 
            "associate's degree", "bachelor's degree", "master's degree"
        ])
        race = st.selectbox("Race/Ethnicity", ["group A", "group B", "group C", "group D", "group E"])

    math = st.slider("Math Score", 0, 100, 50)
    reading = st.slider("Reading Score", 0, 100, 50)
    writing = st.slider("Writing Score", 0, 100, 50)

    if st.button("Predict Student Performance"):
        # Make a DataFrame for new input
        new_student = pd.DataFrame({
            "gender": [gender],
            "race/ethnicity": [race],
            "parental level of education": [parent_edu],
            "lunch": [lunch],
            "test preparation course": [prep],
            "math score": [math],
            "reading score": [reading],
            "writing score": [writing]
        })

        
        for col in new_student.columns:
            if new_student[col].dtype == "object":
                new_student[col] = label_enc.fit_transform(new_student[col])

        
        new_student_scaled = scaler.transform(new_student)

        
        prediction = model.predict(new_student_scaled)[0]

        if prediction == 1:
            st.success("✅ The student is predicted to **PASS** 🎉")
        else:
            st.error("❌ The student is predicted to **FAIL** 😢")
