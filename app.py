
import streamlit as st
import pandas as pd
import joblib
from pathlib import Path
import seaborn as sns
import matplotlib.pyplot as plt
# Page configuration
st.set_page_config(
    page_title="Student Performance Prediction",
    page_icon="🎓",
    layout="wide"
)

# Project folder
BASE_DIR = Path(__file__).resolve().parent

# Load model and dataset
model = joblib.load(
    BASE_DIR / "models" / "student_performance_model.pkl"
)

data = pd.read_csv(
    BASE_DIR / "dataset" / "student_mat_cleaned.csv"
)

# Application heading
st.title("🎓 Student Academic Performance Analytics")
st.header("📊 Student Analytics Dashboard")

col1, col2, col3, col4 = st.columns(4)

col1.metric("Total Students", len(data))

col2.metric(
    "Average Grade",
    f"{data['G3'].mean():.2f}/20"
)

col3.metric(
    "Highest Grade",
    f"{data['G3'].max()}/20"
)

col4.metric(
    "Lowest Grade",
    f"{data['G3'].min()}/20"
)

st.subheader("Grade Distribution")

st.bar_chart(data["G3"].value_counts().sort_index())
st.subheader("Student Final Grade Prediction System")

st.write(
    "Enter the student's academic and personal details "
    "to predict their final examination grade."
)

st.info(
    "Fill in the student information below. "
    "All fields are based on the selected dataset."
)

# Create input form
input_values = {}

with st.form("student_form"):

    st.header("Student Information")

    columns = st.columns(2)

    for index, column in enumerate(data.columns):

        if column == "G3":
            continue

        with columns[index % 2]:

            # Check whether column is numeric
            if pd.api.types.is_numeric_dtype(data[column]):

                minimum = float(data[column].min())
                maximum = float(data[column].max())
                default = float(data[column].median())

                if minimum == maximum:

                    input_values[column] = minimum

                elif pd.api.types.is_integer_dtype(data[column]):

                    input_values[column] = st.number_input(
                        column,
                        min_value=int(minimum),
                        max_value=int(maximum),
                        value=int(default),
                        step=1
                    )

                else:

                    input_values[column] = st.number_input(
                        column,
                        min_value=minimum,
                        max_value=maximum,
                        value=default
                    )

            else:

                options = data[column].dropna().unique().tolist()
                options = sorted(options, key=str)

                if options:
                    input_values[column] = st.selectbox(
                        column,
                        options
                    )
                else:
                    st.warning(f"No available values for {column}")

    submitted = st.form_submit_button(
        "Predict Final Grade"
    )
    # Prediction history
    if "prediction_history" not in st.session_state:
        st.session_state.prediction_history = []

# Prediction
if submitted:

    student_data = pd.DataFrame([input_values])

    prediction = model.predict(student_data)[0]
    st.session_state.prediction_history.append({
        "Predicted Grade": round(float(prediction), 2),
        "Performance": (
            "Excellent" if prediction >= 15
            else "Good" if prediction >= 12
            else "Average" if prediction >= 10
            else "Needs Improvement"
        )
    })

    st.divider()

    st.header("Prediction Result")

    st.metric(
        label="Predicted Final Grade",
        value=f"{prediction:.2f} / 20"
    )

    if prediction >= 15:
        st.success("Excellent academic performance!")

    elif prediction >= 10:
        st.info("Good! Keep improving your performance.")

    elif prediction >= 5:
        st.warning("Needs academic improvement.")

    else:
        st.error("Student may need additional academic support.")

    st.caption(
        "This is a machine learning estimate, not an actual exam result."
    )

    # Student Performance Classification

    st.header("🎯 Student Performance Classification")


    def classify_performance(grade):

        if grade >= 15:
            return "Excellent"

        elif grade >= 12:
            return "Good"

        elif grade >= 10:
            return "Average"

        else:
            return "Needs Improvement"


    data["Performance"] = data["G3"].apply(classify_performance)

    st.subheader("Performance Category Distribution")

    performance_counts = data["Performance"].value_counts()

    st.bar_chart(performance_counts)
    st.subheader("🥧 Performance Distribution - Pie Chart")

    st.plotly_chart(
        __import__("plotly.express").express.pie(
            values=performance_counts.values,
            names=performance_counts.index,
            title="Student Performance Categories"
        ),
        use_container_width=True
    )

    st.subheader("🔍 Filter Student Performance")

    selected_performance = st.multiselect(
        "Select Performance Category",
        options=sorted(data["Performance"].unique()),
        default=sorted(data["Performance"].unique())
    )

    filtered_data = data[
        data["Performance"].isin(selected_performance)
    ]

    st.subheader("Student Performance Summary")

    st.dataframe(
        filtered_data[["G3", "Performance"]],
        use_container_width=True
    )
    # Download Student Performance Report

    st.subheader("📥 Download Student Report")

    csv = filtered_data.to_csv(index=False).encode("utf-8")

    st.download_button(
        label="Download Student Report (CSV)",
        data=csv,
        file_name="student_performance_report.csv",
        mime="text/csv"
    )

    # Download Excel Report

    import io

    excel_buffer = io.BytesIO()

    with pd.ExcelWriter(excel_buffer, engine="openpyxl") as writer:
        filtered_data.to_excel(
            writer,
            index=False,
            sheet_name="Student Performance"
        )

    st.download_button(
        label="📊 Download Student Report (Excel)",
        data=excel_buffer.getvalue(),
        file_name="student_performance_report.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
    )

    # Student Grade Comparison Chart

    st.divider()

    st.header("📈 Student Grade Comparison")

    st.write("Compare the actual final grades of students.")

    st.bar_chart(
        filtered_data["G3"].reset_index(drop=True)
    )

    # Correlation Heatmap

    st.divider()

    st.header("🔥 Student Data Correlation Heatmap")

    numeric_data = data.select_dtypes(include="number")

    fig, ax = plt.subplots(figsize=(12, 7))

    sns.heatmap(
        numeric_data.corr(),
        annot=True,
        cmap="coolwarm",
        fmt=".2f",
        ax=ax
    )

    st.pyplot(fig)
    plt.close(fig)

st.divider()

st.caption(
    "Student Academic Performance Analytics and Prediction System"
)
st.divider()

st.header("📋 Prediction History")

if st.session_state.prediction_history:

    history_df = pd.DataFrame(
        st.session_state.prediction_history
    )

    st.dataframe(
        history_df,
        use_container_width=True
    )

else:
    st.info("No predictions made yet.")
