
# ==========================================
# Lab4: Dry Bean Classification
# Compare Random Forest and Gradient Boosting
# ==========================================

# 1. Import Libraries
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.ensemble import GradientBoostingClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

# 2. ตั้งค่าหน้าเว็บไซต์
st.set_page_config(
    page_title="Dry Bean Classification",
    page_icon="🌱",
    layout="wide"
)

st.title("🌱 Dry Bean Classification System")
st.write(
    "ระบบเปรียบเทียบประสิทธิภาพการจำแนกประเภทเมล็ดถั่ว "
    "ด้วย Random Forest และ Gradient Boosting"
)

st.divider()

# 3. โหลด Dataset
@st.cache_data
def load_data():
    data = pd.read_excel("Dry_Bean_Dataset.xlsx")
    return data

try:
    df = load_data()
    st.success("โหลด Dataset สำเร็จ!")

except Exception as e:
    st.error(f"ไม่สามารถโหลด Dataset ได้: {e}")
    st.stop()

# 4. แสดงข้อมูลเบื้องต้น
st.header("1. Dataset Information")

col1, col2, col3 = st.columns(3)

col1.metric("Total Records", len(df))
col2.metric("Features", len(df.columns) - 1)
col3.metric("Classes", df["Class"].nunique())

with st.expander("ดูตัวอย่างข้อมูล Dataset"):
    st.dataframe(df.head(10), use_container_width=True)

# 5. เตรียมข้อมูลสำหรับฝึกโมเดล
X = df.drop("Class", axis=1)
y = df["Class"]

# แบ่งข้อมูล Train 80% และ Test 20%
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

st.write("Training Data:", len(X_train), "records")
st.write("Testing Data:", len(X_test), "records")

st.divider()

# 6. กำหนด Parameters ผ่าน Sidebar
st.sidebar.header("Model Parameters")

st.sidebar.subheader("Random Forest")

rf_estimators = st.sidebar.slider(
    "RF - Number of Trees",
    min_value=50,
    max_value=500,
    value=100,
    step=50
)

rf_depth = st.sidebar.selectbox(
    "RF - Max Depth",
    [None, 5, 10, 15, 20, 30],
    index=0
)

rf_min_split = st.sidebar.slider(
    "RF - Min Samples Split",
    min_value=2,
    max_value=10,
    value=2
)

st.sidebar.divider()

st.sidebar.subheader("Gradient Boosting")

gb_estimators = st.sidebar.slider(
    "GB - Number of Trees",
    min_value=50,
    max_value=500,
    value=100,
    step=50
)

gb_learning_rate = st.sidebar.select_slider(
    "GB - Learning Rate",
    options=[0.01, 0.05, 0.1, 0.2, 0.3],
    value=0.1
)

gb_depth = st.sidebar.slider(
    "GB - Max Depth",
    min_value=1,
    max_value=10,
    value=3
)

gb_subsample = st.sidebar.select_slider(
    "GB - Subsample",
    options=[0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
    value=1.0
)

# 7. ปุ่มฝึกโมเดล
st.header("2. Model Training")

if st.button("🚀 Train Models & Compare", type="primary"):

    with st.spinner("กำลังฝึกโมเดล กรุณารอสักครู่..."):

        # 7.1 สร้าง Random Forest
        rf_model = RandomForestClassifier(
            n_estimators=rf_estimators,
            max_depth=rf_depth,
            min_samples_split=rf_min_split,
            random_state=42,
            n_jobs=-1
        )

        rf_model.fit(X_train, y_train)

        # ทำนายผล Random Forest
        rf_pred = rf_model.predict(X_test)

        # 7.2 สร้าง Gradient Boosting
        gb_model = GradientBoostingClassifier(
            n_estimators=gb_estimators,
            learning_rate=gb_learning_rate,
            max_depth=gb_depth,
            subsample=gb_subsample,
            random_state=42
        )

        gb_model.fit(X_train, y_train)

        # ทำนายผล Gradient Boosting
        gb_pred = gb_model.predict(X_test)

        # 8. ประเมินผลโมเดล
        def evaluate_model(y_true, y_pred):

            return {
                "Accuracy": accuracy_score(y_true, y_pred),
                "Precision": precision_score(
                    y_true, y_pred, average="macro"
                ),
                "Recall": recall_score(
                    y_true, y_pred, average="macro"
                ),
                "F1-score": f1_score(
                    y_true, y_pred, average="macro"
                )
            }

        rf_result = evaluate_model(y_test, rf_pred)
        gb_result = evaluate_model(y_test, gb_pred)

        # 9. แสดงผลลัพธ์
        st.success("ฝึกโมเดลเสร็จเรียบร้อย!")

        st.header("3. Model Evaluation")

        result_df = pd.DataFrame(
            [rf_result, gb_result],
            index=["Random Forest", "Gradient Boosting"]
        )

        st.dataframe(
            result_df.style.format("{:.4f}"),
            use_container_width=True
        )

        # 10. แสดงกราฟเปรียบเทียบ
        st.header("4. Model Comparison")

        chart_data = result_df.T

        fig, ax = plt.subplots(figsize=(10, 5))

        chart_data.plot(
            kind="bar",
            ax=ax
        )

        ax.set_title("Random Forest vs Gradient Boosting")
        ax.set_ylabel("Score")
        ax.set_xlabel("Evaluation Metrics")
        ax.set_ylim(0, 1.05)
        ax.legend(title="Classification Models")
        ax.grid(axis="y", alpha=0.3)

        plt.xticks(rotation=0)
        plt.tight_layout()

        st.pyplot(fig)
        plt.close(fig)

        # 11. สรุปผลโมเดลที่ดีที่สุด
        st.header("5. Conclusion")

        best_model = result_df["F1-score"].idxmax()

        st.info(
            f"โมเดลที่มีค่า F1-score สูงที่สุดคือ: {best_model}"
        )

        # 12. ดาวน์โหลดผลการเปรียบเทียบ
        csv = result_df.to_csv().encode("utf-8-sig")

        st.download_button(
            label="Download Comparison Results",
            data=csv,
            file_name="model_comparison.csv",
            mime="text/csv"
        )

st.divider()

st.caption(
    "Lab4 - Dry Bean Classification | "
    "Random Forest vs Gradient Boosting"
)