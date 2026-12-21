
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
    confusion_matrix,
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

feature_names = [column for column in df.columns if column != "Class"]
class_names = sorted(df["Class"].dropna().unique())
feature_translations = {
    "Area": "พื้นที่เมล็ด",
    "Perimeter": "เส้นรอบรูปเมล็ด",
    "MajorAxisLength": "ความยาวแกนหลัก",
    "MinorAxisLength": "ความยาวแกนรอง",
    "AspectRation": "อัตราส่วนแกนหลักต่อแกนรอง",
    "Eccentricity": "ความรีของเมล็ด",
    "ConvexArea": "พื้นที่ของรูปนูนที่ครอบเมล็ด",
    "EquivDiameter": "เส้นผ่านศูนย์กลางเทียบเท่า",
    "Extent": "สัดส่วนพื้นที่เมล็ดภายในกรอบสี่เหลี่ยม",
    "Solidity": "สัดส่วนพื้นที่เมล็ดเทียบกับพื้นที่รูปนูน",
    "roundness": "ความกลม",
    "Compactness": "ความกะทัดรัด",
    "ShapeFactor1": "ตัวประกอบรูปร่าง 1",
    "ShapeFactor2": "ตัวประกอบรูปร่าง 2",
    "ShapeFactor3": "ตัวประกอบรูปร่าง 3",
    "ShapeFactor4": "ตัวประกอบรูปร่าง 4"
}
class_translations = {
    "BARBUNYA": "บาร์บุนยา",
    "BOMBAY": "บอมเบย์",
    "CALI": "คาลี",
    "DERMASON": "เดอร์มาซอน",
    "HOROZ": "โฮรอซ",
    "SEKER": "เซเกอร์",
    "SIRA": "ซีรา"
}

col1, col2, col3 = st.columns(3)

col1.metric("Total Records", len(df))
col2.metric("Features", len(feature_names))
col3.metric("Classes", len(class_names))

feature_col, class_col = st.columns(2)

with feature_col:
    with st.expander(f"Features ทั้ง {len(feature_names)} ตัว"):
        st.markdown(
            "\n".join(
                f"- **{name}** — {feature_translations[name]}"
                for name in feature_names
            )
        )

with class_col:
    with st.expander(f"Classes ทั้ง {len(class_names)} คลาส (ชื่อสายพันธุ์ถอดเสียงไทย)"):
        st.markdown(
            "\n".join(
                f"- **{name}** — {class_translations[name]}"
                for name in class_names
            )
        )

with st.expander("ดูตัวอย่างข้อมูล Dataset"):
    st.dataframe(df.head(10), width="stretch")

# 5. เตรียมข้อมูลสำหรับฝึกโมเดล
X = df[feature_names]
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

# 6. กำหนด Parameters ในหน้าหลัก
st.header("Model Parameters")

with st.form("model_parameters"):
    rf_col, gb_col = st.columns(2)

    with rf_col:
        st.subheader("Random Forest")

        rf_estimators = st.number_input(
            "RF - Number of Trees",
            min_value=50,
            max_value=500,
            value=100,
            step=50
        )
        st.caption("จำนวนต้นไม้ที่ใช้ลงคะแนนร่วมกัน | ช่วงที่ปรับได้: 50–500 (เพิ่มครั้งละ 50)")

        rf_depth_value = st.number_input(
            "RF - Max Depth (กรอก 0 หากไม่จำกัด)",
            min_value=0,
            max_value=30,
            value=0,
            step=1
        )
        st.caption("กำหนดความลึกสูงสุดของต้นไม้แต่ละต้น | ช่วงที่ปรับได้: 0–30 (0 = ไม่จำกัด)")

        rf_depth = None if rf_depth_value == 0 else int(rf_depth_value)

        rf_min_split = st.number_input(
            "RF - Min Samples Split",
            min_value=2,
            max_value=10,
            value=2,
            step=1
        )
        st.caption("จำนวนตัวอย่างขั้นต่ำที่ต้องมีเพื่อแบ่งโหนดภายในของต้นไม้ | ช่วงที่ปรับได้: 2–10")

    with gb_col:
        st.subheader("Gradient Boosting")

        gb_estimators = st.number_input(
            "GB - Number of Trees",
            min_value=50,
            max_value=500,
            value=100,
            step=50
        )
        st.caption("จำนวนต้นไม้ที่สร้างต่อเนื่องเพื่อปรับปรุงผลการทำนาย | ช่วงที่ปรับได้: 50–500 (เพิ่มครั้งละ 50)")

        gb_learning_rate = st.number_input(
            "GB - Learning Rate",
            min_value=0.01,
            max_value=0.3,
            value=0.1,
            step=0.01,
            format="%.2f"
        )
        st.caption("ควบคุมขนาดการปรับปรุงผลจากต้นไม้แต่ละรอบ | ช่วงที่ปรับได้: 0.01–0.30 (เพิ่มครั้งละ 0.01)")

        gb_depth = st.number_input(
            "GB - Max Depth",
            min_value=1,
            max_value=10,
            value=3,
            step=1
        )
        st.caption("กำหนดความลึกสูงสุดของต้นไม้แต่ละต้น | ช่วงที่ปรับได้: 1–10")

        gb_subsample = st.number_input(
            "GB - Subsample",
            min_value=0.5,
            max_value=1.0,
            value=1.0,
            step=0.1,
            format="%.1f"
        )
        st.caption("สัดส่วนข้อมูลที่สุ่มใช้ฝึกต้นไม้แต่ละรอบ | ช่วงที่ปรับได้: 0.5–1.0 (เพิ่มครั้งละ 0.1)")

    submitted = st.form_submit_button(
        "🚀 Train Models & Compare",
        type="primary",
        width="stretch"
    )

# 7. ฝึกโมเดลและประเมินผลตามพารามิเตอร์ที่เลือก
@st.cache_data(show_spinner=False)
def train_and_evaluate(
    X_train,
    X_test,
    y_train,
    y_test,
    rf_estimators,
    rf_depth,
    rf_min_split,
    gb_estimators,
    gb_learning_rate,
    gb_depth,
    gb_subsample
):
    rf_model = RandomForestClassifier(
        n_estimators=rf_estimators,
        max_depth=rf_depth,
        min_samples_split=rf_min_split,
        random_state=42,
        n_jobs=-1
    )
    rf_model.fit(X_train, y_train)
    rf_pred = rf_model.predict(X_test)

    gb_model = GradientBoostingClassifier(
        n_estimators=gb_estimators,
        learning_rate=gb_learning_rate,
        max_depth=gb_depth,
        subsample=gb_subsample,
        random_state=42
    )
    gb_model.fit(X_train, y_train)
    gb_pred = gb_model.predict(X_test)

    def evaluate_model(y_true, y_pred):
        return {
            "Accuracy": accuracy_score(y_true, y_pred),
            "Precision": precision_score(
                y_true, y_pred, average="macro"
            ),
            "Recall": recall_score(
                y_true, y_pred, average="macro"
            ),
            "F-measure (F1-score)": f1_score(
                y_true, y_pred, average="macro"
            )
        }

    result_df = pd.DataFrame(
        [
            evaluate_model(y_test, rf_pred),
            evaluate_model(y_test, gb_pred)
        ],
        index=["Random Forest", "Gradient Boosting"]
    )
    class_labels = sorted(y_train.unique())

    return (
        result_df,
        confusion_matrix(y_test, rf_pred, labels=class_labels),
        confusion_matrix(y_test, gb_pred, labels=class_labels),
        class_labels
    )


st.header("2. Model Evaluation")
if submitted:
    with st.spinner("กำลังฝึกโมเดล กรุณารอสักครู่..."):
        st.session_state["training_result"] = train_and_evaluate(
            X_train,
            X_test,
            y_train,
            y_test,
            rf_estimators,
            rf_depth,
            rf_min_split,
            gb_estimators,
            gb_learning_rate,
            gb_depth,
            gb_subsample
        )

if "training_result" in st.session_state:
    result_df, rf_confusion, gb_confusion, class_labels = st.session_state["training_result"]

    st.success("ฝึกโมเดลเสร็จเรียบร้อย!")
    st.dataframe(
        result_df.style.format("{:.4f}"),
        width="stretch"
    )

    # 8. แสดง Confusion Matrix เปรียบเทียบ
    st.header("3. Confusion Matrix Comparison")

    matrix_data = [
        ("Random Forest", rf_confusion),
        ("Gradient Boosting", gb_confusion)
    ]

    fig, axes = plt.subplots(1, 2, figsize=(16, 7))

    for ax, (model_name, matrix) in zip(axes, matrix_data):
        image = ax.imshow(matrix, interpolation="nearest", cmap="Blues")
        ax.set_title(model_name)
        ax.set_xlabel("Predicted Class")
        ax.set_ylabel("Actual Class")
        ax.set_xticks(range(len(class_labels)))
        ax.set_xticklabels(class_labels, rotation=45, ha="right")
        ax.set_yticks(range(len(class_labels)))
        ax.set_yticklabels(class_labels)

        for row in range(matrix.shape[0]):
            for col in range(matrix.shape[1]):
                ax.text(
                    col,
                    row,
                    f"{matrix[row, col]:,}",
                    ha="center",
                    va="center",
                    color="white" if matrix[row, col] > matrix.max() / 2 else "black"
                )

        fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)

    fig.tight_layout()
    st.pyplot(fig, width="stretch")
    plt.close(fig)

    # 9. สรุปผลโมเดลที่ดีที่สุด
    st.header("4. Conclusion")

    best_model = result_df["F-measure (F1-score)"].idxmax()

    st.info(
        f"โมเดลที่มีค่า F-measure สูงที่สุดคือ: {best_model}"
    )

    # 10. ดาวน์โหลดผลการเปรียบเทียบ
    csv = result_df.to_csv().encode("utf-8-sig")

    st.download_button(
        label="Download Comparison Results",
        data=csv,
        file_name="model_comparison.csv",
        mime="text/csv"
    )
else:
    st.info("กรอกพารามิเตอร์ที่ต้องการ แล้วกดปุ่ม Train Models & Compare เพื่อเริ่มฝึกโมเดล")

st.divider()

st.caption(
    "Lab4 - Dry Bean Classification | "
    "Random Forest vs Gradient Boosting"
)