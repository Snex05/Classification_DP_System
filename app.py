
# ==========================================
# Lab4: Dry Bean Classification
# Compare Random Forest and Gradient Boosting
# ==========================================

# 1. Import Libraries
from hashlib import sha256
from io import BytesIO

import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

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

st.title("🌱 Classification System")
st.write(
    "ระบบเปรียบเทียบ Random Forest และ Gradient Boosting "
    "สำหรับจำแนกประเภทข้อมูลจาก Dataset"
)

st.divider()

# 3. เลือกและโหลด Dataset
@st.cache_data
def load_sample_data():
    return pd.read_excel("Dry_Bean_Dataset.xlsx")


@st.cache_data
def load_uploaded_data(file_bytes, file_name):
    if file_name.lower().endswith(".csv"):
        return pd.read_csv(BytesIO(file_bytes))
    return pd.read_excel(BytesIO(file_bytes))


dataset_source = st.radio(
    "เลือก Dataset ที่ต้องการใช้",
    ["Dataset ตัวอย่าง: Dry Bean", "อัปโหลด Dataset ของฉัน"],
    horizontal=True
)

if dataset_source == "Dataset ตัวอย่าง: Dry Bean":
    try:
        df = load_sample_data()
    except (OSError, ValueError) as exc:
        st.error(f"ไม่สามารถโหลด Dataset ตัวอย่างได้: {exc}")
        st.stop()
else:
    uploaded_file = st.file_uploader(
        "อัปโหลดไฟล์ Dataset (CSV หรือ Excel .xlsx)",
        type=["csv", "xlsx"]
    )
    st.caption(
        "ไฟล์ต้องมีคอลัมน์คำตอบ (Class) และอย่างน้อย 1 Feature "
        "รองรับ Feature แบบตัวเลข/ข้อความและเติมค่าที่ขาดให้โดยอัตโนมัติ"
    )
    if uploaded_file is None:
        st.info("อัปโหลดไฟล์ CSV หรือ XLSX เพื่อเริ่มใช้งาน Dataset ของคุณ")
        st.stop()

    try:
        df = load_uploaded_data(uploaded_file.getvalue(), uploaded_file.name)
    except (
        OSError,
        ValueError,
        UnicodeDecodeError,
        pd.errors.EmptyDataError,
        pd.errors.ParserError
    ) as exc:
        st.error(f"อ่านไฟล์ Dataset ไม่สำเร็จ: {exc}")
        st.stop()

if df.empty:
    st.error("Dataset ไม่มีข้อมูล")
    st.stop()

if len(df.columns) < 2:
    st.error("Dataset ต้องมีอย่างน้อย 1 คอลัมน์ Feature และ 1 คอลัมน์ Class")
    st.stop()

st.success(f"โหลด Dataset สำเร็จ: {len(df):,} แถว, {len(df.columns)} คอลัมน์")

target_default = "Class" if "Class" in df.columns else df.columns[-1]
target_options = df.columns.tolist()
target_column = st.selectbox(
    "เลือกคอลัมน์เป้าหมาย (Class) ที่ต้องการให้โมเดลทำนาย",
    options=target_options,
    index=target_options.index(target_default)
)

missing_target_count = int(df[target_column].isna().sum())
if missing_target_count:
    st.warning(
        f"มี {missing_target_count:,} แถวที่ไม่มีค่าในคอลัมน์เป้าหมาย "
        "ระบบจะไม่นำแถวดังกล่าวไปฝึกหรือประเมินโมเดล"
    )
    df = df.dropna(subset=[target_column]).copy()

if df.empty:
    st.error("ไม่พบแถวข้อมูลที่มีค่าในคอลัมน์เป้าหมาย")
    st.stop()

# 4. แสดงข้อมูลเบื้องต้น
st.header("1. Dataset Information")

feature_names = [column for column in df.columns if column != target_column]
empty_features = [name for name in feature_names if df[name].isna().all()]
if empty_features:
    st.warning(
        "ไม่นำ Feature ที่ไม่มีข้อมูลเลยไปฝึกโมเดล: "
        + ", ".join(str(name) for name in empty_features)
    )
    feature_names = [name for name in feature_names if name not in empty_features]

if not feature_names:
    st.error("Dataset ต้องมี Feature ที่มีข้อมูลอย่างน้อย 1 คอลัมน์")
    st.stop()

y = df[target_column].astype(str)
class_names = sorted(y.unique())
if len(class_names) < 2:
    st.error("คอลัมน์เป้าหมายต้องมีอย่างน้อย 2 คลาสสำหรับการจำแนกประเภท")
    st.stop()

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
dataset_fingerprint = sha256(
    pd.util.hash_pandas_object(df, index=True).astype("uint64").to_numpy().tobytes()
).hexdigest()
dataset_id = f"{dataset_source}:{target_column}:{dataset_fingerprint}"

col1, col2, col3 = st.columns(3)

col1.metric("Total Records", len(df))
col2.metric("Features", len(feature_names))
col3.metric("Classes", len(class_names))

feature_col, class_col = st.columns(2)

with feature_col:
    with st.expander(f"Features ทั้ง {len(feature_names)} ตัว"):
        st.caption("แก้หรือกรอกคำแปลภาษาไทยในคอลัมน์ที่สองได้")
        st.data_editor(
            pd.DataFrame({
                "Feature": feature_names,
                "คำแปลภาษาไทย": [
                    feature_translations.get(str(name), "")
                    for name in feature_names
                ]
            }),
            disabled=["Feature"],
            hide_index=True,
            width="stretch",
            key=f"feature_translations_{dataset_id}"
        )

with class_col:
    with st.expander(f"Classes ทั้ง {len(class_names)} คลาส"):
        st.caption("แก้หรือกรอกคำแปล/คำอ่านภาษาไทยในคอลัมน์ที่สองได้")
        st.data_editor(
            pd.DataFrame({
                "Class": class_names,
                "คำแปลภาษาไทย": [
                    class_translations.get(str(name), "")
                    for name in class_names
                ]
            }),
            disabled=["Class"],
            hide_index=True,
            width="stretch",
            key=f"class_translations_{dataset_id}"
        )

with st.expander("ดูตัวอย่างข้อมูล Dataset"):
    st.dataframe(df.head(10), width="stretch")

# 5. เตรียมข้อมูลสำหรับฝึกโมเดล
X = df[feature_names].copy()
for feature in X.select_dtypes(exclude="number").columns:
    X[feature] = X[feature].astype(object)

try:
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )
except ValueError as exc:
    st.error(
        "ไม่สามารถแบ่งข้อมูลแบบ Stratified Train/Test ได้ "
        f"กรุณาตรวจสอบจำนวนตัวอย่างในแต่ละ Class: {exc}"
    )
    st.stop()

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

        rf_min_leaf = st.number_input(
            "RF - Min Samples Leaf",
            min_value=1,
            max_value=50,
            value=1,
            step=1
        )
        st.caption("จำนวนข้อมูลขั้นต่ำที่ต้องอยู่ใน Leaf (โหนดปลายทาง) | ช่วงที่ปรับได้: 1–50")

        rf_bootstrap = st.selectbox(
            "RF - Bootstrap",
            options=[True, False],
            format_func=lambda value: "True - ใช้การสุ่มตัวอย่างแบบ Bootstrap" if value else "False - ไม่ใช้การสุ่มตัวอย่างแบบ Bootstrap"
        )
        st.caption("กำหนดว่าจะสุ่มข้อมูลด้วยการคืนกลับเพื่อสร้างต้นไม้แต่ละต้นหรือไม่")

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
    rf_min_leaf,
    rf_bootstrap,
    gb_estimators,
    gb_learning_rate,
    gb_depth,
    gb_subsample
):
    numeric_features = X_train.select_dtypes(include="number").columns.tolist()
    categorical_features = [
        column for column in X_train.columns if column not in numeric_features
    ]

    def create_pipeline(classifier):
        transformers = []

        if numeric_features:
            transformers.append((
                "numeric",
                SimpleImputer(strategy="median"),
                numeric_features
            ))

        if categorical_features:
            categorical_pipeline = Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("encoder", OneHotEncoder(handle_unknown="ignore"))
            ])
            transformers.append((
                "categorical",
                categorical_pipeline,
                categorical_features
            ))

        return Pipeline([
            ("preprocessor", ColumnTransformer(transformers)),
            ("classifier", classifier)
        ])

    rf_model = create_pipeline(RandomForestClassifier(
        n_estimators=rf_estimators,
        max_depth=rf_depth,
        min_samples_split=rf_min_split,
        min_samples_leaf=rf_min_leaf,
        bootstrap=rf_bootstrap,
        random_state=42,
        n_jobs=-1
    ))
    rf_model.fit(X_train, y_train)
    rf_pred = rf_model.predict(X_test)

    gb_model = create_pipeline(GradientBoostingClassifier(
        n_estimators=gb_estimators,
        learning_rate=gb_learning_rate,
        max_depth=gb_depth,
        subsample=gb_subsample,
        random_state=42
    ))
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
            rf_min_leaf,
            rf_bootstrap,
            gb_estimators,
            gb_learning_rate,
            gb_depth,
            gb_subsample
        )
    st.session_state["training_dataset_id"] = dataset_id

if (
    "training_result" in st.session_state
    and st.session_state.get("training_dataset_id") == dataset_id
):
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
    st.info(
        "กรอกพารามิเตอร์ที่ต้องการ แล้วกดปุ่ม Train Models & Compare "
        "เพื่อเริ่มฝึกโมเดลสำหรับ Dataset ที่เลือก"
    )

st.divider()

st.caption(
    "Lab4 - Dry Bean Classification | "
    "Random Forest vs Gradient Boosting"
)