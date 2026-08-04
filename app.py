import streamlit as st
import joblib

from preprocess import preprocess_text

# ============================
# Load model
# ============================

model = joblib.load("models/naive_bayes.pkl")
vectorizer = joblib.load("models/vectorizer.pkl")

# ============================
# Giao diện
# ============================

st.set_page_config(
    page_title="Text Document Classification",
    page_icon="📄",
    layout="centered"
)

st.title("📄 Text Document Classification")
st.write("**Machine Learning Project using Multinomial Naive Bayes**")

# ============================
# Sidebar
# ============================

st.sidebar.header("Project Information")

st.sidebar.write("""
**Algorithm**
- Multinomial Naive Bayes

**Vectorization**
- CountVectorizer

**Dataset**
- BBC News Dataset

**Categories**
- Business
- Entertainment
- Politics
- Sport
- Tech
""")

# ============================
# Nhập văn bản
# ============================

text = st.text_area(
    "Nhập nội dung văn bản",
    height=200,
    placeholder="Ví dụ: Apple released a new iPhone..."
)

st.divider()

uploaded_file = st.file_uploader(
    "Hoặc tải lên file (.txt)",
    type=["txt"]
)

# ============================
# Predict
# ============================

if st.button("Predict", use_container_width=True):

    if uploaded_file is not None:
        content = uploaded_file.read().decode("utf-8")

    elif text.strip():
        content = text

    else:
        st.warning("Vui lòng nhập văn bản hoặc tải lên file.")
        st.stop()

    # Tiền xử lý
    cleaned = preprocess_text(content)

    # Vector hóa
    vector = vectorizer.transform([cleaned])

    # Dự đoán
    prediction = model.predict(vector)[0]
    probability = model.predict_proba(vector)[0]

    # Icon theo nhãn
    icons = {
        "business": "💼",
        "entertainment": "🎬",
        "politics": "🏛️",
        "sport": "⚽",
        "tech": "💻"
    }

    st.success(f"Kết quả phân loại: {icons.get(prediction, '📄')} **{prediction.upper()}**")

    # Hiển thị văn bản sau tiền xử lý
    with st.expander("Xem văn bản sau khi tiền xử lý"):
        st.write(cleaned)

    # Thống kê
    col1, col2 = st.columns(2)

    with col1:
        st.metric("Số từ", len(cleaned.split()))

    with col2:
        st.metric("Số nhãn", len(model.classes_))

    st.divider()

    st.subheader("Độ tin cậy")

    # Sắp xếp theo xác suất giảm dần
    results = sorted(
        zip(model.classes_, probability),
        key=lambda x: x[1],
        reverse=True
    )

    for label, prob in results:
        st.write(f"**{label}**")
        st.progress(float(prob))
        st.write(f"{prob * 100:.2f}%")

st.divider()

st.caption("Developed with Python, Scikit-learn and Streamlit")