
import streamlit as st
import pandas as pd
import plotly.express as px
import joblib
import zipfile
import io
import time

from pathlib import Path
from html import escape
from preprocess import preprocess_text
import database as db
import json
from datetime import date


# ==================================================
# 1. CAU HINH TRANG
# ==================================================

st.set_page_config(
    page_title="Phân loại tin tức thông minh",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_DIR = Path(__file__).resolve().parent
try:
    db.init_db()
except Exception as e:
    st.error(f"Không thể mở cơ sở dữ liệu: {e}")
    st.stop()
def render_markdown(body, **kwargs):
    if kwargs.get("unsafe_allow_html", False):
        st.html(body)
    else:
        st.markdown(body, **kwargs)

# ==================================================
# 2. CSS - THIET KE GIAO DIEN
# ==================================================

render_markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=Be+Vietnam+Pro:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Be Vietnam Pro', sans-serif;
}

.stApp {
    background-color: #080E1C;
    color: #E2E8F0;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
    max-width: 1500px;
}

[data-testid="stSidebar"] {
    background: #101827;
    border-right: 1px solid #263348;
}

[data-testid="stHeader"] {
    background: transparent;
}

.hero {
    background: linear-gradient(
        120deg, #182D60, #33235D, #172554
    );
    border: 1px solid #454778;
    border-radius: 20px;
    padding: 35px;
    margin-bottom: 25px;
}

.hero-label {
    color: #A5B4FC;
    font-size: 12px;
    letter-spacing: 3px;
    font-weight: 700;
}

.hero h1 {
    color: white;
    font-size: 38px;
    margin: 12px 0;
}

.hero p {
    color: #CBD5E1;
    font-size: 15px;
    line-height: 1.8;
}

.metric-card {
    background: #131E30;
    border: 1px solid #263348;
    border-radius: 16px;
    padding: 22px;
    margin-bottom: 18px;
    transition: all 0.25s ease;
}

.metric-card:hover {
    transform: translateY(-4px);
    border-color: #818CF8;
    box-shadow: 0 8px 25px rgba(99,102,241,0.15);
}

.metric-label {
    color: #94A3B8;
    font-size: 13px;
}

.metric-value {
    color: #F8FAFC;
    font-size: 32px;
    font-weight: 800;
    margin: 8px 0;
}

.metric-note {
    color: #64748B;
    font-size: 12px;
}

.stButton > button {
    width: 100%;
    background: linear-gradient(
        90deg, #2563EB, #7C3AED
    );
    color: white;
    border: none;
    border-radius: 10px;
    padding: 12px 20px;
    font-weight: 700;
    transition: all 0.25s ease;
}

.stButton > button:hover {
    color: white;
    transform: translateY(-2px);
    box-shadow: 0 5px 20px rgba(99,102,241,0.4);
}

.stTextArea textarea {
    background-color: #101827;
    border: 1px solid #334155;
    border-radius: 12px;
    color: #E2E8F0;
}

.stTextArea textarea:focus {
    border-color: #818CF8;
}

[data-testid="stFileUploaderDropzone"] {
    background-color: #131E30;
    border: 2px dashed #475569;
    border-radius: 14px;
    padding: 25px;
}

.result-card {
    background: linear-gradient(
        120deg, #14233D, #252044
    );
    border: 1px solid #454778;
    border-radius: 18px;
    padding: 28px;
    margin: 18px 0;
}

.result-label {
    color: #A5B4FC;
    font-size: 12px;
    letter-spacing: 2px;
}

.result-name {
    font-size: 34px;
    color: white;
    font-weight: 800;
    margin: 10px 0;
}

.result-prob {
    font-size: 28px;
    color: #34D399;
    font-weight: 700;
}

.category-tag {
    display: inline-block;
    border-radius: 8px;
    padding: 8px 14px;
    margin: 4px;
    font-size: 13px;
    font-weight: 600;
}

.footer {
    text-align: center;
    color: #64748B;
    font-size: 12px;
    padding: 30px 0 10px;
    border-top: 1px solid #263348;
    margin-top: 40px;
}

</style>
""", unsafe_allow_html=True)


# ==================================================
# 3. TAI MO HINH DA HUAN LUYEN
# ==================================================

@st.cache_resource
def load_model():
    model = joblib.load(
        BASE_DIR / "models" / "naive_bayes.pkl"
    )

    vectorizer = joblib.load(
        BASE_DIR / "models" / "vectorizer.pkl"
    )

    return model, vectorizer


try:
    model, vectorizer = load_model()

except Exception as e:
    st.error("Không thể tải mô hình.")
    st.code(str(e))
    st.info("Hãy kiểm tra thư mục models hoặc chạy train.py.")
    st.stop()


# ==================================================
# 4. THONG TIN CAC CHU DE
# ==================================================

CATEGORIES = {
    "business": {
        "name": "Business",
        "vi": "Kinh doanh",
        "icon": "💼",
        "color": "#34D399"
    },

    "entertainment": {
        "name": "Entertainment",
        "vi": "Giải trí",
        "icon": "🎬",
        "color": "#C084FC"
    },

    "politics": {
        "name": "Politics",
        "vi": "Chính trị",
        "icon": "🏛️",
        "color": "#FBBF24"
    },

    "sport": {
        "name": "Sport",
        "vi": "Thể thao",
        "icon": "⚽",
        "color": "#FB7185"
    },

    "tech": {
        "name": "Technology",
        "vi": "Công nghệ",
        "icon": "💻",
        "color": "#60A5FA"
    }
}

COLOR_MAP = {
    key: value["color"]
    for key, value in CATEGORIES.items()
}


# ==================================================
# 5. HAM PHAN LOAI VAN BAN
# ==================================================

def classify_text(text):

    # Tiền xử lý văn bản
    cleaned_text = preprocess_text(text)

    if not cleaned_text.strip():
        raise ValueError("Văn bản không có nội dung hợp lệ.")

    # Chuyển văn bản thành vector số
    vector = vectorizer.transform([cleaned_text])

    # Kiểm tra từ vựng đã học
    if vector.nnz == 0:
        raise ValueError(
            "Không tìm thấy từ nào trong bộ từ vựng của mô hình."
        )

    # Dự đoán chủ đề
    prediction = str(model.predict(vector)[0])

    # Tính xác suất của từng chủ đề
    probabilities = model.predict_proba(vector)[0]

    probability_df = pd.DataFrame({
        "Category": model.classes_,
        "Probability": probabilities * 100
    })

    probability_df = probability_df.sort_values(
        by="Probability",
        ascending=False
    )

    confidence = float(probabilities.max() * 100)

    return prediction, confidence, probability_df, cleaned_text


# ==================================================
# 6. CAC THANH PHAN GIAO DIEN
# ==================================================

def metric_card(label, value, note, color="#F8FAFC"):

    render_markdown(f"""
    <div class="metric-card">
        <div class="metric-label">{label}</div>

        <div class="metric-value" style="color:{color}">
            {value}
        </div>

        <div class="metric-note">{note}</div>
    </div>
    """, unsafe_allow_html=True)


def show_hero(title, description):

    render_markdown(f"""
    <div class="hero">
        <div class="hero-label">
            MACHINE LEARNING PROJECT
        </div>

        <h1>{title}</h1>

        <p>{description}</p>
    </div>
    """, unsafe_allow_html=True)


def show_metrics():

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        metric_card(
            "◎ ACCURACY",
            "98.36%",
            "Độ chính xác kiểm thử",
            "#34D399"
        )

    with col2:
        metric_card(
            "▤ DATASET",
            "2,126",
            "Văn bản sau loại trùng"
        )

    with col3:
        metric_card(
            "◇ CATEGORIES",
            "05",
            "Nhóm chủ đề",
            "#A5B4FC"
        )

    with col4:
        metric_card(
            "✓ CORRECT PREDICTIONS",
            "419/426",
            "Dự đoán chính xác"
        )

    st.caption(
        "Số liệu từ lần huấn luyện và kiểm thử đã ghi nhận."
    )


def show_categories():

    st.subheader("Các chủ đề hỗ trợ")

    cols = st.columns(5)

    for col, category in zip(cols, CATEGORIES.values()):

        with col:
            render_markdown(f"""
            <div class="metric-card" style="text-align:center">
                <div style="font-size:35px">
                    {category["icon"]}
                </div>

                <h4 style="color:{category["color"]}">
                    {category["name"]}
                </h4>

                <div style="color:#94A3B8;font-size:13px">
                    {category["vi"]}
                </div>
            </div>
            """, unsafe_allow_html=True)


# ==================================================
# 7. HIEN THI KET QUA PHAN LOAI
# ==================================================

def save_prediction(filename, text, cleaned, prediction, confidence, probability_df, input_type):
    try:
        db.save_history(filename, text, cleaned, prediction, confidence,
                        probability_df.to_dict("records"), input_type)
        return True
    except Exception as e:
        st.warning(f"Đã phân loại nhưng không lưu được lịch sử: {e}")
        return False


def show_result(text, filename="Nhập bàn phím", input_type="Bàn phím"):

    start_time = time.perf_counter()

    try:
        prediction, confidence, probability_df, cleaned = (
            classify_text(text)
        )

    except Exception as e:
        st.error(str(e))
        return

    elapsed = time.perf_counter() - start_time
    if save_prediction(filename, text, cleaned, prediction, confidence, probability_df, input_type):
        st.success("Đã lưu vào lịch sử phân loại.")

    category = CATEGORIES[prediction]

    render_markdown(f"""
    <div class="result-card">

        <div class="result-label">
            KẾT QUẢ PHÂN LOẠI
        </div>

        <div class="result-name">
            {category["icon"]} {category["name"]}
        </div>

        <p style="color:#CBD5E1">
            Chủ đề: {category["vi"]}
        </p>

        <div class="result-prob">
            {confidence:.2f}%
        </div>

        <p style="color:#94A3B8">
            Xác suất dự đoán của mô hình
        </p>

    </div>
    """, unsafe_allow_html=True)

    col1, col2, col3 = st.columns(3)

    col1.metric("Số từ", len(text.split()))
    col2.metric("Số ký tự", len(text))
    col3.metric("Thời gian xử lý", f"{elapsed * 1000:.2f} ms")

    st.subheader("Phân bố xác suất dự đoán")

    fig = px.bar(
        probability_df,
        x="Probability",
        y="Category",
        orientation="h",
        color="Category",
        color_discrete_map=COLOR_MAP,
        text_auto=".2f"
    )

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        showlegend=False,
        height=350,
        xaxis_title="Xác suất (%)",
        yaxis_title="Chủ đề",
        xaxis_range=[0, 110],
        yaxis_autorange="reversed",
        margin=dict(l=10, r=20, t=20, b=20)
    )

    fig.update_traces(
        texttemplate="%{x:.2f}%",
        textposition="outside"
    )

    st.plotly_chart(fig, use_container_width=True)

    with st.expander("Xem bảng xác suất chi tiết"):

        st.dataframe(
            probability_df,
            use_container_width=True,
            hide_index=True
        )

    with st.expander("Xem văn bản sau tiền xử lý"):

        st.text(cleaned)

    st.caption(
        "Xác suất dự đoán cao không đảm bảo "
        "kết quả luôn chính xác."
    )


# ==================================================
# 8. PHAN LOAI HANG LOAT
# ==================================================

def classify_batch(documents, input_type="TXT"):

    results = []

    progress = st.progress(0)
    status = st.empty()

    total = len(documents)

    for index, (filename, text) in enumerate(documents):

        status.text(
            f"Đang xử lý {index + 1}/{total}: {filename}"
        )

        try:
            prediction, confidence, probability_df, cleaned = classify_text(text)
            saved = save_prediction(filename, text, cleaned, prediction, confidence, probability_df, input_type)

            results.append({
                "Tên file": filename,
                "Chủ đề": prediction,
                "Xác suất (%)": round(confidence, 2),
                "Số từ": len(text.split()),
                "Trạng thái": "Thành công",
                "Lịch sử": "Đã lưu" if saved else "Chưa lưu"
            })

        except Exception as e:

            results.append({
                "Tên file": filename,
                "Chủ đề": "N/A",
                "Xác suất (%)": None,
                "Số từ": len(text.split()),
                "Trạng thái": str(e),
                "Lịch sử": "Không lưu"
            })

        progress.progress((index + 1) / total)

    status.empty()
    progress.empty()

    return pd.DataFrame(results)


def show_batch_result(df):

    successful = df[df["Trạng thái"] == "Thành công"]

    st.success("Đã hoàn thành xử lý danh sách văn bản.")

    col1, col2, col3 = st.columns(3)

    col1.metric("Tổng số file", len(df))

    col2.metric(
        "Phân loại thành công",
        len(successful)
    )

    col3.metric(
        "File không hợp lệ",
        len(df) - len(successful)
    )

    st.subheader("Bảng kết quả phân loại")

    st.dataframe(
        df,
        use_container_width=True,
        hide_index=True
    )

    if not successful.empty:

        st.subheader("Thống kê chủ đề")

        distribution = (
            successful["Chủ đề"]
            .value_counts()
            .rename_axis("Category")
            .reset_index(name="Count")
        )

        col1, col2 = st.columns(2)

        with col1:

            fig = px.pie(
                distribution,
                names="Category",
                values="Count",
                hole=0.55,
                color="Category",
                color_discrete_map=COLOR_MAP,
                title="Tỷ lệ các chủ đề"
            )

            fig.update_layout(
                template="plotly_dark",
                paper_bgcolor="rgba(0,0,0,0)",
                height=380
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

        with col2:

            fig = px.bar(
                distribution,
                x="Category",
                y="Count",
                color="Category",
                color_discrete_map=COLOR_MAP,
                text_auto=True,
                title="Số lượng văn bản"
            )

            fig.update_layout(
                template="plotly_dark",
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                showlegend=False,
                height=380
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

    csv = df.to_csv(index=False).encode("utf-8-sig")

    st.download_button(
        label="📥 Tải kết quả CSV",
        data=csv,
        file_name="news_classification_results.csv",
        mime="text/csv",
        use_container_width=True
    )


# ==================================================
# 9. DOC FILE ZIP
# ==================================================

def read_zip(uploaded_zip):

    documents = []

    max_files = 1000
    max_total_size = 50 * 1024 * 1024

    with zipfile.ZipFile(
        io.BytesIO(uploaded_zip.getvalue())
    ) as archive:

        files = [
            item for item in archive.infolist()
            if not item.is_dir()
            and item.filename.lower().endswith(".txt")
        ]

        if len(files) > max_files:
            raise ValueError("ZIP chứa quá 1000 file TXT.")

        if sum(item.file_size for item in files) > max_total_size:
            raise ValueError("Dữ liệu giải nén vượt quá 50 MB.")

        for item in files:

            try:
                text = archive.read(item).decode("utf-8-sig")

                documents.append(
                    (item.filename, text)
                )

            except UnicodeDecodeError:
                st.warning(
                    f"Không đọc được UTF-8: {item.filename}"
                )

    return documents


# ==================================================
# 10. SIDEBAR - THANH DIEU HUONG
# ==================================================

def show_history_stats():
    st.subheader("Thống kê lịch sử phân loại")
    counts = db.stats()
    a, b, c = st.columns(3)
    a.metric("Tổng văn bản đã lưu", counts["total"])
    b.metric("Hôm nay", counts["today"])
    c.metric("Số chủ đề đã dự đoán", counts["categories"])


def show_history():
    show_hero("Lịch sử phân loại", "Tra cứu kết quả đã lưu trên máy bằng SQLite.")
    show_history_stats()
    query = st.text_input("Tìm kiếm tên file hoặc nội dung")
    category = st.selectbox("Chủ đề", [""] + list(CATEGORIES),
                            format_func=lambda x: CATEGORIES[x]["vi"] if x else "Tất cả")
    a, b = st.columns(2)
    start = a.date_input("Từ ngày", value=None)
    end = b.date_input("Đến ngày", value=None)
    if start and end and start > end:
        st.warning("Ngày bắt đầu phải trước hoặc bằng ngày kết thúc.")
        return
    rows = db.list_history(query, category, str(start or ""), str(end or ""))
    if rows:
        df = pd.DataFrame(rows).rename(columns={"id":"ID", "filename":"Tên file",
            "category":"Chủ đề", "confidence":"Xác suất (%)", "word_count":"Số từ",
            "input_type":"Nguồn", "created_at":"Thời gian"})
        df["Xác suất (%)"] = df["Xác suất (%)"].round(2)
        st.dataframe(df, hide_index=True, use_container_width=True)
        st.download_button("Tải CSV lịch sử đang lọc", df.to_csv(index=False).encode("utf-8-sig"),
                           "newsai_history.csv", "text/csv")
        names = {r["id"]: f'#{r["id"]} - {r["filename"]} - {r["created_at"]}' for r in rows}
        selected = st.selectbox("Chọn bản ghi để xem chi tiết", list(names), format_func=names.get)
        record = db.get_history(selected)
        if record:
            st.write(f'Chủ đề: {record["category"]} | Xác suất: {record["confidence"]:.2f}%')
            probs = pd.DataFrame(json.loads(record["probabilities"]))
            fig = px.bar(probs, x="Probability", y="Category", orientation="h",
                         color="Category", color_discrete_map=COLOR_MAP, text_auto=".2f")
            fig.update_layout(template="plotly_dark", showlegend=False, xaxis_range=[0,110])
            st.plotly_chart(fig, use_container_width=True)
            with st.expander("Văn bản gốc"):
                st.text(record["original_text"])
            with st.expander("Văn bản sau tiền xử lý"):
                st.text(record["processed_text"])
            if st.button("Xóa bản ghi đã chọn"):
                db.delete_history(selected)
                st.rerun()
    else:
        st.info("Không có bản ghi phù hợp.")
    if db.stats()["total"]:
        with st.expander("Xóa toàn bộ lịch sử"):
            confirmed = st.checkbox("Tôi xác nhận xóa tất cả bản ghi, kể cả ngoài bộ lọc.")
            if st.button("Xóa toàn bộ", disabled=not confirmed):
                db.clear_history()
                st.rerun()
    st.caption("Lịch sử lưu cục bộ, dùng chung cho các phiên truy cập ứng dụng này. Không có phân quyền người dùng.")


with st.sidebar:

    render_markdown("""
    <h1 style="color:#A5B4FC;margin-bottom:0">
        ◈ NewsAI
    </h1>

    <p style="color:#64748B;font-size:11px;letter-spacing:2px">
        INTELLIGENT CLASSIFIER
    </p>
    """, unsafe_allow_html=True)

    st.divider()

    st.caption("WORKSPACE")

    page = st.radio(
        "Điều hướng",
        [
            "🏠 Tổng quan",
            "📝 Phân loại tin tức",
            "📂 Phân loại hàng loạt",
            "🕘 Lịch sử phân loại",
            "📊 Đánh giá mô hình",
            "ℹ️ Giới thiệu đề tài"
        ],
        label_visibility="collapsed"
    )

    st.divider()

    render_markdown("""
    <div class="metric-card">
        <div style="color:#34D399;font-weight:bold">
            ● Model Ready
        </div>

        <p style="color:#94A3B8;font-size:12px;margin-top:10px">
            Multinomial Naive Bayes
        </p>

        <p style="color:#64748B;font-size:11px">
            Python · Scikit-learn
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.caption("ĐỒ ÁN MÔN HỌC MÁY")

    render_markdown(
        "[🔗 GitHub Project]"
        "(https://github.com/hau98bg/"
        "Machine-Learning-Text-Classification)"
    )


# ==================================================
# 11. TRANG TONG QUAN
# ==================================================

if page == "🏠 Tổng quan":

    show_hero(
        "Phân loại tin tức thông minh",
        "Ứng dụng thuật toán Multinomial Naive Bayes "
        "trong bài toán phân loại văn bản tin tức tiếng Anh."
    )

    show_metrics()

    show_history_stats()
    show_categories()

    st.subheader("Quy trình hoạt động của hệ thống")

    steps = [
        ("01", "📄", "Nhập dữ liệu"),
        ("02", "🧹", "Tiền xử lý"),
        ("03", "🔢", "Vector hóa"),
        ("04", "🧠", "Naive Bayes"),
        ("05", "📊", "Kết quả")
    ]

    cols = st.columns(5)

    for col, (number, icon, title) in zip(cols, steps):

        with col:

            render_markdown(f"""
            <div class="metric-card" style="text-align:center">
                <div style="color:#818CF8">{number}</div>

                <div style="font-size:32px;margin:10px">
                    {icon}
                </div>

                <b>{title}</b>
            </div>
            """, unsafe_allow_html=True)

    st.info(
        "Chọn Phân loại tin tức hoặc Phân loại hàng loạt "
        "ở thanh điều hướng để bắt đầu."
    )


# ==================================================
# 12. TRANG PHAN LOAI DON
# ==================================================

elif page == "📝 Phân loại tin tức":

    show_hero(
        "Phân loại văn bản",
        "Nhập nội dung bài báo từ bàn phím hoặc tải lên "
        "một file TXT để dự đoán chủ đề."
    )

    method = st.radio(
        "Phương thức nhập dữ liệu",
        [
            "⌨️ Nhập văn bản từ bàn phím",
            "📄 Tải một file TXT"
        ],
        horizontal=True
    )

    text = ""
    filename = "Nhập bàn phím"
    input_type = "Bàn phím"

    if method == "⌨️ Nhập văn bản từ bàn phím":

        text = st.text_area(
            "Nội dung tin tức tiếng Anh",
            height=280,
            placeholder=(
                "Enter your English news article here..."
            )
        )

        st.caption(
            f"{len(text.split())} từ · {len(text)} ký tự"
        )

    else:

        uploaded_file = st.file_uploader(
            "Tải lên văn bản",
            type=["txt"]
        )

        if uploaded_file is not None:

            try:

                text = uploaded_file.getvalue().decode(
                    "utf-8-sig"
                )

                filename = uploaded_file.name
                input_type = "TXT"
                st.success(
                    f"Đã tải lên: {uploaded_file.name}"
                )

                with st.expander("Xem nội dung file"):
                    st.text(text)

            except UnicodeDecodeError:

                st.error("File phải sử dụng mã hóa UTF-8.")

    if st.button("✦ PHÂN LOẠI NGAY"):

        if not text.strip():

            st.warning(
                "Vui lòng nhập văn bản hoặc tải file."
            )

        else:

            with st.spinner("Đang phân tích văn bản..."):

                show_result(text, filename, input_type)


# ==================================================
# 13. TRANG PHAN LOAI HANG LOAT
# ==================================================

elif page == "📂 Phân loại hàng loạt":

    show_hero(
        "Batch Classification",
        "Phân loại nhiều bài báo cùng lúc, thống kê "
        "chủ đề và xuất kết quả kiểm thử."
    )

    method = st.radio(
        "Chọn phương thức tải dữ liệu",
        [
            "📑 Nhiều file TXT",
            "📦 Thư mục ZIP"
        ],
        horizontal=True
    )

    documents = []

    if method == "📑 Nhiều file TXT":

        uploaded_files = st.file_uploader(
            "Chọn hoặc kéo thả nhiều file TXT",
            type=["txt"],
            accept_multiple_files=True
        )

        for file in uploaded_files:

            try:

                text = file.getvalue().decode("utf-8-sig")

                documents.append((file.name, text))

            except UnicodeDecodeError:

                st.warning(
                    f"Không đọc được UTF-8: {file.name}"
                )

    else:

        uploaded_zip = st.file_uploader(
            "Tải thư mục đã nén thành ZIP",
            type=["zip"]
        )

        if uploaded_zip is not None:

            try:

                documents = read_zip(uploaded_zip)

            except Exception as e:

                st.error(f"Không thể đọc ZIP: {e}")

    if documents:

        st.success(
            f"Đã nhận {len(documents)} văn bản hợp lệ."
        )

        with st.expander("Danh sách file"):

            st.dataframe(
                pd.DataFrame({
                    "Tên file": [
                        name for name, _ in documents
                    ]
                }),
                hide_index=True,
                use_container_width=True
            )

    if st.button("✦ PHÂN LOẠI TẤT CẢ"):

        if not documents:

            st.warning("Vui lòng tải lên dữ liệu kiểm thử.")

        else:

            st.session_state["batch_result"] = (
                classify_batch(documents, "ZIP" if method == "📦 Thư mục ZIP" else "TXT")
            )

    if "batch_result" in st.session_state:

        st.caption("Kết quả của lần phân loại gần nhất.")

        show_batch_result(
            st.session_state["batch_result"]
        )

        if st.button("Xóa kết quả hiển thị (không xóa lịch sử)"):

            del st.session_state["batch_result"]

            st.rerun()


# ==================================================
# 14. TRANG DANH GIA MO HINH
# ==================================================

elif page == "🕘 Lịch sử phân loại":
    show_history()

elif page == "📊 Đánh giá mô hình":

    show_hero(
        "Model Performance",
        "Kết quả đánh giá thuật toán Multinomial "
        "Naive Bayes trên tập dữ liệu BBC News."
    )

    show_metrics()

    st.info(
        "Các số liệu dưới đây được ghi nhận từ lần "
        "huấn luyện trước, không phải đánh giá trực tiếp "
        "các file vừa tải lên."
    )

    col1, col2 = st.columns(2)

    with col1:

        st.subheader("Phân chia dữ liệu")

        dataset_df = pd.DataFrame({
            "Dataset": [
                "Training Set",
                "Testing Set"
            ],
            "Count": [1700, 426]
        })

        fig = px.pie(
            dataset_df,
            names="Dataset",
            values="Count",
            hole=0.6,
            color_discrete_sequence=[
                "#6366F1",
                "#34D399"
            ]
        )

        fig.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            height=350
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    with col2:

        st.subheader("Kết quả dự đoán")

        result_df = pd.DataFrame({
            "Result": [
                "Chính xác",
                "Sai"
            ],
            "Count": [419, 7]
        })

        fig = px.pie(
            result_df,
            names="Result",
            values="Count",
            hole=0.6,
            color_discrete_sequence=[
                "#34D399",
                "#FB7185"
            ]
        )

        fig.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            height=350
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    st.subheader("Công thức thuật toán")

    labels = [
        "Business",
        "Entertainment",
        "Politics",
        "Sport",
        "Tech"
    ]

    matrix = [
        [92, 0, 1, 0, 3],
        [0, 68, 0, 0, 0],
        [1, 0, 82, 0, 0],
        [0, 0, 0, 109, 0],
        [0, 1, 1, 0, 68]
    ]

    fig = px.imshow(
        matrix,
        x=labels,
        y=labels,
        text_auto=True,
        color_continuous_scale="Blues",
        aspect="auto",
        labels={
            "x": "Nhãn dự đoán",
            "y": "Nhãn thực tế",
            "color": "Số lượng"
        }
    )

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        height=500
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.subheader("Classification Report")

    report = pd.DataFrame({
        "Category": labels,
        "Precision": [0.99, 0.99, 0.98, 1.00, 0.96],
        "Recall": [0.96, 1.00, 0.99, 1.00, 0.97],
        "F1-score": [0.97, 0.99, 0.98, 1.00, 0.96],
        "Support": [96, 68, 83, 109, 70]
    })

    st.dataframe(
        report,
        hide_index=True,
        use_container_width=True
    )

    report_long = report.melt(
        id_vars="Category",
        value_vars=[
            "Precision",
            "Recall",
            "F1-score"
        ],
        var_name="Metric",
        value_name="Score"
    )

    fig = px.bar(
        report_long,
        x="Category",
        y="Score",
        color="Metric",
        barmode="group",
        color_discrete_sequence=[
            "#818CF8",
            "#34D399",
            "#FBBF24"
        ]
    )

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        yaxis_range=[0, 1.05],
        height=400
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )


# ==================================================
# 15. TRANG GIOI THIEU
# ==================================================

elif page == "ℹ️ Giới thiệu đề tài":

    show_hero(
        "About NewsAI",
        "Đồ án môn Học máy - Machine Learning Project"
    )

    st.subheader("Tên đề tài")

    st.write(
        "Ứng dụng thuật toán Multinomial Naive Bayes "
        "trong bài toán phân loại văn bản tin tức."
    )

    st.subheader("Mục tiêu")

    render_markdown("""
    - Xây dựng mô hình phân loại tin tức tự động.
    - Áp dụng thuật toán Multinomial Naive Bayes.
    - Sử dụng Bag of Words để biểu diễn văn bản.
    - Đánh giá hiệu quả mô hình trên dữ liệu BBC News.
    - Xây dựng giao diện hỗ trợ kiểm thử trực quan.
    """)

    st.subheader("Công thức thuật toán")

    st.latex(
        r"P(C|X) = \frac{P(X|C)P(C)}{P(X)}"
    )

    st.latex(
        r"\hat{C} = \arg\max_C "
        r"\left[\log P(C) + "
        r"\sum_{i=1}^{n}x_i\log P(w_i|C)\right]"
    )

    st.subheader("Công nghệ sử dụng")

    technologies = pd.DataFrame({
        "Công nghệ": [
            "Python",
            "Scikit-learn",
            "Streamlit",
            "Pandas",
            "Plotly",
            "Joblib"
        ],
        "Công dụng": [
            "Ngôn ngữ lập trình",
            "Huấn luyện mô hình",
            "Xây dựng giao diện",
            "Xử lý dữ liệu",
            "Trực quan hóa",
            "Lưu và tải mô hình"
        ]
    })

    st.dataframe(
        technologies,
        hide_index=True,
        use_container_width=True
    )

    st.subheader("Tài nguyên dự án")

    render_markdown("""
    - [GitHub cá nhân](https://github.com/hau98bg/Machine-Learning-Text-Classification)
    - [Dữ liệu kiểm thử](https://drive.google.com/drive/folders/1TJZA7rI5VVL2ZmMoXEv33LMMM7f0mEVe)
    """)


# ==================================================
# 16. FOOTER
# ==================================================

render_markdown("""
<div class="footer">
    <b>NEWS AI © 2026</b><br><br>

    Machine Learning Project · Multinomial Naive Bayes<br>

    Powered by Python, Streamlit & Scikit-learn
</div>
""", unsafe_allow_html=True)
