import re
# Tiền xử lý văn bản trước khi vector hoa
def preprocess_text(text):
    """
    Tiền xử lý văn bản.

    Parameters:
        text (str): Văn bản đầu vào.

    Returns:
        str: Văn bản sau khi làm sạch.
    """

    # Kiểm tra nếu dữ liệu không phải chuỗi
    if not isinstance(text, str):
        return ""

    # Chuyển về chữ thường
    text = text.lower()

    # Loại bỏ ký tự đặc biệt, chỉ giữ chữ cái và khoảng trắng
    text = re.sub(r'[^a-z\s]', ' ', text)

    # Loại bỏ khoảng trắng thừa
    text = re.sub(r'\s+', ' ', text).strip()

    return text


# ===========================
# Kiểm tra thử
# ===========================
if __name__ == "__main__":
    sample = "Hello!!! AI is AMAZING 2026."

    print("Văn bản gốc:")
    print(sample)

    print("\nSau khi tiền xử lý:")
    print(preprocess_text(sample))