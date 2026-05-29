# -*- coding: utf-8 -*-
import streamlit as st
import tensorflow as tf
from tensorflow.keras.utils import img_to_array
import numpy as np
from PIL import Image

# 1. Cấu hình trang Streamlit
st.set_page_config(
    page_title="Hệ Thống Nhận Diện Khuôn Mặt",
    page_icon="🤖",
    layout="centered"
)

st.title("🤖 Hệ Thống Nhận Diện Khuôn Mặt")
st.write("Ứng dụng nhận diện khuôn mặt sử dụng CNN và Streamlit.")

# 2. Cache để tải mô hình nhanh hơn, không bị load lại mỗi khi thao tác
@st.cache_resource
def load_my_model():
    # Đảm bảo file 'face_model.h5' nằm cùng thư mục với file face.py này
    model = tf.keras.models.load_model("face_model.h5")
    return model

try:
    model = load_my_model()
    st.success("Tải mô hình thành công!")
except Exception as e:
    st.error(f"Không thể tải mô hình. Hãy đảm bảo file 'face_model.h5' nằm cùng thư mục. Chi tiết lỗi: {e}")
    st.stop()

# 3. Định nghĩa danh sách nhãn (Class Labels) từ thư mục gốc
CLASS_LABELS = {
    0: "Đinh Hữu Khánh Anh",
    1: "Đoàn Hùng",
    2: "Đỗ An Phúc",
    3: "HoangKyAnh",
    4: "Lê Quang Dũng",
    5: "Lê Tuấn Thành",
    6: "Lương Ngọc Thuận",
    7: "Ngô Quốc Trung",
    8: "Nguyen Ngoc Bao",
    9: "Nguyễn Đặng Vinh",
    10: "Nguyễn Hoàng Quế",
    11: "Nguyễn Phạm Hoàng",
    12: "Nguyễn Thị Khánh Lê",
    13: "Nguyễn Thị Ngọc",
    14: "Nguyễn Tiến Mạnh",
    15: "Nguyễn Việt Đức",
    16: "Phạm Gia Thành Duy",
    17: "Phạm Hứa Nhật Minh",
    18: "Phạm Nguyễn Bảo",
    19: "Phạm Phú Hoà",
    20: "Trần Hải Yến",
    21: "Vũ Quang Thái"
}

try:
    # Lấy danh sách tên thư mục con và sắp xếp theo A-Z (đúng chuẩn Keras đọc)
    folder_names = sorted([f for f in os.listdir(DATA_DIR) if os.path.isdir(os.path.join(DATA_DIR, f))])
    CLASS_LABELS = {i: folder_names[i] for i in range(len(folder_names))}
except Exception as e:
    # Nếu không tìm thấy thư mục, hệ thống sẽ báo lỗi để bạn biết đường sửa đường dẫn
    st.error(f"Không thể tự động đọc tên người từ thư mục. Vui lòng kiểm tra lại đường dẫn DATA_DIR. Lỗi: {e}")
    st.stop()

# Kích thước ảnh cần đồng bộ với lúc huấn luyện (200x200)
IMG_WIDTH, IMG_HEIGHT = 200, 200

# 4. Hàm xử lý ảnh và dự đoán
def predict_face(image):
    # Resize ảnh về kích thước mô hình yêu cầu
    img = image.resize((IMG_WIDTH, IMG_HEIGHT))
    # Chuyển ảnh thành mảng numpy
    img_array = img_to_array(img)
    # Chuẩn hóa pixel về [0, 1] như lúc train
    img_array = img_array / 255.0
    # Reshape thành (1, 200, 200, 3)
    img_array = np.expand_dims(img_array, axis=0)
    
    # Dự đoán
    predictions = model.predict(img_array)
    score = tf.nn.softmax(predictions[0]) # Lấy xác suất phần trăm
    class_idx = np.argmax(predictions)
    
    return CLASS_LABELS[class_idx], np.max(score) * 100

# 5. Giao diện chọn nguồn ảnh (Camera hoặc Upload)
option = st.radio("Chọn nguồn cấp dữ liệu ảnh:", ("Sử dụng Camera", "Tải ảnh lên từ thiết bị"))

uploaded_image = None

if option == "Sử dụng Camera":
    # Tính năng bật camera trực tiếp trên trình duyệt
    uploaded_image = st.camera_input("Chụp ảnh khuôn mặt của bạn")
else:
    uploaded_image = st.file_uploader("Chọn một file ảnh (jpg, jpeg, png)...", type=["jpg", "jpeg", "png"])

# 6. Hiển thị kết quả dự đoán
if uploaded_image is not None:
    # Mở ảnh bằng thư viện PIL
    image = Image.open(uploaded_image)
    
    # Nếu là ảnh upload thì hiển thị lên màn hình (ảnh camera đã tự hiển thị sẵn rồi)
    if option == "Tải ảnh lên từ thiết bị":
        st.image(image, caption="Ảnh đã tải lên", use_container_width=True)
    
    # Nút bấm tiến hành nhận diện
    if st.button("Bắt đầu nhận diện 🔍"):
        with st.spinner("Đang phân tích khuôn mặt..."):
            label, confidence = predict_face(image)
            
            # Hiển thị kết quả ra màn hình
            st.write("---")
            st.subheader("Kết quả dự đoán:")
            st.success(f"**Danh tính:** {label}")
            st.info(f"**Độ tin cậy (Confidence):** {confidence:.2f}%")