import streamlit as st
from PIL import Image, ImageOps
import numpy as np
import onnxruntime as ort

# 1. 页面基础配置
st.set_page_config(page_title="菜品智能纠偏", layout="centered")
st.title("🍽️ 菜品图片自动旋转器")
st.markdown("上传一张方向偏转的菜品照片，AI 将自动帮你转正。")

# 2. 加载预训练模型（ONNX 格式）
@st.cache_resource
def get_session():
    # 确保你的仓库里有这个模型文件，否则会报错
    return ort.InferenceSession("orientation_model.onnx")

# 3. 核心算法：预测旋转角度
def get_rotation_angle(img, session):
    # 图像预处理：模型通常需要 224x224 的输入
    input_img = img.convert("RGB").resize((224, 224))
    img_array = np.array(input_img).astype('float32') / 255.0
    img_array = np.transpose(img_array, (2, 0, 1)) # 调整维度顺序
    img_array = np.expand_dims(img_array, axis=0)

    # 运行推理
    ort_inputs = {session.get_inputs()[0].name: img_array}
    preds = session.run(None, ort_inputs)[0]
    
    # 假设模型输出 0:0°, 1:90°, 2:180°, 3:270°
    # 注意：这里的 90° 通常指顺时针偏了 90°
    class_id = np.argmax(preds)
    angles = [0, 90, 180, 270]
    return angles[class_id]

# 4. 上传组件
file = st.file_uploader("选择图片...", type=["jpg", "jpeg", "png"])

if file:
    # 先读取 EXIF 信息（防止部分手机拍摄自带纠偏参数导致冲突）
    original_image = Image.open(file)
    original_image = ImageOps.exif_transpose(original_image)
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.image(original_image, caption="原始图片", use_container_width=True)

    if st.button("✨ 一键自动转正"):
        try:
            session = get_session()
            angle = get_rotation_angle(original_image, session)
            
            # PIL 的 rotate 是逆时针，所以模型预测顺时针 90，我们要逆时针转 -90
            fixed_image = original_image.rotate(-angle, expand=True)
            
            with col2:
                st.image(fixed_image, caption=f"已自动旋转 {angle}°", use_container_width=True)
                st.success("纠正成功！")
        except Exception as e:
            st.error(f"识别失败：请确保 orientation_model.onnx 文件已在目录中。")
