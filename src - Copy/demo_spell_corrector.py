import streamlit as st
import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

# 1. Load Model (Load một lần duy nhất)
@st.cache_resource
def load_model():
    model_path = "outputs/models/vit5_base/checkpoint-1868"
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_path)
    return tokenizer, model

tokenizer, model = load_model()

# 2. Giao diện Web
st.title("Demo: Sửa lỗi chính tả Tiếng Việt (ViT5)")
st.write("Nhập văn bản bị lỗi chính tả vào ô dưới đây:")

noisy_text = st.text_area("Văn bản cần sửa:", "Việc học tập vì thể trở nên có ý nghĩa với hs.")

if st.button("Sửa lỗi"):
    # 3. Suy luận
    inputs = tokenizer(noisy_text, return_tensors="pt")
    with torch.no_grad():
        outputs = model.generate(**inputs, max_length=128, num_beams=4)
    
    corrected_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
    
    st.subheader("Kết quả:")
    st.success(corrected_text)