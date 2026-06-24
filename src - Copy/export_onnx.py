from optimum.onnxruntime import ORTModelForSeq2SeqLM
from transformers import AutoTokenizer
import os

# Đường dẫn đến checkpoint tốt nhất của bạn
# Bạn hãy thay 'checkpoint-1868' bằng checkpoint có kết quả tốt nhất mà bạn đã chọn
MODEL_PATH = "outputs/models/vit5_base/checkpoint-1868"
EXPORT_PATH = "outputs/onnx/"

print(f"Đang xuất mô hình từ {MODEL_PATH} sang ONNX...")

# Sử dụng ORTModelForSeq2SeqLM để export trực tiếp
model = ORTModelForSeq2SeqLM.from_pretrained(MODEL_PATH, export=True)
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)

# Lưu mô hình và tokenizer
model.save_pretrained(EXPORT_PATH)
tokenizer.save_pretrained(EXPORT_PATH)

print(f"Đã xuất thành công tại: {EXPORT_PATH}")