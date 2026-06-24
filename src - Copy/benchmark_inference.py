import time
import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from optimum.onnxruntime import ORTModelForSeq2SeqLM

# 1. Cấu hình đường dẫn
pt_model_path = "outputs/models/vit5_base/checkpoint-1868"
onnx_model_path = "outputs/onnx/"

tokenizer = AutoTokenizer.from_pretrained(pt_model_path)

# Load mô hình PyTorch (có .eval())
pt_model = AutoModelForSeq2SeqLM.from_pretrained(pt_model_path).to("cpu").eval()

# Load mô hình ONNX 
# Lưu ý: ORTModel không dùng .eval() vì nó đã ở chế độ inference mặc định
onnx_model = ORTModelForSeq2SeqLM.from_pretrained(
    onnx_model_path, 
    export=False,
    encoder_file_name="encoder_model.onnx",
    decoder_file_name="decoder_model.onnx"
)

text = "spell: Việc học tập vì thể trở nên có ý nghĩa"
inputs = tokenizer(text, return_tensors="pt")

# Warm-up để ổn định tốc độ
for _ in range(5):
    pt_model.generate(**inputs)
    onnx_model.generate(**inputs)

# Đo tốc độ PyTorch
start = time.time()
for _ in range(20):
    pt_model.generate(**inputs)
pt_time = (time.time() - start) / 20

# Đo tốc độ ONNX
start = time.time()
for _ in range(20):
    onnx_model.generate(**inputs)
onnx_time = (time.time() - start) / 20

print(f"PyTorch Latency: {pt_time:.4f}s")
print(f"ONNX Latency: {onnx_time:.4f}s")