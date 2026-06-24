import pandas as pd
import torch
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
import evaluate  # pip install evaluate jiwer

# 1. Cấu hình
MODEL_PATH = "outputs/models/vit5_base/checkpoint-2802"
TEST_PATH = "data/splits/test.csv"
RESULTS_PATH = "metrics/test_results.csv"

# 2. Setup
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_PATH)
device = "cuda" if torch.cuda.is_available() else "cpu"
model.to(device)
model.eval()

# 3. Load Metrics
wer_metric = evaluate.load("wer")
cer_metric = evaluate.load("cer")

df = pd.read_csv(TEST_PATH)
predictions = []
references = df["clean_text"].tolist()

# 4. Suy luận
print("Đang đánh giá mô hình...")
for noisy in tqdm(df["noisy_text"].astype(str)):
    inputs = tokenizer(noisy, return_tensors="pt", truncation=True, max_length=128).to(device)
    
    with torch.no_grad():
        outputs = model.generate(**inputs, max_length=128, num_beams=4, no_repeat_ngram_size=2)
    
    pred = tokenizer.decode(outputs[0], skip_special_tokens=True).strip()
    predictions.append(pred)

# 5. Tính toán kết quả
wer = wer_metric.compute(predictions=predictions, references=references)
cer = cer_metric.compute(predictions=predictions, references=references)

print(f"\n========== METRICS ==========")
print(f"WER: {wer:.4f}")
print(f"CER: {cer:.4f}")

# 6. Lưu kết quả để làm Error Analysis (Trả lời câu 7 của đề bài)
df["prediction"] = predictions
df.to_csv(RESULTS_PATH, index=False)
print(f"Đã lưu kết quả chi tiết tại {RESULTS_PATH}")