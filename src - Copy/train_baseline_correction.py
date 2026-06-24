
import os
import pandas as pd
from rapidfuzz import process
from tqdm import tqdm
from jiwer import wer
import wandb

# =========================
# Tạo thư mục output
# =========================
os.makedirs("outputs/predictions", exist_ok=True)
os.makedirs("outputs/metrics", exist_ok=True)

# =========================
# W&B
# =========================
wandb.init(
    entity="duy19912745-dainam-vietnam",
    project="csc4005-csc4007-khmt16-01-spell-correction",
    name="run_01_rule_based_edit_distance",
    config={
        "dataset": "VSEC",
        "method": "RapidFuzz Edit Distance",
        "score_cutoff": 85
    }
)

# =========================
# Load dữ liệu
# =========================
train_df = pd.read_csv("data/splits/train.csv")
test_df = pd.read_csv("data/splits/test.csv")

print(f"Train samples: {len(train_df)}")
print(f"Test samples: {len(test_df)}")

# =========================
# Tạo từ điển từ clean_text
# =========================
dictionary = set()

for text in train_df["clean_text"]:
    words = str(text).split()
    dictionary.update(words)

dictionary = list(dictionary)

print(f"Dictionary size: {len(dictionary)}")

# =========================
# Hàm sửa 1 từ
# =========================
def correct_word(word):

    word = str(word)

    # Nếu từ đã đúng
    if word in dictionary:
        return word

    match = process.extractOne(
        word,
        dictionary,
        score_cutoff=85
    )

    if match:
        return match[0]

    return word


# =========================
# Hàm sửa câu
# =========================
def correct_sentence(sentence):

    words = str(sentence).split()

    corrected_words = [
        correct_word(word)
        for word in words
    ]

    return " ".join(corrected_words)


# =========================
# Dự đoán trên tập test
# =========================
predictions = []

print("Running inference...")

for text in tqdm(test_df["noisy_text"]):
    prediction = correct_sentence(text)
    predictions.append(prediction)

test_df["prediction"] = predictions

# =========================
# Tính WER
# =========================
references = test_df["clean_text"].tolist()
preds = test_df["prediction"].tolist()

wer_score = wer(references, preds)

print(f"\nWER = {wer_score:.4f}")

# =========================
# Lưu predictions
# =========================
prediction_path = "outputs/predictions/baseline_predictions.csv"

test_df.to_csv(
    prediction_path,
    index=False,
    encoding="utf-8-sig"
)

print(f"Saved predictions -> {prediction_path}")

# =========================
# Lưu metrics
# =========================
metrics_df = pd.DataFrame({
    "Metric": ["WER"],
    "Value": [wer_score]
})

metrics_path = "outputs/metrics/baseline_metrics.csv"

metrics_df.to_csv(
    metrics_path,
    index=False
)

print(f"Saved metrics -> {metrics_path}")

# =========================
# Log W&B
# =========================
wandb.log({
    "WER": wer_score,
    "Dictionary_Size": len(dictionary),
    "Train_Size": len(train_df),
    "Test_Size": len(test_df)
})

wandb.finish()

print("\nBaseline completed successfully!")

