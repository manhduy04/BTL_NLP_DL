import pandas as pd
from sklearn.model_selection import train_test_split
import os

# Đọc dữ liệu
df = pd.read_csv("data/raw/vsec.csv")

# Chỉ lấy các cột cần thiết
df = df[["text", "corrected_text"]]

# Đổi tên theo đề bài
df = df.rename(columns={
    "text": "noisy_text",
    "corrected_text": "clean_text"
})

# Thêm metadata
df["id"] = range(1, len(df)+1)
df["source"] = "VSEC"

# Xác định loại lỗi
df["error_type"] = "spelling_error"

# Chia train/dev/test
train_df, temp_df = train_test_split(
    df,
    test_size=0.2,
    random_state=42
)

dev_df, test_df = train_test_split(
    temp_df,
    test_size=0.5,
    random_state=42
)

train_df["split"] = "train"
dev_df["split"] = "dev"
test_df["split"] = "test"

# Tạo thư mục
os.makedirs("data/processed", exist_ok=True)
os.makedirs("data/splits", exist_ok=True)

# Lưu file
train_df.to_csv("data/splits/train.csv", index=False)
dev_df.to_csv("data/splits/dev.csv", index=False)
test_df.to_csv("data/splits/test.csv", index=False)

full_df = pd.concat([
    train_df,
    dev_df,
    test_df
])

full_df.to_csv(
    "data/processed/noisy_clean_dataset.csv",
    index=False
)

print("Train:", len(train_df))
print("Dev:", len(dev_df))
print("Test:", len(test_df))
print("Done!") 