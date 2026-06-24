from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

MODEL_PATH = "outputs/models/vit5_base/checkpoint-1868"

tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_PATH)

while True:
    text = input("Input: ")

    inputs = tokenizer(
        text,
        return_tensors="pt"
    )

    outputs = model.generate(
        **inputs,
        max_length=128,
        num_beams=4,
        early_stopping=True,
        no_repeat_ngram_size=2,
        repetition_penalty=1.2
    )

    result = tokenizer.decode(
        outputs[0],
        skip_special_tokens=True
    )

    print("Output:", result)