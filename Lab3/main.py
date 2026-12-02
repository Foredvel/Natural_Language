import torch
import pandas as pd

from transformers import BertTokenizer, BertForMaskedLM
from torch.nn import functional as F

name = "bert-base-multilingual-uncased"

tokenizer = BertTokenizer.from_pretrained(name)

model = BertForMaskedLM.from_pretrained(
    name,
    return_dict=True
)

model.eval()

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

model.to(device)

print("Устройство:", device)
print("Модель загружена")


def predict_masked(text, top_k=10):

    inputs = tokenizer(
        text,
        return_tensors="pt"
    )

    inputs = {
        key: value.to(device)
        for key, value in inputs.items()
    }

    mask_index = torch.where(
        inputs["input_ids"][0] == tokenizer.mask_token_id
    )[0].item()

    with torch.no_grad():
        outputs = model(**inputs)

    logits = outputs.logits[0, mask_index, :]

    probabilities = F.softmax(
        logits,
        dim=-1
    )

    top = torch.topk(
        probabilities,
        k=top_k
    )

    results = []

    for token_id, probability in zip(
        top.indices,
        top.values
    ):
        word = tokenizer.decode(
            [token_id.item()]
        ).strip()

        results.append({
            "Слово": word,
            "Вероятность": probability.item()
        })

    return pd.DataFrame(results)


def check_targets(text, targets, top_k=10):
    results = predict_masked(text, top_k)

    predicted_words = [
        word.lower()
        for word in results["Слово"]
    ]

    print("Предложение:", text)
    print()

    for target in targets:
        target = target.lower()

        tokens = tokenizer.tokenize(target)

        if len(tokens) != 1:
            print(
                f"'{target}' разбивается на токены: {tokens}"
            )
            print("Точное сравнение с одним токеном невозможно.")
            continue

        if target in predicted_words:
            rank = predicted_words.index(target) + 1

            print(
                f"'{target}' найдено на позиции {rank}"
            )
        else:
            print(
                f"'{target}' не попало в топ-10"
            )

    print(results.to_string(index=False))

    


targets = ["происходит", "отличается"]

sentences = [
    "Каждый раз результат [MASK] от предыдущего.",
    "Этот процесс [MASK] в разных условиях по-разному.",
]

for text in sentences:
    print("===========================================================")
    check_targets(text, targets)



