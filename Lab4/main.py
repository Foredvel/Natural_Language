from transformers import GPT2LMHeadModel, GPT2Tokenizer
import torch
import numpy as np


model_name = "ai-forever/rugpt3large_based_on_gpt2"

tokenizer = GPT2Tokenizer.from_pretrained(model_name)

model = GPT2LMHeadModel.from_pretrained(
    model_name,
    torch_dtype=torch.float16
).to("cuda")

model.eval()

 
def generate(
    model,
    tok,
    text,
    seed=4,
    max_new_tokens=250,
    do_sample=True,
    temperature=0.7,
    top_k=50,
    top_p=0.9,
    repetition_penalty=1.05,
    no_repeat_ngram_size=3,
    num_return_sequences=4,
):

    torch.manual_seed(seed)

    input_ids = tok.encode(
        text,
        return_tensors="pt"
    ).to(model.device)

    with torch.inference_mode():
        out = model.generate(
            input_ids=input_ids,
            max_new_tokens=max_new_tokens,
            do_sample=do_sample,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            repetition_penalty=repetition_penalty,
            no_repeat_ngram_size=no_repeat_ngram_size,
            num_return_sequences=num_return_sequences,
            pad_token_id=tokenizer.eos_token_id
        )

    return [
        tok.decode(ids, skip_special_tokens=True)
        for ids in out
    ]

prompt = (
    "Однажды наша семья решила отправиться в путешествие "
    "по нескольким историческим городам России. "
    "В туристическом агентстве нам предложили специальную "
    "программу со скидками на транспорт, проживание "
    "и экскурсии. Предложение показалось очень выгодным, "
    "и мы не стали упускать возможность сэкономить: "
    "мы решили не отказываться от такой акции и"
)

results = generate(
    model,
    tokenizer,
    prompt
)

print(results[1])

text = results[1]

words = ["воспользовались", "посетили"]

for word in words:
    if word.lower() in text.lower():
        print(f"Найдено слово: {word}")
    else:
        print(f"Слово не найдено: {word}")
