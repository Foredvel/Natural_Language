import re
import pymorphy3
from transformers import GPT2LMHeadModel, GPT2Tokenizer
import torch
import numpy as np

morph = pymorphy3.MorphAnalyzer()

TARGETS = ["воспользоваться", "посетить"]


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


def find_words(text):
    found_words = []

    for word in re.findall(r"[а-яё]+", text.lower()):
        lemma = morph.parse(word)[0].normal_form

        if lemma == TARGETS[len(found_words)]:
            found_words.append(word)

            if len(found_words) == len(TARGETS):
                return found_words

    return None
    
    



for seed in range(1, 101):
    print(f"Проверка seed = {seed}")

    results = generate(model, tokenizer, prompt, seed=seed)
    found = False

    for i, text in enumerate(results):
        match = find_words(text[len(prompt):])

        if match:
            word1, word2 = match
            print(f"Найдено! seed = {seed}, вариант {i} (results[{i}])")
            print("----------")
            print(text)
            print("----------")
            print(f"Найдено слово: {word1}")
            print(f"Найдено слово: {word2}")
            print("Порядок соблюдён")
            found = True
            break 

    if found == True:
        break 

