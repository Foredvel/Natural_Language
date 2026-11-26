import sys
import nltk
from nltk.tokenize import sent_tokenize, word_tokenize
import pymorphy3


GENDERS = {'masc', 'femn', 'neut'}
CASES = {'nomn', 'gent', 'datv', 'accs', 'ablt', 'loct', 'voct',
         'gen2', 'acc2', 'loc2'}
CASE_NORM = {'gen2': 'gent', 'acc2': 'accs', 'loc2': 'loct'}

ALLOWED_POS = {'NOUN', 'ADJF'}

morph = pymorphy3.MorphAnalyzer()

# Возвращает начальную форму слова
def lemma(p):
    if 'Patr' in p.tag or 'Surn' in p.tag:
        grams = {'sing', 'nomn'}
        if p.tag.gender:
            grams.add(p.tag.gender)
        inflected = p.inflect(grams)
        if inflected:
            return inflected.word
    return p.normal_form

# Возвращает разборы слова, которые существительные/прилагательные 
def get_variants(word):
    parses = morph.parse(word)
    if not parses or parses[0].tag.POS not in ALLOWED_POS:
        return []

    result = []
    for p in parses:
        if p.tag.POS not in ALLOWED_POS:
            continue
        if 'Apro' in p.tag or 'Abbr' in p.tag or 'Init' in p.tag:
            continue
        result.append(p)
    return result

# Обработка разбора слова
def features(parse):

    gr = set(parse.tag.grammemes)

    cases = gr & CASES
    if not cases:
        return None
    case = CASE_NORM.get(next(iter(cases)), next(iter(cases)))

    if 'sing' in gr:
        number = 'sing'
    elif 'plur' in gr:
        number = 'plur'
    else:
        return None

    genders = gr & GENDERS
    if 'ms-f' in gr:
        genders = {'masc', 'femn'}

    return case, number, genders

# Проверка совпадения падежа, числа и рода 
def agree(p1, p2):
    f1, f2 = features(p1), features(p2)
    if f1 is None or f2 is None:
        return False

    case1, num1, g1 = f1
    case2, num2, g2 = f2

    if case1 != case2 or num1 != num2:
        return False

    if num1 == 'sing':
        if not g1 or not g2:
            return False
        if not (g1 & g2):
            return False
    return True

# Проверка на слово
def is_word(token):
    return any(ch.isalpha() for ch in token)

# Делит текст на предложения и слова, ищет соседние согласованные пары, возвращает их леммы
def find_pairs(text):
    result = []
    for sentence in sent_tokenize(text, language='russian'):
        tokens = word_tokenize(sentence, language='russian')
        for left, right in zip(tokens, tokens[1:]):
            if not (is_word(left) and is_word(right)):
                continue
            v1 = get_variants(left.lower())
            v2 = get_variants(right.lower())
            if not v1 or not v2:
                continue

            found = None
            for p1 in v1:
                for p2 in v2:
                    if agree(p1, p2):
                        found = (lemma(p1), lemma(p2))
                        break
                if found:
                    break
            if found:
                result.append(found)
    return result

def main():
    path = 'input.txt'
    with open(path, encoding='utf-8') as f:
        text = f.read()

    for lemma1, lemma2 in find_pairs(text):
        print(lemma1, lemma2)


if __name__ == '__main__':
    main()
