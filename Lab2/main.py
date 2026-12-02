import numpy as np
from gensim.models import KeyedVectors

wv = KeyedVectors.load_word2vec_format("model.txt", binary=False)
TARGETS = ["тапок", "вишня"]
SUF = "_NOUN"
BAD = ("тап", "вишн")

nouns = [k for k in wv.key_to_index if k.endswith(SUF)]
idx = {k: i for i, k in enumerate(nouns)}
V = np.array([wv[k] for k in nouns], dtype=np.float32)
V /= np.linalg.norm(V, axis=1, keepdims=True) 
t_ids = [idx[t + SUF] for t in TARGETS] 

cand = set()
for q in ([t + SUF for t in TARGETS], [TARGETS[0] + SUF], [TARGETS[1] + SUF]): 
    cand |= {w for w, _ in wv.most_similar(positive=q, topn=300) if w in idx} 
cand = sorted(c for c in cand
              if c.replace(SUF, "").isalpha()
              and not c.replace(SUF, "").startswith(BAD))
cand = [c for c in cand if idx[c] < 30000]  
c_ids = np.array([idx[c] for c in cand])
C = V[c_ids]
print("Существительных:", len(nouns), "| кандидатов:", len(cand))


def ranks(vecs, excl):
    """Ранги целей (0 = 1-е место). excl[r] — id входных слов, их из выдачи убираем."""
    n = np.linalg.norm(vecs, axis=1, keepdims=True) 
    vecs = vecs / np.maximum(n, 1e-9)
    out = []
    for s in range(0, len(vecs), 200):          
        S = vecs[s:s + 200] @ V.T
        S[np.arange(len(S))[:, None], excl[s:s + 200]] = -9
        out.append(np.stack([(S > S[:, [t]]).sum(1) for t in t_ids], 1)) 
    return np.vstack(out)



BEAM, MAX_TERMS = 15, 8
beam = [(np.zeros(V.shape[1], np.float32), (), ())]  
best = None

for step in range(MAX_TERMS):
    signs = [1] if step == 0 else [1, -1] 
    new = []
    for vec, ids, terms in beam:
        for s in signs:
            vecs = vec + s * C                           
            excl = np.column_stack([np.tile(ids, (len(C), 1)).astype(int), c_ids])
            r = ranks(vecs, excl)
            score = r.max(1) * 10**6 + r.sum(1)
            score[[cand.index(w) for _, w in terms]] = 10**12
            for j in np.argsort(score)[:BEAM]:
                new.append((score[j], vecs[j], ids + (c_ids[j],),
                            terms + ((s, cand[j]),), r[j].tolist()))
    new.sort(key=lambda x: x[0])
    seen, beam = set(), []
    for sc, vec, ids, terms, r in new:
        if frozenset(terms) not in seen:
            seen.add(frozenset(terms))
            beam.append((vec, ids, terms, r))
        if len(beam) == BEAM:
            break
    vec, ids, terms, r = beam[0]
    print(f"Шаг {step+1}:", " ".join(("+" if s > 0 else "-") + w.replace(SUF, "") for s, w in terms), r)
    best = (terms, r)
    beam = [b[:3] for b in beam]
    if max(r) < 10:
        break

terms, r = best
pos = [w for s, w in terms if s > 0]
neg = [w for s, w in terms if s < 0]
top = [(w, round(float(sim), 3)) for w, sim in wv.most_similar(positive=pos, negative=neg, topn=5000)
       if w in idx][:10]
print("\n+", pos, "-", neg)
for w, sim in top:
    print(f"  {w:25s} {sim}")
