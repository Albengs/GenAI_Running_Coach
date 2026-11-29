"""Niveau 1 : RAG. Découpage par sections, recherche hybride (bge-m3 dense + BM25, fusion RRF), réponse citée, abstention.

Reconstruire l'index : .venv\\Scripts\\python -m coach.rag
"""
import json
import re
import time
import unicodedata
from pathlib import Path

import numpy as np
import ollama
from rank_bm25 import BM25Okapi

from coach.llm import SYSTEM_PROMPT, chat

ROOT = Path(__file__).resolve().parent.parent
DOCS, INDEX = ROOT / "corpus" / "docs", ROOT / "corpus" / "index"
EMBED_MODEL = "bge-m3"  # multilingue (corpus FR + EN), 8k tokens de contexte
MAX_CHARS = 1500  # ~400 tokens : un plan FFA entier ou une section Wikipédia tient dans 1 à 2 morceaux
K = 5
MIN_DENSE = 0.45  # sous ce score cosinus, aucun extrait n'est pertinent : abstention sans appel au LLM
ABSTAIN = "Je ne trouve pas cette information dans mes documents."

RAG_PROMPT = SYSTEM_PROMPT + f"""

Tu réponds UNIQUEMENT à partir des extraits numérotés fournis par l'utilisateur.
- Après chaque affirmation, cite le ou les extraits utilisés entre crochets, même pour une réponse d'une phrase.
  Exemple : « La sortie longue dure 1h à 1h15 en allure facile [3]. »
- N'ajoute aucun détail absent des extraits.
- Si les extraits ne contiennent pas la réponse, réponds exactement : « {ABSTAIN} »"""


def chunk_doc(path):
    """Morceaux d'au plus MAX_CHARS, jamais coupés au milieu d'une ligne (= une séance ou un paragraphe).
    Chaque morceau commence par « titre du document — section » et, au milieu d'un tableau, par son en-tête."""
    head, _, body = path.read_text(encoding="utf-8").partition("\n\n")
    title, url = head.splitlines()[0][2:], head.splitlines()[1].removeprefix("Source : ")
    chunks, cur, section, table_head = [], [], "", ""

    def flush():
        if any(line != table_head for line in cur):
            prefix = f"{title} — {section}" if section else title
            chunks.append({"id": f"{path.stem}#{len(chunks)}", "title": title, "url": url,
                           "text": prefix + "\n" + "\n".join(cur)})

    for line in body.splitlines():
        if line.startswith("#"):
            flush()
            cur, section, table_head = [], line.lstrip("# "), ""
            continue
        if "|" not in line:
            table_head = ""
        elif not table_head:
            table_head = line
        if cur and sum(len(l) + 1 for l in cur) + len(line) > MAX_CHARS:
            flush()
            # reprise : en-tête du tableau, sinon dernier paragraphe (recouvrement)
            cur = [table_head] if "|" in line else cur[-1:]
        cur.append(line)
    flush()
    return chunks


def tokens(text):
    text = unicodedata.normalize("NFKD", text.lower()).encode("ascii", "ignore").decode()
    return [t for t in re.findall(r"\w+", text) if len(t) > 1]


def embed(texts):
    v = np.array(ollama.embed(model=EMBED_MODEL, input=texts)["embeddings"], dtype=np.float32)
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def build():
    chunks = [c for p in sorted(DOCS.glob("*.md")) for c in chunk_doc(p)]
    emb = np.vstack([embed([c["text"] for c in chunks[i:i + 16]]) for i in range(0, len(chunks), 16)])
    INDEX.mkdir(exist_ok=True)
    np.save(INDEX / "emb.npy", emb)
    (INDEX / "chunks.json").write_text(json.dumps(chunks, ensure_ascii=False, indent=1), encoding="utf-8")
    return chunks, emb


_index = None


def load():
    global _index
    if _index is None:
        stamp, docs = INDEX / "chunks.json", list(DOCS.glob("*.md"))
        chunks = json.loads(stamp.read_text(encoding="utf-8")) if stamp.exists() else []
        stale = (not chunks
                 or {c["id"].split("#")[0] for c in chunks} != {p.stem for p in docs}  # document ajouté ou supprimé
                 or any(p.stat().st_mtime > stamp.stat().st_mtime for p in docs))  # document modifié
        chunks, emb = build() if stale else (chunks, np.load(INDEX / "emb.npy"))
        _index = chunks, emb, BM25Okapi([tokens(c["text"]) for c in chunks])
    return _index


def search(query, k=K):
    """Fusion RRF (k=60) des classements dense et BM25. Renvoie les k morceaux et le meilleur score dense."""
    chunks, emb, bm25 = load()
    dense = emb @ embed([query])[0]
    sparse = bm25.get_scores(tokens(query))
    fused = np.zeros(len(chunks))
    for scores in (dense, sparse):
        ranked = [i for i in np.argsort(-scores)[:50] if scores[i] > 0]
        for rank, i in enumerate(ranked):
            fused[i] += 1 / (60 + rank)
    top = np.argsort(-fused)[:k]
    return [{**chunks[i], "dense": float(dense[i])} for i in top], float(dense.max())


def citations(answer, n_hits):
    """Numéros d'extraits cités : [2], [1, 3] ou [1][3]."""
    nums = {int(n) for group in re.findall(r"\[([\d,\s]+)\]", answer) for n in re.findall(r"\d+", group)}
    return sorted(n for n in nums if 1 <= n <= n_hits)


assert citations("a [1, 3] b [2][9] c [x]", 5) == [1, 2, 3]


def level1(question, trace, history=None):  # history ignoré : le RAG répond question par question
    start = time.perf_counter()
    hits, best = search(question)
    trace.add("retrieve", hits=[[h["id"], round(h["dense"], 3)] for h in hits], best_dense=round(best, 3),
              duration_s=round(time.perf_counter() - start, 3))
    retrieved = [h["id"] for h in hits]
    if best < MIN_DENSE:
        return {"answer": ABSTAIN, "sources": [], "retrieved": retrieved}

    context = "\n\n".join(f"[{n}] {h['text']}" for n, h in enumerate(hits, 1))
    messages = [
        {"role": "system", "content": RAG_PROMPT},
        {"role": "user", "content": f"Extraits :\n\n{context}\n\nQuestion : {question}"},
    ]
    answer = chat(messages, trace).content
    if ABSTAIN not in answer and not citations(answer, len(hits)):
        # le petit modèle oublie souvent de citer sur les réponses courtes : une seule relance
        trace.add("retry", reason="aucune citation")
        messages += [{"role": "assistant", "content": answer},
                     {"role": "user", "content": "Ta réponse ne cite aucun extrait. Réécris-la en ajoutant "
                                                 "après chaque affirmation le numéro de l'extrait entre crochets, ex. [2]."}]
        answer = chat(messages, trace).content
    cited = citations(answer, len(hits))
    sources = [f"[{n}] {hits[n - 1]['title']} — {hits[n - 1]['url']}" for n in cited]
    return {"answer": answer, "sources": sources, "retrieved": retrieved, "cited": [hits[n - 1]["id"] for n in cited]}


if __name__ == "__main__":
    chunks, _ = build()
    sizes = [len(c["text"]) for c in chunks]
    print(f"{len(chunks)} morceaux, {min(sizes)}–{max(sizes)} caractères (moyenne {sum(sizes) // len(sizes)})")
