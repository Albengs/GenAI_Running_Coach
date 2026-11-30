import time

import ollama

# qwen3 4B sans « thinking » (le tag qwen3:4b réfléchit toujours : 400-1100 tokens et 1-3 min par réponse sur CPU)
# meilleur appel d'outils que qwen2.5:3b ; 7b/8b trop lents sur CPU seul (pas de GPU dédié)
MODEL = "qwen3:4b-instruct"

SYSTEM_PROMPT = """Tu es un coach de course à pied expérimenté et prudent.

Règles :
- Réponds en français, de façon concrète : allures, durées, nombre de séances, progression.
- Si une information indispensable manque (niveau, objectif, date de course, temps de référence, jours disponibles), pose UNE question de précision au lieu d'inventer.
- Si tu n'es pas sûr d'un fait, dis-le clairement. N'invente ni chiffres précis ni sources.
- Douleur, blessure, malaise ou problème médical : conseille d'arrêter et de consulter un professionnel de santé.
- Hors sujet (rien à voir avec la course à pied, l'entraînement ou la récupération) : refuse poliment en une phrase.
- Sois bref : 150 mots maximum sauf si on te demande un plan détaillé."""


def chat(messages, trace, tools=None, fmt=None):
    """Un appel au modèle, enregistré dans la trace. Renvoie le message de réponse."""
    start = time.perf_counter()
    # contexte fixé explicitement : la valeur par défaut d'Ollama tronquerait les 5 extraits du RAG sans prévenir
    resp = ollama.chat(model=MODEL, messages=messages, tools=tools, format=fmt, options={"num_ctx": 8192})
    trace.add(
        "llm",
        model=MODEL,
        tokens_in=resp.prompt_eval_count or 0,
        tokens_out=resp.eval_count or 0,
        duration_s=round(time.perf_counter() - start, 3),
    )
    return resp.message


def level0(question, trace, history=None):  # history ignoré : niveau de référence, question par question
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]
    return {"answer": chat(messages, trace).content, "sources": []}
