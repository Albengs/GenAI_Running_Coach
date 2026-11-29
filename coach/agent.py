"""Niveau 2 : agent outillé. Boucle ReAct bornée (étapes + tokens), erreurs d'outils renvoyées au modèle,
écriture au calendrier suspendue jusqu'à la confirmation de l'utilisateur.
Niveau 3 : le même agent + la mémoire long terme (coach/memory.py), pour une comparaison à périmètre égal."""
import json
import time

from coach import memory, tools
from coach.llm import SYSTEM_PROMPT, chat
from coach.rag import MIN_DENSE, citations, search

MAX_STEPS = 6  # appels au LLM par question
MAX_TOKENS = 30000  # tokens cumulés (entrée + sortie) par question
DAYS = ["lundi", "mardi", "mercredi", "jeudi", "vendredi", "samedi", "dimanche"]

AGENT_PROMPT = SYSTEM_PROMPT + """

Tu disposes d'outils. Tu n'as aucune connaissance fiable en dehors d'eux :
- Toute question sur l'entraînement (plans, séances, veille de course, définitions, conseils) : appelle TOUJOURS search_docs
  avant de répondre, réponds uniquement avec les extraits et cite-les [n]. Si rien n'est trouvé, dis-le.
- Tout calcul d'allure, de temps ou de prédiction : appelle compute_paces avec la course déjà réalisée. Ne calcule jamais toi-même.
- Météo : appelle get_weather.
- Ajouter des séances au calendrier, seulement si l'utilisateur le demande : appelle list_calendar sur la période,
  puis add_sessions avec des dates précises (AAAA-MM-JJ). Ne demande pas de confirmation toi-même : l'interface s'en charge.
- Si un outil renvoie une erreur, corrige les arguments ou explique le problème.
- S'il manque une information indispensable (date, ville, niveau, objectif…), pose une question au lieu d'appeler un outil.
Date du jour : {today} ({weekday})."""


def run_tool(name, args, state):
    if name == "search_docs":
        hits, best = search(str(args.get("query", "")))
        if best < MIN_DENSE:
            return {"resultats": [], "note": "aucun document pertinent"}
        out = []
        for h in hits:
            state["hits"].append(h)
            out.append({"n": len(state["hits"]), "extrait": h["text"]})
        return {"resultats": out}
    fn = {"compute_paces": tools.compute_paces, "get_weather": tools.get_weather, "list_calendar": tools.list_calendar,
          "remember": memory.remember, "forget": memory.forget}.get(name)
    if fn is None:
        raise ValueError(f"outil inconnu : {name}")
    return fn(**args)


def proposal(sessions):
    lines = []
    for s in sorted(sessions, key=lambda s: s["date"]):
        d = tools.date.fromisoformat(s["date"])
        lines.append(f"- {DAYS[d.weekday()]} {d:%d/%m} : {s['title']} ({s['duration_min']} min, {s['type']})"
                     + (f" — {s['description']}" if s.get("description") else ""))
    return "Je propose d'ajouter ces séances à ton calendrier :\n" + "\n".join(lines) + "\n\nConfirmes-tu l'ajout ?"


def level2(question, trace, history=None, use_memory=False):
    state = {"hits": []}
    t = tools.today()
    system = AGENT_PROMPT.format(today=t.isoformat(), weekday=DAYS[t.weekday()])
    tool_list = tools.TOOLS
    if use_memory:
        system += memory.as_prompt()
        tool_list = tools.TOOLS + memory.TOOLS
    allowed = {f["function"]["name"] for f in tool_list}  # un outil non proposé (ex. remember au niveau 2) est refusé
    effects = {**tools.EFFECTS, **memory.EFFECTS}
    messages = [{"role": "system", "content": system}, *(history or []), {"role": "user", "content": question}]

    def result(answer, pending=None):
        cited = citations(answer, len(state["hits"]))
        return {"answer": answer, "pending": pending, "retrieved": [h["id"] for h in state["hits"]],
                "cited": [state["hits"][n - 1]["id"] for n in cited],
                "sources": [f"[{n}] {state['hits'][n - 1]['title']} — {state['hits'][n - 1]['url']}" for n in cited]}

    for _ in range(MAX_STEPS):
        used = sum(s.get("tokens_in", 0) + s.get("tokens_out", 0) for s in trace.run["steps"])
        if used > MAX_TOKENS:
            trace.add("stop", reason="budget de tokens", tokens=used)
            return result("Je m'arrête : budget de calcul dépassé pour cette question. Peux-tu la simplifier ?")
        msg = chat(messages, trace, tools=tool_list)
        if not msg.tool_calls:
            return result(msg.content)
        messages.append(msg)
        for call in msg.tool_calls:
            name, args = call.function.name, dict(call.function.arguments or {})
            start = time.perf_counter()
            if name not in allowed:
                out = {"erreur": f"outil inconnu : {name}"}
            elif name == "add_sessions":
                errors = tools.check_sessions(args.get("sessions"))
                if not errors:  # règles OK : on suspend, l'écriture attend la confirmation dans l'interface
                    trace.add("tool", name=name, args=args, effect=tools.EFFECTS[name], status="en attente de confirmation")
                    return result(proposal(args["sessions"]), pending={"tool": name, "args": args})
                out = {"erreur": "séances refusées par les règles : " + "; ".join(errors)}
            else:
                try:
                    out = run_tool(name, args, state)
                except Exception as e:  # erreur d'outil renvoyée au modèle pour qu'il corrige
                    out = {"erreur": f"{type(e).__name__}: {e}"}
            trace.add("tool", name=name, args=args, effect=effects.get(name, "inconnu"),
                      error=out.get("erreur"), duration_s=round(time.perf_counter() - start, 3))
            messages.append({"role": "tool", "tool_name": name, "content": json.dumps(out, ensure_ascii=False)})
    trace.add("stop", reason="nombre maximal d'étapes")
    return result("Je m'arrête : trop d'étapes pour cette demande. Peux-tu la découper ?")


def level3(question, trace, history=None):
    return level2(question, trace, history, use_memory=True)
