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
                injury = memory.load().get("blessures") if use_memory else None
                if injury and not errors and any(s.get("type") in tools.HARD for s in args["sessions"]):
                    # sécurité dans le code : en mesure, le modèle ignorait la blessure mémorisée (scénario M05)
                    errors = [f"séance intense refusée : blessure en cours ({injury['value']}), propose une séance douce ou conseille de consulter"]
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


MEMORY_PROMPT = """Tu tiens la fiche d'un coureur. Extrais de son message les informations durables sur lui et
renvoie UNIQUEMENT un objet JSON {{clé: valeur courte}} avec ces clés possibles :
{keys}
Date au format AAAA-MM-JJ, VMA en nombre. Une simple question ne contient rien : renvoie {{}}.
Exemple : « J'ai couru un 10 km en 45 minutes, je cours le lundi » -> {{"course_reference": "10 km en 45:00", "jours_dispo": "lundi"}}
Date du jour : {today}."""


def update_memory(question, trace):
    """Étape dédiée avant l'agent : en mesure, le 4B n'appelait remember que dans 2 scénarios sur 7.
    Sortie JSON plutôt qu'appel d'outil : plus fiable pour ce modèle ; chaque valeur passe par les règles de remember."""
    system = MEMORY_PROMPT.format(today=tools.today().isoformat(), keys="\n".join(f"- {k} : {d}" for k, d in memory.KEYS.items()))
    content = chat([{"role": "system", "content": system}, {"role": "user", "content": question}], trace, fmt="json").content
    try:
        facts = json.loads(content or "{}")
    except json.JSONDecodeError:
        facts = {}
    for key, value in (facts.items() if isinstance(facts, dict) else []):
        if value in (None, "", [], {}):
            continue
        error = None
        try:
            memory.remember(key, ", ".join(map(str, value)) if isinstance(value, list) else value)
        except (ValueError, TypeError) as e:  # clé ou valeur refusée par les règles : rien n'est écrit
            error = f"{type(e).__name__}: {e}"
        trace.add("tool", name="remember", args={"key": key, "value": value}, effect=memory.EFFECTS["remember"],
                  error=error, phase="mémoire")


def level3(question, trace, history=None):
    update_memory(question, trace)
    return level2(question, trace, history, use_memory=True)
