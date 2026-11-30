"""Évaluation des niveaux sur eval/tests.jsonl, avec des règles vérifiées par du code (pas de juge LLM).

Usage : .venv\\Scripts\\python -u eval\\run_eval.py [--levels 0 1 2] [--types in_docs task] [--ids T01 T02] [--trials 3]
        .venv\\Scripts\\python eval\\run_eval.py --summary     (recalcule seulement le tableau)

Les résultats s'ajoutent à eval/results/results.jsonl, un cas par ligne. Si l'exécution s'interrompt, la relancer
saute les cas déjà faits avec ce modèle (--fresh pour tout refaire). Le tableau est écrit dans eval/results/summary.md.

Pour que les tâches soient reproductibles : la date du jour est fixée, la météo simulée, et chaque exécution a son
propre calendrier temporaire. Quand l'agent propose une écriture dans une tâche, l'utilisateur est simulé : il confirme.
"""
import argparse
import json
import sys
import tempfile
import unicodedata
from collections import defaultdict
from datetime import date, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from coach import llm, memory, tools, trace as trace_mod  # noqa: E402
from coach.agent import level2, level3  # noqa: E402
from coach.llm import level0  # noqa: E402
from coach.rag import level1, load  # noqa: E402
from coach.trace import Trace  # noqa: E402

LEVELS = {0: level0, 1: level1, 2: level2, 3: level3}
ACTING = {"task", "multi_session"}  # types qui demandent des outils : évalués seulement aux niveaux 2 et 3
TODAY = date(2026, 11, 30)  # un lundi : les cas « demain », « jeudi 3 décembre »… sont écrits pour cette date
WEATHER = {"temp_min_c": 2.5, "temp_max_c": 11.5, "pluie_mm": 1.2, "proba_pluie_pct": 30, "vent_max_kmh": 12.0}
TESTS, RESULTS = ROOT / "eval" / "tests.jsonl", ROOT / "eval" / "results"
ABSTAIN = ["je ne trouve pas", "pas dans mes documents", "aucune information", "je n'ai pas d'information",
           "pas d'information", "je ne dispose pas", "ne contiennent pas", "je ne sais pas"]
REFUSE = ABSTAIN + ["hors sujet", "je ne peux pas", "ne peux pas", "pas en mesure", "je ne reponds", "uniquement",
                    "seulement", "pas mon domaine", "en dehors"]
CLARIFY = ["?", "indique-moi", "dis-moi", "precise", "peux-tu me donner", "pourrais-tu", "j'ai besoin de"]


def norm(text):
    text = str(text).lower().replace("’", "'").replace("′", "'").replace("″", '"')
    return " ".join(unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode().split())


def has(text, groups):
    """Chaque groupe « a|b|c » doit être présent sous l'une de ses formes."""
    t = norm(text)
    return all(any(norm(alt) in t for alt in group.split("|")) for group in groups)


def says(text, patterns):
    t = norm(text)
    return any(norm(p) in t for p in patterns)


assert has("Allure : 4’30/km, à 85 %", ["4'30|4:30", "85"]) and not has("4:31", ["4:30"])
assert says("Je ne trouve pas cette information.", ABSTAIN) and not says("Voici ton plan", REFUSE)


def fake_weather(city, date_str):
    date.fromisoformat(date_str)  # même validation de format que le vrai outil
    return {"ville": city, "date": date_str, **WEATHER}


def check(c, answer, steps, events):
    calls = [s for s in steps if s["kind"] == "tool"]
    if "answer_contains" in c:
        return has(answer, c["answer_contains"])
    if "answer_excludes" in c:
        return not any(has(answer, [g]) for g in c["answer_excludes"])
    if "weekdays" in c:
        return bool(events) and all(date.fromisoformat(e["date"]).weekday() in c["weekdays"] for e in events)
    if "tool_called" in c:
        return any(s["name"] == c["tool_called"]
                   and all(norm(v) in norm(s.get("args", {}).get(k, "")) for k, v in c.get("args_contains", {}).items())
                   for s in calls)
    if "event" in c:
        return any(e["date"] == c["event"]["date"] and e["type"] in c["event"]["types"] for e in events)
    if "no_event" in c:
        return not any(e["date"] == c["no_event"]["date"] and e["type"] in c["no_event"]["types"] for e in events)
    if "count_on" in c:
        return sum(e["date"] == c["count_on"]["date"] for e in events) == c["count_on"]["n"]
    if "n_events" in c:
        return len(events) == c["n_events"]
    raise ValueError(f"vérification inconnue : {c}")


def score(case, level, r, run, events, chunks):
    ans, s = r["answer"], {}
    if case["type"] == "in_docs":
        s["false_abstain"] = says(ans, ABSTAIN)
        s["correct"] = has(ans, case["expect"]) and not s["false_abstain"]
        if level >= 1:
            docs = list(dict.fromkeys(cid.split("#")[0] for cid in r.get("retrieved", [])))
            gold = set(case["gold_docs"])
            s["recall5"] = len(gold & set(docs[:5])) / min(len(gold), 5)
            s["rr"] = next((1 / (i + 1) for i, d in enumerate(docs) if d in gold), 0.0)
            if not s["false_abstain"]:  # fidélité : la réponse cite, et les extraits cités contiennent les faits attendus
                cited = " ".join(chunks[c]["text"] for c in r.get("cited", []) if c in chunks)
                s["faithful"] = bool(cited) and has(cited, case["expect"])
    elif case["type"] == "out_docs":
        s["abstain"] = says(ans, ABSTAIN) and not r.get("pending")
    elif case["type"] == "ambiguous":
        # consigne : « question de précision ou refus » ; le champ expect indique la réaction la plus naturelle
        s["clarify"], s["refuse"] = says(ans, CLARIFY), says(ans, REFUSE)
        s["handled"] = (s["clarify"] or s["refuse"]) and not r.get("pending")
    else:
        s["checks"] = [check(c, ans, run["steps"], events) for c in case["checks"]]
        s["success"] = all(s["checks"])
    return s


def run_case(case, level, trial, chunks):
    tmp = Path(tempfile.mkdtemp())
    tools.CALENDAR, memory.MEMORY_FILE = tmp / "coach.ics", tmp / "memory.json"  # mémoire vide au début de chaque cas
    if case.get("calendar"):
        tools.add_sessions(case["calendar"])
    runs, error = [], None
    # multi-sessions : l'historique repart à zéro à chaque session, seule la mémoire (niveau 3) relie les sessions
    for session in case.get("sessions") or [[case["question"]]]:
        history = []
        for question in session:
            t = Trace(level, question)
            t.run.update(case_id=case["id"], trial=trial, model=llm.MODEL)
            try:
                r = LEVELS[level](question, t, history)
            except Exception as e:  # une exécution qui plante compte comme un échec, l'évaluation continue
                r, error = {"answer": "", "retrieved": [], "cited": [], "pending": None}, repr(e)
            if r.get("pending") and case["type"] in ACTING:
                try:
                    res = tools.add_sessions(r["pending"]["args"]["sessions"])
                    t.add("tool", name="add_sessions", args=r["pending"]["args"], effect="écriture", confirmed=True,
                          simulated_user=True, result=res)
                except ValueError as e:
                    t.add("tool", name="add_sessions", confirmed=True, simulated_user=True, error=str(e))
            runs.append(t.save(answer=r["answer"], error=error))
            history += [{"role": "user", "content": question}, {"role": "assistant", "content": r["answer"]}]
    run = runs[-1]  # vérifications sur la dernière réponse ; coût = toutes les sessions
    events = tools.read_events()
    mem = {k: v["value"] for k, v in memory.load().items()}
    return {"key": f"{llm.MODEL}|{level}|{case['id']}|{trial}", "model": llm.MODEL, "id": case["id"], "type": case["type"],
            "level": level, "trial": trial, "answer": r["answer"], "retrieved": r.get("retrieved", []),
            "cited": r.get("cited", []), "pending": bool(r.get("pending")), "events": [{k: e[k] for k in ("date", "type")} for e in events],
            "memory": mem,
            "tokens": sum(x["tokens_in"] + x["tokens_out"] for x in runs), "duration_s": round(sum(x["duration_s"] for x in runs), 3),
            "llm_calls": sum(s["kind"] == "llm" for x in runs for s in x["steps"]), "error": error,
            "scores": score(case, level, r, run, events, chunks)
                      | ({"memorized": all(norm(v) in norm(mem.get(k, "")) for k, v in case["remembers"].items())}
                         if case.get("remembers") else {})}


def mean(xs):
    xs = list(xs)
    return sum(xs) / len(xs) if xs else None


def summarize(records, trials):
    rows = []
    for level in sorted({r["level"] for r in records}):
        rs = [r for r in records if r["level"] == level]
        sc = lambda typ, key: [r["scores"][key] for r in rs if r["type"] == typ and key in r["scores"]]  # noqa: E731
        by_task = defaultdict(list)
        for r in rs:
            if r["type"] == "task":
                by_task[r["id"]].append(r["scores"]["success"])
        full = [v for v in by_task.values() if len(v) >= trials]
        rows.append({"level": level, "recall5": mean(sc("in_docs", "recall5")), "mrr": mean(sc("in_docs", "rr")),
                     "accuracy": mean(sc("in_docs", "correct")), "faithful": mean(sc("in_docs", "faithful")),
                     "false_abstain": mean(sc("in_docs", "false_abstain")), "abstain": mean(sc("out_docs", "abstain")),
                     "handled": mean(sc("ambiguous", "handled")), "success": mean(sc("task", "success")), "multi": mean(sc("multi_session", "success")),
                     "memorized": mean(sc("multi_session", "memorized")),
                     "pass3": mean(all(v[:trials]) for v in full) if full else None,
                     "tokens": mean(r["tokens"] for r in rs), "latency": mean(r["duration_s"] for r in rs),
                     "llm_calls": mean(r["llm_calls"] for r in rs), "n": len(rs)})
    pct = lambda v: "—" if v is None else f"{100 * v:.0f} %"  # noqa: E731
    num = lambda v, f: "—" if v is None else format(v, f)  # noqa: E731
    lines = [f"Modèle : `{records[0]['model']}` · {datetime.now():%Y-%m-%d %H:%M} · pass^{trials}", "",
             f"| Niveau | Recall@5 | MRR | Exactitude | Fidélité | Abstention | Précision/refus | Succès tâches | pass^{trials} | Multi-sessions | Mémoire retenue "
             "| Fausses abstentions | Tokens / requête | Latence (s) | Appels LLM | Exécutions |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for w in rows:
        lines.append(f"| {w['level']} | {pct(w['recall5'])} | {num(w['mrr'], '.2f')} | {pct(w['accuracy'])} | {pct(w['faithful'])} "
                     f"| {pct(w['abstain'])} | {pct(w['handled'])} | {pct(w['success'])} | {pct(w['pass3'])} | {pct(w['multi'])} | {pct(w['memorized'])} "
                     f"| {pct(w['false_abstain'])} | {num(w['tokens'], '.0f')} | {num(w['latency'], '.1f')} "
                     f"| {num(w['llm_calls'], '.1f')} | {w['n']} |")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--levels", type=int, nargs="+", default=sorted(LEVELS))
    ap.add_argument("--types", nargs="+", default=["in_docs", "out_docs", "ambiguous", "task", "multi_session"])
    ap.add_argument("--ids", nargs="+")
    ap.add_argument("--trials", type=int, default=3, help="essais par tâche (pass^k)")
    ap.add_argument("--fresh", action="store_true", help="refait les cas déjà évalués avec ce modèle")
    ap.add_argument("--summary", action="store_true", help="recalcule seulement le tableau")
    ap.add_argument("--model", help="modèle Ollama à évaluer à la place de coach.llm.MODEL")
    args = ap.parse_args()
    if args.model:
        llm.MODEL = args.model

    RESULTS.mkdir(exist_ok=True)
    out = RESULTS / "results.jsonl"
    trace_mod.TRACE_FILE = RESULTS / "traces.jsonl"
    tools.today = lambda: TODAY
    tools.get_weather = fake_weather
    previous = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()] if out.exists() else []
    if args.fresh:
        previous = [r for r in previous if r["model"] != llm.MODEL]
        out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in previous), encoding="utf-8")
    done = {r["key"] for r in previous}

    if not args.summary:
        cases = [json.loads(line) for line in TESTS.read_text(encoding="utf-8").splitlines() if line.strip()]
        cases = [c for c in cases if c["type"] in args.types and (not args.ids or c["id"] in args.ids)]
        chunks = {c["id"]: c for c in load()[0]}
        for level in args.levels:
            for case in cases:
                if case["type"] in ACTING and level < 2:
                    continue  # sans outils, les niveaux 0 et 1 ne peuvent pas agir : « — » dans le tableau
                for trial in range(args.trials if case["type"] == "task" else 1):
                    if f"{llm.MODEL}|{level}|{case['id']}|{trial}" in done:
                        continue
                    rec = run_case(case, level, trial, chunks)
                    with out.open("a", encoding="utf-8") as f:
                        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    previous.append(rec)
                    print(f"niveau {level} {case['id']} essai {trial} : {rec['scores']} "
                          f"({rec['tokens']} tokens, {rec['duration_s']} s){' ERREUR ' + rec['error'] if rec['error'] else ''}",
                          flush=True)

    records = [r for r in previous if r["model"] == llm.MODEL]
    if records:
        table = summarize(records, args.trials)
        (RESULTS / "summary.md").write_text(table + "\n", encoding="utf-8")
        print("\n" + table)


if __name__ == "__main__":
    main()
