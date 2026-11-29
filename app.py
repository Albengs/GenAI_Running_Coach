import streamlit as st

from coach import memory
from coach.agent import level2, level3
from coach.llm import level0
from coach.rag import level1
from coach.tools import add_sessions
from coach.trace import Trace

LEVELS = {0: ("0 · LLM seul", level0), 1: ("1 · RAG", level1), 2: ("2 · Agent", level2),
          3: ("3 · Agent + mémoire", level3)}

st.set_page_config(page_title="Coach de course", page_icon="🏃")
st.title("🏃 Coach de course à pied")

ss = st.session_state
ss.setdefault("history", [])  # {"role", "content", "sources", "run"}
ss.setdefault("pending", None)  # écriture proposée par l'agent, en attente de confirmation

level = st.sidebar.radio("Niveau", list(LEVELS), format_func=lambda n: LEVELS[n][0])
if st.sidebar.button("Nouvelle conversation"):
    ss.history, ss.pending = [], None
    st.rerun()

st.sidebar.subheader("Mémoire du coach (niveau 3)")
known = memory.load()
for key, v in known.items():
    st.sidebar.caption(f"{memory.KEYS.get(key, key)} : {v['value']}")
if not known:
    st.sidebar.caption("Rien de mémorisé.")
elif st.sidebar.button("Effacer la mémoire"):
    for key in list(known):
        memory.forget(key)
    st.rerun()


def say(content, run=None, sources=()):
    ss.history.append({"role": "assistant", "content": content, "sources": list(sources), "run": run})


for m in ss.history:
    with st.chat_message(m["role"]):
        st.write(m["content"])
        for source in m.get("sources", []):
            st.caption(source)
        if m.get("run"):
            st.caption(f"niveau {m['run']['level']} · {m['run']['tokens_in']}+{m['run']['tokens_out']} tokens · {m['run']['duration_s']} s")
            with st.expander("Trace"):
                st.json(m["run"])

if ss.pending:
    yes, no = st.columns(2)
    if yes.button("✅ Confirmer l'ajout au calendrier", use_container_width=True):
        trace = Trace(ss.pending["level"], "confirmation : add_sessions")
        try:
            res = add_sessions(ss.pending["args"]["sessions"])
            trace.add("tool", name="add_sessions", args=ss.pending["args"], effect="écriture", confirmed=True, result=res)
            msg = f"✅ {res['ajoutees']} séance(s) ajoutée(s) au calendrier ({res['fichier']})."
        except ValueError as e:  # le calendrier a pu changer depuis la proposition : règles revérifiées
            trace.add("tool", name="add_sessions", confirmed=True, error=str(e))
            msg = f"Ajout impossible : {e}"
        say(msg, trace.save(answer=msg))
        ss.pending = None
        st.rerun()
    if no.button("Annuler", use_container_width=True):
        say("Ajout annulé, rien n'a été écrit.")
        ss.pending = None
        st.rerun()

question = st.chat_input("Pose ta question au coach…")
if question:
    prior = [{"role": m["role"], "content": m["content"]} for m in ss.history]
    ss.history.append({"role": "user", "content": question})
    ss.pending = None  # une nouvelle question abandonne la proposition en cours
    trace = Trace(level, question)
    try:
        with st.spinner("Le coach réfléchit…"):
            result = LEVELS[level][1](question, trace, prior)
    except Exception as e:  # Ollama arrêté, modèle absent… : on trace l'échec puis on l'affiche
        say(f"Erreur : {e}", trace.save(error=repr(e)))
        st.rerun()
    say(result["answer"], trace.save(answer=result["answer"]), result["sources"])
    if result.get("pending"):
        ss.pending = {**result["pending"], "level": level}
    st.rerun()
