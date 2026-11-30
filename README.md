# Coach de course à pied — un assistant qui lit, agit et se mesure

Projet du mineur IA générative 2026, **parcours Texte**, thème **Coach de course à pied**.
Un assistant construit en 4 niveaux, chacun comparé aux précédents sur le même jeu de test :

| Niveau | Ce qu'il ajoute | Code |
|---|---|---|
| 0 · LLM seul | un prompt de coach soigné, sans documents ni outils (la référence à battre) | [coach/llm.py](coach/llm.py) |
| 1 · RAG | découpage par sections, recherche hybride `bge-m3` + BM25 (fusion RRF), réponse qui cite ses sources, abstention | [coach/rag.py](coach/rag.py) |
| 2 · Agent | 5 outils (recherche, allures, météo Open-Meteo, lecture et écriture du calendrier `.ics`), boucle bornée, règles métier dans le code, confirmation avant d'écrire | [coach/agent.py](coach/agent.py), [coach/tools.py](coach/tools.py) |
| 3 · Mémoire long terme | profil du coureur gardé d'une session à l'autre (VMA, objectif, jours dispo, blessures…), extrait de chaque message par un appel JSON dédié ; pas de séance intense si une blessure est mémorisée | [coach/memory.py](coach/memory.py), [coach/agent.py](coach/agent.py) |

Tout tourne **en local, sans GPU et sans clé d'API** : modèle `qwen3:4b-instruct` et embeddings `bge-m3` via [Ollama](https://ollama.com).
La boucle de l'agent, la validation des actions et l'évaluation sont écrites sans framework.

**Auteurs** : Alban VILLAIN et Thadée Le POEZELLER. Le projet a été fait à deux, mais exécuté et versionné depuis une
seule machine : le modèle tourne en local, et une évaluation complète prend environ 4 h sur CPU. Faire tourner les modèles
et les résultats sur un seul poste garantit que tous les chiffres viennent du même matériel et de la même installation,
d'où un historique git à un seul auteur.

## Installation (Windows, macOS ou Linux)

1. **Ollama** : installer depuis [ollama.com](https://ollama.com) (sous Windows : `winget install Ollama.Ollama`), puis télécharger les modèles (≈ 3,7 Go) :
   ```
   ollama pull qwen3:4b-instruct
   ollama pull bge-m3
   ```
2. **Python 3.12+** et les dépendances :
   ```
   python -m venv .venv
   .venv\Scripts\activate          # macOS/Linux : source .venv/bin/activate
   pip install -r requirements.txt
   ```
3. **Corpus** (non versionné : contenus publics mais tous droits réservés, sauf Wikipédia) :
   ```
   python corpus/fetch.py
   ```
   Le script télécharge 21 des 22 documents listés dans [corpus/sources.md](corpus/sources.md) et n'en garde que le texte.
   Le guide Brooks 10 km a été ajouté à la main : enregistrer la page
   [10K Running & Training Plans](https://www.brooksrunning.com/fr_fr/blog/training-workouts/10k-training-for-beginner-and-advanced-runners.html)
   en PDF dans `corpus/manual/`, puis relancer `python corpus/fetch.py`.
   L'index de recherche (`corpus/index/`) se construit seul à la première question (≈ 3 min sur CPU).

Aucune variable d'environnement n'est nécessaire ; voir [.env.example](.env.example) si Ollama n'écoute pas à l'adresse par défaut.

## Lancer l'application

```
streamlit run app.py
```

Dans la barre latérale : choix du niveau 0 à 3, nouvelle conversation, mémoire du coach (et bouton pour l'effacer).
Sous chaque réponse : sources citées, tokens, durée et trace complète. Quand l'agent propose d'ajouter des séances,
rien n'est écrit avant un clic sur « Confirmer ». Les séances confirmées vont dans `calendar/coach.ics`,
importable dans Google Agenda, Outlook ou Apple Calendrier. Chaque exécution est tracée dans `traces/runs.jsonl`.

## Reproduire l'évaluation

```
python eval.py
```

- Jeu de test : [eval/tests.jsonl](eval/tests.jsonl), 48 cas : 21 réponses dans les documents, 5 hors documents,
  5 demandes ambiguës ou hors sujet, 10 tâches en plusieurs étapes (3 essais chacune, pour pass^3), 7 scénarios multi-sessions.
- Résultats bruts : [eval/results/results.jsonl](eval/results/results.jsonl) (une ligne par exécution),
  traces : [eval/results/traces.jsonl](eval/results/traces.jsonl), tableau : [eval/results/summary.md](eval/results/summary.md).
  [eval/results/test_recherche_forcee.jsonl](eval/results/test_recherche_forcee.jsonl) : test sur 4 cas d'une variante
  non retenue (recherche forcée au niveau 2, voir le rapport, échec 1).
- Les résultats présents sont réutilisés : `python eval.py` réaffiche alors le tableau. `python eval.py --fresh` refait
  toutes les exécutions (plusieurs heures sur CPU) ; une exécution interrompue reprend où elle s'était arrêtée.
- Options : `--levels 0 1`, `--types in_docs task`, `--ids T01 M02`, `--trials 3`, `--model qwen2.5:3b`, `--summary`.
- Reproductibilité : date du jour fixée (lundi 30/11/2026), météo simulée, un calendrier et une mémoire temporaires
  par exécution ; dans les tâches, la confirmation de l'utilisateur est simulée.

Vérifications automatiques sans modèle : `python -m coach.tools` et `python -m coach.memory`.

## Structure

```
app.py               interface Streamlit
eval.py              une commande pour le tableau de résultats
coach/llm.py         client Ollama + niveau 0
coach/rag.py         niveau 1 : découpage, index, recherche hybride, citations, abstention
coach/tools.py       outils de l'agent, schémas JSON, règles métier
coach/agent.py       niveaux 2 et 3 : boucle bornée, confirmation des écritures, extraction de la mémoire
coach/memory.py      niveau 3 : mémoire long terme
coach/trace.py       traces JSONL
corpus/fetch.py      construction du corpus ; corpus/sources.md : sources et licences
eval/tests.jsonl     jeu de test ; eval/run_eval.py : métriques ; eval/results/ : résultats et traces
report/              rapport (HTML source et PDF)
```
