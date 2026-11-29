"""Niveau 3 : mémoire long terme. Profil du coureur (VMA, objectif, jours dispo, blessures…) gardé d'une session à l'autre.

Écriture par l'outil remember / forget. Pas de confirmation : la mémoire est modifiable et visible dans l'interface
(bouton « Effacer la mémoire »), contrairement au calendrier. Règles vérifiées par du code : clés fixées, valeurs bornées.
Auto-test : .venv\\Scripts\\python -m coach.memory
"""
import json
from datetime import date
from pathlib import Path

from coach import tools

MEMORY_FILE = Path(__file__).resolve().parent.parent / "data" / "memory.json"
KEYS = {
    "vma_kmh": "VMA en km/h",
    "course_reference": "dernière course de référence (distance et temps)",
    "objectif": "objectif (course, temps visé)",
    "date_course": "date de la course objectif (AAAA-MM-JJ)",
    "niveau": "niveau et volume d'entraînement",
    "jours_dispo": "jours disponibles pour courir",
    "blessures": "blessures ou douleurs en cours",
    "ville": "ville où il court",
    "preferences": "préférences (terrain, horaires…)",
}


def load():
    return json.loads(MEMORY_FILE.read_text(encoding="utf-8")) if MEMORY_FILE.exists() else {}


def _save(mem):
    MEMORY_FILE.parent.mkdir(exist_ok=True)
    MEMORY_FILE.write_text(json.dumps(mem, ensure_ascii=False, indent=1), encoding="utf-8")


def remember(key, value):
    if key not in KEYS:
        raise ValueError(f"clé inconnue {key!r} : {', '.join(KEYS)}")
    value = str(value).strip()
    if not value or len(value) > 200:
        raise ValueError("valeur vide ou trop longue (200 caractères maximum)")
    if key == "vma_kmh":
        v = float(value.replace(",", ".").lower().replace("km/h", "").strip())
        if not 8 <= v <= 30:
            raise ValueError("VMA hors plage plausible (8 à 30 km/h)")
        value = f"{v:g}"
    if key == "date_course":
        date.fromisoformat(value)
    mem = load()
    mem[key] = {"value": value, "updated": tools.today().isoformat()}
    _save(mem)
    return {"memorise": key, "valeur": value}


def forget(key):
    mem = load()
    if mem.pop(key, None) is None:
        raise ValueError(f"rien n'est mémorisé pour {key!r}")
    _save(mem)
    return {"oublie": key}


def as_prompt():
    mem = load()
    known = "\n".join(f"- {KEYS[k]} : {v['value']} (noté le {v['updated']})" for k, v in mem.items() if k in KEYS)
    return f"""

Mémoire long terme (ce que le coureur t'a dit lors des sessions précédentes) :
{known or "- (rien pour l'instant)"}
Utilise ces informations sans les redemander. Quand le coureur donne une information durable sur lui
({", ".join(KEYS)}), appelle remember ; s'il la corrige, rappelle remember avec la nouvelle valeur ;
s'il demande d'oublier, appelle forget. Tiens compte des blessures avant de proposer une séance intense."""


TOOLS = [
    {"type": "function", "function": {
        "name": "remember", "description": "Mémorise une information durable sur le coureur pour les prochaines sessions.",
        "parameters": {"type": "object", "properties": {
            "key": {"type": "string", "enum": list(KEYS)},
            "value": {"type": "string", "description": "valeur courte, ex. '16' pour la VMA, '10 km en 45:00'"}},
            "required": ["key", "value"]}}},
    {"type": "function", "function": {
        "name": "forget", "description": "Efface une information mémorisée.",
        "parameters": {"type": "object", "properties": {"key": {"type": "string", "enum": list(KEYS)}}, "required": ["key"]}}},
]
EFFECTS = {"remember": "écriture (mémoire, modifiable)", "forget": "écriture (mémoire, modifiable)"}


if __name__ == "__main__":
    import tempfile

    MEMORY_FILE = Path(tempfile.mkdtemp()) / "memory.json"
    assert "rien pour l'instant" in as_prompt()
    assert remember("vma_kmh", "16,5 km/h") == {"memorise": "vma_kmh", "valeur": "16.5"}
    remember("ville", "Lyon")
    remember("vma_kmh", "17")  # correction : la nouvelle valeur remplace l'ancienne
    assert load()["vma_kmh"]["value"] == "17" and "Lyon" in as_prompt()
    forget("ville")
    assert "ville" not in load()
    for bad in [("age", "30"), ("vma_kmh", "45"), ("vma_kmh", "rapide"), ("date_course", "avril"), ("niveau", "")]:
        try:
            remember(*bad)
            raise AssertionError(bad)
        except ValueError:
            pass
    print("memory ok")
