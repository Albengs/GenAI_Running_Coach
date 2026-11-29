"""Outils de l'agent (niveau 2) et règles métier vérifiées par du code.

Effets : compute_paces = calcul, get_weather / list_calendar / search_docs = lecture,
add_sessions = écriture (n'est exécuté qu'après confirmation de l'utilisateur, voir agent.py et app.py).
Auto-test : .venv\\Scripts\\python -m coach.tools
"""
import json
import re
import urllib.parse
import urllib.request
import uuid
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CALENDAR = ROOT / "calendar" / "coach.ics"
SESSION_TYPES = ["footing", "sortie_longue", "fractionne", "seuil", "competition", "renforcement"]
HARD = {"fractionne", "seuil", "competition"}
RACES = {"5 km": 5, "10 km": 10, "semi-marathon": 21.0975, "marathon": 42.195}
# Repères usuels en % de VMA (allure lente -> rapide). Le seuil vers 85 % et le fractionné 95-110 % rejoignent Wikipédia (VMA).
VMA_ZONES = {"footing / endurance": (0.60, 0.70), "allure marathon": (0.75, 0.80), "allure semi-marathon": (0.80, 0.85),
             "seuil / allure 10 km": (0.85, 0.90), "fractionné VMA": (0.95, 1.05)}


def today():
    return date.today()  # fonction à part pour que l'évaluation puisse fixer la date


# ---------- Allures (calcul) ----------

def parse_time(text):
    """'50:00', '1:45:00', '1h45', '1h45m30s' -> secondes."""
    s = str(text).strip().lower().replace(" ", "")
    m = re.fullmatch(r"(\d+)h(\d{1,2})?(?:m(?:in)?)?(\d{1,2})?s?", s)
    if m:
        h, mi, se = (int(x or 0) for x in m.groups())
        return h * 3600 + mi * 60 + se
    parts = s.split(":")
    if not 2 <= len(parts) <= 3 or not all(re.fullmatch(r"\d+(\.\d+)?", p) for p in parts):
        raise ValueError(f"temps illisible : {text!r} (formats acceptés : 50:00, 1:45:00, 1h45)")
    secs = 0.0
    for p in parts:
        secs = secs * 60 + float(p)
    return secs


def fmt_time(seconds):
    seconds = round(seconds)
    h, rest = divmod(seconds, 3600)
    return f"{h}:{rest // 60:02d}:{rest % 60:02d}" if h else f"{rest // 60}:{rest % 60:02d}"


def fmt_pace(sec_per_km):
    sec_per_km = round(sec_per_km)
    return f"{sec_per_km // 60}:{sec_per_km % 60:02d}/km"


def compute_paces(distance_km=None, time=None, vma_kmh=None):
    out = {}
    if distance_km is not None or time is not None:
        if distance_km is None or time is None:
            raise ValueError("distance_km et time vont ensemble")
        d, t = float(distance_km), parse_time(time)
        if not (0.1 <= d <= 300 and t > 0):
            raise ValueError("distance (0,1 à 300 km) ou temps invalide")
        out["allure"] = fmt_pace(t / d)
        out["vitesse_kmh"] = round(d / (t / 3600), 2)
        # formule de Riegel T2 = T1 x (D2/D1)^1.06 : estimation, moins fiable loin de la distance de référence
        out["predictions_riegel"] = {name: {"temps": fmt_time(t * (rd / d) ** 1.06), "allure": fmt_pace(t * (rd / d) ** 1.06 / rd)}
                                     for name, rd in RACES.items()}
    if vma_kmh is not None:
        v = float(vma_kmh)
        if not 8 <= v <= 30:
            raise ValueError("VMA hors plage plausible (8 à 30 km/h)")
        out["allures_vma"] = {zone: f"{fmt_pace(3600 / (v * lo))} à {fmt_pace(3600 / (v * hi))}"
                              for zone, (lo, hi) in VMA_ZONES.items()}
    if not out:
        raise ValueError("donne distance_km + time, ou vma_kmh")
    return out


# ---------- Météo (lecture, Open-Meteo, sans clé) ----------

def fetch_json(url):
    req = urllib.request.Request(url, headers={"User-Agent": "running-coach-course-project"})
    with urllib.request.urlopen(req, timeout=20) as r:
        return json.loads(r.read())


def get_weather(city, date_str):
    d = date.fromisoformat(date_str)
    if not today() <= d <= today() + timedelta(days=15):
        raise ValueError(f"prévisions disponibles seulement du {today()} au {today() + timedelta(days=15)}")
    geo = fetch_json("https://geocoding-api.open-meteo.com/v1/search?"
                     + urllib.parse.urlencode({"name": city, "count": 1, "language": "fr"}))
    if not geo.get("results"):
        raise ValueError(f"ville inconnue : {city}")
    g = geo["results"][0]
    daily = fetch_json("https://api.open-meteo.com/v1/forecast?" + urllib.parse.urlencode({
        "latitude": g["latitude"], "longitude": g["longitude"], "timezone": "auto", "start_date": date_str, "end_date": date_str,
        "daily": "temperature_2m_min,temperature_2m_max,precipitation_sum,precipitation_probability_max,wind_speed_10m_max",
    }))["daily"]
    return {"ville": f"{g['name']} ({g.get('country', '')})", "date": date_str,
            "temp_min_c": daily["temperature_2m_min"][0], "temp_max_c": daily["temperature_2m_max"][0],
            "pluie_mm": daily["precipitation_sum"][0], "proba_pluie_pct": daily["precipitation_probability_max"][0],
            "vent_max_kmh": daily["wind_speed_10m_max"][0]}


# ---------- Calendrier .ics (lecture / écriture) ----------

def ics_escape(text):
    return str(text).replace("\\", "\\\\").replace(";", "\\;").replace(",", "\\,").replace("\n", "\\n")


def read_events(path=None):
    path = path or CALENDAR
    if not path.exists():
        return []
    events = []
    for block in re.findall(r"BEGIN:VEVENT.*?END:VEVENT", path.read_text(encoding="utf-8"), flags=re.S):
        day = re.search(r"^DTSTART[^:]*:(\d{8})", block, flags=re.M)
        title = re.search(r"^SUMMARY:(.*)$", block, flags=re.M)
        kind = re.search(r"^CATEGORIES:(.*)$", block, flags=re.M)
        if day:
            events.append({"date": datetime.strptime(day.group(1), "%Y%m%d").date().isoformat(),
                           "title": title.group(1).strip().replace("\\,", ",") if title else "",
                           "type": kind.group(1).strip() if kind else "", "raw": block})
    return sorted(events, key=lambda e: e["date"])


def list_calendar(start_date=None, end_date=None):
    start = start_date or today().isoformat()
    end = end_date or (date.fromisoformat(start) + timedelta(days=30)).isoformat()
    return {"periode": [start, end],
            "evenements": [{k: e[k] for k in ("date", "title", "type")} for e in read_events() if start <= e["date"] <= end]}


def check_sessions(sessions, path=None):
    """Règles métier avant toute écriture. Renvoie la liste des erreurs (vide = OK)."""
    if not isinstance(sessions, list) or not sessions:
        return ["sessions doit être une liste non vide"]
    if len(sessions) > 28:
        return ["28 séances maximum par ajout"]
    errors, days = [], {}
    for e in read_events(path):
        days[e["date"]] = e["type"]
    new = []
    for i, s in enumerate(sessions, 1):
        if not isinstance(s, dict):
            errors.append(f"séance {i} : format invalide")
            continue
        try:
            d = date.fromisoformat(str(s.get("date")))
        except ValueError:
            errors.append(f"séance {i} : date invalide {s.get('date')!r} (format AAAA-MM-JJ)")
            continue
        if not today() <= d <= today() + timedelta(days=365):
            errors.append(f"séance {i} : le {d} n'est pas dans l'année à venir")
        if s.get("type") not in SESSION_TYPES:
            errors.append(f"séance {i} : type {s.get('type')!r} inconnu ({', '.join(SESSION_TYPES)})")
        dur = s.get("duration_min")
        if not isinstance(dur, (int, float)) or not 10 <= dur <= 300:
            errors.append(f"séance {i} : durée {dur!r} hors de 10 à 300 min")
        if not str(s.get("title") or "").strip():
            errors.append(f"séance {i} : titre manquant")
        if d.isoformat() in days:
            errors.append(f"séance {i} : il y a déjà une séance le {d}")
        days[d.isoformat()] = s.get("type")
        new.append(d)
    pairs = {tuple(sorted((d, d + timedelta(days=k)))) for d in new for k in (-1, 1)}
    for a, b in sorted(pairs):  # pas deux séances dures deux jours de suite (récupération), y compris avec l'existant
        if days.get(a.isoformat()) in HARD and days.get(b.isoformat()) in HARD:
            errors.append(f"deux séances intenses de suite le {a} et le {b} : intercale un footing ou du repos")
    return errors


def add_sessions(sessions, path=None):
    """ÉCRITURE : à n'appeler qu'après confirmation de l'utilisateur."""
    path = path or CALENDAR
    errors = check_sessions(sessions, path)
    if errors:
        raise ValueError("; ".join(errors))
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    blocks = [e["raw"] for e in read_events(path)]
    for s in sessions:
        d = date.fromisoformat(s["date"])
        blocks.append("\r\n".join([
            "BEGIN:VEVENT", f"UID:{uuid.uuid4()}@coach", f"DTSTAMP:{stamp}",
            f"DTSTART;VALUE=DATE:{d:%Y%m%d}", f"DTEND;VALUE=DATE:{d + timedelta(days=1):%Y%m%d}",
            f"SUMMARY:{ics_escape(s['title'])} ({int(s['duration_min'])} min)", f"CATEGORIES:{s['type']}",
            f"DESCRIPTION:{ics_escape(s.get('description', ''))}", "END:VEVENT"]))
    path.parent.mkdir(exist_ok=True)
    # shortcut: lignes non repliées à 75 octets (RFC 5545) ; Google/Outlook/Apple l'acceptent, à replier si un client refuse le fichier
    path.write_text("\r\n".join(["BEGIN:VCALENDAR", "VERSION:2.0", "PRODID:-//Coach course a pied//FR", *blocks,
                                 "END:VCALENDAR"]) + "\r\n", encoding="utf-8", newline="")
    return {"ajoutees": len(sessions), "fichier": str(path.relative_to(ROOT) if path.is_relative_to(ROOT) else path)}


# ---------- Schémas JSON pour le modèle ----------

def _fn(name, description, properties, required):
    return {"type": "function", "function": {"name": name, "description": description, "parameters": {
        "type": "object", "properties": properties, "required": required}}}


TOOLS = [
    _fn("search_docs", "Cherche dans les plans d'entraînement et guides (FFA, NHS, Wikipédia, Migros, Brooks). "
        "Renvoie des extraits numérotés à citer [n].",
        {"query": {"type": "string", "description": "question ou mots-clés"}}, ["query"]),
    _fn("compute_paces", "À partir d'une course DÉJÀ réalisée (distance + temps), calcule son allure et prédit le temps et "
        "l'allure sur 5 km, 10 km, semi-marathon et marathon. À partir de la VMA, donne les allures d'entraînement. "
        "Exemple : « 10 km en 50 min » -> distance_km=10, time='50:00'.",
        {"distance_km": {"type": "number", "description": "distance de la course réalisée, en km"},
         "time": {"type": "string", "description": "temps de cette course réalisée, ex. '50:00' ou '1:45:00'"},
         "vma_kmh": {"type": "number", "description": "VMA en km/h, seulement si l'utilisateur l'a donnée"}}, []),
    _fn("get_weather", "Prévisions météo d'une ville pour un jour (aujourd'hui à J+15).",
        {"city": {"type": "string"}, "date_str": {"type": "string", "description": "AAAA-MM-JJ"}}, ["city", "date_str"]),
    _fn("list_calendar", "Liste les séances déjà présentes dans le calendrier de l'utilisateur.",
        {"start_date": {"type": "string", "description": "AAAA-MM-JJ"}, "end_date": {"type": "string", "description": "AAAA-MM-JJ"}}, []),
    _fn("add_sessions", "Ajoute des séances au calendrier. Appelle-le directement quand l'utilisateur demande un ajout : "
        "l'interface lui demandera de confirmer avant d'écrire.",
        {"sessions": {"type": "array", "items": {"type": "object", "properties": {
            "date": {"type": "string", "description": "AAAA-MM-JJ"},
            "title": {"type": "string", "description": "ex. 'Fractionné 10x400'"},
            "type": {"type": "string", "enum": SESSION_TYPES},
            "duration_min": {"type": "integer"},
            "description": {"type": "string", "description": "détail de la séance"}},
            "required": ["date", "title", "type", "duration_min"]}}}, ["sessions"]),
]
EFFECTS = {"search_docs": "lecture", "compute_paces": "calcul", "get_weather": "lecture",
           "list_calendar": "lecture", "add_sessions": "écriture (confirmation requise)"}


if __name__ == "__main__":
    import tempfile

    assert parse_time("50:00") == 3000 and parse_time("1:45:00") == parse_time("1h45") == 6300
    p = compute_paces(10, "50:00")
    assert p["allure"] == "5:00/km" and p["vitesse_kmh"] == 12.0
    assert p["predictions_riegel"]["semi-marathon"]["allure"] == "5:14/km", p["predictions_riegel"]
    assert compute_paces(vma_kmh=15)["allures_vma"]["fractionné VMA"] == "4:13/km à 3:49/km"
    for bad in ({"distance_km": 10}, {"vma_kmh": 50}, {}):
        try:
            compute_paces(**bad)
            raise AssertionError(bad)
        except ValueError:
            pass

    cal = Path(tempfile.mkdtemp()) / "test.ics"
    d1, d2 = (today() + timedelta(days=1)).isoformat(), (today() + timedelta(days=2)).isoformat()
    ok = [{"date": d1, "title": "Footing", "type": "footing", "duration_min": 45},
          {"date": d2, "title": "VMA 10x400, test", "type": "fractionne", "duration_min": 50}]
    assert add_sessions(ok, cal) == {"ajoutees": 2, "fichier": str(cal)}
    assert [e["title"] for e in read_events(cal)] == ["Footing (45 min)", "VMA 10x400, test (50 min)"]
    d3 = (today() + timedelta(days=3)).isoformat()
    assert any("déjà une séance" in e for e in check_sessions([{**ok[0]}], cal))
    assert any("intenses de suite" in e for e in check_sessions([{**ok[1], "date": d3, "type": "seuil"}], cal))
    assert any("année à venir" in e for e in check_sessions([{**ok[0], "date": "2020-01-01"}], cal))
    assert check_sessions("pas une liste") and check_sessions([{"date": "demain"}])
    print("tools ok")
