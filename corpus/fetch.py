"""Télécharge le corpus public et en extrait le texte dans corpus/docs/<id>.md, plus corpus/sources.md.

PDF ajoutés à la main : les déposer dans corpus/manual/ puis relancer ce script.
Usage : .venv\\Scripts\\python corpus\\fetch.py [--force]   (--force retélécharge les documents déjà présents)
"""
import json
import re
import sys
import urllib.parse
import urllib.request
from html.parser import HTMLParser
from io import BytesIO
from pathlib import Path

from pypdf import PdfReader

ROOT = Path(__file__).resolve().parent
DOCS, MANUAL = ROOT / "docs", ROOT / "manual"
UA = {"User-Agent": "Mozilla/5.0 (running-coach course project)"}

# Plans de la FFA (athle.fr) : identifiants de pages, titres lus sur la page.
FFA_IDS = [1026, 1374, 1378, 1379, 1370, 1390, 1391, 1389, 1387, 1388, 1375, 1377, 1371, 1373]
WIKI_TITLES = ["Vitesse maximale aérobie", "Fractionné", "Fartlek", "Marathon (sport)", "Semi-marathon"]
OTHERS = [  # (id, url, type, zone de contenu pour le HTML ou titre pour le PDF)
    ("nhs-couch-to-5k", "https://www.nhs.uk/better-health/get-active/get-running-with-couch-to-5k/couch-to-5k-running-plan", "html", ("main", "")),
    ("migros-semi-12-semaines", "https://impuls.migros.ch/dam/jcr:60522caf-0215-47b5-a414-d0ca45947ba0/semi-marathon-W12-1-FR.pdf", "pdf", "Migros – Semi-marathon, plan 12 semaines"),
]


class HtmlText(HTMLParser):
    """Texte d'une zone HTML (balise + classe), tableaux rendus en lignes « a | b | c »."""

    SKIP = {"script", "style", "select", "form", "nav", "noscript", "svg", "button"}
    BLOCK = {"p", "br", "div", "li", "h1", "h2", "h3", "h4", "table", "section"}

    def __init__(self, zone):
        super().__init__()
        self.zone_tag, self.zone_class = zone
        self.depth = self.skip = 0
        self.out, self.row, self.title = [], None, ""
        self.in_title = False
        # shortcut: rowspan géré seulement en 1re colonne (cas des plans FFA : numéro de semaine), à généraliser si un autre site en a besoin
        self.span_left, self.span_text, self.span_new = 0, "", False

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag == "title" and not self.title:  # le 1er seulement : les logos SVG ont aussi des <title>
            self.in_title = True
        if not self.depth:
            if tag == self.zone_tag and self.zone_class in (attrs.get("class") or ""):
                self.depth = 1
            return
        if tag == self.zone_tag:
            self.depth += 1
        if tag in self.SKIP:
            self.skip += 1
        elif tag == "tr":
            self.row, self.span_new = [], False
        elif tag in ("td", "th") and self.row is not None:
            self.row.append("")
            span = int(attrs.get("rowspan") or 1)
            if span > 1 and len(self.row) == 1:
                self.span_left, self.span_new = span - 1, True
        elif tag in self.BLOCK and self.row is None:
            self.out.append("\n")
        if tag in ("h1", "h2", "h3", "h4") and self.row is None:
            self.out.append("#" * int(tag[1]) + " ")

    def handle_endtag(self, tag):
        if tag == "title":
            self.in_title = False
        if not self.depth:
            return
        if tag == self.zone_tag:
            self.depth -= 1
        if tag in self.SKIP:
            self.skip = max(0, self.skip - 1)
        elif tag == "tr" and self.row is not None:
            cells = [c.strip() for c in self.row]
            if self.span_new:
                self.span_text = cells[0]
            elif self.span_left:
                cells.insert(0, self.span_text)
                self.span_left -= 1
            if any(cells):
                self.out.append("\n" + " | ".join(cells) + "\n")
            self.row = None
        elif tag in self.BLOCK and self.row is None:
            self.out.append("\n")

    def handle_data(self, data):
        if self.in_title:
            self.title += data
        if not self.depth or self.skip:
            return
        text = " ".join(data.split())
        if not text:
            return
        if self.row:
            self.row[-1] += " " + text
        elif self.row is None:
            self.out.append(text + " ")

    def text(self):
        lines = (" ".join(line.split()) for line in "".join(self.out).splitlines())
        return "\n".join(line for line in lines if line.strip("# "))


def get(url):
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as r:
        return r.read(), r.headers.get_content_charset() or "utf-8"


def html_doc(url, zone):
    data, charset = get(url)
    p = HtmlText(zone)
    p.feed(data.decode(charset, errors="replace"))
    return p.title.split("|")[0].strip(), p.text()


def pdf_text(data):
    return "\n".join(page.extract_text() or "" for page in PdfReader(BytesIO(data)).pages)


def wiki_doc(title):
    q = urllib.parse.urlencode({"action": "query", "prop": "extracts", "explaintext": 1,
                                "redirects": 1, "format": "json", "titles": title})
    data, _ = get("https://fr.wikipedia.org/w/api.php?" + q)
    page = next(iter(json.loads(data)["query"]["pages"].values()))
    # "== Titre ==" -> "## Titre" pour un découpage par titres uniforme
    text = re.sub(r"^(=+)\s*(.*?)\s*\1\s*$", lambda m: "#" * len(m.group(1)) + " " + m.group(2),
                  page["extract"], flags=re.M)
    return page["title"], text


CUT = {"## Notes et références", "## Voir aussi", "## Annexes", "## Bibliographie", "## Bibliographie indicative",
       "## Références et notes", "## Is this page useful?", "Étiquettes"}  # Étiquettes : pied de page Brooks


def tidy(doc_id, title, text):
    """Retire le bruit (références, liens « Retour », titres vides) et fixe un titre lisible pour les citations."""
    lines = []
    for line in text.splitlines():
        if line.strip() in CUT:
            break
        if line.strip() != "Retour":
            lines.append(line)
    # titre vide = suivi directement d'un titre de même niveau ou supérieur (tableaux Wikipédia non extraits)
    kept, next_level = [], 1  # fin du document = comme un titre : un titre final vide est retiré
    for line in reversed([l for l in lines if l.strip()]):
        level = len(line) - len(line.lstrip("#")) if line.startswith("#") else 0
        if level and next_level and next_level <= level:
            continue
        kept.append(line)
        next_level = level
    text = "\n".join(reversed(kept))
    if doc_id.startswith("ffa-"):  # le <title> des pages FFA est parfois faux (1374 : « 3 séances » pour 4)
        title = "FFA – " + " – ".join(l for l in text.split("\n")[:3] if "|" not in l)
    elif doc_id.startswith("wiki-") and not title.startswith("Wikipédia"):
        title = "Wikipédia – " + title
    return title, text


def jobs():
    for i in FFA_IDS:
        url = f"https://www.athle.fr/contenu/plan/{i}"
        yield f"ffa-{i}", url, "FFA", lambda u=url: html_doc(u, ("section", "archives"))
    for t in WIKI_TITLES:
        url = "https://fr.wikipedia.org/wiki/" + urllib.parse.quote(t.replace(" ", "_"))
        yield "wiki-" + re.sub(r"\W+", "-", t.lower()).strip("-"), url, "Wikipédia (CC BY-SA)", lambda t=t: wiki_doc(t)
    for doc_id, url, kind, extra in OTHERS:
        if kind == "html":
            yield doc_id, url, "NHS", lambda u=url, z=extra: html_doc(u, z)
        else:
            yield doc_id, url, "PDF", lambda u=url, t=extra: (t, pdf_text(get(u)[0]))
    for f in sorted(MANUAL.glob("*.pdf")):
        yield "manual-" + f.stem.lower(), f"fichier local : manual/{f.name}", "PDF ajouté à la main", lambda f=f: (f.stem, pdf_text(f.read_bytes()))


def main():
    DOCS.mkdir(exist_ok=True)
    MANUAL.mkdir(exist_ok=True)
    rows = []
    force = "--force" in sys.argv
    for doc_id, url, origin, fetch in jobs():
        path = DOCS / f"{doc_id}.md"
        if path.exists() and not force:  # évite de re-solliciter les sites (athle.fr limite les requêtes)
            head, _, body = path.read_text(encoding="utf-8").partition("\n\n")
            title, text = head.splitlines()[0][2:], body.strip()
        else:
            try:
                title, text = fetch()
            except Exception as e:  # une source en échec ne bloque pas les autres
                print(f"ÉCHEC {doc_id}: {e!r}")
                continue
        title, text = tidy(doc_id, title, text)
        path.write_text(f"# {title}\nSource : {url}\n\n{text}\n", encoding="utf-8")
        rows.append(f"| {doc_id} | {title} | {origin} | {url} | {len(text)} |")
        print(f"ok {doc_id}: {len(text)} caractères")
    (ROOT / "sources.md").write_text(
        "# Sources du corpus\n\nRégénéré par `corpus/fetch.py`. Contenus tous droits réservés sauf Wikipédia (CC BY-SA) : "
        "usage pédagogique avec citation, ne pas republier.\n\n"
        "| id | titre | origine | url | caractères |\n|---|---|---|---|---|\n" + "\n".join(rows) + "\n",
        encoding="utf-8")


if __name__ == "__main__":
    main()
