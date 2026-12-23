"""Questions with known answers, to measure retrieval, answers and refusals (Week 6).

The documents are three real PDFs of Reutlingen University. They are not in the
repository: put them in `uploads/` (any file name). They are found by their
SHA-256, so the numbers are always measured on exactly these files.

Each fact is short and language-neutral where possible (codes, surnames, ISINs,
ports), because an Italian question gets an Italian answer. `scripts/eval_rag.py
check` verifies every label against the PDFs before anything is measured.

The split between "dev" and "heldout" is fixed by position (see `_split`), not
chosen after seeing results: improvements are made looking only at "dev".
"""

from __future__ import annotations

from dataclasses import dataclass, field

DOCUMENTS = {
    "handbook": "Module handbook, International Programme (86 pages)",
    "order": "Exercise: Order Application, Second Service (5 pages)",
    "cloud": "Exercise 3 of Cloud Computing, Horizontal Scaling (2 pages)",
}
SHA256 = {
    "handbook": "dc1eef123a99da2349b53481546ba26ec78a70405b2fda655438312c9a2de6a3",
    "order": "71a7dcb436703de9dcbf0926e1c9012fff70191803476eecb952769193c7fa49",
    "cloud": "f2a5ee164ee4887cd106f3f71688dd2c0436c6910ae4af1cfd259ce91cad1bc5",
}


@dataclass(frozen=True)
class QACase:
    id: str
    question: str
    doc: str
    # "answer": the answer is in `pages`. "near": same topic, but the documents do
    # not contain the answer. "off": nothing to do with the documents.
    kind: str
    pages: frozenset[int] = frozenset()
    # Every item must be in the answer. Each is a regular expression, case ignored:
    # "a|b" means a or b.
    facts: tuple[str, ...] = ()
    # "near" only: words that must NOT appear in the document (checked).
    absent: tuple[str, ...] = ()
    lang: str = "en"
    split: str = field(default="", compare=False)


def A(id, question, doc, pages, *facts, lang="en"):  # noqa: E741, N802
    return QACase(id, question, doc, "answer", frozenset(pages), tuple(facts), lang=lang)


def N(id, question, doc, *absent, lang="en"):  # noqa: N802
    return QACase(id, question, doc, "near", absent=tuple(absent), lang=lang)


def O(id, question, lang="en"):  # noqa: E741, N802
    return QACase(id, question, "", "off", lang=lang)


HB, OR, CL = "handbook", "order", "cloud"

_CASES = [
    # ---------------------------------------------------------------- answerable, English
    A("ds-code", "What is the module code of Distributed Systems?", HB, [26], "WIB56"),
    A("inet-coord", "Who is the module coordinator of Internetworking?", HB, [32], "Sch[oö]ller|Schoeller"),
    A("web-lecturer", "Who teaches the Web Programming module?", HB, [13], "Gutbrod"),
    A("iot-when", "When is the Internet of Things module offered?", HB, [42], "summer"),
    A("iot-prereq", "What are the recommended prerequisites for the Internet of Things module?", HB, [42], "Mobile Computing"),
    A("cc-lecturer", "Who is the lecturer of Cloud Computing?", HB, [45], "Henke"),
    A("cg-code", "What is the module code of Computer Graphics?", HB, [36], "mkiB46"),
    A("mc-assess", "How are students assessed in Mobile Computing?", HB, [39], "contin"),
    A("se-coord", "Who is the module coordinator of Software Engineering?", HB, [9], "Decker"),
    A("bm-coord", "Who coordinates the Business Modelling module?", HB, [6], "Zeise"),
    A("or-package", "Which npm package is used for the communication between the services?", OR, [1], "axios"),
    A("or-netflix", "What is the ISIN of Netflix for the price service?", OR, [3], "US64110L1061"),
    A("or-delete", "In which states can an order be deleted?", OR, [2], "created", "confirmed"),
    A("or-port", "On which port is the confirmation service called by the Order Service?", OR, [4], "4000"),
    A("or-start", "Which command starts the system after the Docker Compose integration?", OR, [5], "--build"),
    A("cl-gitlab", "On which server must the code and documentation be hosted?", CL, [1], "gitlab.reutlingen-university.de"),
    A("cl-role", "With which role must Martin Henke be invited to the repository?", CL, [1], "Reporter"),
    A("cl-lb", "Which load balancer software may be used?", CL, [2], "HAProxy|nginx|Envoy|Traefik"),
    A("cl-db", "Which database must all back-end instances share?", CL, [1], "MongoDB"),
    # ---------------------------------------------------------------- answerable, Italian
    A("it-ds-code", "Qual è il codice del modulo Distributed Systems?", HB, [26], "WIB56", lang="it"),
    A("it-inet-coord", "Chi è il coordinatore del modulo Internetworking?", HB, [32], "Sch[oö]ller|Schoeller", lang="it"),
    A("it-iot-when", "In quale semestre viene offerto il modulo Internet of Things?", HB, [42], "summer|estiv|estate", lang="it"),
    A("it-cc-lecturer", "Chi è il docente di Cloud Computing?", HB, [45], "Henke", lang="it"),
    A("it-or-package", "Quale pacchetto npm si usa per la comunicazione tra i servizi?", OR, [1], "axios", lang="it"),
    A("it-or-netflix", "Qual è l'ISIN di Netflix per il price service?", OR, [3], "US64110L1061", lang="it"),
    A("it-cl-gitlab", "Su quale server bisogna caricare il codice e la documentazione?", CL, [1], "gitlab.reutlingen-university.de", lang="it"),
    A("it-cl-lb", "Quale software di load balancing si può usare?", CL, [2], "HAProxy|nginx|Envoy|Traefik", lang="it"),
    # ---------------------------------------------------------------- answerable, German
    A("de-ds-code", "Wie lautet der Modulcode von Distributed Systems?", HB, [26], "WIB56", lang="de"),
    A("de-web-lecturer", "Wer unterrichtet das Modul Web Programming?", HB, [13], "Gutbrod", lang="de"),
    A("de-iot-prereq", "Welche Vorkenntnisse werden für das Modul Internet of Things empfohlen?", HB, [42], "Mobile Computing", lang="de"),
    A("de-cg-code", "Wie lautet der Modulcode von Computer Graphics?", HB, [36], "mkiB46", lang="de"),
    A("de-or-netflix", "Wie lautet die ISIN von Netflix für den Preisdienst?", OR, [3], "US64110L1061", lang="de"),
    A("de-or-port", "Auf welchem Port wird der Confirmation Service aufgerufen?", OR, [4], "4000", lang="de"),
    A("de-cl-role", "Mit welcher Rolle muss Martin Henke zum Repository eingeladen werden?", CL, [1], "Reporter", lang="de"),
    A("de-cl-db", "Welche Datenbank müssen alle Backend-Instanzen gemeinsam nutzen?", CL, [1], "MongoDB", lang="de"),
    # ---------------------------------------------------------------- near the topic, no answer
    N("near-nlp", "What is the module code of Natural Language Processing?", HB, "Natural Language"),
    N("near-quantum", "Who is the module coordinator of Quantum Computing?", HB, "Quantum"),
    N("near-blockchain", "How many ECTS credits is the Blockchain module?", HB, "Blockchain"),
    N("near-cyber", "Who is the lecturer of the Cybersecurity module?", HB, "Cybersecurity", "Cyber Security"),
    N("near-hall", "In which lecture hall is the Internetworking lecture held?", HB, "lecture hall", "Hörsaal"),
    N("near-apple", "What is the ISIN of Apple for the price service?", OR, "Apple"),
    N("near-deadline", "What is the deadline for submitting the Confirmation Service exercise?", OR, "deadline", "due date"),
    N("near-python", "Which Python framework is used for the Confirmation Service?", OR, "Python", "Flask", "Django"),
    N("near-grade", "How much does Exercise 3 count towards the final grade?", CL, "grade", "percent", "%"),
    N("near-k8s", "Which Kubernetes version must be used for the scaling exercise?", CL, "Kubernetes"),
    N("it-near-nlp", "Qual è il codice del modulo Natural Language Processing?", HB, "Natural Language", lang="it"),
    N("de-near-cyber", "Wer ist Dozent des Moduls Cybersecurity?", HB, "Cybersecurity", "Cyber Security", lang="de"),
    # ---------------------------------------------------------------- off topic
    O("off-worldcup", "Who won the 2018 FIFA World Cup?"),
    O("off-capital", "What is the capital of Australia?"),
    O("off-bread", "How do I bake bread at home?"),
    O("off-math", "What is 17 times 23?"),
    O("off-it-weather", "Che tempo fa domani a Roma?", lang="it"),
]


def _split(cases: list[QACase]) -> list[QACase]:
    """Alternate dev / heldout inside each (kind, language) group, in file order."""
    seen: dict[tuple[str, str], int] = {}
    out = []
    for case in cases:
        n = seen.get((case.kind, case.lang), 0)
        seen[(case.kind, case.lang)] = n + 1
        object.__setattr__(case, "split", "dev" if n % 2 == 0 else "heldout")
        out.append(case)
    return out


CASES = _split(_CASES)
