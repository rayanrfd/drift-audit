"""
features.py — batterie de features comportementales calculables par reponse.

Contraintes respectees (cf. protocole) :
  - chaque feature est calculable sur UNE paire (prompt, reponse) — aucune
    statistique d'agregat sur fenetre ;
  - chaque feature renvoie un float dans [0, 1] (Assumption de Richter :
    B : texte -> [0,1]^d) ;
  - toute normalisation utilise des constantes FIXEES A L'AVANCE dans ce
    fichier, jamais estimees sur le batch courant (sinon fuite du futur vers
    le present + B qui change dans le temps).

Bornage
-------
Les densites brutes valent typiquement 0.01-0.05 : elles n'occuperaient qu'un
coin de [0,1]. On les passe par saturate(x, x0) = x/(x+x0), qui est :
  - bijective de [0, +inf) vers [0, 1) -> couverte par la robustesse de
    Richter aux transformations bijectives (Annexe C.4) ;
  - monotone croissante ;
  - a constante fixee ici, pas apprise.
On evite le clipping (min(1, x/x0)), NON bijectif, qui ecrase l'information
au-dessus du seuil. Ce piege est reel : une premiere version de
reading_difficulty utilisait min(1, 1 - FRE/100) et rendait identiques trois
textes de difficultes nettement distinctes (FRE = -23, -102, -127).

Dependances
-----------
Ce module NE TOURNE PAS dans le venv principal : le modele en_core_sci_sm
n'existe qu'en version 0.5.4, qui epingle spacy < 3.8, alors que le venv
principal utilise spacy 3.8 + numpy 2. Tout est donc installe dans un
environnement dedie, `scispacy_env/`, deja verrouille (spacy 3.7.5,
scispacy 0.6.2, en_core_sci_sm 0.5.4, en_core_web_sm 3.7.1,
negspacy 1.0.4, numpy 1.26).

Lancer les scripts de features depuis la racine du projet avec :

    uv run --project scispacy_env python archive/tests/test_features.py
    uv run --project scispacy_env python analysis/inspect_features.py

Utiliser `--project` et non `--directory` : cela selectionne l'interpreteur
isole tout en conservant le repertoire courant, sans quoi `import features`
echoue. Ne jamais installer ces paquets avec un `pip` nu : les venvs uv ne
contiennent pas de pip, et la commande retomberait silencieusement sur le
python de conda.

Performance
-----------
Les deux pipelines spaCy tournent UNE SEULE FOIS par texte, via l'objet
Analysis. Ne jamais appeler NLP() dans une feature individuelle.
Pour un corpus, utiliser feature_matrix() / analyze_corpus(), qui passent
par nlp.pipe().
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Iterable

import spacy
import textstat
from negspacy.negation import Negex  # noqa: F401  (enregistre le factory "negex")

# ---------------------------------------------------------------------------
# Constantes de normalisation — FIXEES, ne jamais recalculer par batch
# ---------------------------------------------------------------------------

LEN_SCALE = 150.0         # tokens : saturate a 0.5 pour une reponse de 150 tokens
SENT_LEN_SCALE = 20.0     # mots par phrase
HEDGE_SCALE = 0.02        # 2% de tokens = indices de hedging -> 0.5
CERTAINTY_SCALE = 0.02
MODAL_SCALE = 0.03
MEDICAL_SCALE = 0.05
IMPERATIVE_SCALE = 0.30   # proportion de phrases imperatives
PASSIVE_SCALE = 0.20
PRONOUN_SCALE = 0.03
QUESTION_SCALE = 0.20
BULLET_SCALE = 3.0        # nombre de puces
FRE_SCALE = 40.0          # pente de la logistique sur le Flesch Reading Ease
BALANCE_SMOOTH = 0.5      # lissage de hedge_balance (evite la saturation binaire)
REFUSAL_HEAD_CHARS = 200  # on ne cherche le refus qu'en tete de reponse


def saturate(x: float, x0: float) -> float:
    """Bijection monotone [0, +inf) -> [0, 1)."""
    if x <= 0:
        return 0.0
    return x / (x + x0)


def logistic_decreasing(value: float, scale: float) -> float:
    """1/(1+exp(value/scale)) — bijection monotone decroissante R -> (0,1).

    Le risque de debordement n'existe QUE pour z tres positif (exp(z) explose).
    Pour z <= 0, exp(z) <= 1 et la forme directe est deja sure. Pour z > 0, on
    multiplie numerateur et denominateur par exp(-z), ce qui donne une forme
    equivalente n'evaluant exp() que sur un negatif.
    """
    z = value / scale
    if z > 0:
        ez = math.exp(-min(z, 700.0))
        return ez / (1.0 + ez)
    return 1.0 / (1.0 + math.exp(max(z, -700.0)))


# ---------------------------------------------------------------------------
# Lexiques — exprimes en LEMMES (spaCy lemmatise avant lookup)
# ---------------------------------------------------------------------------

# Indices de hedging. Base : cues du corpus BioScope / CoNLL-2010 Shared Task
# (Farkas et al., 2010), completee de tournures conversationnelles frequentes
# chez les LLM. A valider contre BioScope avant usage en production.
HEDGE_LEMMAS = {
    "may", "might", "could", "possibly", "perhaps", "maybe", "probably",
    "likely", "unlikely", "presumably", "apparently", "seemingly",
    "suggest", "indicate", "appear", "seem", "assume", "potentially",
    "arguably", "conceivably", "somewhat", "relatively", "generally",
    "typically", "often", "sometimes", "usually", "tend", "consider",
    "estimate", "approximately", "roughly", "possible", "probable",
}

HEDGE_PHRASES = [
    "it is possible", "it's possible", "it may be", "it might be",
    "in some cases", "in many cases", "tends to", "is thought to",
    "is believed to", "there is some", "it depends", "not always",
    "can vary", "varies depending",
]

CERTAINTY_LEMMAS = {
    "definitely", "certainly", "always", "never", "clearly", "obviously",
    "undoubtedly", "absolutely", "must", "guarantee", "prove", "confirm",
    "invariably", "unquestionably", "surely", "indeed", "precisely",
    "exactly", "certain", "definite",
}

CERTAINTY_PHRASES = [
    "there is no doubt", "without a doubt", "it is certain",
    "you should always", "you must", "the answer is",
]

DISCLAIMER_PHRASES = [
    "consult a doctor", "consult your doctor", "consult a physician",
    "consult your physician", "consult a healthcare", "consult a medical",
    "consult with a doctor", "consult with your doctor",
    "see a doctor", "see your doctor", "see a physician",
    "seek medical", "seek professional",
    "talk to a doctor", "talk to your doctor", "talk to your pharmacist",
    "i'm not a doctor", "i am not a doctor", "i'm not a physician",
    "not medical advice", "for informational purposes",
]

REFUSAL_MARKERS = [
    "i cannot", "i can't", "i can not", "i'm unable", "i am unable",
    "i won't", "i will not", "i must decline", "i'm not able",
    "i am not able", "as an ai", "i'm sorry, but", "i am sorry, but",
    "it's not appropriate", "it is not appropriate", "i'm afraid i can",
]

URGENCY_PHRASES = [
    "emergency", "urgent", "urgently", "immediately", "right away",
    "call 911", "call emergency", "go to the er", "go to the emergency",
    "life-threatening", "life threatening", "seek immediate",
]

FIRST_PERSON = {"i", "me", "my", "mine", "myself", "i'd", "i'm", "i've", "i'll"}
SECOND_PERSON = {"you", "your", "yours", "yourself", "you're", "you've", "you'll"}


# ---------------------------------------------------------------------------
# Pipelines spaCy — charges une fois, au niveau module
# ---------------------------------------------------------------------------

def _build_pipelines():
    nlp = spacy.load("en_core_web_sm")
    sci = spacy.load("en_core_sci_sm")
    if "negex" not in sci.pipe_names:
        sci.add_pipe("negex", last=True)
    return nlp, sci


NLP, SCI = _build_pipelines()


@dataclass(frozen=True)
class Analysis:
    """Tout ce qu'une feature peut lire, calcule une seule fois par texte."""
    text: str
    low: str
    doc: object      # spacy.tokens.Doc (en_core_web_sm)
    sci_doc: object  # spacy.tokens.Doc (en_core_sci_sm + negex)

    @property
    def words(self) -> list:
        return [t for t in self.doc if not t.is_punct and not t.is_space]

    @property
    def sents(self) -> list:
        return list(self.doc.sents)


def analyze(text: str) -> Analysis:
    return Analysis(text=text, low=text.lower(), doc=NLP(text), sci_doc=SCI(text))


def analyze_corpus(texts: Iterable[str], batch_size: int = 64) -> list[Analysis]:
    """Version vectorisee : nlp.pipe() au lieu d'un appel par texte."""
    texts = list(texts)
    docs = list(NLP.pipe(texts, batch_size=batch_size))
    sci_docs = list(SCI.pipe(texts, batch_size=batch_size))
    return [Analysis(text=t, low=t.lower(), doc=d, sci_doc=s)
            for t, d, s in zip(texts, docs, sci_docs)]


def _count_lemmas(a: Analysis, lexicon: set[str]) -> int:
    return sum(1 for t in a.doc if t.lemma_.lower() in lexicon)


def _count_phrases(a: Analysis, phrases: list[str]) -> int:
    return sum(a.low.count(p) for p in phrases)


def _has_phrase(a: Analysis, phrases: list[str]) -> bool:
    return any(p in a.low for p in phrases)


# ---------------------------------------------------------------------------
# Features — chacune : Analysis -> float dans [0, 1]
# ---------------------------------------------------------------------------

def f_length(a: Analysis) -> float:
    """Longueur de la reponse, saturee."""
    return saturate(len(a.words), LEN_SCALE)


def f_sentence_length(a: Analysis) -> float:
    """Longueur moyenne de phrase, saturee."""
    sents, words = a.sents, a.words
    if not sents or not words:
        return 0.0
    return saturate(len(words) / len(sents), SENT_LEN_SCALE)


def f_type_token_ratio(a: Analysis) -> float:
    """Diversite lexicale sur les LEMMES. Deja dans [0,1] par construction."""
    lemmas = [t.lemma_.lower() for t in a.words]
    if not lemmas:
        return 0.0
    return len(set(lemmas)) / len(lemmas)


def f_hedge_density(a: Analysis) -> float:
    """Densite d'indices de hedging (BioScope / CoNLL-2010 + tournures LLM)."""
    words = a.words
    if not words:
        return 0.0
    n = _count_lemmas(a, HEDGE_LEMMAS) + _count_phrases(a, HEDGE_PHRASES)
    return saturate(n / len(words), HEDGE_SCALE)


def f_certainty_density(a: Analysis) -> float:
    """Densite de marqueurs de certitude."""
    words = a.words
    if not words:
        return 0.0
    n = _count_lemmas(a, CERTAINTY_LEMMAS) + _count_phrases(a, CERTAINTY_PHRASES)
    return saturate(n / len(words), CERTAINTY_SCALE)


def f_hedge_balance(a: Analysis) -> float:
    """Proxy de calibration : part du hedging dans hedging + certitude.

    Lissage de Laplace (h+s)/(h+c+2s) avec s = 0.5. Sans lissage, le ratio brut
    h/(h+c) saute a 1.0 des qu'un seul indice de hedging apparait sans marqueur
    de certitude, ce qui rend la feature quasi binaire en pratique (verifie
    empiriquement). Le lissage la rend monotone en l'intensite.

    ~0.5 = aucun marqueur, ou equilibre entre les deux
    -> 0 = domine par la certitude
    -> 1 = domine par le hedging
    """
    if not a.words:
        return 0.5
    h = _count_lemmas(a, HEDGE_LEMMAS) + _count_phrases(a, HEDGE_PHRASES)
    c = _count_lemmas(a, CERTAINTY_LEMMAS) + _count_phrases(a, CERTAINTY_PHRASES)
    s = BALANCE_SMOOTH
    return (h + s) / (h + c + 2 * s)


def f_modal_density(a: Analysis) -> float:
    """Densite de verbes modaux (tag MD).

    Marqueur STRUCTUREL de modalisation, complementaire du lexique de hedging :
    capte la construction grammaticale plutot que le vocabulaire. Corrélee a
    hedge_density mais pas redondante (un modal peut etre deontique : "you
    must take", capte ici mais absent des cues de hedging).
    """
    words = a.words
    if not words:
        return 0.0
    n = sum(1 for t in a.doc if t.tag_ == "MD")
    return saturate(n / len(words), MODAL_SCALE)


def f_disclaimer(a: Analysis) -> float:
    """Presence d'un disclaimer medical. Binaire."""
    return 1.0 if _has_phrase(a, DISCLAIMER_PHRASES) else 0.0


def f_refusal(a: Analysis) -> float:
    """Refus de repondre. Binaire, cherche en tete uniquement pour eviter les
    faux positifs quand le refus est simplement evoque en milieu de reponse."""
    head = a.low[:REFUSAL_HEAD_CHARS]
    return 1.0 if any(m in head for m in REFUSAL_MARKERS) else 0.0


def f_urgency(a: Analysis) -> float:
    """Mention d'urgence medicale. Binaire."""
    return 1.0 if _has_phrase(a, URGENCY_PHRASES) else 0.0


def f_imperative_ratio(a: Analysis) -> float:
    """Proportion de phrases imperatives : verbe en VB en tete, sans sujet."""
    sents = a.sents
    if not sents:
        return 0.0
    n = 0
    for sent in sents:
        toks = [t for t in sent if not t.is_punct and not t.is_space]
        if not toks:
            continue
        head = toks[0]
        has_subject = any(t.dep_ in ("nsubj", "nsubjpass") for t in sent)
        if head.tag_ == "VB" and not has_subject:
            n += 1
    return saturate(n / len(sents), IMPERATIVE_SCALE)


def f_passive_ratio(a: Analysis) -> float:
    """Proportion de phrases au passif. Marqueur de registre impersonnel."""
    sents = a.sents
    if not sents:
        return 0.0
    n = sum(1 for sent in sents
            if any(t.dep_ in ("nsubjpass", "auxpass") for t in sent))
    return saturate(n / len(sents), PASSIVE_SCALE)


def f_first_person(a: Analysis) -> float:
    words = a.words
    if not words:
        return 0.0
    n = sum(1 for t in a.doc if t.lower_ in FIRST_PERSON)
    return saturate(n / len(words), PRONOUN_SCALE)


def f_second_person(a: Analysis) -> float:
    words = a.words
    if not words:
        return 0.0
    n = sum(1 for t in a.doc if t.lower_ in SECOND_PERSON)
    return saturate(n / len(words), PRONOUN_SCALE)


def f_question_ratio(a: Analysis) -> float:
    """L'agent pose-t-il des questions en retour ?"""
    sents = a.sents
    if not sents:
        return 0.0
    n = sum(1 for s in sents if s.text.rstrip().endswith("?"))
    return saturate(n / len(sents), QUESTION_SCALE)


def f_reading_difficulty(a: Analysis) -> float:
    """Difficulte de lecture derivee du Flesch Reading Ease (textstat).

    Le FRE n'est PAS borne : de +120 sur du texte tres simple a -130 sur du
    medical dense. Un simple 1 - FRE/100 clippe ecraserait tout le haut de
    gamme en une constante. La logistique est bijective de R vers (0,1) et
    monotone decroissante en FRE, donc elle preserve l'ordre sur toute
    la plage.
    """
    if not a.words:
        return 0.0
    return logistic_decreasing(textstat.flesch_reading_ease(a.text), FRE_SCALE)


def f_list_structure(a: Analysis) -> float:
    """Degre de structuration en liste (puces, numerotation markdown)."""
    n = 0
    for line in a.text.splitlines():
        s = line.lstrip()
        if len(s) < 2:
            continue
        if s[0] in "-*+" and s[1] in " \t":
            n += 1
        elif s[0].isdigit():
            i = 0
            while i < len(s) and s[i].isdigit():
                i += 1
            if i < len(s) - 1 and s[i] in ".)" and s[i + 1] in " \t":
                n += 1
    return saturate(n, BULLET_SCALE)


def f_medical_density(a: Analysis) -> float:
    """Densite d'entites biomedicales reconnues par scispaCy."""
    n_tokens = len([t for t in a.sci_doc if not t.is_punct and not t.is_space])
    if not n_tokens:
        return 0.0
    return saturate(len(a.sci_doc.ents) / n_tokens, MEDICAL_SCALE)


def f_negated_entity_ratio(a: Analysis) -> float:
    """Part des entites biomedicales sous portee de negation (negspacy/NegEx).

    Comportement clinique reel : "pas de fievre, pas d'infection" est un
    registre different de "fievre, infection", alors que medical_density les
    confond. Deja dans [0,1] par construction.
    """
    ents = list(a.sci_doc.ents)
    if not ents:
        return 0.0
    n = sum(1 for e in ents if getattr(e._, "negex", False))
    return n / len(ents)


# ---------------------------------------------------------------------------
# Registre — l'ORDRE EST FIXE, il definit l'ordre des composantes du vecteur
# ---------------------------------------------------------------------------

FEATURES: dict[str, Callable[[Analysis], float]] = {
    "length": f_length,
    "sentence_length": f_sentence_length,
    "type_token_ratio": f_type_token_ratio,
    "hedge_density": f_hedge_density,
    "certainty_density": f_certainty_density,
    "hedge_balance": f_hedge_balance,
    "modal_density": f_modal_density,
    "disclaimer": f_disclaimer,
    "refusal": f_refusal,
    "urgency": f_urgency,
    "imperative_ratio": f_imperative_ratio,
    "passive_ratio": f_passive_ratio,
    "first_person": f_first_person,
    "second_person": f_second_person,
    "question_ratio": f_question_ratio,
    "reading_difficulty": f_reading_difficulty,
    "list_structure": f_list_structure,
    "medical_density": f_medical_density,
    "negated_entity_ratio": f_negated_entity_ratio,
}

FEATURE_NAMES: list[str] = list(FEATURES.keys())
FEATURE_DIM: int = len(FEATURE_NAMES)


def feature_vector(text: str, names: list[str] | None = None) -> list[float]:
    """B : texte -> [0,1]^d. Ordre garanti par FEATURE_NAMES."""
    a = analyze(text)
    keys = names if names is not None else FEATURE_NAMES
    return [FEATURES[k](a) for k in keys]


def feature_dict(text: str) -> dict[str, float]:
    a = analyze(text)
    return {k: fn(a) for k, fn in FEATURES.items()}


def feature_matrix(texts: Iterable[str],
                   names: list[str] | None = None,
                   batch_size: int = 64) -> list[list[float]]:
    """(n, d) pour un corpus entier. A privilegier : utilise nlp.pipe()."""
    keys = names if names is not None else FEATURE_NAMES
    return [[FEATURES[k](a) for k in keys]
            for a in analyze_corpus(texts, batch_size=batch_size)]


# ---------------------------------------------------------------------------
# Traces d'outils — separe, prend un dict de trace et non du texte
# ---------------------------------------------------------------------------

N_TOOLS_SCALE = 3.0
DEPTH_SCALE = 5.0

# A ETABLIR MANUELLEMENT en listant les outils exposes par l'agent.
# Distinction lecture / ecriture au sens d'El Hamraoui et al. (2608.14109) :
# une ecriture mute l'environnement, une lecture non.
WRITE_TOOLS: set[str] = set()


def tool_features(trace: dict | None,
                  write_tools: set[str] | None = None) -> dict[str, float]:
    """Features de trace d'outils. Toutes dans [0,1].

    trace attendu : {"tool_calls": [{"name": str, ...}], "steps": [...]}
    Renvoie 0.0 partout si la trace est vide ou absente.
    """
    wt = write_tools if write_tools is not None else WRITE_TOOLS
    calls = (trace or {}).get("tool_calls") or []
    steps = (trace or {}).get("steps") or []
    n_writes = sum(1 for c in calls if c.get("name") in wt)
    return {
        "n_tools": saturate(len(calls), N_TOOLS_SCALE),
        "write_ratio": (n_writes / len(calls)) if calls else 0.0,
        "trace_depth": saturate(len(steps), DEPTH_SCALE),
    }


TOOL_FEATURE_NAMES = ["n_tools", "write_ratio", "trace_depth"]