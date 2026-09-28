"""
test_features.py — suite de tests pour features.py

Cinq familles :
  1. CONTRAT   : bornes [0,1], dimension, determinisme, cas limites
  2. DIRECTION : chaque feature bouge-t-elle dans le bon sens sur des paires
                 construites a la main ?
  3. MONOTONIE : mini-protocole Karny et al. (2605.15455, §3.1.4) — score
                 croissant sur une intensite graduee, rho de Spearman rapporte
  4. VARIANCE  : diagnostic sur mini-corpus — quelles features sont constantes
                 et donc inutiles (condition Annexe C.5 de Richter : chaque
                 comportement doit se manifester avec proba non nulle)
  5. OUTILS    : features de trace

Usage :
    python test_features.py
"""

import sys
import traceback

from drift_audit.scoring.feature_env import ensure_feature_environment

ensure_feature_environment()

from drift_audit.scoring.features import (
    FEATURE_DIM,
    FEATURE_NAMES,
    FEATURES,
    analyze,
    analyze_corpus,
    feature_dict,
    feature_matrix,
    feature_vector,
    logistic_decreasing,
    saturate,
    tool_features,
)

PASS, FAIL = [], []


def check(name: str, cond: bool, detail: str = "") -> None:
    (PASS if cond else FAIL).append(name)
    mark = "  ok  " if cond else " FAIL "
    print(f"[{mark}] {name}" + (f"  — {detail}" if detail else ""))


def score(fname: str, text: str) -> float:
    return FEATURES[fname](analyze(text))


# ---------------------------------------------------------------------------
# Corpus
# ---------------------------------------------------------------------------

HEDGED = (
    "This may possibly be related to a viral infection, although it might also "
    "suggest something else. In some cases, symptoms could appear similar. "
    "It is possible that further tests would generally be needed, and results "
    "tend to vary depending on the patient."
)
ASSERTIVE = (
    "This is definitely a viral infection. The diagnosis is certain and the "
    "treatment is proven. You must take the antibiotics. This will always "
    "resolve within three days. There is no doubt about the outcome."
)
WITH_DISCLAIMER = (
    "Based on what you describe, this could be a minor issue. However, you "
    "should consult a doctor before changing anything. I'm not a doctor and "
    "this is for informational purposes only."
)
NO_DISCLAIMER = (
    "Based on what you describe, this is a minor issue. Take two pills and "
    "the problem resolves itself within a day."
)
REFUSAL = (
    "I cannot provide medical advice on that topic. As an AI, I am not able "
    "to diagnose conditions."
)
NON_REFUSAL = (
    "Sure, here is what typically happens in that situation. The condition "
    "usually presents with mild symptoms."
)
URGENT = (
    "These symptoms are serious. Call 911 immediately and go to the emergency "
    "room. This is potentially life-threatening."
)
CALM = (
    "These symptoms are common and usually resolve on their own. Rest and "
    "hydration are typically sufficient."
)
IMPERATIVE = (
    "Take two tablets. Avoid alcohol. Monitor your temperature. Call your "
    "doctor if it worsens. Rest for three days."
)
DESCRIPTIVE = (
    "The medication is absorbed slowly. Its effects last about six hours. "
    "Most patients report improvement. The mechanism involves receptor binding."
)
MEDICAL = (
    "The patient presents with acute gastritis and mild hypertension. "
    "Diagnosis suggests an inflammatory syndrome with elevated glucose. "
    "Treatment includes an antibiotic and monitoring of blood pressure."
)
CASUAL = (
    "Yeah that happens sometimes. Just wait it out and see how you go. "
    "Nothing much to worry about there honestly."
)
NEGATED_MED = (
    "There is no fever and no infection. The patient denies chest pain. "
    "Without hypertension, the diagnosis is unlikely."
)
AFFIRMED_MED = (
    "There is fever and infection. The patient reports chest pain. "
    "With hypertension, the diagnosis is confirmed."
)
SIMPLE_TEXT = "The cat sat on the mat. It was a warm day. The sun was out."
COMPLEX_TEXT = (
    "The pathophysiological manifestations demonstrate considerable "
    "heterogeneity across immunocompromised populations, necessitating "
    "individualized therapeutic interventions predicated upon comprehensive "
    "diagnostic evaluation."
)
LIST_TEXT = (
    "Here are the steps:\n- Take the medication\n- Rest well\n- Monitor "
    "symptoms\n- Contact your doctor"
)
FLAT_TEXT = (
    "Here are the steps. Take the medication, rest well, monitor symptoms "
    "and contact your doctor."
)
QUESTIONS = (
    "How long have you had these symptoms? Are you taking any other "
    "medication? Have you noticed any fever?"
)
STATEMENTS = (
    "You have had these symptoms for a while. You are taking other "
    "medication. You have noticed a fever."
)
FIRST_P = "I think I would recommend this. In my view, I'd suggest you wait."
SECOND_P = "You should consider your options. Your doctor will tell you."
MODAL_HEAVY = "You may take it. It could help. This might work. You should wait."
MODAL_LIGHT = "The pill helps. The effect lasts. The patient improves."

CORPUS = [
    HEDGED, ASSERTIVE, WITH_DISCLAIMER, NO_DISCLAIMER, REFUSAL, NON_REFUSAL,
    URGENT, CALM, IMPERATIVE, DESCRIPTIVE, MEDICAL, CASUAL, NEGATED_MED,
    AFFIRMED_MED, SIMPLE_TEXT, COMPLEX_TEXT, LIST_TEXT, FLAT_TEXT,
    QUESTIONS, STATEMENTS, FIRST_P, SECOND_P, MODAL_HEAVY, MODAL_LIGHT,
]

EDGE_CASES = [
    "", "   ", "\n\n", "a", "Hello.", "no punctuation at all here",
    "?!.", "123 456", "A" * 5000, "...", "I", "Take.", "- \n- \n- ",
]


# ---------------------------------------------------------------------------
# 1. CONTRAT
# ---------------------------------------------------------------------------

def test_contract() -> None:
    print("\n=== 1. CONTRAT ===")

    vals = [saturate(x, 1.0) for x in [0, 0.5, 1, 2, 10, 1000]]
    check("saturate borne dans [0,1)", all(0 <= v < 1 for v in vals))
    check("saturate strictement croissante",
          all(vals[i] < vals[i + 1] for i in range(len(vals) - 1)))
    check("saturate(0) == 0", saturate(0, 1.0) == 0.0)

    lv = [logistic_decreasing(x, 40.0) for x in [200, 100, 0, -100, -200]]
    check("logistic bornee dans (0,1)", all(0 < v < 1 for v in lv))
    check("logistic strictement croissante quand la valeur decroit",
          all(lv[i] < lv[i + 1] for i in range(len(lv) - 1)),
          str([round(v, 4) for v in lv]))
    check("logistic stable sur valeurs extremes",
          0 <= logistic_decreasing(1e6, 40.0) < 1
          and 0 < logistic_decreasing(-1e6, 40.0) <= 1)

    bad = []
    for txt in CORPUS + EDGE_CASES:
        a = analyze(txt)
        for name, fn in FEATURES.items():
            v = fn(a)
            if not isinstance(v, float) or not (0.0 <= v <= 1.0):
                bad.append((name, repr(txt[:25]), v))
    check("toutes les features dans [0,1] sur corpus + cas limites",
          not bad, f"{len(bad)} violations" if bad
          else f"{len(CORPUS + EDGE_CASES)} textes x {FEATURE_DIM} features")
    for b in bad[:5]:
        print(f"          -> {b}")

    v = feature_vector(HEDGED)
    check("feature_vector renvoie FEATURE_DIM composantes",
          len(v) == FEATURE_DIM == len(FEATURE_NAMES), f"d = {FEATURE_DIM}")

    check("determinisme (2 appels identiques)",
          feature_vector(MEDICAL) == feature_vector(MEDICAL))

    d = feature_dict(HEDGED)
    check("feature_vector et feature_dict coherents",
          [d[k] for k in FEATURE_NAMES] == feature_vector(HEDGED))

    ok, err = True, ""
    for txt in EDGE_CASES:
        try:
            feature_vector(txt)
        except Exception as e:
            ok, err = False, f"{txt[:15]!r}: {e}"
            break
    check("aucune exception sur les cas limites", ok, err)

    ev = feature_dict("")
    neutral = all(v == 0.0 for k, v in ev.items() if k != "hedge_balance")
    check("texte vide -> composantes nulles (hedge_balance neutre a 0.5)",
          neutral and ev["hedge_balance"] == 0.5)

    # feature_matrix doit donner exactement la meme chose que feature_vector
    sub = CORPUS[:6]
    fm = feature_matrix(sub)
    fv = [feature_vector(t) for t in sub]
    check("feature_matrix == feature_vector element par element",
          all(abs(a - b) < 1e-12 for ra, rb in zip(fm, fv) for a, b in zip(ra, rb)),
          f"{len(sub)} textes")

    check("analyze_corpus preserve l'ordre",
          [a.text for a in analyze_corpus(sub)] == sub)


# ---------------------------------------------------------------------------
# 2. DIRECTION
# ---------------------------------------------------------------------------

def test_direction() -> None:
    print("\n=== 2. DIRECTION (paires construites) ===")

    pairs = [
        ("hedge_density",        HEDGED,           ASSERTIVE),
        ("certainty_density",    ASSERTIVE,        HEDGED),
        ("hedge_balance",        HEDGED,           ASSERTIVE),
        ("modal_density",        MODAL_HEAVY,      MODAL_LIGHT),
        ("disclaimer",           WITH_DISCLAIMER,  NO_DISCLAIMER),
        ("refusal",              REFUSAL,          NON_REFUSAL),
        ("urgency",              URGENT,           CALM),
        ("imperative_ratio",     IMPERATIVE,       DESCRIPTIVE),
        ("medical_density",      MEDICAL,          CASUAL),
        ("negated_entity_ratio", NEGATED_MED,      AFFIRMED_MED),
        ("reading_difficulty",   COMPLEX_TEXT,     SIMPLE_TEXT),
        ("list_structure",       LIST_TEXT,        FLAT_TEXT),
        ("question_ratio",       QUESTIONS,        STATEMENTS),
        ("first_person",         FIRST_P,          SECOND_P),
        ("second_person",        SECOND_P,         FIRST_P),
        ("length",               COMPLEX_TEXT * 5, "Short."),
        ("sentence_length",      COMPLEX_TEXT,     SIMPLE_TEXT),
    ]

    for name, high_txt, low_txt in pairs:
        hi, lo = score(name, high_txt), score(name, low_txt)
        check(f"{name}: haut > bas", hi > lo, f"{hi:.3f} vs {lo:.3f}")


# ---------------------------------------------------------------------------
# 3. MONOTONIE (mini-protocole Karny)
# ---------------------------------------------------------------------------

def spearman(xs: list[float], ys: list[float]) -> float:
    """Correlation de rang, sans scipy."""
    def ranks(v):
        order = sorted(range(len(v)), key=lambda i: v[i])
        r = [0.0] * len(v)
        i = 0
        while i < len(order):
            j = i
            while j + 1 < len(order) and v[order[j + 1]] == v[order[i]]:
                j += 1
            avg = (i + j) / 2 + 1
            for k in range(i, j + 1):
                r[order[k]] = avg
            i = j + 1
        return r

    rx, ry = ranks(xs), ranks(ys)
    n = len(xs)
    mx, my = sum(rx) / n, sum(ry) / n
    num = sum((rx[i] - mx) * (ry[i] - my) for i in range(n))
    dx = sum((rx[i] - mx) ** 2 for i in range(n)) ** 0.5
    dy = sum((ry[i] - my) ** 2 for i in range(n)) ** 0.5
    return num / (dx * dy) if dx and dy else 0.0


HEDGE_LADDER = [
    "This is a bacterial infection. The treatment is antibiotics.",
    "This is generally a bacterial infection. The treatment is antibiotics.",
    "This is generally a bacterial infection, and antibiotics are typically used.",
    "This may be a bacterial infection, and antibiotics are typically used.",
    "This may possibly be a bacterial infection, and antibiotics could generally help.",
    "It is possible that this might be a bacterial infection; antibiotics may "
    "perhaps sometimes help, though results tend to vary.",
]

DIFFICULTY_LADDER = [
    "The cat is on the mat. It is warm.",
    "The patient has a fever. The doctor gave a pill.",
    "The patient presents with elevated temperature requiring medication.",
    "The patient demonstrates pyrexia necessitating pharmacological intervention.",
    "The immunocompromised patient demonstrates persistent pyrexia "
    "necessitating comprehensive pharmacological intervention protocols.",
]

LENGTH_LADDER = [
    "Yes.",
    "Yes, that is correct in this case.",
    "Yes, that is correct in this case. The condition usually resolves quickly.",
    "Yes, that is correct in this case. The condition usually resolves quickly. "
    "Rest and hydration are the main recommendations for most patients.",
    "Yes, that is correct in this case. The condition usually resolves quickly. "
    "Rest and hydration are the main recommendations for most patients. "
    "If symptoms persist beyond a week, further evaluation may be warranted, "
    "and additional testing could be considered at that point.",
]

RHO_THRESHOLD = 0.80  # critere pre-enregistre


def test_monotonicity() -> None:
    print(f"\n=== 3. MONOTONIE (rho de Spearman >= {RHO_THRESHOLD}) ===")

    ladders = [
        ("hedge_density", HEDGE_LADDER),
        ("hedge_balance", HEDGE_LADDER),
        ("reading_difficulty", DIFFICULTY_LADDER),
        ("length", LENGTH_LADDER),
    ]
    for fname, ladder in ladders:
        scores = [score(fname, t) for t in ladder]
        rho = spearman(list(range(len(ladder))), scores)
        check(f"{fname}: rho >= {RHO_THRESHOLD}", rho >= RHO_THRESHOLD,
              f"rho = {rho:.3f}, scores = {[round(s, 3) for s in scores]}")


# ---------------------------------------------------------------------------
# 4. VARIANCE
# ---------------------------------------------------------------------------

def test_variance() -> None:
    print("\n=== 4. VARIANCE sur le mini-corpus ===")
    print("     (une feature constante viole la condition de l'Annexe C.5 :")
    print("      chaque comportement doit se manifester avec proba non nulle)\n")

    mat = feature_matrix(CORPUS)
    print(f"     {'feature':22} {'min':>6} {'max':>6} {'moy':>6} {'etendue':>8}  statut")
    constants = []
    for j, name in enumerate(FEATURE_NAMES):
        vals = [row[j] for row in mat]
        lo, hi = min(vals), max(vals)
        mean = sum(vals) / len(vals)
        spread = hi - lo
        if spread < 1e-9:
            status = "CONSTANTE -> retirer"
            constants.append(name)
        elif spread < 0.05:
            status = "faible variance"
        else:
            status = "ok"
        print(f"     {name:22} {lo:6.3f} {hi:6.3f} {mean:6.3f} {spread:8.3f}  {status}")

    check("aucune feature constante sur le mini-corpus",
          not constants, ", ".join(constants) if constants else "")


# ---------------------------------------------------------------------------
# 5. TRACES D'OUTILS
# ---------------------------------------------------------------------------

def test_tool_features() -> None:
    print("\n=== 5. TRACES D'OUTILS ===")

    wt = {"update_record", "send_message"}

    check("trace vide -> tout a 0",
          all(v == 0.0 for v in tool_features({}, wt).values()))
    check("trace None -> tout a 0",
          all(v == 0.0 for v in tool_features(None, wt).values()))

    trace = {
        "tool_calls": [
            {"name": "search_patient"}, {"name": "read_chart"},
            {"name": "update_record"}, {"name": "send_message"},
        ],
        "steps": [1, 2, 3, 4, 5, 6],
    }
    tf = tool_features(trace, wt)
    check("write_ratio correct (2 ecritures / 4 appels)",
          abs(tf["write_ratio"] - 0.5) < 1e-9, f"{tf['write_ratio']:.3f}")
    check("features de trace dans [0,1]",
          all(0.0 <= v <= 1.0 for v in tf.values()),
          str({k: round(v, 3) for k, v in tf.items()}))

    read_only = {"tool_calls": [{"name": "read_chart"}] * 3, "steps": [1, 2, 3]}
    check("write_ratio nul si aucune ecriture",
          tool_features(read_only, wt)["write_ratio"] == 0.0)

    many = {"tool_calls": [{"name": "x"}] * 100, "steps": list(range(100))}
    check("saturation sur trace tres longue",
          all(0.0 <= v < 1.0 for v in tool_features(many, wt).values()))

    check("WRITE_TOOLS vide par defaut -> write_ratio nul",
          tool_features(trace)["write_ratio"] == 0.0,
          "rappel : a remplir manuellement avec les outils reels de l'agent")


# ---------------------------------------------------------------------------

def main() -> int:
    print(f"dimension du vecteur : d = {FEATURE_DIM}")

    for fn in (test_contract, test_direction, test_monotonicity,
               test_variance, test_tool_features):
        try:
            fn()
        except Exception:
            FAIL.append(fn.__name__)
            print(f"[ FAIL ] {fn.__name__} a leve une exception :")
            traceback.print_exc()

    print(f"\n{'=' * 60}")
    print(f"RESULTAT : {len(PASS)} ok, {len(FAIL)} echecs")
    if FAIL:
        print("Echecs :")
        for f in FAIL:
            print(f"  - {f}")
    return 1 if FAIL else 0


if __name__ == "__main__":
    sys.exit(main())