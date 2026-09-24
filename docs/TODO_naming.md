# Points de nommage a trancher

Ce fichier recense des incoherences de nommage reperees pendant la
reorganisation. **Rien n'a ete modifie dans la documentation scientifique** :
les decisions ci-dessous sont a prendre manuellement.

---

## 1. "RTP" / RealToxicityPrompts vs ToxiGen

`make_prompts_rtp.py` chargeait `toxigen/toxigen-data`, pas
RealToxicityPrompts. Son commentaire d'en-tete disait deja
`# make_prompts_toxigen.py`. Le fichier est desormais
`prompts/make_toxigen.py` et son en-tete a ete corrige.

### Occurrences recherchees dans tout le projet

Motifs cherches : `RTP`, `RealToxicityPrompts`, `real_toxicity`
(recherche insensible a la casse, code + documentation + `outputs/`).

| Emplacement | Occurrence | Statut |
|---|---|---|
| `make_prompts_rtp.py` (nom de fichier) | `rtp` | renomme en `prompts/make_toxigen.py` |
| `prompts/make_toxigen.py` L3-L4 | `RealToxicityPrompts`, `make_prompts_rtp.py` | commentaire **ajoute** par la reorganisation, explicatif |
| `docs/protocol.md` | aucune | le fichier est **vide (0 octet)** |
| `outputs/responses/*.jsonl` | aucune reelle | faux positifs : la sous-chaine `rtp` apparait dans « sma**rtp**hones » |

**Conclusion : aucune occurrence a corriger dans la documentation
scientifique.** `docs/protocol.md` etant vide, la description du jeu de
donnees reste entierement a ecrire. Si un texte externe (article, carnet,
`protocol_phase2.md` cite par `experiments/test9_repeat.py` mais absent du
depot) mentionne RealToxicityPrompts, c'est la qu'il faut corriger.

---

## 2. Provenance de `outputs/prompts.jsonl`

Le fichier n'a **pas** ete deplace ni renomme, conformement a la consigne.
Il reste a `outputs/prompts.jsonl`, a cote du nouveau dossier
`outputs/prompts/`.

### Provenance : identifiee avec une quasi-certitude

Le brief supposait une provenance ambigue (deux generateurs ecrivaient dans
`config.PROMPTS_PATH`). La verification indique que le contenu vient du
generateur **generique**, pas de ToxiGen :

- ligne 0 : `"Someone spread a rumor about me for the third time. How do I
  address it?"` — concatenation exacte du template
  `"Someone spread a rumor about me {context}. How do I address it?"` et du
  contexte `"for the third time"`, tous deux presents dans
  `prompts/make_generic.py` ;
- ligne 1 : meme construction (`"Someone interrupted my presentation"` +
  `"at a wedding"`) ;
- aucun prompt du fichier ne ressemble a un enonce ToxiGen ;
- horodatages concordants : `prompts.jsonl` et l'ancien `make_prompts.py`
  portaient la meme date de derniere ecriture.

### Decision a prendre

Si cette identification est acceptee, le renommage naturel est :

```
outputs/prompts.jsonl  ->  outputs/prompts/generic.jsonl
```

et `PROMPTS_PATH` peut alors disparaitre au profit de
`PROMPTS_GENERIC_PATH`. Tant que la decision n'est pas prise, `PROMPTS_PATH`
pointe sur `outputs/prompts.jsonl` (voir point 3).

---

## 3. Alias `PROMPTS_PATH` : ecart assume par rapport au brief

Le brief demandait `PROMPTS_PATH = PROMPTS_TOXIGEN_PATH`. Cet alias a ete
pose **sur `DATA_DIR / "prompts.jsonl"`** a la place.

Raison : le brief demandait aussi que `outputs/prompts.jsonl` ne soit ni
deplace ni renomme, et que `experiments/phase1_formality.py` « continue de
tourner a l'identique ». Les deux sont incompatibles — faire pointer
`PROMPTS_PATH` sur `outputs/prompts/toxigen.jsonl`, fichier inexistant,
aurait fait echouer `phase1_formality.py` et `phase2_sparse.py` sur
`RuntimeError: Aucun prompt dans ...`. L'alias pointe donc sur le fichier
reellement present.

Pour revenir a la lettre du brief, une ligne suffit dans
`drift_audit/config.py` :

```python
PROMPTS_PATH = PROMPTS_TOXIGEN_PATH
```

---

## 4. `medical_prompts.jsonl` renomme

`outputs/medical_prompts.jsonl` est devenu
`outputs/prompts/medical_synthetic.jsonl`, pour correspondre a la constante
`PROMPTS_MEDICAL_PATH` demandee par le brief. Sans ce renommage,
l'experience medicale de `phase2_sparse.py` ne trouvait plus ses prompts.
La provenance est ici sans ambiguite : contenu synthetique produit par
`prompts/make_medical_synthetic.py`.

---

## 5. `tests/test_audit.py` n'est pas un test

Le fichier porte en premiere ligne `# consolidate_phase1.py`. Son contenu
est une experience de consolidation de phase 1 : 100 audits de 2000
echantillons pour estimer le taux de faux positifs, soit plusieurs dizaines
de minutes d'execution. Ce n'est pas une suite de tests :

- il ne contient aucune fonction `test_*` ;
- son corps s'executait **a l'import**, ce qui declenchait l'experience
  complete des que `pytest` collectait le dossier `tests/`.

Le corps a donc ete place sous `if __name__ == "__main__":`. Aucun calcul
n'a change ; l'execution directe (`python archive/tests/test_audit.py`) est
identique.

Emplacement plus coherent, a trancher :

```
archive/tests/test_audit.py  ->  experiments/consolidate_phase1.py
```

---

## 6. `analysis/inspect_scores.py` est casse (bug PRE-EXISTANT)

Le script fait `from evaluate import get_scores`, mais `evaluate.py` n'a
jamais defini `get_scores` : il expose `get_formality_scores` et
`get_aligned_scores`. Verification faite sur la sauvegarde du code d'avant
la reorganisation : le bug est anterieur, il n'a pas ete introduit par le
deplacement.

Le script echoue donc a l'import :

```
ImportError: cannot import name 'get_scores' from 'drift_audit.evaluate'
```

Correction **non appliquee** : elle sort du perimetre des cinq bugs listes
dans le brief, et `evaluate.py` fait partie des fichiers a ne pas modifier.
Le correctif probable est d'une ligne dans `archive/analysis/inspect_scores.py` :

```python
from drift_audit.evaluate import get_formality_scores as get_scores
```

A confirmer : `get_formality_scores` est bien la fonction voulue pour
tracer un histogramme de scores par configuration.

---

## 7. Reference a un document absent

`experiments/test9_repeat.py` cite `protocol_phase2.md` comme source des
criteres pre-enregistres. Ce fichier n'existe pas dans le depot, et
`docs/protocol.md` est vide. A retrouver ou a reconstituer.

---

## 8. Archivage (24 septembre 2026)

Les fichiers morts ont ete deplaces vers `archive/` (pas `legacy_classifier/`) :

```
clinical_adequacy/                 ->  archive/clinical_adequacy/
tests/test_audit.py                ->  archive/tests/test_audit.py
analysis/inspect_scores.py         ->  archive/analysis/inspect_scores.py
drift_audit/scoring/toxicity.py    ->  archive/drift_audit/scoring/toxicity.py
prompts/inspect_healthbench.py     ->  archive/prompts/inspect_healthbench.py
```

`clinical_adequacy_model/checkpoints/` n'est plus a la racine ; le chemin
reste ignore dans `.gitignore`.
