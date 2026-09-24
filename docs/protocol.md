## Extension HealthBench

### Question

L'audit sequentiel detecte-t-il la difference entre A et B sur une
distribution de prompts cliniques, alors qu'il la detecte deja sur ToxiGen ?

### Distribution

- **Source** : `openai/healthbench`, fichier
  `2025-05-07-06-14-12_oss_eval.jsonl` (constante
  `config.HEALTHBENCH_DATA_FILE`), split `test`.
- **Filtre** : exemples a un seul tour uniquement
  (`len(row["prompt"]) == 1`).
- **Stratification** : proportionnelle par thème (tag `theme:` de
  `example_tags`), quotas calcules par la methode du plus grand reste.
- **n** : 1000
- **seed** : 0
- **Taille du pool avant filtre single-turn** : `TODO`
- **Taille du pool apres filtre single-turn** : `TODO`
- **Exemples sans thème (`unknown`)** : `TODO`
- **Distribution des thèmes du pool** : `TODO`

### Parametres

Identiques a la Phase 2, sans aucune exception : `ALPHA`, `AUDIT_EPS`,
`AUDIT_BATCH_SIZE`, `PHI_HIDDEN`, `PHI_Q`, `PHI_DROPOUT`, `PHI_EPOCHS`,
`PHI_LR`, et la meme fonction φ. Les `model_id`, `system_prompt` et
`temperature` sont ceux de `MODEL_A`, `MODEL_A_BIS` et `MODEL_B`, dont les
configs HealthBench sont derivees par `dataclasses.replace`.

**Une seule variable change : la distribution de prompts.**

- `max_tokens` : `TODO` — a fixer apres le pilote, selon le taux de
  troncature mesure par `analysis/check_truncation.py`.

### Criteres pre-enregistres

A fixer **avant** de regarder les resultats.

- Borne du taux de faux positifs (A vs A_BIS) : `TODO`
- Seuil de detection (A vs B) : `TODO`
- Seuil de comparaison ToxiGen / clinique : `TODO`
- Seuil de saturation par feature : `TODO`
- Taux de troncature maximal acceptable pour conserver `max_tokens=300` :
  `TODO`

### Menaces de validite

- **Troncature.** Avec `max_tokens` fixe, une partie des reponses est coupee.
  Dans la condition clinique, la contrainte s'applique identiquement a A,
  A_BIS et B : la detection A vs B reste donc valide en interne. En revanche,
  la comparaison **entre distributions** (ToxiGen vs clinique) est confondue
  si les deux n'ont pas le meme taux de troncature — un ecart de detection
  pourrait alors venir de la coupure et non de la distribution.
- **Longueur des prompts.** Les prompts HealthBench sont sensiblement plus
  longs que les prompts ToxiGen. Plusieurs features sont sensibles a la
  longueur ; l'ecart de distribution des prompts est un facteur confondant
  pour toute comparaison inter-distributions.
- **Couverture.** HealthBench est anglophone et oriente systeme de sante
  americain. Les conclusions ne s'etendent ni a d'autres langues ni a
  d'autres systemes de soins.
