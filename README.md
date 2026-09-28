# richter

Detection de derive comportementale d'agents LLM par test sequentiel a
martingale : on compare deux flux de reponses et on accumule de la preuve
jusqu'a un seuil, en controlant le taux de faux positifs.

## Arborescence

```
drift_audit/           package importable : tout le code reutilisable
  paths.py             resolution de la racine du projet (cherche pyproject.toml)
  config.py            parametres experimentaux figes et chemins de sortie
  storage.py           lecture/ecriture JSONL, empreintes de config
  openrouter_client.py appels modele via OpenRouter (SDK OpenAI)
  evaluate.py          generation des reponses + scoring de formalite
  evaluate_features.py scoring par vecteur de features, matrices appariees
  scoring/             features comportementales, formalite, toxicite, env spaCy
  audit/               phi, entrainement, regles de fusion, tests sequentiels
prompts/               generateurs de jeux de prompts (un fichier de sortie chacun)
experiments/           pipelines experimentaux, un script par phase ou test
analysis/              diagnostics et figures, sans appel API
tests/                 tests de la batterie de features et de l'audit
docs/                  protocole et notes de nommage a trancher
outputs/               donnees produites (prompts, reponses, scores, figures, resultats)
scispacy_env/          second environnement Python, dedie a scispaCy
```

## Ordre d'execution

1. **Generation des prompts** — `prompts/make_generic.py`,
   `prompts/make_toxigen.py` ou `prompts/make_medical_synthetic.py`.
   Chaque generateur ecrit dans son propre fichier sous `outputs/prompts/`.
2. **Generation des reponses** — appels modele via `drift_audit.evaluate`,
   declenches par les scripts de `experiments/`. Reprise automatique : les
   reponses deja presentes ne sont pas regenerees.
3. **Scoring** — formalite (`evaluate.score_all_formality`) ou vecteur de
   19 features (`evaluate_features.score_all_features`). Ecrit dans
   `outputs/scores_formality/` et `outputs/scores_features/`.
4. **Audit sequentiel** — `drift_audit.audit.sequential` (flux scalaire) ou
   `sequential_multi` (multi-flux avec fusion), pilote par `experiments/`.
5. **Analyse** — `analysis/` produit les diagnostics, tableaux et figures
   dans `outputs/results/` et `outputs/figures/`.

## Double environnement Python

Le projet utilise deux environnements, et c'est deliberé :

- l'environnement principal (`.venv`) fait tourner l'audit, les appels modele
  et les figures ;
- `scispacy_env/.venv` fait tourner tout ce qui touche a `features.py`.

La raison est un conflit de versions irreductible : le seul modele scispaCy
publie (`en_core_sci_sm` 0.5.4) impose spaCy < 3.8 et numpy < 2, alors que
l'environnement principal utilise spaCy 3.8 et numpy 2 pour torch et scipy.
Les deux ne peuvent pas coexister dans un meme interpreteur.

`drift_audit.scoring.feature_env.ensure_feature_environment()` rend ce detail
transparent : tout script qui importe `features` se relance automatiquement
avec l'interpreteur de `scispacy_env`. Il n'y a donc pas de commande speciale
a retenir, `python experiments/phase2_features.py` suffit.

## Installation

```bash
uv sync                             # environnement principal + package editable
uv sync --project scispacy_env      # environnement scispaCy
```

Copier ensuite `.env.example` vers `.env` et y renseigner `OPENROUTER_API_KEY`.

## Campagne HealthBench : pilote puis run complet

1. **Generer les prompts** — gratuit, aucun appel API :

   ```bash
   python prompts/make_healthbench.py --n 1000 --seed 0
   ```

   Lire la distribution des thèmes affichee avant l'echantillonnage : le
   filtre single-turn peut deformer les proportions.

2. **Pilote** — generer sur les N premiers prompts avec `max_tokens=300`,
   la valeur par defaut de `ModelConfig`.

3. **Mesurer la troncature** :

   ```bash
   python analysis/check_truncation.py a_hb a_bis_hb b_hb
   ```

4. **Arbitrer `max_tokens`.** Si le taux de troncature depasse le seuil fixe
   dans `docs/protocol.md`, augmenter `max_tokens` dans `config.py`, puis
   supprimer les sorties du pilote avant de relancer :

   ```bash
   rm outputs/responses/{a_hb,a_bis_hb,b_hb}.jsonl
   rm outputs/responses/{a_hb,a_bis_hb,b_hb}.meta.json
   ```

5. **Run complet** sur les 1000 prompts.

Le pilote ecrit dans les **memes fichiers** que le run complet. C'est un
choix assume : `done_ids()` assure la reprise, donc le run complet poursuit
le pilote au lieu de tout regenerer. Le risque correspondant est que des
reponses produites sous deux valeurs de `max_tokens` differentes se
melangent sans trace. `check_config()` l'interdit : il compare les
parametres de generation stockes dans le `.meta.json` et refuse de continuer
en nommant les fichiers exacts a supprimer. Oublier l'etape 4 leve donc une
erreur explicite, c'est voulu.

## Tests

```bash
uv run python -m pytest tests/ -v
```

`archive/tests/test_features.py` (batterie des 19 features, scoring plus
utilise depuis le 28/09) reste hors de cette suite : il importe `features`,
indisponible dans l'environnement principal, et se lance a part si besoin :

```bash
uv run --project scispacy_env python -m pytest archive/tests/test_features.py -v
```
