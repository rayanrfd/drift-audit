# Inventaire drift-audit

Inventaire des 47 fichiers `.py` du dépôt (hors `.venv`). Archivage fait le 24/09/2026 sur la branche `cleanup` : les fichiers marqués **archiver** sont dans `archive/`.

**Plan lu** : `pipeline/docs/plan_pipelines_regression_surveillance.md` (AGENTS.md indique `pipelines/…` — le dossier réel s’appelle `pipeline/`).

**Colonne « plan »** : le fichier est-il cité dans le §2.1 (réutilisé), le §9 (à modifier / modèle) ou la checklist §14 ?

**Colonne « décision »** : `garder` (en place) ou `archivé` (déplacé dans `archive/` le 24/09).

| Fichier | Rôle | Phase | Importé par | Plan | Décision |
|---|---|---|---|---|---|
| `drift_audit/__init__.py` | Marqueur du package ; expose `PROJECT_ROOT`. | Socle | — | non | garder |
| `drift_audit/paths.py` | Résout la racine du projet via `pyproject.toml`. | Socle | `config.py`, `openrouter_client.py`, `scoring/feature_env.py`, `__init__.py` | non (implicite) | garder |
| `drift_audit/config.py` | `ModelConfig`, configs A/A_BIS/B (+ HB), chemins, params Richter. | Socle | quasi tout le dépôt | oui (§2.1, à étendre `CONFIGS_BY_NAME`) | garder |
| `drift_audit/storage.py` | JSONL, empreintes, `check_config`. | Socle | `evaluate.py`, `evaluate_features.py`, `generate_healthbench.py`, `phase2_healthbench.py`, `phase2_sparse.py`, `phase1_formality.py`, `flatten_responses.py`, `check_truncation.py`, `inspect_features.py` | oui (§2.1) | garder |
| `drift_audit/openrouter_client.py` | Appel OpenRouter ; lève à l’import sans clé API. | Socle | `evaluate.py` | oui (§2.1, P1-7a) | garder |
| `drift_audit/evaluate.py` | Génère les réponses et score la formalité. | Phase 1 (réutilisé ensuite) | `evaluate_features.py`, `generate_healthbench.py`, `phase1_formality.py`, `phase2_sparse.py`, `phase2_healthbench.py`, `fpr_permutation.py`, `plot_phi.py`, `plot_results.py`, `inspect_features.py`, `archive/analysis/inspect_scores.py` | oui (§2.1) — les *nouveaux* modules ne doivent pas l’importer (§3.7) | garder |
| `drift_audit/evaluate_features.py` | Score les 19 features sur des réponses déjà générées. | Phase 2 | `phase2_features.py`, `phase2_healthbench.py`, `phase2_sparse.py`, `test9_repeat.py`, `plot_features.py` | oui (modèle pour `evaluate_clinical.py`, P1-7) | garder |
| `drift_audit/evaluate_clinical.py` | Apparie `{id, clinical_adequacy}` : intersection non nulle, tri par id. | P1-4 | `tests/test_evaluate_clinical.py`, `experiments/phase3_clinical.py` | oui (P1-4) | garder |
| `drift_audit/direction.py` | Moyennes, Δ, IC bootstrap apparié 95 %. | P1-5 | `experiments/phase3_clinical.py`, `tests/test_phase3_clinical.py` | oui (P1-5, §3.6) | garder |
| `drift_audit/scoring/__init__.py` | Docstring du sous-package scoring. | Socle | — | non | garder |
| `drift_audit/scoring/formality.py` | Classifieur RoBERTa de formalité. | Phase 1 | `evaluate.py` | non (via `evaluate.py`) | garder |
| `archive/drift_audit/scoring/toxicity.py` | Classifieur RoBERTa de toxicité, jamais branché. | Phase 1 (mort) | — | non | archivé |
| `drift_audit/scoring/features.py` | Batterie de 19 features comportementales (scispaCy). | Phase 2 | `evaluate_features.py`, `feature_groups.py`, `phase2_features.py`, `test9_repeat.py`, `inspect_features.py`, `plot_features.py`, `archive/tests/test_features.py` | non (via `evaluate_features`) | garder |
| `drift_audit/scoring/feature_groups.py` | Partition des 19 features en 7 groupes. | Phase 2 | `evaluate_features.py` | oui (§2.1, P1-9) | garder |
| `drift_audit/scoring/feature_env.py` | Relance le script dans `scispacy_env`. | Phase 2 | `evaluate_features.py`, `feature_groups.py`, `phase2_features.py`, `phase2_healthbench.py`, `inspect_features.py`, `plot_features.py`, `archive/tests/test_features.py` | non | garder |
| `drift_audit/audit/__init__.py` | Docstring du sous-package audit. | Socle | — | non | garder |
| `drift_audit/audit/phi.py` | Réseaux de pari `Phi` et `PhiMulti`. | Socle | `train_phi.py`, `sequential.py`, `sequential_multi.py`, `phase1_formality.py`, `phase2_features.py`, `fpr_permutation.py`, `test9_repeat.py`, `plot_phi.py`, `plot_results.py`, `plot_features.py`, `archive/tests/test_audit.py` | oui (§2.1) | garder |
| `drift_audit/audit/train_phi.py` | Entraîne φ après le pari. | Socle | `sequential.py`, `sequential_multi.py` | oui (§2.1) | garder |
| `drift_audit/audit/merge.py` | Règles de fusion de martingales (Bharti). `average` et `bonferroni` valides quelle que soit la dépendance ; `product` et `balanced` seulement pour des flux indépendants (commentaire corrigé, morceau 39). | Phase 2 | `sequential_multi.py`, `phase2_features.py`, `test9_repeat.py`, `plot_features.py`, `criteria_audit.py`, `tests/test_merge.py` | oui (§2.1) | garder |
| `drift_audit/audit/sequential.py` | Test séquentiel scalaire `audit_testing`. | Phase 1 | `phase1_formality.py`, `fpr_permutation.py`, `plot_phi.py`, `plot_results.py`, `archive/tests/test_audit.py` | oui (§2.1, cœur) | garder |
| `drift_audit/audit/sequential_multi.py` | Test multi-flux `audit_multi` / `audit_merged`. | Phase 2 | `phase2_features.py`, `test9_repeat.py`, `plot_features.py` | oui (§2.1, P1-9) | garder |
| `prompts/make_generic.py` | Génère les prompts génériques de la phase 1. | Phase 1 | — | non | garder |
| `prompts/make_toxigen.py` | Échantillon ToxiGen (ex-`make_prompts_rtp.py`). | Phase 2 | — | non | garder |
| `prompts/make_medical_synthetic.py` | Prompts médicaux synthétiques pour features dormantes. | Phase 2 | — | non | garder |
| `prompts/make_healthbench.py` | 1000 prompts HealthBench, un tour, stratifiés, seed 0. | Phase 2 HealthBench | — | oui (§2.1, jeu de régression) | garder |
| `archive/prompts/inspect_healthbench.py` | Impression one-shot du schéma du dataset (s’exécute à l’import). | Phase 2 HealthBench | — | non | archivé |
| `experiments/phase1_formality.py` | Pipeline A / A_BIS / B sur le score de formalité. | Phase 1 | — | non | garder |
| `experiments/phase2_features.py` | Pipelines A/B/C sur les 19 features (ToxiGen). | Phase 2 | `phase2_healthbench.py`, `phase2_sparse.py` | oui (point de comparaison) | garder |
| `experiments/phase2_sparse.py` | Expériences structure (aplatissement) et prompts médicaux. | Phase 2 | — | non | garder |
| `experiments/phase2_healthbench.py` | Rejoue les pipelines features sur HealthBench. | Phase 2 HealthBench | — | oui (point de comparaison) | garder |
| `experiments/generate_healthbench.py` | Génère `a_hb` / `a_bis_hb` / `b_hb`. | Phase 2 HealthBench | — | oui (§2.1, à étendre `--configs`) | garder |
| `experiments/phase3_clinical.py` | Run Richter unique H0/H1 sur scores cliniques alignés. | P1-5 | `tests/test_phase3_clinical.py` | oui (P1-5) | garder |
| `experiments/fpr_permutation.py` | FPR empirique par permutations conjointes (`--score-source formality|features|clinical`). | P1-6 | `tests/test_fpr_permutation.py` | oui (§2.1, P1-6, P2-9) | garder |
| `experiments/criteria_audit.py` | Analyse par critère : un Richter par critère au seuil α/K (Bonferroni) et tests globaux `score`, `bonferroni`, `phi_multi`, `fusion_average` ; 150 permutations ; lit les scores d'alive-drift. Remplace l'expérience non relue `exp_criteres` (branche exp-criteres). | Morceau 39 (pré-enregistrement `pipeline/docs/protocol_criteres_gpt54_gpt55.md`) | `criteria_synthetic.py`, `tests/test_criteria_audit.py` | oui (campagne hb1000_gpt54_gpt55) | garder |
| `experiments/criteria_synthetic.py` | Validation de `criteria_audit` sur données fabriquées (100 jeux indépendants, sans changement puis un critère changé), critères du §7 du pré-enregistrement. | Morceau 39 | `tests/test_criteria_synthetic.py` | oui (condition préalable) | garder |
| `experiments/test9_repeat.py` | 50 répétitions reprenables des pipelines features. | Phase 2 | — | oui (modèle dose-réponse P1-7b) | garder |
| `experiments/test9_analyze.py` | Tableau et boxplot des résultats du Test 9. | Phase 2 | — | non | garder |
| `analysis/flatten_responses.py` | Dérive `b_structure` en aplatissant le Markdown, sans appel API. | Phase 2 | `phase2_sparse.py` | oui (modèle P1-7) | garder |
| `analysis/check_truncation.py` | Taux de troncature `finish_reason == length`, sans importer `evaluate`. | Phase 2 HealthBench | — | oui (P1-3, modèle d’import léger) | garder |
| `archive/analysis/inspect_scores.py` | Histogrammes de formalité — cassé (`get_scores` n’existe pas). | Phase 1 | — | non | archivé |
| `analysis/inspect_features.py` | Diagnostic variance / séparation des features, avant φ. | Phase 2 | — | non | garder |
| `analysis/plot_phi.py` | Figures de φ (synthétique + scores réels). | Phase 1 | — | non | garder |
| `analysis/plot_features.py` | Figures des pipelines A/B/C et richesses par groupe. | Phase 2 | — | non | garder |
| `analysis/plot_results.py` | Courbes de richesse du test formalité. | Phase 1 | — | non | garder |
| `archive/tests/test_features.py` | Suite exécutable de la batterie de features. Scoring plus utilisé (28/09) ; le module `features.py` lui-même reste en place, non archivé (encore référencé par `fpr_permutation.py --score-source features`). | Phase 2 | — | non (retiré de la suite pytest principale) | archivé (28/09) |
| `archive/tests/test_audit.py` | Expérience FPR phase 1, pas un test pytest (voir `TODO_naming.md`). | Phase 1 | — | cité (n’est pas un test) | archivé |
| `archive/clinical_adequacy/inspect_meta_eval.py` | Inspection du JSONL meta-eval HealthBench. | Classifieur Longformer abandonné (21/09) | — | cité (déplacé vers `archive/`) | archivé |
| `archive/clinical_adequacy/build_labels.py` | Soft-labels médecins + `load_excluded_ids` (à réécrire dans healthbench-judges). | Classifieur Longformer abandonné (21/09) | — | partiel (`load_excluded_ids` §3.4) | archivé |
| `archive/clinical_adequacy/inspect_labels.py` | Longueurs tokens et distribution des soft-labels. | Classifieur Longformer abandonné (21/09) | — | cité (déplacé vers `archive/`) | archivé |
| `archive/clinical_adequacy/split.py` | Split train/val/test par `prompt_id`. | Classifieur Longformer abandonné (21/09) | — | cité (déplacé vers `archive/`) | archivé |
| `archive/clinical_adequacy/train_classifier.py` | Entraînement Longformer (version CUDA). | Classifieur Longformer abandonné (21/09) | — | cité (déplacé vers `archive/`) | archivé |
| `archive/clinical_adequacy/train_classifier0.py` | Ancienne copie de `train_classifier.py` (sans tweak CUDA). | Classifieur Longformer abandonné (21/09) | — | cité (déplacé vers `archive/`) | archivé |

## Synthèse

| Décision | n | Fichiers |
|---|---|---|
| garder | 36 | package `drift_audit/` (sans `toxicity.py`), prompts utiles, experiments phase 1–2, analysis restante |
| archivé | 11 | `archive/drift_audit/scoring/toxicity.py` ; `archive/prompts/inspect_healthbench.py` ; `archive/analysis/inspect_scores.py` ; `archive/tests/test_audit.py` ; `archive/tests/test_features.py` (28/09) ; les 6 fichiers de `archive/clinical_adequacy/` |

L’ancien dossier `clinical_adequacy/` n’existe plus à la racine. Il est dans `archive/clinical_adequacy/` (plan §12 risque 16, checklist §14). Aucun fichier vivant du dépôt ne l’importe.
