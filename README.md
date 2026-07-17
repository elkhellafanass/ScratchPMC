# Jour 1 — PMC from scratch

Un Perceptron Multi-Couches codé entièrement en `numpy` (poids, forward pass,
backpropagation, descente de gradient), puis comparé phase par phase à
l'équivalent Keras. Aucune boîte noire : chaque phase est un fichier
autonome, exécutable indépendamment.

> À personnaliser avant de pousser sur GitHub : renommez ce dépôt en
> `deeplearning-j1-pmc-from-scratch-NOM-Prenom` et ajoutez votre nom ici.

## Environnement

Développé et testé avec **Python 3.12** (TensorFlow n'a pas encore de wheel
pour Python 3.14 au moment de ce TP).

```bash
pip install numpy matplotlib scikit-learn tensorflow
```

Chaque script se lance indépendamment : `python phase1_neurone.py`, etc.
Tous les scripts numpy fixent `np.random.seed(...)` pour la reproductibilité.

## Contenu

| Phase | Fichier | Sujet | Résultat clé |
|---|---|---|---|
| 1 | `phase1_neurone.py` | Neurone unique, forward pass, loss BCE | Loss ≈ 0.75 (poids fixés, pas d'entraînement) |
| 2 | `phase2_gradient.py` | Descente de gradient manuelle, courbe de loss | Loss décroît de 0.693 → 0.591 (lr=0.1, 50 epochs) |
| 3 | `phase3_xor.py` | XOR : échec du neurone seul, victoire du réseau 2-2-1 | 100% accuracy, loss ≈ 0.002 |
| 4 | `phase4_spirale.py` | Spirale 2D, réseau 2-64-64-1, frontière non-linéaire | 100% accuracy (train), sous-fitting visible en 2-2-1 |
| 5 | `phase5_keras_mnist.py` | Même problème en Keras sur MNIST flatten | 97.7% test accuracy en 5 epochs |
| 6 | `phase6_activations.py` | sigmoid vs tanh vs ReLU | ReLU converge le plus vite (epoch <0.1 loss atteinte en 2 epochs) |
| 7 | `phase7_learning_rate.py` | Impact du learning rate (1e-7 / 1e-3 / 1.0) | 1e-3 est le sweet spot ; 1e-7 et 1.0 échouent (~10% acc) |
| 8 | `phase8_pipeline_personnel.py` | Pipeline complet (Breast Cancer) numpy + Keras | ~97-98% test accuracy, comparaison quantitative |
| 9 (bonus) | `phase9_ablation.py` | Ablation study profondeur × largeur (9 configs, MNIST) | Plateau au-delà de depth=2/width=64 |
| 10 (bonus) | `phase10_timing.py` | Benchmark numpy vs Keras (569 → 100 000 exemples) | Facteur d'accélération croissant avec la taille du dataset |

## Ce que chaque phase démontre

**Phase 1-2** : le neurone comme produit scalaire + biais, la loss BCE, et
comment la descente de gradient corrige les poids epoch par epoch. Poids
initialisés à zéro ou learning rate nul/trop grand sont testés explicitement
comme cas limites.

**Phase 3** : preuve empirique qu'un neurone seul ne peut pas résoudre XOR
(non linéairement séparable), et qu'une couche cachée le résout. Un bug
classique a été rencontré et corrigé ici : avec des biais initialisés à
zéro, le seed 42 tombe dans le minimum local connu du XOR (loss ≈ 0.35,
50% accuracy) — randomiser aussi les biais règle le problème.

**Phase 4** : même logique sur un problème 2D plus riche (spirale), avec
ReLU et initialisation He. Le learning rate du template (0.01) s'est révélé
trop faible pour converger en 2000 epochs de full-batch gradient descent
sans momentum ; passé à 0.5, la trajectoire attendue (accuracy croissante
epoch 500 → 1000 → 1500) est retrouvée.

**Phase 5-7** : bascule vers Keras. Même logique, une fraction du code.
Comparaison quantitative des fonctions d'activation et du learning rate,
avec cas limites (activation linéaire, softmax en couche cachée, lr
extrêmes) et scénarios adversariaux (batch_size=1, lr=1.0).

**Phase 8** : pipeline de bout en bout sur un dataset réel (Breast Cancer
Wisconsin, sklearn) : chargement, split, normalisation (fit sur train
uniquement), entraînement numpy et Keras, comparaison. Cas limite (données
manquantes simulées + imputation médiane) et scénario adversarial (entrée
hors distribution) inclus.

**Phase 9 (bonus)** : ablation study 3×3 (profondeur × largeur) sur MNIST
avec heatmap d'accuracy, + configuration extrême (depth=5, width=512) pour
observer l'overfitting.

**Phase 10 (bonus)** : mesure chiffrée du gain de vitesse Keras/TensorFlow
vs numpy pur, du petit dataset (569 exemples) au grand (100 000 exemples),
avec le facteur d'accélération qui croît avec la taille des données.

## Structure des commits

Un commit par phase, staging explicite (`git add phaseN_xxx.py`), pas de
`git add .` ni de commit fourre-tout — conformément à la consigne du cours.
