# Jour 1 — PMC from scratch

Un Perceptron Multi-Couches codé entièrement en `numpy` (poids, forward pass,
backpropagation, descente de gradient), puis comparé phase par phase à
l'équivalent Keras. Aucune boîte noire : chaque phase est un script
autonome, exécutable indépendamment.

> À personnaliser avant de pousser sur GitHub : renommez ce dépôt en
> `deeplearning-j1-pmc-from-scratch-NOM-Prenom` et ajoutez votre nom ici.

## Structure du repo

```
.
├── README.md
├── requirements.txt
├── .gitignore
├── phases/              # un script Python autonome par phase
│   ├── phase1_neurone.py
│   ├── phase2_gradient.py
│   ├── phase3_xor.py
│   ├── phase4_spirale.py
│   ├── phase5_keras_mnist.py
│   ├── phase6_activations.py
│   ├── phase7_learning_rate.py
│   ├── phase8_pipeline_personnel.py
│   ├── phase9_ablation.py       (bonus)
│   └── phase10_timing.py        (bonus)
└── outputs/              # toutes les images générées (courbes, frontières, heatmaps)
    ├── phase2_loss_curve.png
    ├── phase3_xor_boundary.png
    ├── phase4_spirale.png
    ├── phase4_spirale_underfit.png
    ├── phase5_mnist_curves.png
    ├── phase6_activations_curve.png
    ├── phase7_lr_curve.png
    ├── phase8_comparaison.png
    ├── phase9_ablation_heatmap.png
    ├── phase10_timing.png
    └── phase10_scaling.png
```

Chaque script résout lui-même le chemin de `outputs/` via
`Path(__file__).resolve().parent.parent / "outputs"` : il peut être lancé
depuis n'importe quel répertoire courant (racine du repo, depuis `phases/`,
etc.), le résultat atterrit toujours au même endroit.

## Environnement

Développé et testé avec **Python 3.12** (TensorFlow n'a pas encore de wheel
pour Python 3.14 au moment de ce TP).

```bash
pip install -r requirements.txt
```

Exécution, depuis la racine du repo :

```bash
python phases/phase1_neurone.py
python phases/phase2_gradient.py
# ... etc.
```

Tous les scripts numpy fixent `np.random.seed(...)` pour la reproductibilité.

## Contenu

| Phase | Fichier | Sujet | Résultat clé |
|---|---|---|---|
| 1 | `phases/phase1_neurone.py` | Neurone unique, forward pass, loss BCE | Loss ≈ 0.75 (poids fixés, pas d'entraînement) |
| 2 | `phases/phase2_gradient.py` | Descente de gradient manuelle, courbe de loss | Loss décroît de 0.693 → 0.591 (lr=0.1, 50 epochs) |
| 3 | `phases/phase3_xor.py` | XOR : échec du neurone seul, victoire du réseau 2-2-1 | 100% accuracy, loss ≈ 0.002 |
| 4 | `phases/phase4_spirale.py` | Spirale 2D, réseau 2-64-64-1, frontière non-linéaire | 100% accuracy (train), sous-fitting visible en 2-2-1 |
| 5 | `phases/phase5_keras_mnist.py` | Même problème en Keras sur MNIST flatten | 97.6% test accuracy en 5 epochs |
| 6 | `phases/phase6_activations.py` | sigmoid vs tanh vs ReLU | ReLU atteint le seuil <0.1 val_loss le plus vite |
| 7 | `phases/phase7_learning_rate.py` | Impact du learning rate (1e-7 / 1e-3 / 1.0) | 1e-3 est le sweet spot ; 1e-7 et 1.0 échouent (~10% acc) |
| 8 | `phases/phase8_pipeline_personnel.py` | Pipeline complet (Breast Cancer) numpy + Keras | ~97-99% test accuracy, comparaison quantitative |
| 9 (bonus) | `phases/phase9_ablation.py` | Ablation study profondeur × largeur (9 configs, MNIST) | Plateau au-delà de depth=2/width=64 |
| 10 (bonus) | `phases/phase10_timing.py` | Benchmark numpy vs Keras (569 → 100 000 exemples) | Voir "résultat contre-intuitif" ci-dessous |

## Ce que chaque phase démontre

**Phase 1-2** : le neurone comme produit scalaire + biais, la loss BCE, et
comment la descente de gradient corrige les poids epoch par epoch. Poids
initialisés à zéro ou learning rate nul/trop grand sont testés explicitement
comme cas limites.

**Phase 3** : preuve empirique qu'un neurone seul ne peut pas résoudre XOR
(non linéairement séparable), et qu'une couche cachée le résout.

**Phase 4** : même logique sur un problème 2D plus riche (spirale), avec
ReLU et initialisation He.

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

**Phase 10 (bonus)** : mesure chiffrée numpy vs Keras/TensorFlow, du petit
dataset (569 exemples) au grand (100 000 exemples). Voir plus bas — le
résultat mesuré sur cette machine va à l'encontre de l'intuition du cours.

## Bugs rencontrés et corrigés en construisant ce repo

Trois bugs réels sont apparus en exécutant effectivement chaque script
(pas juste en l'écrivant) — corrigés puis re-vérifiés :

1. **Minimum local du XOR (phase 3)** : avec les biais du réseau 2-2-1
   initialisés à zéro, le seed 42 tombait dans le minimum local classique
   du XOR (loss ≈ 0.35, 50% accuracy au lieu de 100%). Randomiser aussi les
   biais (facteur 0.5, comme les poids) casse mieux la symétrie entre les
   deux neurones cachés et résout le problème.

2. **Learning rate trop faible (phase 4)** : le `lr = 0.01` du template ne
   suffit pas à faire converger le réseau 2-64-64-1 en 2000 epochs de
   full-batch gradient descent sans momentum (plafonne vers 70% accuracy).
   Passé à `lr = 0.5`, la trajectoire attendue par l'énoncé (accuracy
   croissante epoch 500 → 1000 → 1500 → >90%) est retrouvée.

3. **Résultat contre-intuitif, pas un bug de calcul mais de ma propre
   interprétation (phase 10)** : sur cette machine (CPU uniquement, pas de
   GPU), le numpy full-batch s'est révélé **plus rapide** que Keras pour ce
   tout petit réseau `[n_features → 16 → 8 → 1]` — l'inverse de ce que le
   cours laisse attendre. Explication : Keras découpe l'entraînement en
   mini-batches (`batch_size=32`), et chaque mini-batch déclenche un
   aller-retour Python/graphe TensorFlow dont l'overhead, fixe par step,
   domine largement le calcul lui-même quand le réseau est minuscule. Le
   numpy full-batch, lui, ne fait qu'un seul gros produit matriciel par
   epoch — imbattable à cette échelle. L'avantage de Keras/TensorFlow décrit
   dans le cours (GPU, gros modèles, gros batches) apparaît quand le calcul
   matriciel devient le vrai goulot d'étranglement, pas l'orchestration.
   Numpy reste plus rapide sur toute la plage testée (569 à 100 000
   exemples), mais son avantage se réduit avec la taille du dataset (de
   ~120x à ~35x) — cohérent avec l'idée que Keras finirait par rattraper
   son retard sur des données/modèles encore plus gros. Une première version
   de mon code de comparaison avait en plus une inversion de logique
   (`ratio >= 1` interprété comme "Keras plus rapide" alors que ça veut
   dire l'inverse) : corrigée et revérifiée avant de tirer cette conclusion.

## Structure des commits

Un commit par phase, staging explicite (`git add phaseN_xxx.py`), pas de
`git add .` ni de commit fourre-tout — conformément à la consigne du cours.
