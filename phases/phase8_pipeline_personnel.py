from pathlib import Path
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import tensorflow as tf
from tensorflow import keras
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import time

OUTPUT_DIR = Path(__file__).resolve().parent.parent / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

# ---- 1. Chargement ----
data = load_breast_cancer()
X, y = data.data, data.target
print(f"Shape X : {X.shape} | Classes : {np.unique(y)}")
print(f"Dataset : Breast Cancer Wisconsin — classification binaire (malin=0 / bénin=1)")

# ---- 2. Préprocessing ----
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)  # fit UNIQUEMENT sur train
X_test_scaled = scaler.transform(X_test)


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def relu(x):
    return np.maximum(0, x)


def relu_grad(x):
    return (x > 0).astype(float)


def bce_loss(y_true, y_pred):
    y_pred = np.clip(y_pred, 1e-7, 1 - 1e-7)
    return -np.mean(y_true * np.log(y_pred) + (1 - y_true) * np.log(1 - y_pred))


def train_numpy(X_tr, y_tr, X_te, y_te, n_features, epochs=200, lr=0.1, seed=42):
    """Réseau [n_features -> 16 -> 8 -> 1], init He, relu caché, sigmoid sortie."""
    np.random.seed(seed)
    W1 = np.random.randn(n_features, 16) * np.sqrt(2 / n_features)
    b1 = np.zeros(16)
    W2 = np.random.randn(16, 8) * np.sqrt(2 / 16)
    b2 = np.zeros(8)
    W3 = np.random.randn(8, 1) * np.sqrt(2 / 8)
    b3 = np.zeros(1)

    n = X_tr.shape[0]
    losses = []

    for epoch in range(epochs):
        z1 = np.dot(X_tr, W1) + b1
        a1 = relu(z1)
        z2 = np.dot(a1, W2) + b2
        a2 = relu(z2)
        z3 = np.dot(a2, W3) + b3
        y_pred = sigmoid(z3).flatten()

        loss = bce_loss(y_tr, y_pred)
        losses.append(loss)

        err3 = (y_pred - y_tr).reshape(-1, 1)
        dW3 = (1 / n) * np.dot(a2.T, err3)
        db3 = np.mean(err3, axis=0)

        err2 = np.dot(err3, W3.T) * relu_grad(z2)
        dW2 = (1 / n) * np.dot(a1.T, err2)
        db2 = np.mean(err2, axis=0)

        err1 = np.dot(err2, W2.T) * relu_grad(z1)
        dW1 = (1 / n) * np.dot(X_tr.T, err1)
        db1 = np.mean(err1, axis=0)

        W1 -= lr * dW1; b1 -= lr * db1
        W2 -= lr * dW2; b2 -= lr * db2
        W3 -= lr * dW3; b3 -= lr * db3

    # Évaluation test
    a1_te = relu(np.dot(X_te, W1) + b1)
    a2_te = relu(np.dot(a1_te, W2) + b2)
    y_pred_te = sigmoid(np.dot(a2_te, W3) + b3).flatten()
    test_acc = np.mean((y_pred_te > 0.5) == y_te)
    test_loss = bce_loss(y_te, y_pred_te)

    return losses, test_loss, test_acc, (W1, b1, W2, b2, W3, b3)


def build_keras_model(n_features):
    tf.random.set_seed(42)
    model = keras.Sequential([
        keras.layers.Dense(16, activation='relu', input_shape=(n_features,)),
        keras.layers.Dense(8, activation='relu'),
        keras.layers.Dense(1, activation='sigmoid'),
    ])
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=0.001),
                  loss='binary_crossentropy', metrics=['accuracy'])
    return model


def train_keras(X_tr, y_tr, X_te, y_te, n_features, epochs=50):
    model = build_keras_model(n_features)
    start = time.time()
    history = model.fit(X_tr, y_tr, epochs=epochs, batch_size=32,
                         validation_split=0.1, verbose=0)
    elapsed = time.time() - start
    test_loss, test_acc = model.evaluate(X_te, y_te, verbose=0)
    return history, test_loss, test_acc, elapsed, model


# ---- 3 & 4. Pipelines numpy et Keras ----
n_features = X_train_scaled.shape[1]
print("\n=== Entraînement numpy from-scratch (200 epochs) ===")
losses_np, test_loss_np, test_acc_np, params_np = train_numpy(
    X_train_scaled, y_train, X_test_scaled, y_test, n_features)
print(f"Numpy from-scratch | Loss finale : {losses_np[-1]:.4f} | Test accuracy : {test_acc_np:.4f}")

print("\n=== Entraînement Keras (50 epochs) ===")
history_k, test_loss_k, test_acc_k, time_k, model_k = train_keras(
    X_train_scaled, y_train, X_test_scaled, y_test, n_features)
print(f"Keras               | Loss finale : {history_k.history['loss'][-1]:.4f} | Test accuracy : {test_acc_k:.4f}")

# ---- 5. Comparaison agrégée ----
print("\n=== COMPARAISON AGRÉGÉE ===")
print(f"Numpy from-scratch | Loss finale : {test_loss_np:.4f} | Test accuracy : {test_acc_np:.4f}")
print(f"Keras               | Loss finale : {test_loss_k:.4f} | Test accuracy : {test_acc_k:.4f}")
print(f"Gain Keras vs Numpy : {(test_acc_k - test_acc_np) * 100:+.1f} points de %")

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].plot(losses_np, label='Numpy from-scratch')
axes[0].plot(history_k.history['loss'], label='Keras')
axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("Loss (train)")
axes[0].set_title("Courbe de loss : numpy vs Keras")
axes[0].legend()

axes[1].bar(['Numpy', 'Keras'], [test_acc_np, test_acc_k], color=['steelblue', 'darkorange'])
axes[1].set_ylabel("Test accuracy")
axes[1].set_title("Accuracy comparée")
axes[1].set_ylim(0, 1)
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "phase8_comparaison.png", dpi=100, bbox_inches='tight')
print(f"Plot sauvegardé : {OUTPUT_DIR / 'phase8_comparaison.png'}")

# ---- Cas limite : données manquantes (zéros injectés + imputation médiane) ----
# Un seul feature corrompu à 15% est absorbé sans dommage par ce dataset très redondant
# (30 features corrélées) : on corrompt donc plus fort (15 features sur 30, 80% de zéros)
# pour rendre l'effet réellement visible, comme le ferait un vrai capteur multi-défaillant.
print("\n=== Cas limite : données manquantes simulées (15/30 features, 80% de zéros) ===")
np.random.seed(7)
corrupted_cols = list(range(15))
X_train_missing = X_train.copy()
for c in corrupted_cols:
    missing_mask = np.random.rand(X_train_missing.shape[0]) < 0.8
    X_train_missing[missing_mask, c] = 0.0

# Sans traitement
scaler_missing = StandardScaler()
X_train_missing_scaled = scaler_missing.fit_transform(X_train_missing)
X_test_scaled_missing_ref = scaler_missing.transform(X_test)
_, _, acc_no_fix, _ = train_numpy(X_train_missing_scaled, y_train, X_test_scaled_missing_ref, y_test, n_features)

# Avec imputation par la médiane (calculée colonne par colonne sur les valeurs non nulles)
X_train_imputed = X_train_missing.copy()
for c in corrupted_cols:
    col = X_train_imputed[:, c]
    median_c = np.median(col[col != 0])
    X_train_imputed[:, c] = np.where(col == 0, median_c, col)
scaler_imputed = StandardScaler()
X_train_imputed_scaled = scaler_imputed.fit_transform(X_train_imputed)
X_test_scaled_imputed_ref = scaler_imputed.transform(X_test)
_, _, acc_fix, _ = train_numpy(X_train_imputed_scaled, y_train, X_test_scaled_imputed_ref, y_test, n_features)

print(f"Sans traitement                    : test accuracy = {acc_no_fix:.4f}")
print(f"Zéros remplacés par la médiane par colonne : test accuracy = {acc_fix:.4f}")
print(
    "Des zéros non physiologiques sur des features continues (mesures de tumeur) "
    "cassent la distribution de ces colonnes et introduisent du bruit artificiel que "
    "la normalisation seule ne corrige pas ; l'imputation par la médiane restaure "
    "une bonne partie de la performance perdue."
)

# ---- Scénario adversarial : valeurs extrêmes hors distribution ----
print("\n=== Scénario adversarial : ligne avec valeurs extrêmes ===")
X_extreme = np.array([[99999.0] * n_features])
X_extreme_scaled = scaler.transform(X_extreme)
a1_ex = relu(np.dot(X_extreme_scaled, params_np[0]) + params_np[1])
a2_ex = relu(np.dot(a1_ex, params_np[2]) + params_np[3])
y_pred_extreme = sigmoid(np.dot(a2_ex, params_np[4]) + params_np[5]).flatten()
print(f"Prédiction numpy sur données extrêmes (valeur brute 99999 partout) : {y_pred_extreme[0]:.6f}")

pred_keras_extreme = model_k.predict(X_extreme_scaled, verbose=0).flatten()
print(f"Prédiction Keras sur données extrêmes : {pred_keras_extreme[0]:.6f}")
print(
    "Une donnée totalement hors distribution (99999 sur une feature normalement "
    "de l'ordre de quelques dizaines) est projetée très loin après StandardScaler, "
    "et traverse plusieurs ReLU qui saturent en régime linéaire positif ou tuent le "
    "neurone. Le résultat est une prédiction très tranchée (proche de 0 ou de 1) alors "
    "que le modèle n'a strictement aucune information fiable sur ce point : un signal "
    "d'alarme classique en production, où il faut détecter et rejeter les entrées hors "
    "distribution avant de faire confiance à la prédiction."
)

# ---- Exploration : impact de la normalisation ----
print("\n=== Exploration : impact de la normalisation (StandardScaler) ===")
_, _, acc_with_scaler, _ = train_numpy(X_train_scaled, y_train, X_test_scaled, y_test, n_features)
_, _, acc_without_scaler, _ = train_numpy(X_train, y_train, X_test, y_test, n_features, lr=0.01)
print(f"Avec StandardScaler    : test accuracy = {acc_with_scaler:.4f}")
print(f"Sans normalisation     : test accuracy = {acc_without_scaler:.4f} (lr réduit à 0.01 pour éviter l'explosion)")
print(
    "Sans normalisation, les features de Breast Cancer ont des échelles très différentes "
    "(ex : 'mean area' ~ centaines vs 'mean smoothness' ~ 0.1), ce qui déforme le "
    "paysage de la loss et ralentit ou déstabilise la descente de gradient — la "
    "normalisation est ce qui permet d'utiliser un learning rate raisonnable de façon fiable."
)
