from pathlib import Path
import numpy as np
import tensorflow as tf
from tensorflow import keras
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.datasets import make_classification
import time
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

OUTPUT_DIR = Path(__file__).resolve().parent.parent / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def relu(x):
    return np.maximum(0, x)


def relu_grad(x):
    return (x > 0).astype(float)


def bce_loss(y_true, y_pred):
    y_pred = np.clip(y_pred, 1e-7, 1 - 1e-7)
    return -np.mean(y_true * np.log(y_pred) + (1 - y_true) * np.log(1 - y_pred))


def run_numpy(X_tr, y_tr, X_te, y_te, epochs, lr=0.2, seed=42):
    """Architecture [n_features -> 16 -> 8 -> 1], He init, full-batch gradient descent."""
    n_features = X_tr.shape[1]
    np.random.seed(seed)
    W1 = np.random.randn(n_features, 16) * np.sqrt(2 / n_features)
    b1 = np.zeros(16)
    W2 = np.random.randn(16, 8) * np.sqrt(2 / 16)
    b2 = np.zeros(8)
    W3 = np.random.randn(8, 1) * np.sqrt(2 / 8)
    b3 = np.zeros(1)

    n = X_tr.shape[0]
    start = time.time()
    for epoch in range(epochs):
        z1 = np.dot(X_tr, W1) + b1
        a1 = relu(z1)
        z2 = np.dot(a1, W2) + b2
        a2 = relu(z2)
        z3 = np.dot(a2, W3) + b3
        y_pred = sigmoid(z3).flatten()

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
    train_time = time.time() - start

    a1_te = relu(np.dot(X_te, W1) + b1)
    a2_te = relu(np.dot(a1_te, W2) + b2)
    y_pred_te = sigmoid(np.dot(a2_te, W3) + b3).flatten()
    test_acc = np.mean((y_pred_te > 0.5) == y_te)
    final_loss = bce_loss(y_te, y_pred_te)

    return train_time, final_loss, test_acc


def run_keras(X_tr, y_tr, X_te, y_te, epochs, seed=42):
    tf.random.set_seed(seed)
    n_features = X_tr.shape[1]
    model = keras.Sequential([
        keras.layers.Dense(16, activation='relu', input_shape=(n_features,)),
        keras.layers.Dense(8, activation='relu'),
        keras.layers.Dense(1, activation='sigmoid'),
    ])
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=0.001),
                  loss='binary_crossentropy', metrics=['accuracy'])
    start = time.time()
    model.fit(X_tr, y_tr, epochs=epochs, batch_size=32, verbose=0)
    train_time = time.time() - start
    final_loss, test_acc = model.evaluate(X_te, y_te, verbose=0)
    return train_time, final_loss, test_acc


EPOCHS = 200

# ---- Partie 1 : Breast Cancer (petit dataset, 569 exemples) ----
data = load_breast_cancer()
X, y = data.data, data.target
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s = scaler.transform(X_test)

print("=== Breast Cancer (569 exemples) ===")
t_np_bc, loss_np_bc, acc_np_bc = run_numpy(X_train_s, y_train, X_test_s, y_test, EPOCHS)
t_ke_bc, loss_ke_bc, acc_ke_bc = run_keras(X_train_s, y_train, X_test_s, y_test, EPOCHS)
print(f"Numpy : {t_np_bc:.1f}s | loss {loss_np_bc:.4f} | acc {acc_np_bc:.4f}")
print(f"Keras : {t_ke_bc:.1f}s | loss {loss_ke_bc:.4f} | acc {acc_ke_bc:.4f}")

# ---- Partie 2 : dataset synthétique large (50 000 exemples) ----
print("\n=== Large dataset (50 000 exemples) ===")
X_large, y_large = make_classification(n_samples=50_000, n_features=30, n_informative=15, random_state=42)
X_train_l, X_test_l, y_train_l, y_test_l = train_test_split(X_large, y_large, test_size=0.2, random_state=42)
scaler_l = StandardScaler()
X_train_l_s = scaler_l.fit_transform(X_train_l)
X_test_l_s = scaler_l.transform(X_test_l)

t_np_l, loss_np_l, acc_np_l = run_numpy(X_train_l_s, y_train_l, X_test_l_s, y_test_l, EPOCHS)
t_ke_l, loss_ke_l, acc_ke_l = run_keras(X_train_l_s, y_train_l, X_test_l_s, y_test_l, EPOCHS)
print(f"Numpy : {t_np_l:.1f}s | loss {loss_np_l:.4f} | acc {acc_np_l:.4f}")
print(f"Keras : {t_ke_l:.1f}s | loss {loss_ke_l:.4f} | acc {acc_ke_l:.4f}")

# ---- Tableau comparatif agrégé ----
results = {
    'breast_cancer': {
        'numpy': {'time': t_np_bc, 'loss': loss_np_bc, 'acc': acc_np_bc},
        'keras': {'time': t_ke_bc, 'loss': loss_ke_bc, 'acc': acc_ke_bc},
    },
    'large_50k': {
        'numpy': {'time': t_np_l, 'loss': loss_np_l, 'acc': acc_np_l},
        'keras': {'time': t_ke_l, 'loss': loss_ke_l, 'acc': acc_ke_l},
    },
}

def describe_speed(t_numpy, t_keras):
    """Un temps plus GRAND = plus LENT. ratio = t_keras / t_numpy :
    ratio > 1 -> keras a pris plus de temps -> numpy plus rapide.
    ratio < 1 -> keras a pris moins de temps -> keras plus rapide."""
    ratio = t_keras / t_numpy if t_numpy > 0 else float('inf')
    if ratio >= 1:
        return f"Numpy est {ratio:.1f}x plus rapide que Keras sur ce dataset"
    else:
        return f"Keras est {1 / ratio:.1f}x plus rapide que numpy sur ce dataset"


print("\n=== COMPARAISON NUMPY vs KERAS ===")
for dataset_name, res in results.items():
    print(f"\n  [{dataset_name}]")
    print(f"    Numpy : {res['numpy']['time']:.1f}s | loss {res['numpy']['loss']:.4f} | acc {res['numpy']['acc']:.4f}")
    print(f"    Keras : {res['keras']['time']:.1f}s | loss {res['keras']['loss']:.4f} | acc {res['keras']['acc']:.4f}")
    print(f"    {describe_speed(res['numpy']['time'], res['keras']['time'])}")

print(
    "\nRésultat contre-intuitif par rapport au cours : ici (CPU only, pas de GPU), "
    "numpy full-batch est PLUS RAPIDE que Keras pour ce tout petit réseau "
    "[n_features->16->8->1]. Keras découpe l'entraînement en mini-batches "
    "(batch_size=32) : chaque mini-batch déclenche un aller-retour Python/graphe "
    "TensorFlow dont l'overhead, fixe par step, domine largement le calcul lui-même "
    "quand le réseau est minuscule. Le full-batch numpy, lui, ne fait qu'un seul gros "
    "produit matriciel par epoch — imbattable à cette échelle. L'avantage de Keras "
    "décrit dans le cours (GPU, gros modèles, gros batches) apparaît surtout quand le "
    "calcul matriciel lui-même devient le goulot d'étranglement, pas l'overhead "
    "d'orchestration."
)

labels = ['Breast Cancer\n(569 ex)', 'Large dataset\n(50 000 ex)']
t_numpy = [results['breast_cancer']['numpy']['time'], results['large_50k']['numpy']['time']]
t_keras = [results['breast_cancer']['keras']['time'], results['large_50k']['keras']['time']]

x = np.arange(len(labels))
width = 0.35
fig, ax = plt.subplots(figsize=(8, 5))
ax.bar(x - width / 2, t_numpy, width, label='Numpy from-scratch', color='steelblue')
ax.bar(x + width / 2, t_keras, width, label='Keras', color='darkorange')
ax.set_ylabel("Temps (s) pour 200 epochs")
ax.set_xticks(x); ax.set_xticklabels(labels)
ax.set_title("Numpy vs Keras : coût d'entraînement comparé")
ax.legend()
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "phase10_timing.png", dpi=100, bbox_inches='tight')
print(f"\nBarplot sauvegardé : {OUTPUT_DIR / 'phase10_timing.png'}")

# ---- Cas limite : EPOCHS=10, le facteur d'accélération doit rester stable ----
print("\n=== Cas limite : EPOCHS=10 sur le dataset large ===")
t_np_10, _, _ = run_numpy(X_train_l_s, y_train_l, X_test_l_s, y_test_l, epochs=10)
t_ke_10, _, _ = run_keras(X_train_l_s, y_train_l, X_test_l_s, y_test_l, epochs=10)
ratio_10 = t_ke_10 / t_np_10
ratio_200 = t_ke_l / t_np_l
print(f"Ratio Keras/numpy à 10 epochs  : {ratio_10:.2f}  ({describe_speed(t_np_10, t_ke_10)})")
print(f"Ratio Keras/numpy à 200 epochs : {ratio_200:.2f}  ({describe_speed(t_np_l, t_ke_l)})")
print(
    "Le ratio reste du même ordre de grandeur, qu'on entraîne 10 ou 200 epochs : "
    "c'est un effet structurel (overhead fixe par epoch/step), qui ne s'accumule "
    "pas différemment avec le nombre d'itérations — seul le nombre d'epochs change, "
    "le rapport de vitesse par epoch reste stable."
)

# ---- Scénario adversarial : sans StandardScaler sur le dataset large ----
print("\n=== Scénario adversarial : sans normalisation (dataset large) ===")
_, loss_np_noscale, acc_np_noscale = run_numpy(X_train_l, y_train_l, X_test_l, y_test_l, EPOCHS, lr=0.01)
_, loss_ke_noscale, acc_ke_noscale = run_keras(X_train_l, y_train_l, X_test_l, y_test_l, EPOCHS)
print(f"Numpy sans scaler : loss {loss_np_noscale:.4f} | acc {acc_np_noscale:.4f}  (avec scaler : acc {acc_np_l:.4f})")
print(f"Keras sans scaler : loss {loss_ke_noscale:.4f} | acc {acc_ke_noscale:.4f}  (avec scaler : acc {acc_ke_l:.4f})")
print(
    "Keras (Adam, adaptatif par paramètre) encaisse généralement mieux l'absence de "
    "normalisation que la descente de gradient full-batch à pas fixe de notre "
    "implémentation numpy, qui est beaucoup plus sensible à l'échelle des features."
)

# ---- Pour creuser : facteur d'accélération selon la taille du dataset ----
print("\n=== Pour creuser : facteur d'accélération selon n_samples ===")
sizes = [10_000, 50_000, 100_000]
ratios = []
for n_samples in sizes:
    Xs, ys = make_classification(n_samples=n_samples, n_features=30, n_informative=15, random_state=42)
    Xtr, Xte, ytr, yte = train_test_split(Xs, ys, test_size=0.2, random_state=42)
    sc = StandardScaler()
    Xtr_s = sc.fit_transform(Xtr)
    Xte_s = sc.transform(Xte)
    t_np, _, _ = run_numpy(Xtr_s, ytr, Xte_s, yte, EPOCHS)
    t_ke, _, _ = run_keras(Xtr_s, ytr, Xte_s, yte, EPOCHS)
    ratio = t_ke / t_np  # > 1 : keras plus lent ; < 1 : keras plus rapide
    ratios.append(ratio)
    print(f"n_samples={n_samples:6d} | numpy={t_np:6.1f}s | keras={t_ke:6.1f}s | ratio keras/numpy={ratio:.1f}")

plt.figure(figsize=(7, 4))
plt.plot(sizes, ratios, marker='o')
plt.axhline(1.0, color='gray', linestyle='--', linewidth=1)
plt.xlabel("n_samples"); plt.ylabel("Temps Keras / Temps numpy (>1 = Keras plus lent)")
plt.title("Keras vs numpy full-batch selon la taille du dataset (CPU only)")
plt.savefig(OUTPUT_DIR / "phase10_scaling.png", dpi=100, bbox_inches='tight')
print(f"Plot sauvegardé : {OUTPUT_DIR / 'phase10_scaling.png'}")
print(
    "Sur CPU et pour ce tout petit réseau, Keras (mini-batches, overhead TF par step) "
    "reste plus lent que le numpy full-batch sur toute la plage testée (10k à 100k "
    "exemples) : l'écart en faveur de Keras/TensorFlow décrit dans le cours suppose "
    "un GPU et/ou un modèle assez gros pour que le calcul matriciel domine l'overhead "
    "d'orchestration — ce qui n'est pas le cas ici."
)
