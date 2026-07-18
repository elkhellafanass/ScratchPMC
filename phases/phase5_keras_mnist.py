from pathlib import Path
import numpy as np
import tensorflow as tf
from tensorflow import keras
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import time

OUTPUT_DIR = Path(__file__).resolve().parent.parent / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

(X_train, y_train), (X_test, y_test) = keras.datasets.mnist.load_data()

# Préprocessing : flatten 28x28 -> 784, normaliser entre 0 et 1
X_train = X_train.reshape(-1, 784).astype('float32') / 255.0
X_test = X_test.reshape(-1, 784).astype('float32') / 255.0

print(f"Train : {X_train.shape} | Test : {X_test.shape}")
print(f"Classes uniques : {np.unique(y_train)}")

model = keras.Sequential([
    keras.layers.Dense(128, activation='relu', input_shape=(784,)),
    keras.layers.Dense(64, activation='relu'),
    keras.layers.Dense(10, activation='softmax'),
])

model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy'],
)

model.summary()

start = time.time()
history = model.fit(
    X_train, y_train,
    epochs=5, batch_size=64, validation_split=0.1, verbose=1,
)
elapsed = time.time() - start

test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
print(f"\nTemps d'entraînement : {elapsed:.1f}s")
print(f"Test accuracy : {test_acc:.4f}")
print(f"Test loss : {test_loss:.4f}")

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].plot(history.history['loss'], label='train')
axes[0].plot(history.history['val_loss'], label='val')
axes[0].set_title("Loss"); axes[0].legend()
axes[1].plot(history.history['accuracy'], label='train')
axes[1].plot(history.history['val_accuracy'], label='val')
axes[1].set_title("Accuracy"); axes[1].legend()
plt.savefig(OUTPUT_DIR / "phase5_mnist_curves.png", dpi=100, bbox_inches='tight')
print(f"Courbes sauvegardées : {OUTPUT_DIR / 'phase5_mnist_curves.png'}")

# ---- Cas limite : epochs=0 ----
print("\n=== Cas limite : epochs=0 ===")
model_e0 = keras.Sequential([
    keras.layers.Dense(128, activation='relu', input_shape=(784,)),
    keras.layers.Dense(64, activation='relu'),
    keras.layers.Dense(10, activation='softmax'),
])
model_e0.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
history_e0 = model_e0.fit(X_train, y_train, epochs=0, batch_size=64, validation_split=0.1, verbose=0)
print(f"history.history avec epochs=0 : {history_e0.history}")
print("Keras ne lève pas d'erreur : il retourne un historique vide ({}), le modèle reste non entraîné (poids initiaux).")

# ---- Scénario adversarial : batch_size=1 (SGD pur) vs batch_size=64 ----
print("\n=== Scénario adversarial : batch_size=1 vs batch_size=64 (1 epoch, sous-échantillon) ===")
# Sous-échantillon pour garder le batch_size=1 raisonnable en temps d'exécution
X_small, y_small = X_train[:3000], y_train[:3000]

def build_model():
    m = keras.Sequential([
        keras.layers.Dense(128, activation='relu', input_shape=(784,)),
        keras.layers.Dense(64, activation='relu'),
        keras.layers.Dense(10, activation='softmax'),
    ])
    m.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    return m

tf.random.set_seed(42)
model_bs1 = build_model()
start_bs1 = time.time()
hist_bs1 = model_bs1.fit(X_small, y_small, epochs=1, batch_size=1, verbose=0)
time_bs1 = time.time() - start_bs1

tf.random.set_seed(42)
model_bs64 = build_model()
start_bs64 = time.time()
hist_bs64 = model_bs64.fit(X_small, y_small, epochs=1, batch_size=64, verbose=0)
time_bs64 = time.time() - start_bs64

print(f"batch_size=1  | temps: {time_bs1:.1f}s | loss finale (dernier batch report): {hist_bs1.history['loss'][-1]:.4f}")
print(f"batch_size=64 | temps: {time_bs64:.1f}s | loss finale (dernier batch report): {hist_bs64.history['loss'][-1]:.4f}")
print(f"Facteur de ralentissement batch_size=1 vs 64 : {time_bs1 / time_bs64:.1f}x")
print(
    "Le coût d'un batch_size trop petit : chaque exemple déclenche une mise à jour de poids "
    "séparée (overhead Python/TF par step), donc le temps d'entraînement explose, sans "
    "gain de qualité correspondant — la loss est aussi beaucoup plus bruitée step par step."
)

# ---- Pour aller plus loin : comparaison d'architectures A/B/C ----
print("\n=== Comparaison architectures A / B / C (5 epochs, batch=64) ===")
architectures = {
    'A (128-64-10)': [128, 64],
    'B (256-128-64-10)': [256, 128, 64],
    'C (512-10)': [512],
}

arch_results = []
for name, widths in architectures.items():
    tf.random.set_seed(42)
    layers = [keras.layers.Dense(widths[0], activation='relu', input_shape=(784,))]
    for w in widths[1:]:
        layers.append(keras.layers.Dense(w, activation='relu'))
    layers.append(keras.layers.Dense(10, activation='softmax'))
    m = keras.Sequential(layers)
    m.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    n_params = m.count_params()

    start_a = time.time()
    h = m.fit(X_train, y_train, epochs=5, batch_size=64, validation_split=0.1, verbose=0)
    t_a = time.time() - start_a
    val_acc = h.history['val_accuracy'][-1]
    arch_results.append((name, n_params, val_acc, t_a))

print(f"{'Architecture':20s} | {'Params':10s} | {'val_accuracy':12s} | {'Temps (s)':10s}")
print("-" * 60)
for name, n_params, val_acc, t_a in arch_results:
    print(f"{name:20s} | {n_params:10,d} | {val_acc:.4f}       | {t_a:.1f}")
print(
    "\nConclusion attendue : sur MNIST, les 3 architectures atteignent des accuracies "
    "proches (problème peu profond, features simples) ; l'architecture la plus large "
    "(C) ou la plus profonde (B) coûte plus de paramètres et de temps pour un gain "
    "marginal — voir la phase 9 (ablation study) pour une analyse plus poussée."
)
