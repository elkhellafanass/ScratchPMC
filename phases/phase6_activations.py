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
X_train = X_train.reshape(-1, 784).astype('float32') / 255.0
X_test = X_test.reshape(-1, 784).astype('float32') / 255.0


def build_and_train(hidden_activation, epochs=10):
    tf.random.set_seed(42)
    model = keras.Sequential([
        keras.layers.Dense(128, activation=hidden_activation, input_shape=(784,)),
        keras.layers.Dense(64, activation=hidden_activation),
        keras.layers.Dense(10, activation='softmax'),
    ])
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.001),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy'],
    )
    start = time.time()
    history = model.fit(X_train, y_train, epochs=epochs, batch_size=64,
                         validation_split=0.1, verbose=0)
    elapsed = time.time() - start
    test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)

    val_losses = history.history['val_loss']
    convergence_epoch = next((i + 1 for i, v in enumerate(val_losses) if v < 0.1), "N/A")

    return {
        'activation': hidden_activation,
        'val_loss_final': val_losses[-1],
        'test_accuracy': test_acc,
        'convergence_epoch_sub01': convergence_epoch,
        'train_time_s': elapsed,
    }, val_losses


activations = ['sigmoid', 'tanh', 'relu']
results = []
histories = {}

for activation in activations:
    r, val_losses = build_and_train(activation, epochs=10)
    results.append(r)
    histories[activation] = val_losses

print("\n=== TABLEAU COMPARATIF ===")
print(f"{'Activation':10s} | {'Val loss epoch 10':18s} | {'Test accuracy':14s} | {'Epoch < 0.1 loss':16s} | {'Temps (s)':10s}")
print("-" * 80)
for r in results:
    print(f"{r['activation']:10s} | {r['val_loss_final']:.4f}             | "
          f"{r['test_accuracy']:.4f}       | {str(r['convergence_epoch_sub01']):16s} | "
          f"{r['train_time_s']:.0f}")

plt.figure(figsize=(10, 5))
for activation, val_losses in histories.items():
    plt.plot(range(1, 11), val_losses, label=activation, linewidth=2)
plt.xlabel("Epoch"); plt.ylabel("Val Loss")
plt.title("Convergence selon la fonction d'activation (MNIST)")
plt.legend()
plt.savefig(OUTPUT_DIR / "phase6_activations_curve.png", dpi=100, bbox_inches='tight')
print(f"\nCourbe sauvegardée : {OUTPUT_DIR / 'phase6_activations_curve.png'}")

# ---- Cas limite : activation "linear" (aucune activation sur les couches cachées) ----
print("\n=== Cas limite : pas d'activation (linéaire) sur les couches cachées ===")
r_linear, val_losses_linear = build_and_train(None, epochs=10)
r_linear['activation'] = 'linear'
results.append(r_linear)
histories['linear'] = val_losses_linear
print(f"linear     | val_loss: {r_linear['val_loss_final']:.4f} | test_acc: {r_linear['test_accuracy']:.4f} "
      f"| conv: {r_linear['convergence_epoch_sub01']}")
best_relu_loss = next(r['val_loss_final'] for r in results if r['activation'] == 'relu')
print(f"Comparaison avec ReLU (val_loss={best_relu_loss:.4f}) : la version linéaire reste nettement "
      f"moins performante, car deux couches Dense sans activation se réduisent mathématiquement "
      f"à une seule transformation linéaire (voir section 4 du cours) — seule la couche de sortie "
      f"softmax introduit de la non-linéarité.")

# ---- Scénario adversarial : softmax sur toutes les couches (y compris cachées) ----
print("\n=== Scénario adversarial : softmax en couches cachées (mauvaise pratique) ===")
r_softmax, val_losses_softmax = build_and_train('softmax', epochs=10)
r_softmax['activation'] = 'softmax_hidden'
print(f"softmax_hidden | val_loss: {r_softmax['val_loss_final']:.4f} | test_acc: {r_softmax['test_accuracy']:.4f}")
relu_acc = next(r['test_accuracy'] for r in results if r['activation'] == 'relu')
print(f"Test accuracy ReLU : {relu_acc:.4f}  vs  softmax en couches cachées : {r_softmax['test_accuracy']:.4f}")
print(
    "Softmax force chaque couche cachée à produire une distribution de probabilités "
    "(somme=1, valeurs toutes petites et positives) : l'information de magnitude et de signe "
    "portée par chaque neurone est écrasée avant même d'atteindre la couche suivante, "
    "ce qui appauvrit fortement ce que le réseau peut représenter. Softmax n'a de sens "
    "qu'en sortie, comme normalisation finale d'un score en probabilités."
)

# ---- Pour aller plus loin : profondeur avec ReLU ----
print("\n=== Pour aller plus loin : variation de la profondeur (ReLU) ===")


def build_depth_model(widths):
    tf.random.set_seed(42)
    layers = [keras.layers.Dense(widths[0], activation='relu', input_shape=(784,))]
    for w in widths[1:]:
        layers.append(keras.layers.Dense(w, activation='relu'))
    layers.append(keras.layers.Dense(10, activation='softmax'))
    model = keras.Sequential(layers)
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=0.001),
                  loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    return model


depth_configs = {
    'peu profond [256]': [256],
    'moyen [128,64]': [128, 64],
    'plus profond [128,64,32]': [128, 64, 32],
}

depth_results = []
for name, widths in depth_configs.items():
    model = build_depth_model(widths)
    start = time.time()
    h = model.fit(X_train, y_train, epochs=10, batch_size=64, validation_split=0.1, verbose=0)
    elapsed = time.time() - start
    test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
    depth_results.append((name, test_acc, elapsed))

print(f"{'Profondeur':26s} | {'Test acc':10s} | {'Temps (s)':10s}")
print("-" * 55)
for name, acc, t in depth_results:
    print(f"{name:26s} | {acc:.4f}     | {t:.1f}")
print(
    "\nSur MNIST (problème visuellement simple), la profondeur n'améliore les résultats "
    "que marginalement au-delà de 2 couches cachées, pour un coût en temps croissant : "
    "les gains de profondeur se voient surtout sur des tâches plus complexes (images "
    "naturelles, texte)."
)
