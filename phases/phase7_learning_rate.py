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


def build_model():
    return keras.Sequential([
        keras.layers.Dense(128, activation='relu', input_shape=(784,)),
        keras.layers.Dense(64, activation='relu'),
        keras.layers.Dense(10, activation='softmax'),
    ])


def run_with_optimizer(optimizer, epochs=10):
    tf.random.set_seed(42)
    model = build_model()
    model.compile(optimizer=optimizer, loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    start = time.time()
    history = model.fit(X_train, y_train, epochs=epochs, batch_size=64,
                         validation_split=0.1, verbose=0)
    elapsed = time.time() - start
    test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
    return history.history['val_loss'], test_acc, elapsed


learning_rates = [1e-7, 1e-3, 1.0]
lr_labels = ['trop petit (1e-7)', 'sweet spot (1e-3)', 'trop grand (1.0)']

results = []
histories = {}

for lr, label in zip(learning_rates, lr_labels):
    val_losses, test_acc, elapsed = run_with_optimizer(keras.optimizers.Adam(learning_rate=lr))
    results.append({
        'lr': lr, 'label': label,
        'val_loss_final': val_losses[-1],
        'test_accuracy': test_acc,
        'train_time_s': elapsed,
    })
    histories[label] = val_losses

print("\n=== TABLEAU COMPARATIF LEARNING RATE ===")
print(f"{'LR':8s} | {'Label':24s} | {'Val loss final':14s} | {'Test acc':10s} | {'Temps (s)':10s}")
print("-" * 80)
for r in results:
    print(f"{r['lr']:.0e} | {r['label']:24s} | {r['val_loss_final']:.4f}         | "
          f"{r['test_accuracy']:.4f}   | {r['train_time_s']:.0f}")

plt.figure(figsize=(10, 5))
for label, val_losses in histories.items():
    plt.plot(range(1, 11), val_losses, label=label, linewidth=2)
plt.xlabel("Epoch"); plt.ylabel("Val Loss")
plt.title("Impact du learning rate sur la convergence (MNIST)")
plt.legend(); plt.yscale('log')
plt.savefig(OUTPUT_DIR / "phase7_lr_curve.png", dpi=100, bbox_inches='tight')
print(f"\nCourbe sauvegardée : {OUTPUT_DIR / 'phase7_lr_curve.png'}")

# ---- Cas limite : delta loss pour lr=1e-7 ----
print("\n=== Cas limite : lr=1e-7, delta loss epoch 1 -> epoch 10 ===")
lr_small_losses = histories['trop petit (1e-7)']
delta = lr_small_losses[0] - lr_small_losses[-1]
test_acc_small = next(r['test_accuracy'] for r in results if r['label'] == 'trop petit (1e-7)')
print(f"Val loss epoch 1  : {lr_small_losses[0]:.6f}")
print(f"Val loss epoch 10 : {lr_small_losses[-1]:.6f}")
print(f"Delta loss : {delta:.6f}")
print(
    f"Test accuracy : {test_acc_small:.2%} — malgré un delta loss non nul, le réseau reste "
    f"proche du hasard (10 classes = 10% de base). Le pas est trop petit pour que ce léger "
    f"mouvement se traduise en vraies prédictions correctes ; à ce rythme il faudrait des "
    f"milliers d'epochs pour atteindre une accuracy exploitable."
)

# ---- Scénario adversarial : déjà couvert par lr=1.0 ci-dessus, on isole la lecture ----
print("\n=== Scénario adversarial : lr=1.0, la loss oscille-t-elle autour de 2.3 (uniforme 10 classes) ? ===")
lr_big_losses = histories['trop grand (1.0)']
print(f"Val losses (10 epochs) : {[round(v, 3) for v in lr_big_losses]}")
uniform_entropy = -np.log(1 / 10)
print(f"Référence -log(1/10) = {uniform_entropy:.4f} (prédiction uniforme sur 10 classes)")

# ---- Pour aller plus loin : SGD vs Adam au sweet spot ----
print("\n=== Pour aller plus loin : SGD vs Adam ===")
optimizers_to_test = [
    ('Adam lr=1e-3', keras.optimizers.Adam(learning_rate=1e-3)),
    ('SGD lr=1e-3', keras.optimizers.SGD(learning_rate=1e-3)),
    ('SGD lr=1e-2', keras.optimizers.SGD(learning_rate=1e-2)),
]

opt_results = []
for name, opt in optimizers_to_test:
    val_losses, test_acc, elapsed = run_with_optimizer(opt)
    opt_results.append((name, val_losses[-1], test_acc, elapsed))

print(f"{'Optimizer':16s} | {'Val loss final':14s} | {'Test acc':10s} | {'Temps (s)':10s}")
print("-" * 60)
for name, vl, acc, t in opt_results:
    print(f"{name:16s} | {vl:.4f}         | {acc:.4f}   | {t:.1f}")

adam_acc = opt_results[0][2]
sgd_1e3_acc = opt_results[1][2]
sgd_1e2_acc = opt_results[2][2]
print(
    f"\nAdam (acc={adam_acc:.4f}) converge nettement plus vite que SGD au même lr=1e-3 "
    f"(acc={sgd_1e3_acc:.4f}) en seulement 10 epochs. Avec un lr 10x plus grand "
    f"(1e-2, acc={sgd_1e2_acc:.4f}), SGD {'rattrape' if sgd_1e2_acc >= adam_acc - 0.01 else 'ne rattrape pas complètement'} "
    f"Adam : SGD a besoin d'un pas plus grand pour compenser l'absence de mémoire de moment."
)
