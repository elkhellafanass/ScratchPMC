from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

OUTPUT_DIR = Path(__file__).resolve().parent.parent / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

X = np.array([[0.2, 0.1], [0.8, 0.9], [0.3, 0.7], [0.9, 0.2]])
y = np.array([0, 1, 1, 0])


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def compute_loss(y_true, y_pred):
    y_pred = np.clip(y_pred, 1e-7, 1 - 1e-7)
    return -np.mean(y_true * np.log(y_pred) + (1 - y_true) * np.log(1 - y_pred))


def train(X, y, learning_rate, n_epochs, verbose=True):
    np.random.seed(42)
    w = np.random.randn(2) * 0.01  # petits poids aléatoires — briser la symétrie
    b = 0.0
    losses = []

    for epoch in range(n_epochs):
        # Forward pass
        z = np.dot(X, w) + b
        y_pred = sigmoid(z)

        loss = compute_loss(y, y_pred)
        losses.append(loss)

        # Gradient BCE+sigmoid (les deux se simplifient élégamment via la chain rule)
        error = y_pred - y
        dw = (1 / len(y)) * np.dot(X.T, error)
        db = np.mean(error)

        # Descente de gradient
        w = w - learning_rate * dw
        b = b - learning_rate * db

        if verbose and epoch % 10 == 0:
            print(f"Epoch {epoch:3d} | Loss: {loss:.4f} | w: {w.round(3)} | b: {b:.3f}")

    return w, b, losses


print("=== Scénario normal : lr=0.1 ===")
w, b, losses = train(X, y, learning_rate=0.1, n_epochs=50)

plt.figure(figsize=(8, 4))
plt.plot(losses)
plt.xlabel("Epoch")
plt.ylabel("Loss BCE")
plt.title("Convergence du neurone unique")
plt.savefig(OUTPUT_DIR / "phase2_loss_curve.png", dpi=100, bbox_inches='tight')
print(f"\nCourbe sauvegardée : {OUTPUT_DIR / 'phase2_loss_curve.png'}")
print(f"Loss finale : {losses[-1]:.4f}")

# Cas limite : learning_rate = 0. La loss ne doit pas bouger.
print("\n=== Cas limite : learning_rate = 0 ===")
_, _, losses_lr0 = train(X, y, learning_rate=0.0, n_epochs=50, verbose=False)
print(f"Loss epoch 0  : {losses_lr0[0]:.4f}")
print(f"Loss epoch 49 : {losses_lr0[-1]:.4f} (doit être identique : les poids ne bougent pas)")

# Scénario adversarial : learning_rate = 10.0. La loss doit exploser / osciller.
print("\n=== Scénario adversarial : learning_rate = 10.0 ===")
_, _, losses_lr10 = train(X, y, learning_rate=10.0, n_epochs=50, verbose=False)
print(f"Loss finale (lr=10.0) : {losses_lr10[-1]:.4f}")
print(f"Loss finale (lr=0.1)  : {losses[-1]:.4f}")
print("Comparaison : un lr trop grand dégrade ou déstabilise la convergence au lieu de l'accélérer.")
