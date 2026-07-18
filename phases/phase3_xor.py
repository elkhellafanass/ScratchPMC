from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

OUTPUT_DIR = Path(__file__).resolve().parent.parent / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

X_xor = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=float)
y_xor = np.array([0, 1, 1, 0])


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def compute_loss_bce(y_true, y_pred):
    y_pred = np.clip(y_pred, 1e-7, 1 - 1e-7)
    return -np.mean(y_true * np.log(y_pred) + (1 - y_true) * np.log(1 - y_pred))


def train_xor(X, y, hidden_size=2, learning_rate=0.5, n_epochs=10000, seed=42, verbose=True):
    np.random.seed(seed)
    # Architecture n_features-hidden_size-1, facteur 0.5 sur poids ET biais.
    # Un biais initialisé à zéro peut, pour certains seeds (dont 42), laisser le
    # réseau tomber dans le minimum local classique du XOR (loss ~0.35, 50% acc) :
    # randomiser aussi les biais casse mieux la symétrie entre neurones cachés.
    W1 = np.random.randn(2, hidden_size) * 0.5
    b1 = np.random.randn(hidden_size) * 0.5
    W2 = np.random.randn(hidden_size, 1) * 0.5
    b2 = np.random.randn(1) * 0.5

    losses = []
    n = X.shape[0]

    for epoch in range(n_epochs):
        # Forward pass couche 1 (cachée)
        z1 = np.dot(X, W1) + b1
        a1 = sigmoid(z1)

        # Forward pass couche 2 (sortie)
        z2 = np.dot(a1, W2) + b2
        a2 = sigmoid(z2)
        y_pred = a2.flatten()

        loss = compute_loss_bce(y, y_pred)
        losses.append(loss)

        # Backprop couche 2 (BCE+sigmoid : simplification connue)
        error2 = (y_pred - y).reshape(-1, 1)          # [n, 1]
        dW2 = (1 / n) * np.dot(a1.T, error2)           # [hidden_size, 1]
        db2 = np.mean(error2, axis=0)                  # [1]

        # Backprop couche 1 (chain rule à travers W2 puis dérivée de sigmoid)
        error1 = np.dot(error2, W2.T) * (a1 * (1 - a1))  # [n, hidden_size]
        dW1 = (1 / n) * np.dot(X.T, error1)              # [2, hidden_size]
        db1 = np.mean(error1, axis=0)                    # [hidden_size]

        # Mise à jour des poids
        W1 -= learning_rate * dW1
        b1 -= learning_rate * db1
        W2 -= learning_rate * dW2
        b2 -= learning_rate * db2

        if verbose and epoch % 2000 == 0:
            acc = np.mean((y_pred > 0.5) == y)
            print(f"Epoch {epoch:5d} | Loss: {loss:.4f} | Accuracy: {acc:.2%}")

    return W1, b1, W2, b2, losses, y_pred


print("=== Scénario normal : réseau 2-2-1 ===")
W1, b1, W2, b2, losses, y_pred = train_xor(X_xor, y_xor, hidden_size=2)
final_acc = np.mean((y_pred > 0.5) == y_xor)
print(f"\nLoss finale : {losses[-1]:.4f}")
print(f"Accuracy finale : {final_acc:.2%}")

# Frontière de décision (réseau 2-2-1)
xx, yy = np.meshgrid(np.linspace(-0.5, 1.5, 200), np.linspace(-0.5, 1.5, 200))
grid = np.c_[xx.ravel(), yy.ravel()]
z1g = sigmoid(np.dot(grid, W1) + b1)
z2g = sigmoid(np.dot(z1g, W2) + b2).reshape(xx.shape)

plt.figure(figsize=(8, 6))
plt.contourf(xx, yy, z2g, alpha=0.4, cmap='RdBu')
plt.scatter(X_xor[:, 0], X_xor[:, 1], c=y_xor, s=100, cmap='RdBu', edgecolors='k')
plt.title("XOR : frontière de décision du réseau 2-2-1")
plt.savefig(OUTPUT_DIR / "phase3_xor_boundary.png", dpi=100, bbox_inches='tight')
print(f"Plot sauvegardé : {OUTPUT_DIR / 'phase3_xor_boundary.png'}")

# Cas limite : couche cachée réduite à 1 seul neurone (2-1-1)
print("\n=== Cas limite : réseau 2-1-1 (1 seul neurone caché) ===")
_, _, _, _, losses_1, y_pred_1 = train_xor(X_xor, y_xor, hidden_size=1, verbose=False)
acc_1 = np.mean((y_pred_1 > 0.5) == y_xor)
print(f"Loss finale : {losses_1[-1]:.4f}")
print(f"Accuracy finale : {acc_1:.2%}")
print(
    "Explication : avec un seul neurone caché, le réseau ne dispose que d'une seule "
    "représentation intermédiaire — il retombe essentiellement sur un séparateur linéaire "
    "et ne peut pas représenter les deux frontières nécessaires pour isoler l'anti-diagonale "
    "du XOR. Il plafonne généralement autour de 50-75% d'accuracy au lieu de 100%."
)

# Scénario adversarial : 5% de bruit sur les coordonnées XOR
print("\n=== Scénario adversarial : XOR + 5% de bruit gaussien ===")
np.random.seed(0)
X_xor_noisy = X_xor + np.random.randn(*X_xor.shape) * 0.05
_, _, _, _, losses_noisy, y_pred_noisy = train_xor(X_xor_noisy, y_xor, hidden_size=2, verbose=False)
acc_noisy = np.mean((y_pred_noisy > 0.5) == y_xor)
print(f"Loss finale (bruité) : {losses_noisy[-1]:.4f}  (propre : {losses[-1]:.4f})")
print(f"Accuracy finale (bruité) : {acc_noisy:.2%}  (propre : {final_acc:.2%})")
print(
    "Sur seulement 4 points, un bruit de 5% reste généralement absorbé par le réseau "
    "2-2-1 (la marge de séparation est grande à cette échelle), mais la frontière tracée "
    "se déforme légèrement autour des points déplacés."
)
