from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

OUTPUT_DIR = Path(__file__).resolve().parent.parent / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)


def generate_spiral(n_points=200, noise=0.1, seed=42):
    """Génère deux spirales entrelacées : classe 0 et classe 1."""
    np.random.seed(seed)
    n = n_points // 2
    theta0 = np.linspace(0, 4 * np.pi, n) + np.random.randn(n) * noise
    theta1 = np.linspace(0, 4 * np.pi, n) + np.random.randn(n) * noise + np.pi
    r = np.linspace(0.1, 1.0, n)
    X0 = np.c_[r * np.cos(theta0), r * np.sin(theta0)]
    X1 = np.c_[r * np.cos(theta1), r * np.sin(theta1)]
    X = np.vstack([X0, X1])
    y = np.hstack([np.zeros(n), np.ones(n)])
    return X, y


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def relu(x):
    return np.maximum(0, x)


def relu_grad(x):
    return (x > 0).astype(float)


def bce_loss(y_true, y_pred):
    y_pred = np.clip(y_pred, 1e-7, 1 - 1e-7)
    return -np.mean(y_true * np.log(y_pred) + (1 - y_true) * np.log(1 - y_pred))


def init_params(hidden1, hidden2, seed=42):
    """Architecture 2-hidden1-hidden2-1 avec initialisation He."""
    np.random.seed(seed)
    W1 = np.random.randn(2, hidden1) * np.sqrt(2 / 2)
    b1 = np.zeros(hidden1)
    W2 = np.random.randn(hidden1, hidden2) * np.sqrt(2 / hidden1)
    b2 = np.zeros(hidden2)
    W3 = np.random.randn(hidden2, 1) * np.sqrt(2 / hidden2)
    b3 = np.zeros(1)
    return W1, b1, W2, b2, W3, b3


def train_spiral(X, y, hidden1=64, hidden2=64, lr=0.5, n_epochs=2000, seed=42, verbose=True):
    W1, b1, W2, b2, W3, b3 = init_params(hidden1, hidden2, seed=seed)
    n = X.shape[0]
    losses = []

    for epoch in range(n_epochs):
        # Forward — 3 couches
        z1 = np.dot(X, W1) + b1
        a1 = relu(z1)
        z2 = np.dot(a1, W2) + b2
        a2 = relu(z2)
        z3 = np.dot(a2, W3) + b3
        y_pred = sigmoid(z3).flatten()

        loss = bce_loss(y, y_pred)
        losses.append(loss)

        # Backward — chain rule, couche par couche
        err3 = (y_pred - y).reshape(-1, 1)                     # [n, 1]
        dW3 = (1 / n) * np.dot(a2.T, err3)
        db3 = np.mean(err3, axis=0)

        err2 = np.dot(err3, W3.T) * relu_grad(z2)              # [n, hidden2]
        dW2 = (1 / n) * np.dot(a1.T, err2)
        db2 = np.mean(err2, axis=0)

        err1 = np.dot(err2, W2.T) * relu_grad(z1)              # [n, hidden1]
        dW1 = (1 / n) * np.dot(X.T, err1)
        db1 = np.mean(err1, axis=0)

        W1 -= lr * dW1; b1 -= lr * db1
        W2 -= lr * dW2; b2 -= lr * db2
        W3 -= lr * dW3; b3 -= lr * db3

        if verbose and epoch % 500 == 0:
            acc = np.mean((y_pred > 0.5) == y)
            print(f"Epoch {epoch:4d} | Loss: {loss:.4f} | Accuracy: {acc:.2%}")

    return W1, b1, W2, b2, W3, b3, losses, y_pred


def plot_boundary(X, y, W1, b1, W2, b2, W3, b3, losses, filename, title):
    h = 0.02
    xx, yy = np.meshgrid(np.arange(X[:, 0].min() - 0.2, X[:, 0].max() + 0.2, h),
                          np.arange(X[:, 1].min() - 0.2, X[:, 1].max() + 0.2, h))
    grid = np.c_[xx.ravel(), yy.ravel()]
    a1g = relu(np.dot(grid, W1) + b1)
    a2g = relu(np.dot(a1g, W2) + b2)
    zg = sigmoid(np.dot(a2g, W3) + b3).reshape(xx.shape)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    axes[0].contourf(xx, yy, zg, alpha=0.4, cmap='RdBu')
    axes[0].scatter(X[:, 0], X[:, 1], c=y, cmap='RdBu', s=10, edgecolors='none')
    axes[0].set_title(title)
    axes[1].plot(losses)
    axes[1].set_xlabel("Epoch"); axes[1].set_ylabel("Loss BCE")
    axes[1].set_title("Courbe de loss spirale")
    plt.savefig(filename, dpi=100, bbox_inches='tight')
    plt.close(fig)


# Note lr : en full-batch gradient descent sans momentum ni Adam, lr=0.01 est
# beaucoup trop faible pour ce réseau 2-64-64-1 (plafonne vers 70% en 2000 epochs).
# lr=0.5 reproduit la trajectoire attendue (~70% ep.500, ~85% ep.1000, >90% ep.1500).
print("=== Scénario normal : réseau 2-64-64-1, noise=0.15 ===")
X, y = generate_spiral(n_points=400, noise=0.15)
W1, b1, W2, b2, W3, b3, losses, y_pred = train_spiral(X, y, hidden1=64, hidden2=64)
acc_normal = np.mean((y_pred > 0.5) == y)
print(f"\nLoss finale : {losses[-1]:.4f}")
print(f"Accuracy finale : {acc_normal:.2%}")
plot_boundary(X, y, W1, b1, W2, b2, W3, b3, losses, OUTPUT_DIR / "phase4_spirale.png",
              "Frontière de décision (2-64-64-1)")
print(f"Plot sauvegardé : {OUTPUT_DIR / 'phase4_spirale.png'}")

# Cas limite : architecture 2-2-1 (underfitting délibéré)
print("\n=== Cas limite : réseau 2-2-1 (underfitting délibéré) ===")
W1s, b1s, W2s, b2s, W3s, b3s, losses_small, y_pred_small = train_spiral(
    X, y, hidden1=2, hidden2=2, lr=0.5, n_epochs=2000, verbose=False)
acc_small = np.mean((y_pred_small > 0.5) == y)
print(f"Loss finale (2-2-1)   : {losses_small[-1]:.4f}   | Accuracy : {acc_small:.2%}")
print(f"Loss finale (2-64-64-1): {losses[-1]:.4f}   | Accuracy : {acc_normal:.2%}")
plot_boundary(X, y, W1s, b1s, W2s, b2s, W3s, b3s, losses_small, OUTPUT_DIR / "phase4_spirale_underfit.png",
              "Frontière de décision (2-2-1, underfitting)")
print(f"Plot sauvegardé : {OUTPUT_DIR / 'phase4_spirale_underfit.png'} (frontière nettement moins fine)")

# Scénario adversarial : noise=0.5 (fort bruit)
print("\n=== Scénario adversarial : noise=0.5 ===")
X_noisy, y_noisy = generate_spiral(n_points=400, noise=0.5)
_, _, _, _, _, _, losses_noisy, y_pred_noisy = train_spiral(X_noisy, y_noisy, hidden1=64, hidden2=64, verbose=False)
acc_noisy = np.mean((y_pred_noisy > 0.5) == y_noisy)
print(f"Accuracy (noise=0.15) : {acc_normal:.2%}")
print(f"Accuracy (noise=0.5)  : {acc_noisy:.2%}")
print(
    "Avec noise=0.5, les deux spirales s'entremêlent nettement plus. Le réseau "
    "2-64-64-1 a assez de capacité pour quasiment mémoriser ce nuage de points "
    "(accuracy encore très haute, mesurée en train — pas en test), mais la frontière "
    "tracée devient beaucoup plus irrégulière et dentelée : c'est le signe qu'il "
    "épouse le bruit plutôt qu'une vraie structure, ce qui généraliserait mal sur "
    "de nouveaux points (overfitting)."
)
