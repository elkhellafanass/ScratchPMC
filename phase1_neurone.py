import numpy as np

X = np.array([
    [0.2, 0.1],
    [0.8, 0.9],
    [0.3, 0.7],
    [0.9, 0.2],
])
y = np.array([0, 1, 1, 0])


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def forward(X, w, b):
    z = np.dot(X, w) + b
    return sigmoid(z)


def compute_loss(y_true, y_pred):
    y_pred = np.clip(y_pred, 1e-7, 1 - 1e-7)
    return -np.mean(y_true * np.log(y_pred) + (1 - y_true) * np.log(1 - y_pred))


# Poids fixés — pas encore d'entraînement dans cette phase
w = np.array([0.5, -0.3])
b = 0.1

y_pred = forward(X, w, b)
loss = compute_loss(y, y_pred)

print("=== Scénario normal ===")
print(f"Prédictions : {y_pred.round(3)}")
print(f"Étiquettes  : {y}")
print(f"Loss BCE    : {loss:.4f}")

# Cas limite : toutes les entrées à zéro. Le biais seul pilote la sortie.
print("\n=== Cas limite : X = zeros ===")
X_zeros = np.zeros((4, 2))
y_pred_zeros = forward(X_zeros, w, b)
loss_zeros = compute_loss(y, y_pred_zeros)
print(f"Prédictions : {y_pred_zeros.round(3)} (attendu : sigmoid(b)={sigmoid(b):.4f} partout)")
print(f"Loss BCE    : {loss_zeros:.4f}")

# Scénario adversarial : poids à 0. Le réseau ne peut rien prédire, sortie = 0.5 partout.
print("\n=== Scénario adversarial : w = zeros, b = 0 ===")
w_zero = np.zeros(2)
b_zero = 0.0
y_pred_adversarial = forward(X, w_zero, b_zero)
loss_adversarial = compute_loss(y, y_pred_adversarial)
print(f"Prédictions : {y_pred_adversarial.round(3)} (attendu : 0.5 partout)")
print(f"Loss BCE    : {loss_adversarial:.4f} (attendu : -log(0.5) ≈ 0.6931)")
