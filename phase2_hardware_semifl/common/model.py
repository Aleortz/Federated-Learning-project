"""
Modelos lineales en numpy (sin dependencias de ML), iguales en orquestador, master y peers.

- LogisticModel: regresion logistica binaria (el modelo de la phase 1). W (d,), b escalar.
- SoftmaxModel:  regresion softmax multiclase (Diabetes 012 con 3 clases, AG News con 4).
                 W (d, C), b (C,).
- crear_modelo(n_features, n_classes): logistica si C = 2, softmax si C > 2.

FedProx: entrenar(..., mu, W_ref, b_ref) suma mu * (w - w_ref) al gradiente, es decir minimiza
F_k(w) + (mu/2)||w - w_ref||^2 (Li et al., 2020). Con mu = 0 es exactamente el SGD de FedAvg.

Solo W y b viajan por la red. Con hash_dim = 1024 y 4 clases (AG News) son ~4 100 floats,
~22 KB en float32/base64 (common/transporte.py), dentro del limite del canal.
"""
import numpy as np

from common import metrics


def sigmoide(z):
    return 0.5 * (1.0 + np.tanh(0.5 * z))        # estable para |z| grande


def softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def como_b(b):
    """Normaliza el sesgo recibido: escalar (float) en el modelo binario, vector en el multiclase."""
    arr = np.asarray(b, dtype=np.float64)
    return float(arr.reshape(-1)[0]) if arr.size == 1 else arr.reshape(-1).copy()


def crear_modelo(n_features, n_classes=2, W=None, b=None):
    if n_classes <= 2:
        return LogisticModel(n_features, W, 0.0 if b is None else b)
    return SoftmaxModel(n_features, n_classes, W, b)


class LogisticModel:
    n_classes = 2

    def __init__(self, n_features, W=None, b=0.0):
        self.n_features = n_features
        self.W = np.zeros(n_features) if W is None else np.asarray(W, dtype=np.float64).copy()
        self.b = float(b)

    # ---- parametros ----
    def get_params(self):
        return {"W": self.W.copy(), "b": self.b}

    def set_params(self, W, b):
        W = np.asarray(W, dtype=np.float64)
        if W.shape != (self.n_features,):
            raise ValueError(f"W tiene forma {W.shape}, se esperaba ({self.n_features},)")
        b = como_b(b)
        if not (np.all(np.isfinite(W)) and np.isfinite(b)):
            raise ValueError("parametros no finitos")
        self.W, self.b = W.copy(), float(b)

    # ---- inferencia ----
    def proba(self, X):
        return sigmoide(X @ self.W + self.b)

    def predict(self, X):
        return (self.proba(X) >= 0.5).astype(np.int64)

    def loss(self, X, y, l2=0.0):
        p = np.clip(self.proba(X), 1e-12, 1 - 1e-12)
        ce = -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))
        return float(ce + 0.5 * l2 * np.dot(self.W, self.W))

    def evaluar(self, X, y, l2=0.0):
        p = self.proba(X)
        m = metrics.clasificacion(y, (p >= 0.5).astype(np.int64))
        m["auc_macro"] = metrics.auc_macro(y, p)
        m["loss"] = self.loss(X, y, l2)
        return m

    # ---- entrenamiento local ----
    def entrenar(self, X, y, epochs, batch_size, lr, l2=0.0, seed=0, mu=0.0, W_ref=None, b_ref=None):
        """SGD con minibatch sobre el modelo actual (+ termino proximal si mu > 0). Devuelve la perdida media."""
        if len(y) == 0:
            raise ValueError("no hay muestras locales para entrenar")
        if mu > 0:
            W_ref = self.W.copy() if W_ref is None else np.asarray(W_ref, dtype=np.float64)
            b_ref = self.b if b_ref is None else como_b(b_ref)
        rng = np.random.default_rng(seed)
        total, vistas = 0.0, 0
        for _ in range(epochs):
            orden = rng.permutation(len(y))
            for ini in range(0, len(y), batch_size):
                idx = orden[ini:ini + batch_size]
                xb, yb = X[idx], y[idx]
                p = sigmoide(xb @ self.W + self.b)
                err = p - yb
                gW = xb.T @ err / len(idx) + l2 * self.W
                gb = float(err.mean())
                if mu > 0:                                     # FedProx
                    gW = gW + mu * (self.W - W_ref)
                    gb += mu * (self.b - b_ref)
                self.W -= lr * gW
                self.b -= lr * gb
                pc = np.clip(p, 1e-12, 1 - 1e-12)
                total += float(-(yb * np.log(pc) + (1 - yb) * np.log(1 - pc)).sum())
                vistas += len(idx)
        return total / vistas


class SoftmaxModel:
    def __init__(self, n_features, n_classes, W=None, b=None):
        if n_classes < 2:
            raise ValueError("n_classes debe ser >= 2")
        self.n_features, self.n_classes = n_features, n_classes
        self.W = np.zeros((n_features, n_classes)) if W is None else np.asarray(W, dtype=np.float64).copy()
        self.b = np.zeros(n_classes) if b is None else np.asarray(b, dtype=np.float64).reshape(-1).copy()

    def get_params(self):
        return {"W": self.W.copy(), "b": self.b.copy()}

    def set_params(self, W, b):
        W = np.asarray(W, dtype=np.float64)
        b = np.asarray(b, dtype=np.float64).reshape(-1)
        if W.shape != (self.n_features, self.n_classes) or b.shape != (self.n_classes,):
            raise ValueError(f"W/b tienen forma {W.shape}/{b.shape}, se esperaba "
                             f"({self.n_features}, {self.n_classes})/({self.n_classes},)")
        if not (np.all(np.isfinite(W)) and np.all(np.isfinite(b))):
            raise ValueError("parametros no finitos")
        self.W, self.b = W.copy(), b.copy()

    def proba(self, X):
        return softmax(X @ self.W + self.b)

    def predict(self, X):
        return np.argmax(X @ self.W + self.b, axis=1).astype(np.int64)

    def loss(self, X, y, l2=0.0):
        p = np.clip(self.proba(X), 1e-12, 1.0)
        ce = -np.mean(np.log(p[np.arange(len(y)), y]))
        return float(ce + 0.5 * l2 * np.sum(self.W * self.W))

    def evaluar(self, X, y, l2=0.0):
        p = self.proba(X)
        m = metrics.clasificacion(y, np.argmax(p, axis=1), self.n_classes)
        m["auc_macro"] = metrics.auc_macro(y, p, self.n_classes)
        m["loss"] = self.loss(X, y, l2)
        return m

    def entrenar(self, X, y, epochs, batch_size, lr, l2=0.0, seed=0, mu=0.0, W_ref=None, b_ref=None):
        if len(y) == 0:
            raise ValueError("no hay muestras locales para entrenar")
        if mu > 0:
            W_ref = self.W.copy() if W_ref is None else np.asarray(W_ref, dtype=np.float64)
            b_ref = self.b.copy() if b_ref is None else np.asarray(b_ref, dtype=np.float64).reshape(-1)
        rng = np.random.default_rng(seed)
        y = np.asarray(y, dtype=np.int64)
        total, vistas = 0.0, 0
        for _ in range(epochs):
            orden = rng.permutation(len(y))
            for ini in range(0, len(y), batch_size):
                idx = orden[ini:ini + batch_size]
                xb, yb = X[idx], y[idx]
                p = softmax(xb @ self.W + self.b)
                pc = np.clip(p[np.arange(len(idx)), yb], 1e-12, 1.0)
                err = p
                err[np.arange(len(idx)), yb] -= 1.0
                gW = xb.T @ err / len(idx) + l2 * self.W
                gb = err.mean(axis=0)
                if mu > 0:                                     # FedProx
                    gW = gW + mu * (self.W - W_ref)
                    gb = gb + mu * (self.b - b_ref)
                self.W -= lr * gW
                self.b -= lr * gb
                total += float(-np.log(pc).sum())
                vistas += len(idx)
        return total / vistas
