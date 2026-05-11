import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
from typing import Optional, Tuple, List
import pennylane as qml


class MiXEchoStrideLockDS995RMKFeatureMap(BaseFeatureMap):
    """MiXEcho‑StrideLock‑DS99.5‑RMK feature map.

    Mixed CZ/CNOT echo shells with stride-locked masked linear projections.
    Deterministic, number-of-qubits agnostic; projections defined in 80-D PCA space.

    Args:
        n_qubits (int): number of qubits
        depth (int, optional): number of alternating echo layers. Defaults to 3.
        angle_scale (float, optional): global multiplier for all encoding angles. Defaults to 1.0.
        layer_decay (float, optional): per-layer multiplicative decay for angles. Defaults to 0.96.
        use_shap (bool, optional): if True, apply gentle SHAP weights to coordinates. Defaults to False.
        shap_weights (Optional[np.ndarray], optional): Array of shape (80,) with nonnegative SHAP weights.
            If provided, clipped with a floor and normalized to mean 1. Defaults to None.
    """

    # fixed feature-space dimension after PCA
    FEATURE_DIM: int = 80

    # caps and default per-gate-class strengths (multipliers of pi)
    THETA_CAP_GLOBAL: float = 0.95 * np.pi
    PRE_COEFF_PI: float = 0.48
    POST_COEFF_PI: float = 0.44
    A_COEFF_PI: float = 0.42
    B_COEFF_PI: float = 0.40

    # mask bank size (power of two for Hadamard)
    MASK_BANK_SIZE: int = 128

    def __init__(
        self,
        n_qubits: int,
        depth: int = 3,
        angle_scale: float = 1.0,
        layer_decay: float = 0.96,
        use_shap: bool = False,
        shap_weights: Optional[np.ndarray] = None,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.depth: int = int(depth)
        self.angle_scale: float = float(angle_scale)
        self.layer_decay: float = float(layer_decay)
        self.use_shap: bool = bool(use_shap)

        # coordinate scaling S' = diag(s_j * w_j); we keep s_j = 1 (offline), optional w_j from SHAP
        self.coord_weights: np.ndarray = np.ones(self.FEATURE_DIM, dtype=float)
        if self.use_shap and shap_weights is not None:
            w = np.array(shap_weights, dtype=float).reshape(-1)
            if w.size == self.FEATURE_DIM:
                # gentle normalization with lower bound
                eps_w = 0.2
                w = np.maximum(w, eps_w)
                w = w / np.mean(w)
                self.coord_weights = self.coord_weights * w

        # deterministic projection rows R in R^{80}: stride-locked finite-difference templates
        self.R: np.ndarray = self._build_projection_rows(self.FEATURE_DIM)
        # L1 norms used to stabilize angle magnitudes across rows (acts like s_{r,g})
        self.R_abs_sums: np.ndarray = np.sum(np.abs(self.R), axis=1)

        # Hadamard-sparse mask bank (RM/Kerdock surrogate), cropped to 80 dims
        self.M: np.ndarray = self._build_mask_bank(self.MASK_BANK_SIZE, self.FEATURE_DIM)

        # layer-wise index mapping coefficients (a_l, b_l) with a_l coprime to 80
        self.a_layers, self.b_layers = self._layer_index_params(self.depth, self.FEATURE_DIM)

        # mask index schedules per gate class (a_g, b_g, c_g), co-prime to MASK_BANK_SIZE
        self.mask_idx_params = {
            "pre": (3, 5, 17),
            "post": (7, 11, 23),
            "A": (9, 13, 31),
            "B": (15, 21, 47),
        }

        # per-gate class coefficients (in radians)
        self.c_pre: float = self.angle_scale * self.PRE_COEFF_PI * np.pi
        self.c_post: float = self.angle_scale * self.POST_COEFF_PI * np.pi
        self.c_A: float = self.angle_scale * self.A_COEFF_PI * np.pi
        self.c_B: float = self.angle_scale * self.B_COEFF_PI * np.pi

    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        # prepare 80-D feature vector and apply fixed linear scaling
        x_vec = np.zeros(self.FEATURE_DIM, dtype=float)
        x_flat = np.asarray(x, dtype=float).reshape(-1)
        L_in = min(x_flat.size, self.FEATURE_DIM)
        x_vec[:L_in] = x_flat[:L_in]
        x_scaled = x_vec * self.coord_weights

        # build layers
        for l in range(self.depth):
            layer_factor = self.layer_decay ** l

            # pre single-qubit embeddings: alternate axes by (l+q) parity to break commuting pockets
            for q in range(self.n_qubits):
                th = self._theta(x_scaled=x_scaled, l=l, q=q, gate_class="pre") * layer_factor
                if (l + q) % 2 == 0:
                    qml.RY(phi=th, wires=q)
                else:
                    qml.RX(phi=th, wires=q)

            # Echo-A: CZ-based echo shell on staggered pairs
            start_A = l % 2
            for q in range(start_A, self.n_qubits - 1, 2):
                t = q + 1
                thA = self._theta(x_scaled=x_scaled, l=l, q=q, gate_class="A") * layer_factor
                # RX echoes around CZ to avoid diagonal commutation
                qml.RX(phi=thA, wires=q)
                qml.RX(phi=-thA, wires=t)
                qml.CZ(wires=[q, t])
                qml.RX(phi=-thA, wires=q)
                qml.RX(phi=thA, wires=t)
                qml.CZ(wires=[q, t])

            # Echo-B: shifted CNOT ladder with target-axis encoding
            shift_B = (l + 1) % 2
            for q in range(shift_B, self.n_qubits - 1, 2):
                t = q + 1
                thB = self._theta(x_scaled=x_scaled, l=l, q=q, gate_class="B") * layer_factor
                qml.RY(phi=thB, wires=t)
                qml.CNOT(wires=[q, t])
                qml.RY(phi=-thB, wires=t)

            # post single-qubit embeddings: mix axes
            for q in range(self.n_qubits):
                th = self._theta(x_scaled=x_scaled, l=l, q=q, gate_class="post") * layer_factor
                if (l + q) % 2 == 0:
                    qml.RZ(phi=th, wires=q)
                else:
                    qml.RX(phi=th, wires=q)

    # -------------------------- helpers --------------------------
    def _theta(self, x_scaled: np.ndarray, l: int, q: int, gate_class: str) -> float:
        """Compute masked linear angle with per-gate-class scaling and global clamp."""
        # map to projection row index in 80-D frame
        k = (self.a_layers[l] * q + self.b_layers[l]) % self.FEATURE_DIM
        base_row = self.R[k]

        # select mask for gate class
        ag, bg, cg = self.mask_idx_params[gate_class]
        m_idx = (ag * l + bg * q + cg) % self.MASK_BANK_SIZE
        mask = self.M[m_idx]

        # masked row and normalized dot
        row = base_row * mask
        denom = max(self.R_abs_sums[k], 1e-8)
        val = float(np.dot(row, x_scaled)) / denom

        # per-gate coefficients
        if gate_class == "pre":
            coeff = self.c_pre
        elif gate_class == "post":
            coeff = self.c_post
        elif gate_class == "A":
            coeff = self.c_A
        else:
            coeff = self.c_B

        theta = np.clip(coeff * val, -self.THETA_CAP_GLOBAL, self.THETA_CAP_GLOBAL)
        return float(theta)

    @staticmethod
    def _build_projection_rows(d: int) -> np.ndarray:
        """Build 80 deterministic stride-locked finite-difference rows; each L2-normalized."""
        rows: List[np.ndarray] = []
        dilations = [1, 2, 4]
        for s in dilations:
            for c in range(0, d, s):
                # D family: first-order difference at stride s
                vD = np.zeros(d, dtype=float)
                vD[c % d] += 1.0
                vD[(c + s) % d] -= 1.0
                n = np.linalg.norm(vD)
                if n > 0:
                    rows.append(vD / n)
                if len(rows) >= d:
                    break

                # L family: second-order Laplacian at stride s
                vL = np.zeros(d, dtype=float)
                vL[(c - s) % d] += 1.0
                vL[c % d] += -2.0
                vL[(c + s) % d] += 1.0
                n = np.linalg.norm(vL)
                if n > 0:
                    rows.append(vL / n)
                if len(rows) >= d:
                    break

                # G family: width-5 symmetric stencil at stride s
                vG = np.zeros(d, dtype=float)
                idxs = [c - 2 * s, c - s, c, c + s, c + 2 * s]
                coeffs = [-1.0, 4.0, -6.0, 4.0, -1.0]
                for ii, cc in zip(idxs, coeffs):
                    vG[ii % d] += cc
                n = np.linalg.norm(vG)
                if n > 0:
                    rows.append(vG / n)
                if len(rows) >= d:
                    break
            if len(rows) >= d:
                break

        # If not enough rows, fill deterministically with cyclic shifts of a base difference
        base = np.zeros(d, dtype=float)
        base[0] = 1.0
        base[1 % d] = -1.0
        base = base / np.linalg.norm(base)
        while len(rows) < d:
            shift = len(rows)
            rows.append(np.roll(base, shift))

        R = np.stack(rows[:d], axis=0)
        return R.astype(float)

    @staticmethod
    def _hadamard(n: int) -> np.ndarray:
        """Generate Sylvester-type Hadamard matrix of size n (n power of 2)."""
        if n == 1:
            return np.array([[1.0]], dtype=float)
        H2 = MiXEchoStrideLockDS995RMKFeatureMap._hadamard(n // 2)
        top = np.concatenate([H2, H2], axis=1)
        bottom = np.concatenate([H2, -H2], axis=1)
        H = np.concatenate([top, bottom], axis=0)
        return H

    def _build_mask_bank(self, bank_size: int, d: int) -> np.ndarray:
        """Build a ±1 mask bank using Hadamard rows, cropped to d columns and L2-normalized to keep scale stable."""
        H = self._hadamard(bank_size)
        # take first d columns; normalize each row to unit L2 norm in d-dim subspace
        M = H[:, :d]
        norms = np.linalg.norm(M, axis=1, keepdims=True) + 1e-12
        M = M / norms
        # Convert to ±1-like with unit entries scaled to 1/sqrt(d) in effect
        return M.astype(float)

    @staticmethod
    def _coprimes_upto(n: int) -> List[int]:
        cps = []
        for k in range(1, n):
            if np.gcd(k, n) == 1:
                cps.append(k)
        return cps

    def _layer_index_params(self, depth: int, mod: int) -> Tuple[List[int], List[int]]:
        """Choose (a_l, b_l) with a_l coprime to mod for each layer l."""
        cop = self._coprimes_upto(mod)
        primes = [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47]
        a_list: List[int] = []
        b_list: List[int] = []
        for l in range(depth):
            a_list.append(cop[(2 * l + 1) % len(cop)])
            b_list.append((primes[(3 * l + 2) % len(primes)] * (l + 1)) % mod)
        return a_list, b_list
