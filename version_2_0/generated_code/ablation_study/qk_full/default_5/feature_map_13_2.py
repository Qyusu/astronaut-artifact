import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
from typing import List, Optional, Sequence
import pennylane as qml


class RISSTDEBLv3FeatureMap(BaseFeatureMap):
    """RI‑SST‑DE‑BL v3 feature map.

    Rotation‑Invariant Scale‑Staggered Twirl Dual‑Echo with Variance‑Balanced Load and
    reproducible gamma protocol (train-only gamma supported via setters). Works for any qubit count.
    Defaults target strong performance on 10-qubit simulators.
    """

    def __init__(
        self,
        n_qubits: int,
        L: int = 20,
        banks: int = 2,
        k: int = 6,
        gamma_min: float = 1e-3,
        theta_y: float = 0.4 * np.pi,
        theta_z: float = 0.4 * np.pi,
        theta_e: float = 0.25 * np.pi,
        theta_par: float = 0.2 * np.pi,
        use_parity: bool = True,
        rho_triplet: int = 1,
    ) -> None:
        """Initialize the feature map.

        Args:
            n_qubits (int): number of qubits.
            L (int, optional): number of encoding layers. Defaults to 20.
            banks (int, optional): number of Z-encoding banks per layer. Defaults to 2.
            k (int, optional): sparsity for circulant Y-embedding. Defaults to 6.
            gamma_min (float, optional): minimal participation floor. Defaults to 1e-3.
            theta_y (float, optional): Y-encoding scale. Defaults to 0.4π.
            theta_z (float, optional): Z-encoding bank scale. Defaults to 0.4π.
            theta_e (float, optional): echo single-qubit rotation scale. Defaults to 0.25π.
            theta_par (float, optional): parity gadget scale. Defaults to 0.2π.
            use_parity (bool, optional): include ZZZ parity gadgets on odd layers. Defaults to True.
            rho_triplet (int, optional): triplet anchor rotation step. Defaults to 1.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # constants
        self.d: int = 80

        # hyperparameters
        self.n_qubits: int = int(n_qubits)
        self.L: int = int(max(1, L))
        self.banks: int = int(max(1, banks))
        self.k: int = int(max(1, k))
        self.gamma_min: float = float(max(0.0, gamma_min))
        self.theta_y: float = float(theta_y)
        self.theta_z: float = float(theta_z)
        self.theta_e: float = float(theta_e)
        self.theta_par: float = float(theta_par)
        self.use_parity: bool = bool(use_parity)
        self.rho_triplet: int = int(max(1, rho_triplet))

        # layer scaling schedule m_l, capped at 1.5
        self.m_l: np.ndarray = np.array([min(1.5, 1.0 + 0.03 * l) for l in range(self.L)], dtype=float)

        # balanced base stride for mapping features to wires
        self.t: int = self.d // self.n_qubits
        self.r: int = self.d - self.n_qubits * self.t

        # precompute sparse circulant base vector for Y-embedding (deterministic low-correlation pattern)
        self._vy_pos, self._vy_sign = self._make_sparse_base(self.d, self.k)

        # default gamma map (train-only set via setters). Shape (L, banks, n_qubits)
        self.gamma_map: np.ndarray = np.ones((self.L, self.banks, self.n_qubits), dtype=float)
        if self.gamma_min > 0.0:
            self.gamma_map = np.maximum(self.gamma_map, self.gamma_min)

        # bank offsets spread across d (variance-balanced load across banks)
        self.bank_offsets: List[int] = [((s + 1) * self.d) // (self.banks + 1) for s in range(self.banks)]

        # Z-bank per-slot support size (features per slot)
        self.kz_per_slot: int = 2

    # ---------------------------- public gamma API ----------------------------
    def set_gamma_map(self, gamma_map: np.ndarray) -> None:
        """Set the per-slot gamma map (training-only protocol). Expects shape (L, banks, n_qubits)."""
        gm = np.asarray(gamma_map, dtype=float)
        if gm.shape != (self.L, self.banks, self.n_qubits):
            raise ValueError(
                f"gamma_map shape must be (L, banks, n_qubits)=({self.L},{self.banks},{self.n_qubits}), got {gm.shape}"
            )
        self.gamma_map = np.maximum(gm, self.gamma_min)

    def set_gamma_from_variances(
        self,
        var_per_feature: np.ndarray,
        tau_target: float = 1.0,
        eps: float = 1e-12,
    ) -> None:
        """Compute and set gamma_map from robust per-feature variances (train split only).

        Args:
            var_per_feature (np.ndarray): shape (80,) variances σ_j^2.
            tau_target (float): target variance after scaling. Defaults to 1.0.
            eps (float): numerical epsilon. Defaults to 1e-12.
        """
        v = np.asarray(var_per_feature, dtype=float).reshape(-1)
        if v.shape[0] != self.d:
            raise ValueError(f"Expected variance vector of length {self.d}, got {v.shape[0]}")
        gm = np.zeros((self.L, self.banks, self.n_qubits), dtype=float)
        for l in range(self.L):
            for s in range(self.banks):
                for q in range(self.n_qubits):
                    idxs = self._slot_indices(l=l, s=s, q=q)
                    sum_var = float(np.sum(v[idxs]))
                    g = np.sqrt(tau_target / (sum_var + eps)) if sum_var > 0.0 else 0.0
                    gm[l, s, q] = max(self.gamma_min, g)
        self.gamma_map = gm

    # ---------------------------- helpers ----------------------------
    def _make_sparse_base(self, d: int, k: int) -> (np.ndarray, np.ndarray):
        pos = np.array(np.floor(np.linspace(0, d - 1, k, endpoint=True)), dtype=int)
        pos = np.unique(pos)
        while len(pos) < k:
            c = (pos[-1] + (d // k + 1)) % d
            if c in pos:
                c = (c + 1) % d
            pos = np.append(pos, c)
        pos = pos[:k]
        sign = np.array([1 if (j % 2 == 0) else -1 for j in range(k)], dtype=int)
        return pos, sign

    def _y_embed(self, x: np.ndarray) -> np.ndarray:
        y = np.zeros(self.n_qubits, dtype=float)
        # circulant shifts by wire index
        for q in range(self.n_qubits):
            shift = q % self.d
            acc = 0.0
            for p, sgn in zip(self._vy_pos, self._vy_sign):
                idx = (p + shift) % self.d
                acc += sgn * (x[idx] - 0.5)
            y[q] = acc / float(self.k)
        return y

    def _slot_indices(self, l: int, s: int, q: int) -> List[int]:
        # Balanced replication: base block per wire, then bank offset, then small stride for multi-feature slot
        base = q * self.t + (1 if ((q + l) % self.n_qubits) < self.r else 0)
        start = (base + self.bank_offsets[s] + l) % self.d
        step = max(1, self.d // (self.banks * self.kz_per_slot))
        return [int((start + u * step) % self.d) for u in range(self.kz_per_slot)]

    def _cz_ring(self, hop: int) -> None:
        n = self.n_qubits
        if n < 2:
            return
        for i in range(n):
            j = (i + hop) % n
            if i < j:  # avoid duplicate pair in the ring
                qml.CZ(wires=[i, j])

    # ---------------------------- circuit ----------------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        x = np.asarray(x, dtype=float).reshape(-1)
        if x.shape[0] != self.d:
            raise ValueError(f"Expected input dimension {self.d}, got {x.shape[0]}")

        y_lin = self._y_embed(x)

        for l in range(self.L):
            m = self.m_l[l]

            # Bank 0 with staggered twirl around RZ
            s = 0
            for q in range(self.n_qubits):
                idxs = self._slot_indices(l=l, s=s, q=q)
                val = float(np.mean(x[idxs] - 0.5))
                phi = m * self.theta_z * self.gamma_map[l, s, q] * val
                if ((q + l + s) % 2) == 0:
                    qml.Hadamard(wires=q)
                    qml.RZ(phi=phi, wires=q)
                    qml.Hadamard(wires=q)
                else:
                    qml.RZ(phi=phi, wires=q)

            # Entangler E1 (nearest-neighbor ring)
            self._cz_ring(hop=1)

            # Echo block A: RX
            for q in range(self.n_qubits):
                qml.RX(phi=m * self.theta_e * y_lin[q], wires=q)

            # Entangler E2 (hop recomputed by active gamma)
            mean_gamma = np.mean(self.gamma_map[l], axis=0)
            n_active = int(np.sum(mean_gamma > self.gamma_min)) if self.gamma_min > 0.0 else self.n_qubits
            hop2 = max(1, int(round(max(1, n_active) / 3)))
            self._cz_ring(hop=hop2)

            # Bank 1 with staggered twirl around RZ
            s = 1 % self.banks
            for q in range(self.n_qubits):
                idxs = self._slot_indices(l=l, s=s, q=q)
                val = float(np.mean(x[idxs] - 0.5))
                phi = m * self.theta_z * self.gamma_map[l, s, q] * val
                if ((q + l + s) % 2) == 0:
                    qml.Hadamard(wires=q)
                    qml.RZ(phi=phi, wires=q)
                    qml.Hadamard(wires=q)
                else:
                    qml.RZ(phi=phi, wires=q)

            # Echo block B: RY and ring entangler again for symmetry
            for q in range(self.n_qubits):
                qml.RY(phi=m * self.theta_y * y_lin[q], wires=q)
            self._cz_ring(hop=hop2)

            # Optional parity gadgets on odd layers (disjoint triplets with rotating anchor)
            if self.use_parity and (self.n_qubits >= 3) and (l % 2 == 1):
                m_trip = self.n_qubits // 3
                anchor = (l * self.rho_triplet) % self.n_qubits
                for j in range(m_trip):
                    a = (anchor + 3 * j) % self.n_qubits
                    b = (a + 1) % self.n_qubits
                    c = (a + 2) % self.n_qubits
                    # form a small linear angle from corresponding slot means (bank 0 indices)
                    idxa = self._slot_indices(l=l, s=0, q=a)
                    idxb = self._slot_indices(l=l, s=0, q=b)
                    idxc = self._slot_indices(l=l, s=0, q=c)
                    ang = m * self.theta_par * (
                        float(np.mean(x[idxa] - 0.5))
                        + float(np.mean(x[idxb] - 0.5))
                        + float(np.mean(x[idxc] - 0.5))
                    ) / 3.0
                    qml.PauliRot(theta=ang, pauli_word="ZZZ", wires=[a, b, c])
