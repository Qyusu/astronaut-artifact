import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import Dict, List, Optional, Sequence, Tuple


class IPR_EP_BiC_DS_ZZFeatureMap(BaseFeatureMap):
    """Interleaved Per‑Row Exact Projection with Bi‑Conjugated Two‑Local and
    Distance×Sparsity‑Stratified ZZ (device‑agnostic, logical‑80 input).

    - Input features: x in [0,1]^80, centered to x' = x - 0.5.
    - Layers: L0 = ceil(80 / n_qubits), total L = 2*L0.
    - Single‑qubit encoders per layer: RZ and RY with linear forms r^Z, r^Y (k‑sparse ±1),
      coefficients alpha from Box∩L2 projection.
    - Two‑local ZZ gates per layer from a maximal ring matching at distance d, with sparse
      support vectors h (k in k_supports). Bi‑conjugation: RX(chi)⊗RX(chi), fixed ZZ pre‑phase,
      data‑dependent ZZ, then RX(−chi)⊗RX(−chi).

    Defaults are tuned for n_qubits=10 but work for any n.
    """

    def __init__(
        self,
        n_qubits: int,
        distances: Sequence[int] = (1, 2, 3, 5),
        k_supports: Sequence[int] = (2, 8, 20),
        k_rz: int = 5,
        k_ry: int = 7,
        theta_max: float = 0.6,
        delta: float = 1e-3,
        gamma_schedule: Optional[Sequence[float]] = None,
        chi_dict: Optional[Dict[int, float]] = None,
        phi_dict: Optional[Dict[int, float]] = None,
        R_alpha: Optional[float] = None,
        R_beta: Optional[float] = None,
        seed: int = 42,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = int(n_qubits)
        self.L0: int = int(np.ceil(80 / max(1, self.n_qubits)))
        self.L: int = 2 * self.L0
        self.distances: Tuple[int, ...] = tuple(int(d) for d in distances) if len(distances) > 0 else (1,)
        self.k_supports: Tuple[int, ...] = tuple(int(k) for k in k_supports) if len(k_supports) > 0 else (2,)
        self.k_rz: int = int(max(1, k_rz))
        self.k_ry: int = int(max(1, k_ry))
        self.theta_max: float = float(theta_max)
        self.delta: float = float(delta)
        self.c_cap: float = 1.0 / (2.0 * np.sqrt(2.0) * np.sqrt(-np.log(self.delta / 2.0)))
        self.R_alpha: float = float(R_alpha) if R_alpha is not None else np.inf
        self.R_beta: float = float(R_beta) if R_beta is not None else np.inf
        self.seed: int = int(seed)

        # default chi and phi per distance (bi‑conjugation and pre‑phase)
        if chi_dict is None:
            chi_dict = {1: np.pi / 5, 2: np.pi / 6, 3: np.pi / 8, 5: np.pi / 10}
        if phi_dict is None:
            phi_dict = {1: 0.34, 2: 0.28, 3: 0.24, 5: 0.20}
        self.chi: Dict[int, float] = {int(d): float(chi_dict.get(int(d), chi_dict[min(chi_dict.keys(), key=lambda k: abs(k - d))])) for d in self.distances}
        self.phi: Dict[int, float] = {int(d): float(phi_dict.get(int(d), phi_dict[min(phi_dict.keys(), key=lambda k: abs(k - d))])) for d in self.distances}

        # RX mixer schedule per layer (smooth cosine window)
        if gamma_schedule is None:
            gam = []
            for l in range(self.L):
                gam.append(0.33 * (0.5 * (1.0 + np.cos(np.pi * l / max(1, self.L - 1)))) + 0.05)
            gamma_schedule = gam
        self.gamma: np.ndarray = np.asarray(gamma_schedule, dtype=float).reshape(self.L)

        # RNG
        self._rng = np.random.default_rng(self.seed)

        # Precompute per‑layer single‑qubit encoders and coefficients
        self.r_z: np.ndarray
        self.r_y: np.ndarray
        self.alpha_z: np.ndarray
        self.alpha_y: np.ndarray
        self._build_single_qubit_bank()

        # Precompute two‑local edge sets and coefficients
        self.edges: List[List[Tuple[int, int]]]
        self.edge_meta: List[List[Dict[str, object]]]
        self._build_two_local_bank()

    # ------------------------ helpers ------------------------
    def _project_box_l2(self, a_hat: np.ndarray, R: float) -> np.ndarray:
        """Exact projection to {a: 0<=a<=a_hat, ||a||_2<=R} minimizing ||a - a_hat||_2.
        Here the solution is radial scaling of a_hat when ||a_hat||>R.
        """
        if not np.isfinite(R) or R <= 0.0:
            return np.zeros_like(a_hat)
        nrm = float(np.linalg.norm(a_hat))
        if nrm <= R:
            return a_hat
        if nrm == 0.0:
            return a_hat
        return (R / nrm) * a_hat

    def _sparse_pm(self, m: int, k: int, key: Tuple[int, ...]) -> np.ndarray:
        """Deterministic k‑sparse ±1 vector in R^m given a tuple key."""
        rng = np.random.default_rng(hash(key) % (2**63 - 1))
        k_eff = max(1, min(k, m))
        idx = rng.choice(m, size=k_eff, replace=False)
        signs = rng.choice([-1.0, 1.0], size=k_eff)
        v = np.zeros(m, dtype=float)
        v[idx] = signs
        return v

    def _build_single_qubit_bank(self) -> None:
        n = self.n_qubits
        L = self.L
        m = 80
        self.r_z = np.zeros((L, n, m), dtype=float)
        self.r_y = np.zeros((L, n, m), dtype=float)
        a_hat_z = np.zeros((L, n), dtype=float)
        a_hat_y = np.zeros((L, n), dtype=float)

        for l in range(L):
            for q in range(n):
                rz = self._sparse_pm(m, self.k_rz, key=(l, q, 0, self.seed))
                ry = self._sparse_pm(m, self.k_ry, key=(l, q, 1, self.seed))
                self.r_z[l, q, :] = rz
                self.r_y[l, q, :] = ry
                l1z = float(np.sum(np.abs(rz)))
                l1y = float(np.sum(np.abs(ry)))
                a_hat_z[l, q] = min(self.theta_max / (np.pi * max(1.0, l1z)), self.c_cap)
                a_hat_y[l, q] = min(self.theta_max / (np.pi * max(1.0, l1y)), self.c_cap)

        # per‑layer Box∩L2 projection (keeps as is unless R_alpha finite and small)
        self.alpha_z = np.zeros_like(a_hat_z)
        self.alpha_y = np.zeros_like(a_hat_y)
        for l in range(L):
            self.alpha_z[l, :] = self._project_box_l2(a_hat_z[l, :], self.R_alpha)
            self.alpha_y[l, :] = self._project_box_l2(a_hat_y[l, :], self.R_alpha)

    def _maximal_ring_matching(self, n: int, d: int) -> List[Tuple[int, int]]:
        used = [False] * n
        pairs: List[Tuple[int, int]] = []
        for i in range(n):
            if used[i]:
                continue
            j = (i + d) % n
            if j == i or used[j]:
                continue
            pairs.append((i, j))
            used[i] = True
            used[j] = True
        return pairs

    def _build_two_local_bank(self) -> None:
        n = self.n_qubits
        L = self.L
        m = 80
        self.edges = []
        self.edge_meta = []

        for l in range(L):
            d = self.distances[l % len(self.distances)]
            pairs = self._maximal_ring_matching(n, d) if n >= 2 else []
            meta_l: List[Dict[str, object]] = []
            beta_hat_list: List[float] = []
            for t, (i, j) in enumerate(pairs):
                k = self.k_supports[(l + t) % len(self.k_supports)]
                h = self._sparse_pm(m, k, key=(l, i, j, k, self.seed))
                beta_hat = min(self.theta_max / (np.pi * np.sqrt(max(1, k))), self.c_cap)
                meta_l.append({
                    "pair": (i, j),
                    "d": int(d),
                    "k": int(k),
                    "h": h,
                    "beta_hat": float(beta_hat),
                })
                beta_hat_list.append(beta_hat)
            # layer projection for betas
            if len(beta_hat_list) > 0:
                beta_tilde = self._project_box_l2(np.asarray(beta_hat_list, dtype=float), self.R_beta)
            else:
                beta_tilde = np.asarray([], dtype=float)
            for idx in range(len(meta_l)):
                meta_l[idx]["beta"] = float(beta_tilde[idx])
                dcur = int(meta_l[idx]["d"])  # type: ignore[index]
                meta_l[idx]["chi"] = float(self.chi.get(dcur, self.chi[min(self.chi.keys(), key=lambda k: abs(k - dcur))]))
                meta_l[idx]["phi"] = float(self.phi.get(dcur, self.phi[min(self.phi.keys(), key=lambda k: abs(k - dcur))]))

            self.edges.append(pairs)
            self.edge_meta.append(meta_l)

    # ------------------------ circuit ------------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map. Input is PCA‑80 sample.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        x = np.asarray(x, dtype=float).reshape(-1)
        assert x.shape[0] == 80, "Input x must have shape (80,)"
        x_c = x - 0.5

        # initial Hadamards
        for w in range(self.n_qubits):
            qml.Hadamard(wires=w)

        for l in range(self.L):
            # two‑local block with bi‑conjugation
            for e in self.edge_meta[l]:
                i, j = e["pair"]  # type: ignore[index]
                chi = float(e["chi"])  # type: ignore[index]
                phi = float(e["phi"])  # type: ignore[index]
                beta = float(e["beta"])  # type: ignore[index]
                h = e["h"]  # type: ignore[index]

                qml.RX(phi=chi, wires=i)
                qml.RX(phi=chi, wires=j)
                # fixed ZZ pre‑phase: IsingZZ(2*phi) = exp(−i phi Z⊗Z)
                qml.IsingZZ(2.0 * phi, wires=[i, j])
                # data‑dependent ZZ: vartheta = 2π β h^T x', IsingZZ(2*vartheta)
                vartheta = 2.0 * np.pi * beta * float(np.dot(h, x_c))
                qml.IsingZZ(2.0 * vartheta, wires=[i, j])
                qml.RX(phi=-chi, wires=i)
                qml.RX(phi=-chi, wires=j)

            # single‑qubit encoders and RX mixer
            dot_z = self.r_z[l, :, :].dot(x_c)
            dot_y = self.r_y[l, :, :].dot(x_c)
            theta_z = 2.0 * np.pi * self.alpha_z[l, :] * dot_z
            theta_y = 2.0 * np.pi * self.alpha_y[l, :] * dot_y

            for q in range(self.n_qubits):
                qml.RZ(phi=float(theta_z[q]), wires=q)
                qml.RY(phi=float(theta_y[q]), wires=q)
                qml.RX(phi=float(self.gamma[l]), wires=q)

        # final Hadamards
        for w in range(self.n_qubits):
            qml.Hadamard(wires=w)
