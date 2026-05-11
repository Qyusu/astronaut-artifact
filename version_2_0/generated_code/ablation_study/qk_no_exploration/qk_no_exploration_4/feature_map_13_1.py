import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import Dict, List, Optional, Sequence, Tuple


class CDA_PREP_EP_RxMC_DZFeatureMap(BaseFeatureMap):
    """CDA‑PR‑EP‑RxMC‑DZ Feature Map (Logical‑80 Fixed‑Layer, Device‑Agnostic Scheduler).

    This feature map encodes 80 PCA features (x in [0,1]^80) onto n physical qubits using
    fixed-depth reuploading with data-dependent ZZ entanglers and Rx pre-/post-conjugation.

    Design highlights (concise):
    - Centered inputs x' = x - 0.5.
    - Per layer l: 2π-scaled linear encoders on RZ/RY using sparse ±1 vectors r_{l,j}^c.
    - Data-dependent ZZ gates on a distance-cycled ring matching, with sparsified linear forms h_e.
    - Rx preconjugation (chi_d) and fixed ZZ pre-phase (phi_d) before data ZZ, then Rx(-chi_d).
    - Hadamard at start/end. Depth scales with layers, independent of n_qubits.

    Args:
        n_qubits (int): number of qubits (device-agnostic). Evaluated typically at n=10.
        L_log (int, optional): logical half-depth; total layers = 2*L_log. Default: 10.
        distances (Sequence[int], optional): chord distances for ring matchings. Default: (1, 2, 3, 5).
        k_supports (Sequence[int], optional): feature support sizes for ZZ linear forms. Default: (2, 8, 20).
        gamma_schedule (Optional[Sequence[float]]): per-layer RX mixer angles gamma_l. If None, uses
            a smooth cosine schedule. Default: None.
        chi_dict (Optional[Dict[int, float]]): preconjugation Rx angles per distance d. Default: None
            -> {1: pi/4, 2: pi/6, 3: pi/8, 5: pi/10}.
        phi_dict (Optional[Dict[int, float]]): fixed ZZ pre-phase per distance d. Default: None
            -> {1: 0.35, 2: 0.30, 3: 0.25, 5: 0.20} (radians in e^{-i phi Z⊗Z}).
        R_alpha (Optional[float]): L2-ball radius for single-qubit alpha projection. If None, auto so
            no shrinkage (keeps box). Default: None.
        R_zz (Optional[float]): L2-ball radius for ZZ beta projection per layer. If None, auto so
            no shrinkage (keeps box). Default: None.
        seed (int, optional): RNG seed for reproducibility. Default: 42.
    """

    def __init__(
        self,
        n_qubits: int,
        L_log: int = 10,
        distances: Sequence[int] = (1, 2, 3, 5),
        k_supports: Sequence[int] = (2, 8, 20),
        gamma_schedule: Optional[Sequence[float]] = None,
        chi_dict: Optional[Dict[int, float]] = None,
        phi_dict: Optional[Dict[int, float]] = None,
        R_alpha: Optional[float] = None,
        R_zz: Optional[float] = None,
        seed: int = 42,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.L_log: int = int(L_log)
        self.L: int = 2 * self.L_log  # total layers
        self.distances: Tuple[int, ...] = tuple(int(d) for d in distances) if len(distances) > 0 else (1,)
        self.k_supports: Tuple[int, ...] = tuple(int(k) for k in k_supports) if len(k_supports) > 0 else (2,)
        self.seed: int = int(seed)

        # constants from the design
        self.theta_max: float = 0.6
        self.delta: float = 1e-3
        # cap for coefficients
        self.c_cap: float = 1.0 / (2.0 * np.sqrt(2.0) * np.sqrt(-np.log(self.delta / 2.0)))

        # pre/post conjugation and fixed ZZ phase defaults
        if chi_dict is None:
            chi_dict = {1: np.pi / 4, 2: np.pi / 6, 3: np.pi / 8, 5: np.pi / 10}
        if phi_dict is None:
            phi_dict = {1: 0.35, 2: 0.30, 3: 0.25, 5: 0.20}
        # ensure all distances have entries; fallback to nearest key if missing
        self.chi: Dict[int, float] = {int(d): float(chi_dict.get(int(d), chi_dict[min(chi_dict.keys(), key=lambda k: abs(k - d))])) for d in self.distances}
        self.phi: Dict[int, float] = {int(d): float(phi_dict.get(int(d), phi_dict[min(phi_dict.keys(), key=lambda k: abs(k - d))])) for d in self.distances}

        # RNG for deterministic constructions
        self._rng = np.random.default_rng(self.seed)

        # build per-layer gamma schedule (RX mixer)
        if gamma_schedule is None:
            # smooth cosine schedule with small offset; bounded to keep angles moderate
            gs = []
            for l in range(self.L):
                val = 0.32 * (0.5 * (1.0 + np.cos(np.pi * l / max(1, self.L - 1)))) + 0.04
                gs.append(float(val))
            gamma_schedule = gs
        self.gamma: np.ndarray = np.asarray(gamma_schedule, dtype=float).reshape(self.L)

        # per-channel sparsity for r vectors (chosen to balance expressivity and stability)
        self.sparsity_rz: int = 5
        self.sparsity_ry: int = 7

        # projection radii (auto: no shrinkage beyond box)
        self.R_alpha: float = float(R_alpha) if R_alpha is not None else np.inf
        self.R_zz: float = float(R_zz) if R_zz is not None else np.inf

        # Precompute encoder structures independent of data x
        # - Sparse encoder matrices r_z[l, j, 80], r_y[l, j, 80]
        # - Alpha coefficients alpha_z[l, j], alpha_y[l, j]
        self.r_z: np.ndarray
        self.r_y: np.ndarray
        self.alpha_z: np.ndarray
        self.alpha_y: np.ndarray
        self._build_single_qubit_encoders()

        # - Edge matchings and ZZ encoders per layer
        #   Each layer chooses one ring distance in a cycle, builds a maximal matching
        #   and assigns a sparse h_e vector with support k in k_supports (cycled).
        self.edges: List[List[Tuple[int, int]]]
        self.edge_meta: List[List[Dict[str, object]]]
        self._build_two_qubit_encoders()

    # ---------------------- helper builders ----------------------
    def _project_box_l2(self, a_hat: np.ndarray, R: float) -> np.ndarray:
        """Project a_hat to {a: 0<=a<=a_hat, ||a||_2 <= R} minimizing ||a - a_hat||_2.
        For this special box (upper bound equals a_hat and lower bound 0), the solution is
        radial scaling: if ||a_hat|| <= R return a_hat else return (R/||a_hat||)*a_hat.
        """
        norm = float(np.linalg.norm(a_hat))
        if not np.isfinite(R) or R <= 0.0:
            return np.zeros_like(a_hat)
        if norm <= R:
            return a_hat
        if norm == 0.0:
            return a_hat
        return (R / norm) * a_hat

    def _sparse_pm_vector(self, dim: int, k: int, key: Tuple[int, ...]) -> np.ndarray:
        """Deterministically construct a k-sparse ±1 vector in R^dim using key."""
        rng = np.random.default_rng(hash(key) % (2**63 - 1))
        k_eff = max(1, min(k, dim))
        idx = rng.choice(dim, size=k_eff, replace=False)
        signs = rng.choice([-1.0, 1.0], size=k_eff)
        v = np.zeros(dim, dtype=float)
        v[idx] = signs
        return v

    def _build_single_qubit_encoders(self) -> None:
        n = self.n_qubits
        L = self.L
        dim_x = 80

        # storage
        self.r_z = np.zeros((L, n, dim_x), dtype=float)
        self.r_y = np.zeros((L, n, dim_x), dtype=float)
        alpha_hat_z = np.zeros((L, n), dtype=float)
        alpha_hat_y = np.zeros((L, n), dtype=float)

        # construct sparse encoders and alpha-hat via cap rule
        for l in range(L):
            for j in range(n):
                rz = self._sparse_pm_vector(dim_x, self.sparsity_rz, key=(l, j, 0, self.seed))
                ry = self._sparse_pm_vector(dim_x, self.sparsity_ry, key=(l, j, 1, self.seed))
                self.r_z[l, j, :] = rz
                self.r_y[l, j, :] = ry
                l1_rz = float(np.sum(np.abs(rz)))
                l1_ry = float(np.sum(np.abs(ry)))
                a_hat_z = min(self.theta_max / (np.pi * max(1.0, l1_rz)), self.c_cap)
                a_hat_y = min(self.theta_max / (np.pi * max(1.0, l1_ry)), self.c_cap)
                alpha_hat_z[l, j] = a_hat_z
                alpha_hat_y[l, j] = a_hat_y

        # per-layer projection to L2 ball (auto radius by default keeps alpha_hat)
        self.alpha_z = np.zeros_like(alpha_hat_z)
        self.alpha_y = np.zeros_like(alpha_hat_y)
        for l in range(L):
            self.alpha_z[l, :] = self._project_box_l2(alpha_hat_z[l, :], self.R_alpha)
            self.alpha_y[l, :] = self._project_box_l2(alpha_hat_y[l, :], self.R_alpha)
        # global energy normalization eta_c chosen to 1.0 to preserve box bounds by default
        # (compute S_c = sum_l ||tilde_alpha_l||^2 so eta=1)
        # This step is retained for completeness; no rescaling applied.

    def _maximal_ring_matching(self, n: int, d: int) -> List[Tuple[int, int]]:
        """Build a maximal disjoint edge set on a ring of n nodes with chord distance d."""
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

    def _build_two_qubit_encoders(self) -> None:
        n = self.n_qubits
        L = self.L
        dim_x = 80
        self.edges = []
        self.edge_meta = []

        for l in range(L):
            d = self.distances[l % len(self.distances)]
            pairs = self._maximal_ring_matching(n, d) if n >= 2 else []
            meta_l: List[Dict[str, object]] = []
            # build beta hat per edge, with sparse h_e supports
            beta_hat_list: List[float] = []
            for idx, (i, j) in enumerate(pairs):
                k = self.k_supports[(l + idx) % len(self.k_supports)]
                h_vec = self._sparse_pm_vector(dim_x, k, key=(l, i, j, k, self.seed))
                beta_hat = min(self.theta_max / (np.pi * np.sqrt(max(1, k))), self.c_cap)
                meta_l.append({
                    "pair": (i, j),
                    "d": int(d),
                    "k": int(k),
                    "h": h_vec,
                    "beta_hat": float(beta_hat),
                })
                beta_hat_list.append(beta_hat)
            # project beta_hat vector to L2 ball (auto keeps as-is by default)
            if len(beta_hat_list) > 0:
                beta_hat_arr = np.asarray(beta_hat_list, dtype=float)
                beta_tilde = self._project_box_l2(beta_hat_arr, self.R_zz)
            else:
                beta_tilde = np.asarray([], dtype=float)
            # assign final betas (no additional scaling to preserve box)
            for idx in range(len(meta_l)):
                meta_l[idx]["beta"] = float(beta_tilde[idx])
                # attach pre-phase parameters for this distance
                dcur = int(meta_l[idx]["d"])  # type: ignore[index]
                meta_l[idx]["chi"] = float(self.chi.get(dcur, self.chi[min(self.chi.keys(), key=lambda k: abs(k - dcur))]))
                meta_l[idx]["phi"] = float(self.phi.get(dcur, self.phi[min(self.phi.keys(), key=lambda k: abs(k - dcur))]))

            self.edges.append(pairs)
            self.edge_meta.append(meta_l)

    # ---------------------- main circuit ----------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        # center input to [-0.5, 0.5]
        x = np.asarray(x, dtype=float).reshape(-1)
        assert x.shape[0] == 80, "Input x must have shape (80,)"
        x_c = x - 0.5

        # initial Hadamards
        for w in range(self.n_qubits):
            qml.Hadamard(wires=w)

        # layered encoding
        for l in range(self.L):
            # two-qubit block with Rx pre/post and ZZ phases
            meta_l = self.edge_meta[l]
            for e in meta_l:
                i, j = e["pair"]  # type: ignore[index]
                chi = float(e["chi"])  # type: ignore[index]
                phi = float(e["phi"])  # type: ignore[index]
                beta = float(e["beta"])  # type: ignore[index]
                h = e["h"]  # type: ignore[index]

                # Rx preconjugation
                qml.RX(phi=chi, wires=i)
                qml.RX(phi=chi, wires=j)
                # fixed ZZ pre-phase: e^{-i phi Z⊗Z} -> IsingZZ with angle 2*phi
                qml.IsingZZ(2.0 * phi, wires=[i, j])
                # data-dependent ZZ with angle vartheta_e(x) = 2π * beta * h^T x'
                vartheta = 2.0 * np.pi * beta * float(np.dot(h, x_c))
                qml.IsingZZ(2.0 * vartheta, wires=[i, j])
                # Rx deconjugation
                qml.RX(phi=-chi, wires=i)
                qml.RX(phi=-chi, wires=j)

            # single-qubit encoders (RZ then RY) and RX mixer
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
