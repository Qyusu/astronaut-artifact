import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import Optional, Tuple


class HdcPrbMc2FeatureMap(BaseFeatureMap):
    """HDC‑PRB‑MC2 feature map: R_y pre-layer, robust caps, surrogate selection, and adaptive defaults.

    This implementation is dynamic in the number of qubits and lazily adapts to the input dimension
    on first call. It follows the provided idea: deterministic RY(pi/2) pre-layer, analytic per-row
    angle caps, surrogate dense-row selection, adaptive suppression rule, and re-use of the dense set
    across all layers.

    Args:
        n_qubits (int): number of qubits.
        n_layers (int, optional): circuit depth (number of encoding layers). Defaults to 8.
        m_cand (int, optional): number of dense candidate rows for surrogate selection. Defaults to 1024.
        m_sel (int, optional): number of dense rows selected (before adaptive suppression). Defaults to 50.
        gamma_rx (float, optional): fixed RX angle appended in each layer. Defaults to 0.15.
        use_alternating_ry (bool, optional): if True, apply the pre-layer RY(pi/2) only on even qubits
            when layer index is even and on odd qubits when layer index is odd. Defaults to False (apply on all).
        seed (Optional[int], optional): deterministic seed for candidate generation. Defaults to 1337.

    Notes:
        - The input x is expected to be in [0, 1]^d. It is centered as x' = x - 0.5.
        - Analytic per-row caps guarantee worst-case angle safety for all x' in [-0.5, 0.5]^d.
        - Dense selection uses a deterministic surrogate and is reused across all layers.
        - ZZ entanglers use a ring topology.
    """

    # Fixed algorithmic constants (do not expose as __init__ args unless essential)
    _A_PERM: int = 31  # permutation multiplier, coprime with d=80
    _P_LARGE: float = 0.07  # kept for completeness (not used for branching here)

    # Safety and scaling constants
    _S0: float = 0.5
    _S_MIN: float = 0.05
    _S_MAX: float = 2.0
    _THETA_MAX: float = np.pi / 2.0
    _DELTA: float = 1e-3
    _RHO_THRESH: float = 0.10
    _M_MIN: int = 5

    # One-hot stride across layers (deterministic lightweight diversification)
    _ONEHOT_STRIDE: int = 3

    def __init__(
        self,
        n_qubits: int,
        n_layers: int = 8,
        m_cand: int = 1024,
        m_sel: int = 50,
        gamma_rx: float = 0.15,
        use_alternating_ry: bool = False,
        seed: Optional[int] = 1337,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.n_layers: int = int(n_layers)
        self.m_cand: int = int(m_cand)
        self.m_sel_target: int = int(m_sel)
        self.gamma_rx: float = float(gamma_rx)
        self.use_alternating_ry: bool = bool(use_alternating_ry)
        self.seed: Optional[int] = seed

        # Lazy-init state (determined on first call when input dimension is known)
        self._is_setup: bool = False
        self._d: Optional[int] = None

        # Precomputed structures (filled in _lazy_setup)
        self._perm: Optional[np.ndarray] = None  # permutation over [0..d-1]
        self._P_dense: Optional[np.ndarray] = None  # (m_sel, d)
        self._alpha_dense_z: Optional[np.ndarray] = None  # (m_sel,)
        self._alpha_dense_y: Optional[np.ndarray] = None  # (m_sel,)
        self._alpha_onehot: Optional[float] = None  # scalar (same for all qubits)
        self._onehot_base_idx: Optional[np.ndarray] = None  # (n_qubits,) base indices per qubit

        self._edges: Optional[np.ndarray] = None  # (E,2)
        self._H_edges: Optional[np.ndarray] = None  # (E,d) unit-L2 rows
        self._beta_zz: Optional[np.ndarray] = None  # (E,)

    # ------------------------- internal helpers -------------------------
    @staticmethod
    def _clamp(val: float, lo: float, hi: float) -> float:
        return float(max(lo, min(hi, val)))

    @staticmethod
    def _l2_normalize_row(v: np.ndarray) -> np.ndarray:
        nrm = float(np.linalg.norm(v) + 1e-12)
        return v / nrm

    def _permute(self, d: int) -> np.ndarray:
        # Deterministic permutation pi(i) = (a * i) mod d
        a = self._A_PERM
        if np.gcd(a, d) != 1:
            # ensure coprime; find next a
            a = next(x for x in range(a, a + d) if np.gcd(x, d) == 1)
        return (a * np.arange(d)) % d

    def _dense_candidates(self, d: int, m: int, rng: np.random.RandomState) -> np.ndarray:
        # Deterministic, structured dense rows using a cos/sin bank over permuted coordinates
        perm = self._perm
        P = np.zeros((m, d), dtype=float)
        two_pi_over_d = 2.0 * np.pi / float(d)
        for j in range(m):
            t = j + 1
            arg = two_pi_over_d * (perm * t)
            r = np.cos(arg) + 0.5 * np.sin(2.0 * arg)
            # small deterministic jitter to break symmetries
            r += 0.01 * np.cos(3.0 * arg + 0.123 * t)
            P[j] = self._l2_normalize_row(r)
        return P

    def _rms(self, P: np.ndarray) -> float:
        m, d = P.shape
        return float(np.linalg.norm(P, ord="fro") / np.sqrt(max(m * d, 1)))

    def _theta_cap_const(self) -> float:
        # constant term: theta_max / (2π t_delta)
        t_delta = np.sqrt(0.5 * np.log(2.0 / self._DELTA))
        return float(self._THETA_MAX / (2.0 * np.pi * t_delta))

    def _row_caps(self, P: np.ndarray) -> np.ndarray:
        # For unit-L2 rows r: c_r = min(1/(2||r||_1), theta_max/(2π t_delta))
        l1 = np.sum(np.abs(P), axis=1) + 1e-12
        c1 = 1.0 / (2.0 * l1)
        c2 = self._theta_cap_const()
        return np.minimum(c1, c2)

    def _project_caps_to_l2(self, caps: np.ndarray, S_c: float) -> np.ndarray:
        # alpha = caps scaled so that ||alpha||_2 <= sqrt(S_c)
        r = float(np.sqrt(max(S_c, 1e-12)))
        nrm = float(np.linalg.norm(caps))
        if nrm <= r:
            return caps.copy()
        return caps * (r / (nrm + 1e-12))

    def _adaptive_dense_selection(
        self, P_cand: np.ndarray, m_sel_target: int, onehot_cap: float
    ) -> Tuple[np.ndarray, np.ndarray]:
        # Surrogate selection: take rows with largest caps (promotes survival under projection)
        caps_all = self._row_caps(P_cand)
        idx_sorted = np.argsort(-caps_all)
        m_sel = int(m_sel_target)
        # Adaptive suppression loop using median ratio
        while True:
            chosen = idx_sorted[:m_sel]
            P_sel = P_cand[chosen]
            # Channel RMS and S_c
            S_ref = 1.0 / np.sqrt(P_sel.shape[1])
            S_c = self._clamp(self._S0 * (S_ref / self._rms(P_sel)), self._S_MIN, self._S_MAX)
            alpha_dense = self._project_caps_to_l2(self._row_caps(P_sel), S_c)
            # robust ratio
            med_dense = float(np.median(alpha_dense)) if alpha_dense.size > 0 else 0.0
            med_onehot = float(onehot_cap)
            rho = med_dense / (med_onehot + 1e-12)
            if (rho >= self._RHO_THRESH) or (m_sel <= self._M_MIN):
                return P_sel, alpha_dense
            m_sel = max(int(np.ceil(m_sel / 2.0)), self._M_MIN)

    def _build_edges_and_betas(self, d: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        # Ring topology
        edges = np.stack([np.arange(self.n_qubits), (np.arange(self.n_qubits) + 1) % self.n_qubits], axis=1)
        # Build h_e as normalized sum of one-hot vectors at per-qubit base indices
        H = np.zeros((edges.shape[0], d), dtype=float)
        for e_idx, (q0, q1) in enumerate(edges):
            k0 = self._onehot_base_idx[q0]
            k1 = self._onehot_base_idx[q1]
            vec = np.zeros(d, dtype=float)
            vec[int(k0)] += 1.0
            vec[int(k1)] += 1.0
            H[e_idx] = self._l2_normalize_row(vec)
        # Caps and projection for ZZ channel
        caps = self._row_caps(H)
        S_ref = 1.0 / np.sqrt(d)
        S_zz = self._clamp(self._S0 * (S_ref / self._rms(H)), self._S_MIN, self._S_MAX)
        beta = self._project_caps_to_l2(caps, S_zz)
        return edges, H, beta

    def _lazy_setup(self, d: int) -> None:
        # permutation
        self._perm = self._permute(d)
        self._d = d

        # base one-hot indices per qubit
        self._onehot_base_idx = self._perm[np.arange(self.n_qubits) % d]

        # One-hot cap (unit-L2 one-hot -> L1=1): min(1/2, theta_const)
        onehot_cap = min(0.5, self._theta_cap_const())
        self._alpha_onehot = float(onehot_cap)

        # Dense candidate bank (shared for Z and Y channels), surrogate selection and adaptive suppression
        rng = np.random.RandomState(self.seed if self.seed is not None else 1337)
        self._perm = self._permute(d)  # ensure perm set
        P_cand = self._dense_candidates(d=d, m=self.m_cand, rng=rng)

        P_sel, alpha_dense = self._adaptive_dense_selection(
            P_cand=P_cand, m_sel_target=self.m_sel_target, onehot_cap=onehot_cap
        )

        # Reuse selection across channels; compute separate S_c scalings if desired (here identical)
        self._P_dense = P_sel  # (m_sel, d)
        self._alpha_dense_z = alpha_dense.copy()
        self._alpha_dense_y = alpha_dense.copy()

        # ZZ entanglers on a ring
        edges, H, beta = self._build_edges_and_betas(d)
        self._edges, self._H_edges, self._beta_zz = edges, H, beta

        self._is_setup = True

    # ------------------------- circuit -------------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create the HDC‑PRB‑MC2 quantum feature map circuit.

        The input data is centered and encoded via dense and one-hot channels with analytic caps,
        interleaved with ZZ entanglers. A deterministic RY(pi/2) pre-layer is applied within every
        layer, and the whole circuit is wrapped by H^{\otimes n} at the beginning and end.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        d = int(x.shape[0])
        if (not self._is_setup) or (self._d != d):
            self._lazy_setup(d)

        # Center input
        x_center = x.astype(float) - 0.5

        # Precompute projections for efficiency
        # Dense scalar signals (same for all qubits)
        if self._P_dense is not None and self._P_dense.size > 0:
            proj_dense = self._P_dense @ x_center  # (m_sel,)
            z_scalar = 2.0 * np.pi * float(np.dot(self._alpha_dense_z, proj_dense))
            y_scalar = 2.0 * np.pi * float(np.dot(self._alpha_dense_y, proj_dense))
        else:
            z_scalar = 0.0
            y_scalar = 0.0

        # ZZ phases per edge
        if self._H_edges is not None and self._H_edges.size > 0:
            proj_zz = self._H_edges @ x_center  # (E,)
            # ϑ_e = 2π β_e h_e^T x', IsingZZ uses exp(-i φ/2 Z⊗Z) so set φ = 2*ϑ_e
            phi_zz = 2.0 * (2.0 * np.pi * self._beta_zz * proj_zz)  # (E,)
        else:
            phi_zz = np.zeros(0, dtype=float)

        # Global in/out Hadamards
        for q in range(self.n_qubits):
            qml.Hadamard(wires=q)

        # Layers
        for l in range(self.n_layers):
            # Deterministic RY(pi/2) pre-layer
            if self.use_alternating_ry:
                # even layers -> even qubits, odd layers -> odd qubits
                parity = l % 2
                for q in range(self.n_qubits):
                    if (q % 2) == parity:
                        qml.RY(phi=np.pi / 2.0, wires=q)
            else:
                for q in range(self.n_qubits):
                    qml.RY(phi=np.pi / 2.0, wires=q)

            # ZZ entanglers (ring)
            for e_idx, (q0, q1) in enumerate(self._edges):
                qml.IsingZZ(phi=float(phi_zz[e_idx]), wires=[int(q0), int(q1)])

            # Single-qubit Z and Y encodings
            for q in range(self.n_qubits):
                # One-hot index per layer (deterministic stride)
                idx = int(self._perm[(q + l * self._ONEHOT_STRIDE) % self._d])
                z_angle = z_scalar + 2.0 * np.pi * self._alpha_onehot * float(x_center[idx])
                qml.RZ(phi=float(z_angle), wires=q)
                qml.RY(phi=float(y_scalar), wires=q)

            # Fixed RX mixer
            for q in range(self.n_qubits):
                qml.RX(phi=self.gamma_rx, wires=q)

        # Global out Hadamards
        for q in range(self.n_qubits):
            qml.Hadamard(wires=q)
