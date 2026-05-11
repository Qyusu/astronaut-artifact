import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import List, Tuple, Dict


class TriAxisCalCayleyEPEv72(BaseFeatureMap):
    """TriAxis‑CalCayley‑EPE v7.2 feature map.

    Deterministic tri-axial single-qubit encoding with Cayley generator pairings,
    greedy spectral-gap augmentation, and an echoed palindromic ZZ block.
    Angles are linear functions of the input x (affine via centering), with
    deterministic constants precomputed from n_qubits and fixed schedules.

    Defaults are tuned for a 10-qubit noiseless simulator but scale to any n_qubits.

    Args:
        n_qubits (int): number of qubits
        reps (int, optional): number of repeated tri-axial + EPE entangling layers. Defaults to 2.
        alpha (float, optional): echo-phase injection strength for mid-block Z-rotations. Defaults to 0.6.
        beta (float, optional): global scaling for single-qubit angles (all axes). Defaults to 0.8.
        mu (float, optional): global scaling for ZZ angles before dominance guard. Defaults to 0.5.
        theta_cap (float, optional): per-axis cap used to set deterministic scales. Defaults to np.pi/3.
        use_irrational_freqs (bool, optional): use irrational-inspired frequency set; if False, use rational set. Defaults to True.
    """

    # fixed design constants (not exposed as __init__ args)
    _FEATURE_DIM: int = 80
    _SIN_MIX: float = 0.35  # small sinusoidal admixture to break symmetries (linear weights)
    _PHASES: Dict[str, float] = {"X": 0.0, "Y": 2.0 * np.pi / 7.0, "Z": 2.0 * np.pi / 5.0}
    _DOMINANCE_C: float = 0.7  # ZZ dominance guard relative to singles
    _EPS: float = 1e-12

    def __init__(
        self,
        n_qubits: int,
        reps: int = 2,
        alpha: float = 0.6,
        beta: float = 0.8,
        mu: float = 0.5,
        theta_cap: float = np.pi / 3.0,
        use_irrational_freqs: bool = True,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.reps: int = int(reps)
        self.alpha: float = float(alpha)
        self.beta: float = float(beta)
        self.mu: float = float(mu)
        self.theta_cap: float = float(theta_cap)
        self.use_irrational_freqs: bool = bool(use_irrational_freqs)

        # precompute deterministic linear maps and entangler topology
        self._init_axis_weights()
        self._init_generators_and_edges()

    # -------------------- internal deterministic setup --------------------
    def _gen_freqs(self, axis: str) -> List[int]:
        """Generate per-qubit integer frequencies for the given axis (deterministic)."""
        Q = self.n_qubits
        F = self._FEATURE_DIM
        freqs: List[int] = []
        if self.use_irrational_freqs:
            # golden-ratio inspired, decorrelated by axis
            phi = (1.0 + np.sqrt(5.0)) / 2.0
            shift = {"X": 0.0, "Y": 0.37, "Z": 0.73}[axis]
            for q in range(Q):
                # map to [1, F-1]
                base = int(np.floor(((q + 1) * phi + shift) * F)) % (F - 1) + 1
                freqs.append(base)
        else:
            # simple rational sets with axis-dependent offsets (coprime tendencies)
            for q in range(Q):
                if axis == "X":
                    f = (q + 1) % (F - 1) + 1
                elif axis == "Y":
                    f = (2 * q + 1) % (F - 1) + 1
                else:  # Z
                    f = (3 * q + 1) % (F - 1) + 1
                freqs.append(f)
        return freqs

    def _build_axis_weight_matrix(self, axis: str) -> np.ndarray:
        """Construct weight matrix W_axis with shape (n_qubits, 80)."""
        Q = self.n_qubits
        F = self._FEATURE_DIM
        freqs = self._gen_freqs(axis)
        phase = self._PHASES[axis]
        W = np.zeros((Q, F), dtype=float)
        for q in range(Q):
            f = freqs[q]
            # cosine carrier + small sine admixture (all linear weights)
            js = np.arange(F)
            carrier = np.cos(2.0 * np.pi * f * js / F + phase)
            mix = np.sin(2.0 * np.pi * ((f + q + 1) % F) * js / F + 0.1)
            W[q, :] = carrier + self._SIN_MIX * mix
        return W

    def _init_axis_weights(self) -> None:
        """Precompute axis weight matrices and per-qubit scaling to enforce deterministic caps."""
        F = self._FEATURE_DIM
        # axis weight matrices
        self.WX: np.ndarray = self._build_axis_weight_matrix("X")  # (Q, 80)
        self.WY: np.ndarray = self._build_axis_weight_matrix("Y")
        self.WZ: np.ndarray = self._build_axis_weight_matrix("Z")

        # per-qubit denominators using centered domain x' in [-0.5, 0.5]^F
        def denom_rows(W: np.ndarray) -> np.ndarray:
            return 0.5 * np.sum(np.abs(W), axis=1) + self._EPS

        self._denX = denom_rows(self.WX)
        self._denY = denom_rows(self.WY)
        self._denZ = denom_rows(self.WZ)

        # scales so that |angle| <= beta * theta_cap (for each axis)
        self._scaleX: np.ndarray = (self.beta * self.theta_cap) / self._denX
        self._scaleY: np.ndarray = (self.beta * self.theta_cap) / self._denY
        self._scaleZ: np.ndarray = (self.beta * self.theta_cap) / self._denZ

        # pre-store offset for affine centering (linear+constant)
        self._x_center: np.ndarray = -0.5 * np.ones(F, dtype=float)

    def _spectral_gap(self, gens_abs: List[int]) -> float:
        """Spectral gap for the undirected circulant with steps gens_abs on Q nodes."""
        Q = self.n_qubits
        if len(gens_abs) == 0:
            return 0.0
        deg = 2.0 * float(len(gens_abs))
        ks = np.arange(1, Q)  # exclude k=0
        # lambda_k = sum_{g} 2 cos(2π k g / Q)
        lam = np.zeros_like(ks, dtype=float)
        for g in gens_abs:
            lam += 2.0 * np.cos(2.0 * np.pi * ks * g / Q)
        return float(deg - np.max(np.abs(lam)))

    def _augment_generators(self, base_gens: List[int]) -> List[int]:
        """Greedy augmentation maximizing spectral gap with deterministic tie-breaks."""
        Q = self.n_qubits
        max_e = 2 if Q <= 32 else (1 if Q <= 80 else 0)
        S = sorted(set(base_gens))
        candidates = [g for g in range(1, Q // 2 + 1) if g not in S]
        for _ in range(max_e):
            best_g = None
            best_gap = -np.inf
            for g in candidates:
                gap = self._spectral_gap(S + [g])
                if gap > best_gap or (np.isclose(gap, best_gap) and (best_g is None or g < best_g)):
                    best_gap = gap
                    best_g = g
            if best_g is None:
                break
            S.append(best_g)
            candidates.remove(best_g)
        return sorted(S)

    def _init_generators_and_edges(self) -> None:
        """Initialize Cayley generators (with augmentation) and per-edge ZZ scales."""
        Q = self.n_qubits
        # base generators (co-prime style)
        base_gens = [1, 3 if Q >= 4 else 1]
        gens = self._augment_generators(base_gens)
        self.generators: List[int] = gens

        # build unique edges per generator and precompute linear ZZ weights
        # ZZ weights derived from Z-axis weights: w_edge = 0.5*(WZ[i]+WZ[j])
        self.edges_by_gen: Dict[int, List[Tuple[int, int, np.ndarray, float]]] = {}
        zz_cap = min(self.mu, self._DOMINANCE_C * self.beta * self.theta_cap)
        for g in gens:
            edges_g: List[Tuple[int, int, np.ndarray, float]] = []
            for i in range(Q):
                j = (i + g) % Q
                if i < j:  # unordered unique edge
                    w_edge = 0.5 * (self.WZ[i, :] + self.WZ[j, :])
                    den_edge = 0.5 * float(np.sum(np.abs(w_edge))) + self._EPS
                    # scale so that |theta_zz| <= min(mu, c*beta*theta_cap)
                    scale_edge = zz_cap / den_edge
                    edges_g.append((i, j, w_edge, scale_edge))
            self.edges_by_gen[g] = edges_g

    # -------------------- circuit construction --------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of the TriAxis‑CalCayley‑EPE v7.2 feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        # ensure proper shape and dtype
        assert x is not None, "Input x must not be None"
        if x.shape[0] != self._FEATURE_DIM:
            raise ValueError(f"Expected x shape (80,), got {x.shape}")
        xc = x.astype(float) + self._x_center  # centered affine map

        # precompute single-qubit angles (per-axis), bounded as |angle| <= beta*theta_cap
        ax = (self.WX @ xc) * self._scaleX  # (Q,)
        ay = (self.WY @ xc) * self._scaleY
        az = (self.WZ @ xc) * self._scaleZ

        # precompute ZZ half-angles per edge for current x
        # store by generator to preserve deterministic ordering
        zz_half_by_gen: Dict[int, List[Tuple[int, int, float]]] = {}
        for g in self.generators:
            half_list: List[Tuple[int, int, float]] = []
            for (i, j, w_edge, scale_edge) in self.edges_by_gen[g]:
                theta = float(scale_edge * np.dot(w_edge, xc))
                half_list.append((i, j, 0.5 * theta))
            zz_half_by_gen[g] = half_list

        # build layered circuit
        wires = list(range(self.n_qubits))
        for layer in range(self.reps):
            # axis-decoupled sign schedule for mild frequency staggering
            sgnX = 1.0 if (layer % 2 == 0) else -1.0
            sgnY = -1.0 if (layer % 2 == 0) else 1.0
            sgnZ = 1.0

            # tri-axial single-qubit encoding
            for q in wires:
                qml.RX(phi=sgnX * ax[q], wires=q)
                qml.RY(phi=sgnY * ay[q], wires=q)
                qml.RZ(phi=sgnZ * az[q], wires=q)

            # echoed palindromic ZZ block with alpha-weighted mid Z-phase and RX(pi) echoes
            # forward half (in generator order)
            for g in self.generators:
                for (i, j, half_angle) in zz_half_by_gen[g]:
                    qml.IsingZZ(phi=half_angle, wires=[i, j])

            # mid echo: inject alpha-weighted Z phase using az and flip with RX(pi)
            for q in wires:
                qml.RZ(phi=self.alpha * az[q], wires=q)
                qml.RX(phi=np.pi, wires=q)

            # reverse half (palindrome)
            for g in reversed(self.generators):
                for (i, j, half_angle) in zz_half_by_gen[g]:
                    qml.IsingZZ(phi=half_angle, wires=[i, j])

            # unwind echo flips
            for q in wires:
                qml.RX(phi=np.pi, wires=q)
