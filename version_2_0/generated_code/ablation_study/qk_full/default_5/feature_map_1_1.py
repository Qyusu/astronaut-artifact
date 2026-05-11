import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import List, Optional, Tuple


class MuSCATCEv3FeatureMap(BaseFeatureMap):
    """MuSCAT-CE v3 feature map: Cross-Validated, Robust-Calibrated Multi-Scale Contrast Axis-Twirl.

    Notes
    - Deterministic, non-trainable linear encodings of x.
    - Dynamic in n_qubits; defaults selected for a 10-qubit noiseless simulator.
    - Calibration scalings are implemented deterministically (variance-targeting surrogate) with safe clipping.
      External CV-safe scales can be injected later via load_calibration().
    - No measurements are performed here.
    """

    # Fixed protocol constants (not init arguments)
    _SIGMA_TARGET: float = 0.2 * np.pi  # target angle std for variance/MAD schemes
    _S_MIN: float = 0.1
    _S_MAX: float = 10.0
    _VAR_X_EST: float = 1.0 / 12.0  # Var[U(0,1)] surrogate used for variance targeting when no CV scales provided
    _DILATED_DELTA: int = 2  # E_dil spacing (CZ at distance 2)

    def __init__(
        self,
        n_qubits: int,
        L: int = 9,
        alpha_y: float = 1.0,
        beta: float = 0.8,
        gamma: float = 1.1,
        epsilon: float = 0.2,
        n_twirls: int = 2,
        echo_period: int = 3,
        w_loc: int = 3,
        seed: int = 1337,
        normalization_mode: str = "variance",
    ) -> None:
        """Initialize the MuSCAT-CE v3 feature map.

        Args:
            n_qubits (int): number of qubits
            L (int, optional): number of layers. Defaults to 9.
            alpha_y (float, optional): scaling for RY block. Defaults to 1.0.
            beta (float, optional): scaling for twirl RZ blocks. Defaults to 0.8.
            gamma (float, optional): scaling for echo rotations. Defaults to 1.1.
            epsilon (float, optional): per-layer linear scaling increment. Defaults to 0.2.
            n_twirls (int, optional): number of basis-twirl RZ blocks per layer. Defaults to 2.
            echo_period (int, optional): apply one commutator-echo every echo_period layers. Defaults to 3.
            w_loc (int, optional): local echo entangler width (distance caps). Defaults to 3.
            seed (int, optional): RNG seed for deterministic row constructions. Defaults to 1337.
            normalization_mode (str, optional): 'variance' (default) or 'none'.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)

        # hyperparameters
        self.n_qubits: int = n_qubits
        self.L: int = int(L)
        self.alpha_y: float = float(alpha_y)
        self.beta: float = float(beta)
        self.gamma: float = float(gamma)
        self.epsilon: float = float(epsilon)
        self.n_twirls: int = int(n_twirls)
        self.echo_period: int = max(1, int(echo_period))
        self.w_loc: int = int(w_loc)
        self.seed: int = int(seed)
        self.normalization_mode: str = normalization_mode.lower()

        # derived / internal
        self._rng = np.random.RandomState(self.seed)
        self._d: int = -1  # feature dimension (lazy)
        self._initialized: bool = False

        # basis sequence for twirls (cycle through 'H' and 'HS')
        self._basis_seq: List[str] = ["H" if (i % 2 == 0) else "HS" for i in range(self.n_twirls)]

        # weights (rows) and calibrated (scaled) weights; lazy-allocated on first call
        self._Wy_cal: Optional[np.ndarray] = None              # shape (L, n_qubits, d)
        self._At_cal: Optional[List[np.ndarray]] = None        # list of shape (L, n_qubits, d)
        self._We_cal: Optional[np.ndarray] = None              # shape (L, n_qubits, d)

        # external calibration holder (optional)
        self._external_scales_loaded: bool = False

    # ---------------------- public API ----------------------
    def load_calibration(
        self,
        s_y: Optional[np.ndarray] = None,
        s_twirl: Optional[List[np.ndarray]] = None,
        s_e: Optional[np.ndarray] = None,
    ) -> None:
        """Load externally computed, CV-safe per-row scales. Optional.

        Args:
            s_y (np.ndarray, optional): shape (L, n_qubits), scales for RY rows.
            s_twirl (List[np.ndarray], optional): list of arrays each (L, n_qubits) for each twirl block.
            s_e (np.ndarray, optional): shape (L, n_qubits), scales for echo rows.
        """
        self._ext_s_y = s_y
        self._ext_s_twirl = s_twirl
        self._ext_s_e = s_e
        self._external_scales_loaded = True
        # force rebuild on next call (dimension must match x)
        self._initialized = False

    # ---------------------- core helpers ----------------------
    def _lazy_build(self, d: int) -> None:
        """Build deterministic multi-scale row sets and calibrated weights for given input dimension d."""
        self._d = int(d)

        Wy = np.zeros((self.L, self.n_qubits, self._d), dtype=float)
        At_list: List[np.ndarray] = [np.zeros((self.L, self.n_qubits, self._d), dtype=float) for _ in range(self.n_twirls)]
        We = np.zeros((self.L, self.n_qubits, self._d), dtype=float)

        # construct rows
        for l in range(self.L):
            for q in range(self.n_qubits):
                Wy[l, q, :] = self._make_multiscale_row(layer=l, qubit=q, kind=0, d=self._d)
                for s_id in range(self.n_twirls):
                    At_list[s_id][l, q, :] = self._make_multiscale_row(layer=l, qubit=q, kind=1 + s_id, d=self._d)
                We[l, q, :] = self._make_multiscale_row(layer=l, qubit=q, kind=100, d=self._d)

        # compute per-row scales
        if self._external_scales_loaded:
            s_y = self._ext_s_y if (hasattr(self, "_ext_s_y") and self._ext_s_y is not None) else None
            s_twirl = self._ext_s_twirl if (hasattr(self, "_ext_s_twirl") and self._ext_s_twirl is not None) else None
            s_e = self._ext_s_e if (hasattr(self, "_ext_s_e") and self._ext_s_e is not None) else None
        else:
            s_y = None
            s_twirl = None
            s_e = None

        Sy = self._compute_scales(Wy) if s_y is None else self._clip_scales(s_y)
        Slist = [self._compute_scales(At_list[i]) if (s_twirl is None or len(s_twirl) <= i or s_twirl[i] is None)
                 else self._clip_scales(s_twirl[i]) for i in range(self.n_twirls)]
        Se = self._compute_scales(We) if s_e is None else self._clip_scales(s_e)

        # apply calibration into rows (calibrated rows)
        Wy_cal = Wy * Sy[:, :, None]
        At_cal_list = [At_list[i] * Slist[i][:, :, None] for i in range(self.n_twirls)]
        We_cal = We * Se[:, :, None]

        self._Wy_cal = Wy_cal
        self._At_cal = At_cal_list
        self._We_cal = We_cal

        self._initialized = True

    def _make_multiscale_row(self, layer: int, qubit: int, kind: int, d: int) -> np.ndarray:
        """Deterministic, L1-normalized multi-scale row vector of length d.

        kind: 0 -> RY block, 1.. -> twirl blocks, 100 -> echo block
        """
        # choose a local block size based on kind and layer
        # scales ~ {d/20, d/10, d/5}
        base = max(1, d // 20)
        block_sizes = [base, max(2, d // 10), max(4, d // 5)]
        bs = block_sizes[(layer + qubit + kind) % len(block_sizes)]

        # anchor index for locality (wrap-around)
        anchor = (qubit * (d // max(1, self.n_qubits)) + 13 * layer + 7 * kind) % d

        v = np.zeros(d, dtype=float)
        # local block (contrast component)
        left = anchor
        right = (anchor + bs) % d
        if left < right:
            v[left:right] += 1.0
        else:
            v[left:] += 1.0
            v[:right] += 1.0

        # sparse Rademacher component for global mixing
        self._rng.seed((self.seed + 7919 * (kind + 1) + 104729 * (layer + 1) + 19937 * (qubit + 1)) & 0xFFFFFFFF)
        nnz = max(1, d // 16)
        idx = self._rng.choice(a=d, size=nnz, replace=False)
        signs = self._rng.choice(a=np.array([-1.0, 1.0]), size=nnz)
        v[idx] += 0.5 * signs

        # small jitter to break ties
        v += 0.01 * self._rng.randn(d)

        # L1-normalize
        norm1 = float(np.sum(np.abs(v))) + 1e-12
        v = v / norm1
        return v

    def _compute_scales(self, rows: np.ndarray) -> np.ndarray:
        """Deterministic per-row scales using variance-targeting surrogate and clipping."""
        if self.normalization_mode == "none":
            s = np.ones((self.L, self.n_qubits), dtype=float)
        else:
            # Var(u·x) ≈ VAR_X_EST * ||u||_2^2 for x in [0,1]^d (independent uniform surrogate)
            l2sq = np.sum(rows ** 2, axis=2)  # (L, n_qubits)
            var_est = self._VAR_X_EST * l2sq
            var_est = np.maximum(var_est, 1e-12)
            s = self._SIGMA_TARGET / np.sqrt(var_est)
        return self._clip_scales(s)

    def _clip_scales(self, s: np.ndarray) -> np.ndarray:
        return np.clip(s, a_min=self._S_MIN, a_max=self._S_MAX)

    def _apply_basis(self, basis: str, dagger: bool = False) -> None:
        """Apply B_s (or its adjoint) across all wires."""
        for w in range(self.n_qubits):
            if not dagger:
                if basis == "H":
                    qml.Hadamard(wires=w)
                elif basis == "HS":
                    qml.Hadamard(wires=w)
                    qml.S(wires=w)
                else:
                    qml.Hadamard(wires=w)
            else:
                if basis == "H":
                    qml.Hadamard(wires=w)  # H is self-adjoint
                elif basis == "HS":
                    qml.adjoint(qml.S)(wires=w)
                    qml.Hadamard(wires=w)
                else:
                    qml.Hadamard(wires=w)

    def _entangler_ring(self, max_distance: int = 1) -> None:
        """Local ring entangler using CZ at distances 1..max_distance (capped by n_qubits//2)."""
        if self.n_qubits < 2:
            return
        dmax = int(min(max_distance, max(1, self.n_qubits // 2)))
        for dist in range(1, dmax + 1):
            for i in range(self.n_qubits):
                j = (i + dist) % self.n_qubits
                qml.CZ(wires=[i, j])

    def _permutation_layer(self, layer: int) -> None:
        """Wire permutation via nearest-neighbor SWAPs, alternating pattern per layer."""
        if self.n_qubits < 2:
            return
        if layer % 2 == 0:
            pairs = [(i, i + 1) for i in range(0, self.n_qubits - 1, 2)]
        else:
            pairs = [(i, i + 1) for i in range(1, self.n_qubits - 1, 2)]
        for a, b in pairs:
            qml.SWAP(wires=[a, b])

    # ---------------------- circuit ----------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create the MuSCAT-CE v3 quantum feature map circuit.

        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        # lazy build calibrated rows for current feature dimension
        d = int(x.shape[0])
        if (not self._initialized) or (self._d != d):
            self._lazy_build(d=d)

        # shorthand
        Wy_cal = self._Wy_cal  # (L, n_qubits, d)
        At_cal = self._At_cal  # list of (L, n_qubits, d)
        We_cal = self._We_cal  # (L, n_qubits, d)

        # layers
        for l in range(self.L):
            lam = 1.0 + self.epsilon * float(l)

            # RY block: Θ_y^(l)(x)
            thetas_y = lam * self.alpha_y * (Wy_cal[l] @ x)
            for q in range(self.n_qubits):
                qml.RY(phi=float(thetas_y[q]), wires=q)

            # Twirl blocks: product over s of B_s^† RZ(Θ_{s}^{(l)}(x)) B_s
            for s_id in range(self.n_twirls):
                basis = self._basis_seq[s_id]
                self._apply_basis(basis=basis, dagger=False)
                thetas_z = lam * float(self.beta) * (At_cal[s_id][l] @ x)
                for q in range(self.n_qubits):
                    qml.RZ(phi=float(thetas_z[q]), wires=q)
                self._apply_basis(basis=basis, dagger=True)

            # Commutator echo C_echo^(l) every echo_period layers
            if ((l + 1) % self.echo_period) == 0:
                # E_loc
                self._entangler_ring(max_distance=max(1, min(self.w_loc, self.n_qubits // 2)))
                # echo axis alternation across echo indices
                echo_index = (l + 1) // self.echo_period
                axis_is_x = (echo_index % 2 == 1)  # X on odd echoes, Y on even echoes
                thetas_e = lam * self.gamma * (We_cal[l] @ x)
                for q in range(self.n_qubits):
                    if axis_is_x:
                        qml.RX(phi=float(thetas_e[q]), wires=q)
                    else:
                        qml.RY(phi=float(thetas_e[q]), wires=q)
                # E_loc again
                self._entangler_ring(max_distance=max(1, min(self.w_loc, self.n_qubits // 2)))

            # E_dil (fixed spacing CZ at distance _DILATED_DELTA)
            if self.n_qubits >= 2:
                self._entangler_ring(max_distance=min(self._DILATED_DELTA, max(1, self.n_qubits // 2)))

            # Permutation layer P_l
            self._permutation_layer(layer=l)
