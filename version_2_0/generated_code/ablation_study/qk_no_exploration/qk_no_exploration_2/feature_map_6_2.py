import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import Dict, List, Tuple


class TriAxisEPESpectralStaggerV7(BaseFeatureMap):
    """TriAxis‑EPE v7‑SpectralStagger feature map.

    Tri-axial linear single-qubit encoding with pseudo-period spectral staggering
    and echoed palindromic ZZ entanglers. The construction is deterministic,
    linear in the input x, and Q-agnostic.

    Args:
        n_qubits (int): number of qubits (Q)
        reps (int, optional): number of macro-layers (T). Defaults to 6.
        alpha (float, optional): echo pre-phase strength. Defaults to 0.6.
        beta (float, optional): single-qubit frequency exponent. Defaults to 0.85.
        mu (float, optional): ZZ frequency exponent. Defaults to 0.5.
        theta_cap (float, optional): per-axis angle cap for singles. Defaults to np.pi/3.
        use_rational_freqs (bool, optional): if True use integer frequency sets; else use irrational-inspired shifts. Defaults to True.
    """

    # fixed design constants
    _FEATURE_DIM: int = 80
    _EPS: float = 1e-12
    _DOMINANCE_C: float = 0.7  # ZZ dominance relative to singles

    # frequency sets per axis (deterministic)
    _FSETS_RATIONAL: Dict[str, List[int]] = {
        "Z": [1, 3, 5, 7],
        "X": [2, 11, 13, 17],
        "Y": [19, 23, 29, 31],
    }

    def __init__(
        self,
        n_qubits: int,
        reps: int = 6,
        alpha: float = 0.6,
        beta: float = 0.85,
        mu: float = 0.5,
        theta_cap: float = np.pi / 3.0,
        use_rational_freqs: bool = True,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.reps: int = int(reps)
        self.alpha: float = float(alpha)
        self.beta: float = float(beta)
        self.mu: float = float(mu)
        self.theta_cap: float = float(theta_cap)
        self.use_rational_freqs: bool = bool(use_rational_freqs)

        # deterministic orthonormal bases C,U,V (80x80) via QR with fixed seeds
        self.C, self.U, self.V = self._init_orthonormal_bases()
        # denominators per row to bound |s^B_k(x)| <= 1 for x' in [-0.5,0.5]^80
        self._denC = self._row_denoms(self.C)
        self._denU = self._row_denoms(self.U)
        self._denV = self._row_denoms(self.V)

        # per-axis per-qubit frequencies and normalized hats in [0,1]
        self.freqs, self.hatf = self._init_axis_freqs()

        # ZZ scaling base so that max |theta_zz| <= c * beta * theta_cap
        # Since |s1+s2| <= 2 and pair_norm <= 1, set base = c*beta*theta_cap/2.
        self._zz_base_scale: float = self._DOMINANCE_C * self.beta * self.theta_cap / 2.0

        # pairing generators per layer (spectral stagger): [1, 3, floor(Q/2)] cyclic
        g3 = max(1, self.n_qubits // 2)
        self._gen_cycle: List[int] = [1, 3 if self.n_qubits >= 4 else 1, g3]

    # -------------------- deterministic helpers --------------------
    def _init_orthonormal_bases(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        F = self._FEATURE_DIM
        def orth(seed: int) -> np.ndarray:
            rng = np.random.RandomState(seed)
            A = rng.normal(size=(F, F))
            Q, R = np.linalg.qr(A)
            # fix sign to make deterministic
            s = np.sign(np.diag(R))
            Q = Q * s
            return Q.astype(float)
        return orth(101), orth(307), orth(701)

    def _row_denoms(self, M: np.ndarray) -> np.ndarray:
        return 0.5 * np.sum(np.abs(M), axis=1) + self._EPS

    def _init_axis_freqs(self) -> Tuple[Dict[str, List[int]], Dict[str, List[float]]]:
        Q = self.n_qubits
        Fsets = self._FSETS_RATIONAL
        freqs: Dict[str, List[int]] = {"Z": [], "X": [], "Y": []}
        hatf: Dict[str, List[float]] = {"Z": [], "X": [], "Y": []}
        for axis in ["Z", "X", "Y"]:
            base = Fsets[axis]
            fmax = float(max(base))
            for q in range(Q):
                f = base[q % len(base)]
                freqs[axis].append(int(f))
                hatf[axis].append(float(f) / fmax)
        return freqs, hatf

    def _axis_state(self, axis: str, x_centered: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        if axis == "Z":
            y = self.C @ x_centered
            return y, self._denC
        if axis == "X":
            z = self.U @ x_centered
            return z, self._denU
        # axis == "Y"
        w = self.V @ x_centered
        return w, self._denV

    def _idx_schedule(self, axis: str, q: int, t: int) -> int:
        # staggered linear index using per-qubit frequency
        f = self.freqs[axis][q]
        # deterministic pseudo-periodic walk over 80 features
        return int((q * f + t * (f + 1)) % self._FEATURE_DIM)

    def _pair_axes(self, t: int) -> Tuple[str, str]:
        cyc = [("Z", "X"), ("X", "Y"), ("Y", "Z")]
        return cyc[t % 3]

    # -------------------- circuit construction --------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of the feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        if x is None or x.shape[0] != self._FEATURE_DIM:
            raise ValueError(f"Expected x shape (80,), got {None if x is None else x.shape}")

        # center to symmetric box [-0.5, 0.5]^80 for robust linear bounds
        xc = x.astype(float) - 0.5

        # precompute standardized coordinates s^B_k(x) for B in {Z,X,Y}
        stateZ, denZ = self._axis_state("Z", xc)
        stateX, denX = self._axis_state("X", xc)
        stateY, denY = self._axis_state("Y", xc)
        sZ = stateZ / denZ
        sX = stateX / denX
        sY = stateY / denY

        wires = list(range(self.n_qubits))

        for t in range(self.reps):
            # per-qubit single-axis angles for this layer
            thZ = np.zeros(self.n_qubits, dtype=float)
            thX = np.zeros(self.n_qubits, dtype=float)
            thY = np.zeros(self.n_qubits, dtype=float)
            for q in wires:
                # indices per axis
                iZ = self._idx_schedule("Z", q, t)
                iX = self._idx_schedule("X", q, t)
                iY = self._idx_schedule("Y", q, t)
                # frequency normalized factors
                hz = self.hatf["Z"][q] ** self.beta
                hx = self.hatf["X"][q] ** self.beta
                hy = self.hatf["Y"][q] ** self.beta
                # single-qubit angles (bounded by theta_cap)
                thZ[q] = hz * self.theta_cap * sZ[iZ]
                thX[q] = hx * self.theta_cap * sX[iX]
                thY[q] = hy * self.theta_cap * sY[iY]

            # choose pair axes and generator for this layer
            B1, B2 = self._pair_axes(t)
            g = self._gen_cycle[t % len(self._gen_cycle)]

            # helper to fetch s and hatf per axis
            def s_and_hat(axis: str, q: int) -> Tuple[float, float]:
                if axis == "Z":
                    idx = self._idx_schedule("Z", q, t)
                    return float(sZ[idx]), float(self.hatf["Z"][q])
                if axis == "X":
                    idx = self._idx_schedule("X", q, t)
                    return float(sX[idx]), float(self.hatf["X"][q])
                idx = self._idx_schedule("Y", q, t)
                return float(sY[idx]), float(self.hatf["Y"][q])

            # build edge list for generator g (unique unordered pairs)
            edges: List[Tuple[int, int, float]] = []  # (i, j, theta_zz)
            for i in wires:
                j = (i + g) % self.n_qubits
                if i < j:
                    s1, h1 = s_and_hat(B1, i)
                    s2, h2 = s_and_hat(B2, j)
                    pair_norm = ((h1 * h1 + h2 * h2) / 2.0) ** (self.mu / 2.0)
                    theta_zz = self._zz_base_scale * pair_norm * (s1 + s2)
                    edges.append((i, j, theta_zz))

            # pre-echo ZZ half-block with +alpha/2
            for (i, j, th) in edges:
                qml.IsingZZ(phi=0.5 * self.alpha * th, wires=[i, j])

            # first singles: RY RX RZ (tri-axial)
            for q in wires:
                qml.RY(phi=thY[q], wires=q)
                qml.RX(phi=thX[q], wires=q)
                qml.RZ(phi=thZ[q], wires=q)

            # central ZZ half-block with -1/2
            for (i, j, th) in edges:
                qml.IsingZZ(phi=-0.5 * th, wires=[i, j])

            # second singles (palindrome-style reuse of angles)
            for q in wires:
                qml.RY(phi=thY[q], wires=q)
                qml.RX(phi=thX[q], wires=q)
                qml.RZ(phi=thZ[q], wires=q)
