import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import Optional, Tuple, List


class QMixFECFFeatureMap(BaseFeatureMap):
    """QMix-FE-CF-FA (final): QFIM‑validated inspired mixer + expander‑aware entangler feature map.

    This feature map implements the unitary per layer U_ell(x) = E_ell D_ell(Q_ell x)
    with three-axis linear encoders (RZ -> RX -> RY), deterministic non-trainable
    parameters, and an expander-style entangling pattern with tapered ZZ couplings.

    Design goals:
    - Independent of the number of qubits (works for any n_qubits).
    - Deterministic mixers Q_ell: structured permutations/fast transforms.
    - OA→permutation mapping to select which input feature drives each axis per qubit.
    - Controlled tapering of entanglers with layer- and graph-length-aware schedule.

    Args:
        n_qubits (int): Number of qubits (wires).
        depth (int, optional): Number of encoding/entangling layers. Defaults to 4.
        theta0 (float, optional): Base ZZ coupling strength for entanglers. Defaults to np.pi/16.
        gamma (float, optional): Taper exponent for entangling angle schedule. Defaults to 0.5.
        kappa (float, optional): Per-feature floor coefficient for rotation strengths. Defaults to 0.05.
        lambda_pi_scale (float, optional): Scale factor multiplying pi in encoder coefficients. Defaults to np.pi.
        axis_alphas (Tuple[float,float,float] | None, optional): Frequency parameters per axis (Z,X,Y) for
            deterministic coefficient scheduling. Defaults to (0.618, 0.414, 0.732).
        axis_betas (Tuple[float,float,float] | None, optional): Phase offsets per axis (Z,X,Y). Defaults to (0.0, 0.2, 0.4).
        perm_symbols (int, optional): Number of symbols for OA→permutation mapping. Defaults to 4.

    Notes:
        - To optionally account for feature-wise standard deviations when setting floors, set
          `self.feature_std = np.array([...])` of shape (d,) externally before kernel evaluation.
          If left as None, unit std is assumed.
        - No measurements are performed here; this is a state-preparation feature map.
    """

    def __init__(
        self,
        n_qubits: int,
        depth: int = 4,
        theta0: float = float(np.pi / 16.0),
        gamma: float = 0.5,
        kappa: float = 0.05,
        lambda_pi_scale: float = float(np.pi),
        axis_alphas: Optional[Tuple[float, float, float]] = None,
        axis_betas: Optional[Tuple[float, float, float]] = None,
        perm_symbols: int = 4,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.depth: int = int(depth)
        self.theta0: float = float(theta0)
        self.gamma: float = float(gamma)
        self.kappa: float = float(kappa)
        self.lambda_pi: float = float(lambda_pi_scale)
        self.perm_symbols: int = int(max(2, perm_symbols))

        # Axis schedules (Z, X, Y)
        if axis_alphas is None:
            axis_alphas = (0.618, 0.414, 0.732)
        if axis_betas is None:
            axis_betas = (0.0, 0.2, 0.4)
        self.axis_alphas: np.ndarray = np.array(axis_alphas, dtype=float)
        self.axis_betas: np.ndarray = np.array(axis_betas, dtype=float)

        # Dataset statistics placeholder for per-feature floors (user may set externally)
        self.feature_std: Optional[np.ndarray] = None  # shape (d,), default None -> treated as ones

        # Expander-style generator base (ring graph on n_qubits)
        self._g1 = self._nearest_coprime_step(n_qubits, max(1, n_qubits // 3))
        self._g2 = self._nearest_coprime_step(n_qubits, max(1, n_qubits // 5))
        # small deterministic perturbation sequence base
        self._perturb_cycle: List[int] = [1, 2, 3, 2, 1, 4]

    # ------------------------ public API ------------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        # Ensure 1-D numpy array
        vec = np.asarray(x, dtype=float).ravel()
        d: int = int(vec.shape[0])

        # Use unit std if not provided
        if self.feature_std is None:
            sigma = np.ones(d, dtype=float)
        else:
            sigma = np.asarray(self.feature_std, dtype=float).ravel()
            if sigma.shape[0] != d:
                # Safe fallback to ones if mismatch
                sigma = np.ones(d, dtype=float)

        # Build layers
        for ell in range(self.depth):
            # Mixer output y = Q_ell x
            y = self._mixer_map(vec, ell)

            # OA→Permutation per axis for deterministic feature assignment
            perm_z = self._oa_permutation(d=d, ell=ell, axis=0)
            perm_x = self._oa_permutation(d=d, ell=ell, axis=1)
            perm_y = self._oa_permutation(d=d, ell=ell, axis=2)

            # Local three-axis linear encoding per qubit: RZ -> RX -> RY
            for q in range(self.n_qubits):
                jz = int(perm_z[q % d])
                cx = self._axis_coeff(ell=ell, j=jz, axis=0, sigma=sigma)
                qml.RZ(phi=float(cx * y[jz]), wires=q)

            for q in range(self.n_qubits):
                jx = int(perm_x[q % d])
                cx = self._axis_coeff(ell=ell, j=jx, axis=1, sigma=sigma)
                qml.RX(phi=float(cx * y[jx]), wires=q)

            for q in range(self.n_qubits):
                jy = int(perm_y[q % d])
                cy = self._axis_coeff(ell=ell, j=jy, axis=2, sigma=sigma)
                qml.RY(phi=float(cy * y[jy]), wires=q)

            # Expander-aware entangler with tapered ZZ couplings and Clifford frames
            self._apply_entangler_layer(ell=ell)

    # ------------------------ helpers ------------------------
    @staticmethod
    def _fractional_part(val: float) -> float:
        return float(val - np.floor(val))

    @staticmethod
    def _gcd(a: int, b: int) -> int:
        while b:
            a, b = b, a % b
        return abs(a)

    def _nearest_coprime_step(self, n: int, start: int) -> int:
        """Find a small positive step s in [1, n-1] near `start` with gcd(s, n)=1."""
        if n <= 2:
            return 1 if n == 2 else 0
        s = max(1, min(n - 1, int(start)))
        if self._gcd(s, n) == 1:
            return s
        # search outward deterministically
        for k in range(1, n):
            for cand in (s - k, s + k):
                if 1 <= cand <= n - 1 and self._gcd(cand, n) == 1:
                    return cand
        return 1

    def _fwht_trim(self, v: np.ndarray) -> np.ndarray:
        """Walsh-Hadamard transform with zero-padding to next power of two, then trim.
        The result is scaled by 1/sqrt(m) to keep magnitudes stable.
        """
        a = np.asarray(v, dtype=float).ravel()
        d = a.shape[0]
        m = 1 << int(np.ceil(np.log2(max(1, d))))
        buf = np.zeros(m, dtype=float)
        buf[:d] = a
        h = 1
        while h < m:
            for i in range(0, m, h * 2):
                for j in range(i, i + h):
                    x = buf[j]
                    y = buf[j + h]
                    buf[j] = x + y
                    buf[j + h] = x - y
            h *= 2
        buf *= (1.0 / np.sqrt(m))
        return buf[:d]

    def _mixer_map(self, x: np.ndarray, ell: int) -> np.ndarray:
        """Deterministic, structured mixer Q_ell: R^d -> R^d.
        Combines permutations and a FWHT-based butterfly in a cyclic schedule.
        """
        d = int(x.shape[0])
        mode = ell % 5
        if mode == 0:
            # identity
            return x
        elif mode == 1:
            # cyclic shift by a co-prime-like stride depending on layer
            shift = ((ell + 1) * 11) % max(1, d)
            return np.roll(x, shift=shift)
        elif mode == 2:
            # reversal
            return x[::-1]
        elif mode == 3:
            # modular stride permutation
            s = (2 * ell + 7) % max(1, d)
            s = s if s != 0 else 1
            idx = (np.arange(d) * s) % d
            return x[idx]
        else:
            # butterfly-like mixing via FWHT (zero-padded)
            return self._fwht_trim(x)

    def _oa_permutation(self, d: int, ell: int, axis: int) -> np.ndarray:
        """OA→permutation mapping using balanced symbol assignment with deterministic tie-breaking.
        key_i = (symbol, i), permutation is argsort by lexicographic key.
        """
        symbols = self.perm_symbols
        step = (ell + 1) * (axis + 1)
        offset = (axis + 2) * (ell + 1) + (axis + 1)
        i = np.arange(d, dtype=int)
        sym = (i * step + offset) % symbols
        # lexicographic sort by (symbol, index)
        keys = sym.astype(np.int64) * (d + 1) + i
        return np.argsort(keys, kind="mergesort")

    def _axis_coeff(self, ell: int, j: int, axis: int, sigma: np.ndarray) -> float:
        """Deterministic encoder coefficient for axis in {0:Z, 1:X, 2:Y}.
        c_A(ell,j) = max(kappa * sigma_j * pi_scale, pi_scale * frac(alpha_A * (ell+1) + beta_A)).
        """
        base = self.lambda_pi * self._fractional_part(self.axis_alphas[axis] * (ell + 1) + self.axis_betas[axis])
        floor = self.kappa * float(sigma[j]) * self.lambda_pi
        return float(max(floor, base))

    def _entangler_edges_and_theta(self, ell: int) -> Tuple[List[Tuple[int, int]], float]:
        n = self.n_qubits
        if n < 2:
            return [], 0.0
        # base generator steps and small deterministic perturbation
        base_diffs = [1, self._g1, self._g2]
        p = self._perturb_cycle[ell % len(self._perturb_cycle)]
        diffs = []
        for g in base_diffs:
            gp = (g + p) % n
            gp = gp if gp != 0 else g
            if 1 <= gp <= n - 1:
                diffs.append(gp)
        # unique positive deltas
        diffs = sorted(list(set(diffs)))
        # edges on a ring, unique undirected
        edges_set = set()
        for delta in diffs:
            for q in range(n):
                r = (q + delta) % n
                a, b = (q, r) if q < r else (r, q)
                if a != b:
                    edges_set.add((a, b))
        edges = sorted(list(edges_set))
        # mean chord length for tapering
        chord = [min(d, n - d) for d in diffs]
        mean_delta = float(np.mean(chord)) if chord else 1.0
        theta = float(self.theta0 / ((1.0 + mean_delta) ** self.gamma))
        return edges, theta

    def _apply_entangler_layer(self, ell: int) -> None:
        edges, theta = self._entangler_edges_and_theta(ell)
        if not edges:
            return
        # Global Clifford frames to realize XX/YY couplings by conjugation
        frame = ell % 3  # 0: ZZ, 1: XX via H, 2: YY via Rx(pi/2)
        if frame == 1:
            for w in range(self.n_qubits):
                qml.Hadamard(wires=w)
        elif frame == 2:
            for w in range(self.n_qubits):
                qml.RX(phi=float(np.pi / 2.0), wires=w)

        for (i, j) in edges:
            qml.IsingZZ(phi=theta, wires=[i, j])

        if frame == 1:
            for w in range(self.n_qubits):
                qml.Hadamard(wires=w)
        elif frame == 2:
            for w in range(self.n_qubits):
                qml.RX(phi=float(-np.pi / 2.0), wires=w)
