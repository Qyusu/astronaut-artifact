import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math
from typing import Iterable, List, Optional, Sequence, Tuple, Dict
import pennylane as qml


class CESMADREFMFeatureMap(BaseFeatureMap):
    """Calibrated, Scheduler‑Ensembled Scaled Multi‑Axis Data‑Reuploading Entangled Feature Map (CE‑S‑MA‑DR‑EFM).

    Key defaults target good performance for n_qubits=10 on noiseless simulators while remaining n‑agnostic.
    """

    # fixed constants for this feature map
    _F_DIM: int = 80  # PCA compressed feature length
    _BASES: Dict[str, float] = {"X": np.pi, "Y": np.pi, "Z": 2 * np.pi}
    _AXIS_TO_IDX: Dict[str, int] = {"X": 0, "Y": 1, "Z": 2}

    def __init__(
        self,
        n_qubits: int,
        r: int = 2,  # repetition factor (controls total depth L)
        alpha: float = 1.4,  # geometric progression factor for per-layer scaling
        s_x: float = 1.0,  # per-axis multipliers
        s_y: float = 1.0,
        s_z: float = 2.0,
        scheduler: str = "mod",  # one of {"mod", "latin", "random"}
        random_seed: int = 23,
    ) -> None:
        """Initialize the CE‑S‑MA‑DR‑EFM feature map class.

        Args:
            n_qubits (int): number of qubits
            r (int, optional): repetition factor for data reuploading. Defaults to 2.
            alpha (float, optional): per-layer geometric scaling factor. Defaults to 1.4.
            s_x (float, optional): X-axis scaling. Defaults to 1.0.
            s_y (float, optional): Y-axis scaling. Defaults to 1.0.
            s_z (float, optional): Z-axis scaling. Defaults to 2.0.
            scheduler (str, optional): feature scheduler type: 'mod', 'latin', or 'random'. Defaults to 'mod'.
            random_seed (int, optional): seed for randomized scheduler. Defaults to 23.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.r: int = int(max(1, r))
        self.alpha: float = float(alpha)
        self.sx: float = float(s_x)
        self.sy: float = float(s_y)
        self.sz: float = float(s_z)
        self.scheduler: str = str(scheduler)
        self.random_seed: int = int(random_seed)

        # precompute a Latin stride coprime with F for the latin scheduler
        self._latin_stride: int = self._find_coprime_stride(self._F_DIM, start=max(3, self.n_qubits))

    # ------------------------- public API -------------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of the CE‑S‑MA‑DR‑EFM feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        # basic validation and preprocessing
        if x is None:
            raise ValueError("Input x must be provided.")
        if x.ndim != 1:
            raise ValueError(f"Input x must be 1-D of length {self._F_DIM}, got shape {x.shape}.")
        if x.shape[0] != self._F_DIM:
            raise ValueError(f"Input feature length must be {self._F_DIM}, got {x.shape[0]}.")

        # center to [-0.5, 0.5] to reduce angle wrapping
        x_prime = x.astype(float) - 0.5

        # initial layer of Hadamards
        for w in range(self.n_qubits):
            qml.Hadamard(wires=w)

        # compute number of logical layers L
        L = int(math.ceil(self.r * self._F_DIM / (3 * self.n_qubits)))

        # apply layered data-reuploading with axis cycling X -> Y -> Z (each with its entangler)
        for l in range(L):
            c_l = float(self.alpha ** l)

            # X axis
            thetas_x = self._angles_for_axis(x_prime=x_prime, layer=l, axis="X", c_l=c_l)
            for q in range(self.n_qubits):
                qml.RX(phi=thetas_x[q], wires=q)
            self._entangle_block_x()

            # Y axis
            thetas_y = self._angles_for_axis(x_prime=x_prime, layer=l, axis="Y", c_l=c_l)
            for q in range(self.n_qubits):
                qml.RY(phi=thetas_y[q], wires=q)
            self._entangle_block_ring_cz()

            # Z axis
            thetas_z = self._angles_for_axis(x_prime=x_prime, layer=l, axis="Z", c_l=c_l)
            for q in range(self.n_qubits):
                qml.RZ(phi=thetas_z[q], wires=q)
            self._entangle_block_ring_cz()

    # ------------------------- calibration (optional utility) -------------------------
    def calibrate(
        self,
        X_cal: np.ndarray,
        alpha_grid: Optional[Sequence[float]] = None,
        s_z_grid: Optional[Sequence[float]] = None,
        cv_threshold: float = 0.35,
    ) -> Dict[str, np.ndarray]:
        """Deterministic calibration of (alpha, s_z) using circular variance constraints.

        This routine selects the largest-coverage setting among candidates that satisfy the
        circular-variance limit, approximating an expressivity objective while avoiding angle wrapping.

        Args:
            X_cal (np.ndarray): calibration set of shape (m, 80)
            alpha_grid (Sequence[float], optional): candidate alphas. Defaults to [1.2,1.3,1.4,1.5,1.6].
            s_z_grid (Sequence[float], optional): candidate s_z. Defaults to [1.0,1.5,2.0,2.5].
            cv_threshold (float, optional): max allowed circular variance per angle. Defaults to 0.35.

        Returns:
            Dict[str, np.ndarray]: diagnostics including selected params and CV summaries.
        """
        if X_cal is None or X_cal.ndim != 2 or X_cal.shape[1] != self._F_DIM:
            raise ValueError(f"X_cal must be of shape (m, {self._F_DIM}).")
        alpha_grid = list(alpha_grid) if alpha_grid is not None else [1.2, 1.3, 1.4, 1.5, 1.6]
        s_z_grid = list(s_z_grid) if s_z_grid is not None else [1.0, 1.5, 2.0, 2.5]

        Xp = X_cal.astype(float) - 0.5  # center
        m = Xp.shape[0]
        L = int(math.ceil(self.r * self._F_DIM / (3 * self.n_qubits)))

        # precompute schedulers per (l, axis)
        indices_cache: Dict[Tuple[int, int], List[int]] = {}
        for l in range(L):
            for axis in ("X", "Y", "Z"):
                aidx = self._AXIS_TO_IDX[axis]
                indices_cache[(l, aidx)] = self._schedule_indices(layer=l, axis_index=aidx)

        # evaluate candidates
        accepted: List[Tuple[float, float, float]] = []  # (alpha, s_z, avg_CV)
        cv_hist: List[Tuple[float, float, float]] = []  # (alpha, s_z, CV_max)

        thr = float(cv_threshold)
        relaxed = False
        while True:
            accepted.clear()
            cv_hist.clear()
            for alpha in alpha_grid:
                for s_z in s_z_grid:
                    CVs: List[float] = []
                    CV_max = 0.0
                    # iterate angles over all (l, axis, q)
                    for l in range(L):
                        c_l = float(alpha ** l)
                        for axis in ("X", "Y", "Z"):
                            aidx = self._AXIS_TO_IDX[axis]
                            idxs = indices_cache[(l, aidx)]
                            base = self._BASES[axis]
                            scale_axis = self.sx if axis == "X" else (self.sy if axis == "Y" else s_z)
                            # compute angles for all samples and qubits in this axis/layer
                            # shape: (m, n_qubits)
                            feats = Xp[:, np.array(idxs, dtype=int)]
                            thetas = base * scale_axis * c_l * feats
                            # circular variance per qubit
                            exp_i = np.exp(1j * thetas)
                            R = np.abs(exp_i.mean(axis=0))  # resultant length per qubit
                            CV = 1.0 - R
                            CVs.extend(CV.tolist())
                            CV_max = max(CV_max, float(CV.max()))
                    cv_hist.append((alpha, s_z, CV_max))
                    if CV_max <= thr:
                        avg_cv = float(np.mean(CVs))
                        accepted.append((alpha, s_z, avg_cv))
            if accepted:
                break
            # relax threshold deterministically if nothing accepted
            thr = min(0.9, thr + 0.05)
            relaxed = True
            if thr >= 0.9 and not accepted:
                break

        # choose candidate with highest average CV among accepted (proxy for expressivity)
        if accepted:
            best = max(accepted, key=lambda t: t[2])
            self.alpha = float(best[0])
            self.sz = float(best[1])

        return {
            "accepted": np.array(accepted, dtype=float),
            "cv_hist": np.array(cv_hist, dtype=float),
            "cv_threshold_used": np.array([thr], dtype=float),
            "threshold_relaxed": np.array([1.0 if relaxed else 0.0], dtype=float),
            "alpha_selected": np.array([self.alpha], dtype=float),
            "s_z_selected": np.array([self.sz], dtype=float),
        }

    # ------------------------- helpers -------------------------
    def _angles_for_axis(self, x_prime: np.ndarray, layer: int, axis: str, c_l: float) -> np.ndarray:
        """Compute angles for a given axis at a given layer for all qubits.

        Args:
            x_prime (np.ndarray): centered features of shape (80,)
            layer (int): layer index (0-based)
            axis (str): one of {'X','Y','Z'}
            c_l (float): per-layer scale alpha**layer

        Returns:
            np.ndarray: angles per qubit, shape (n_qubits,)
        """
        aidx = self._AXIS_TO_IDX[axis]
        idxs = self._schedule_indices(layer=layer, axis_index=aidx)
        base = self._BASES[axis]
        s_axis = self.sx if axis == "X" else (self.sy if axis == "Y" else self.sz)
        vals = x_prime[np.array(idxs, dtype=int)]
        return base * s_axis * c_l * vals

    def _schedule_indices(self, layer: int, axis_index: int) -> List[int]:
        """Return feature indices assigned to each qubit for the given layer and axis.

        Deterministic and independent of n_qubits; supports 'mod', 'latin', and 'random' modes.
        """
        F = self._F_DIM
        n = self.n_qubits
        mode = self.scheduler.lower()

        if mode == "mod":
            # modular arithmetic baseline: stride of 3 ensures good coverage since gcd(3,80)=1
            start = (layer * 3 * n + axis_index) % F
            return [int((start + 3 * q) % F) for q in range(n)]

        if mode == "latin":
            # cyclic Latin-like scheduler using a stride coprime with F
            stride = self._latin_stride
            base = (layer * 3 + axis_index) % F
            return [int((base + q * stride) % F) for q in range(n)]

        if mode == "random":
            # seeded randomized arithmetic progression with stride coprime with F
            seed = (self.random_seed * 9973 + 7919 * (layer + 1) + 104729 * (axis_index + 1)) & 0x7FFFFFFF
            rng = np.random.RandomState(seed)
            r0 = int(rng.randint(0, F))
            stride = self._sample_coprime_stride(F=F, rng=rng)
            return [int((r0 + q * stride) % F) for q in range(n)]

        # fallback to mod if unknown
        start = (layer * 3 * n + axis_index) % F
        return [int((start + 3 * q) % F) for q in range(n)]

    @staticmethod
    def _find_coprime_stride(F: int, start: int = 3) -> int:
        """Find the smallest stride >= start that is coprime with F."""
        s = max(1, int(start))
        while math.gcd(s, F) != 1:
            s += 1
        return s

    @staticmethod
    def _sample_coprime_stride(F: int, rng: np.random.RandomState) -> int:
        """Sample a random stride in [1, F-1] that is coprime with F."""
        while True:
            s = int(rng.randint(1, F))
            if math.gcd(s, F) == 1:
                return s

    # entangler blocks
    def _entangle_block_x(self) -> None:
        """Staggered CNOT entangler (approximately n/2 two-qubit gates)."""
        # even-odd pattern
        for i in range(0, self.n_qubits - 1, 2):
            qml.CNOT(wires=[i, i + 1])

    def _entangle_block_ring_cz(self) -> None:
        """CZ ring entangler (n two-qubit gates)."""
        for i in range(self.n_qubits):
            qml.CZ(wires=[i, (i + 1) % self.n_qubits])
