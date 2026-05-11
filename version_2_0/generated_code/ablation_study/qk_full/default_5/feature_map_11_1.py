import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import List, Tuple


class RISTEPAmpEchoPlusFeatureMap(BaseFeatureMap):
    """RI-STEP-AmpEcho+ feature map (Compilation-aware canonical form).

    This implementation encodes input features via circulant linear projections,
    periodic Clifford twirls (p=2), and echoed CZ entanglers at multiple ring hops.
    It is fully dynamic in the number of qubits and contains tuned defaults.
    """

    # Fixed auxiliary constants (not exposed as __init__ args)
    _X_DIM: int = 80  # PCA-compressed input dimension
    _SEED_BASE: int = 3761  # fixed seed for deterministic bases
    _JITTER_SCALE: float = 0.02  # small dithering in bases

    def __init__(
        self,
        n_qubits: int,
        layers: int = 4,
        hop2: int | None = None,
        theta_y: float = 0.7 * np.pi,
        theta_z1: float = 0.6 * np.pi,
        theta_z2: float = 0.8 * np.pi,
        theta_e: float = 0.45 * np.pi,
        theta_par: float = 0.35 * np.pi,
    ) -> None:
        """Initialize RI-STEP-AmpEcho+ feature map.

        Args:
            n_qubits (int): number of qubits.
            layers (int, optional): number of encoding/entangling layers (depth). Defaults to 4.
            hop2 (int | None, optional): second entangler hop distance (ring). Defaults to round(n/3) lower-bounded by 2.
            theta_y (float, optional): RY encoding strength cap. Defaults to 0.7*pi.
            theta_z1 (float, optional): first RZ encoding strength cap. Defaults to 0.6*pi.
            theta_z2 (float, optional): second RZ encoding strength cap. Defaults to 0.8*pi.
            theta_e (float, optional): echoed-CZ amplitude cap. Defaults to 0.45*pi.
            theta_par (float, optional): parity-lift local Z cap. Defaults to 0.35*pi.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.layers: int = int(layers)
        # choose hop2 heuristically if not given
        if hop2 is None:
            h2 = max(2, int(round(self.n_qubits / 3)))
            # avoid degeneracy with hop1=1 and trivial wrap cases
            if h2 % self.n_qubits == 1:
                h2 = (h2 + 1) % self.n_qubits or 2
            self.hop2: int = h2
        else:
            self.hop2: int = int(hop2) % self.n_qubits if self.n_qubits > 0 else 0
            if self.hop2 in (0, 1):
                self.hop2 = 2 if self.n_qubits > 2 else 1
        # angle caps / strengths
        self.theta_y: float = float(theta_y)
        self.theta_z1: float = float(theta_z1)
        self.theta_z2: float = float(theta_z2)
        self.theta_e: float = float(theta_e)
        self.theta_par: float = float(theta_par)

        # precompute deterministic base vectors (length X_DIM), zero-mean and L2-normalized
        self._vY, self._vZ1, self._vZ2, self._vE, self._vP = self._make_bases()

    # -------------------- internal utilities --------------------
    def _hann(self, n: int) -> np.ndarray:
        k = np.arange(n, dtype=float)
        return 0.5 - 0.5 * np.cos(2 * np.pi * (k / n))

    def _make_base(self, n: int, freq: float, phase: float, seed: int) -> np.ndarray:
        k = np.arange(n, dtype=float)
        win = self._hann(n)
        base = np.cos(2 * np.pi * (freq * k / n) + phase) * win
        # small deterministic jitter
        rng = np.random.default_rng(self._SEED_BASE + seed)
        jitter = self._JITTER_SCALE * (rng.standard_normal(n))
        v = base + jitter
        v = v - np.mean(v)
        norm = np.linalg.norm(v) or 1.0
        return v / norm

    def _make_bases(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        n = self._X_DIM
        vY = self._make_base(n=n, freq=5.0, phase=0.15 * np.pi, seed=11)
        vZ1 = self._make_base(n=n, freq=9.0, phase=0.35 * np.pi, seed=23)
        vZ2 = self._make_base(n=n, freq=15.0, phase=0.65 * np.pi, seed=37)
        vE = self._make_base(n=n, freq=3.0, phase=0.05 * np.pi, seed=51)
        vP = self._make_base(n=n, freq=7.0, phase=0.25 * np.pi, seed=71)
        return vY, vZ1, vZ2, vE, vP

    def _roll_dot(self, v: np.ndarray, x: np.ndarray, shift: int) -> float:
        # roll by shift modulo vector length to create circulant family
        r = np.roll(v, int(shift) % v.size)
        return float(np.dot(r, x))

    def _cap(self, val: float, cap: float) -> float:
        return float(np.clip(val, a_min=-cap, a_max=cap))

    def _m_layer(self, l: int) -> float:
        return float(min(1.8, 1.0 + 0.2 * l))

    def _unique_ring_pairs(self, h: int) -> List[Tuple[int, int]]:
        n = self.n_qubits
        pairs_set: set[Tuple[int, int]] = set()
        for q in range(n):
            r = (q + h) % n
            a, b = (q, r) if q < r else (r, q)
            if a != b:
                pairs_set.add((a, b))
        return sorted(pairs_set)

    # -------------------- circuit --------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        # Center and scale input for stable angles
        # x in [0,1] -> center to zero-mean
        x = np.asarray(x, dtype=float).reshape(-1)
        assert x.size == self._X_DIM, "Input x must be of shape (80,) for this feature map."
        x_c = x - 0.5

        n = self.n_qubits
        if n == 0:
            return

        # Two ring hop distances
        hop_list = [1]
        if n > 2 and (self.hop2 % n) not in (0, 1):
            hop_list.append(self.hop2 % n)

        # Layers with logical cyclic shift b_l = l mod n
        for l in range(self.layers):
            b_l = l % n
            m_l = self._m_layer(l=l)

            # Clifford twirl pattern with period p=2: even l -> H, odd l -> S then H
            if (l % 2) == 0:
                for q in range(n):
                    qml.Hadamard(wires=q)
            else:
                for q in range(n):
                    qml.S(wires=q)
                    qml.Hadamard(wires=q)

            # Local encodings: RY and two RZ stacks (circulant projections with logical shift)
            for q in range(n):
                j_shift = (q + b_l) % n  # logical index for circulant shift (mod ring size)
                # Use X-dimension length for rolling the base vectors
                # Map ring shift into base vector index space
                shift80 = int(j_shift % self._X_DIM)

                # RY
                ang_y = m_l * self.theta_y * self._roll_dot(self._vY, x_c, shift=shift80)
                ang_y = self._cap(ang_y, cap=self.theta_y)
                qml.RY(phi=ang_y, wires=q)

                # RZ stack 1
                ang_z1 = m_l * self.theta_z1 * self._roll_dot(self._vZ1, x_c, shift=shift80)
                ang_z1 = self._cap(ang_z1, cap=self.theta_z1)
                qml.RZ(phi=ang_z1, wires=q)

                # RZ stack 2
                ang_z2 = m_l * self.theta_z2 * self._roll_dot(self._vZ2, x_c, shift=shift80)
                ang_z2 = self._cap(ang_z2, cap=self.theta_z2)
                qml.RZ(phi=ang_z2, wires=q)

                # Parity-lift Z on anchored subset (j % 2 == 0)
                if (j_shift % 2) == 0:
                    ang_par = m_l * self.theta_par * self._roll_dot(self._vP, x_c, shift=shift80)
                    ang_par = self._cap(ang_par, cap=self.theta_par)
                    qml.RZ(phi=ang_par, wires=q)

            # Echoed entangler shells for each hop in hop_list
            for h in hop_list:
                pairs = self._unique_ring_pairs(h=h)
                for (qa, qb) in pairs:
                    # logical shift indices for both qubits
                    j_a = (qa + b_l) % n
                    j_b = (qb + b_l) % n
                    shift80_a = int(j_a % self._X_DIM)
                    shift80_b = int(j_b % self._X_DIM)
                    # amplitude from local projections (symmetric)
                    proj_a = self._roll_dot(self._vE, x_c, shift=shift80_a)
                    proj_b = self._roll_dot(self._vE, x_c, shift=shift80_b)
                    phi = m_l * self.theta_e * 0.5 * (proj_a + proj_b)
                    phi = self._cap(phi, cap=self.theta_e)

                    # AmpEcho: RZ(phi) — CZ — RZ(-phi) — CZ
                    qml.RZ(phi=phi, wires=qa)
                    qml.RZ(phi=phi, wires=qb)
                    qml.CZ(wires=[qa, qb])
                    qml.RZ(phi=-phi, wires=qa)
                    qml.RZ(phi=-phi, wires=qb)
                    qml.CZ(wires=[qa, qb])
