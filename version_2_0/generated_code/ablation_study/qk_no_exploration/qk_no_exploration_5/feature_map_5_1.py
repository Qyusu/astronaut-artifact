import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import Optional


class DTASigmaDeltaXPZZILCv3FeatureMap(BaseFeatureMap):
    """DTA-ΣΔ-XPZZ-ILC v3 feature map.

    Design goals:
    - Input-linear encoders with deterministic ΣΔ-style dithering to reduce tone collisions.
    - Noncommuting single-qubit RX/RZ and commuting Ising XX/YY/ZZ entanglers to induce BCH combination tones.
    - Block schedule that covers all PCA features regardless of qubit count.

    Args:
        n_qubits (int): number of qubits.
        depth_blocks (Optional[int], optional): number of feature blocks (repetitions over the block schedule).
            If None, uses ceil(N_features / n_qubits) to cover all features at least once. Defaults to None.
        layers_per_block (int, optional): number of XP+entangler layers per block. Defaults to 2.
        alpha_single (float, optional): coefficient for RX/RZ encoders. Defaults to 1.0.
        alpha_pair_zz (float, optional): coefficient for ZZ entanglers (Δ-based). Defaults to 0.7.
        alpha_pair_xx (float, optional): coefficient for XX entanglers (Σ-based). Defaults to 0.5.
        alpha_pair_yy (float, optional): coefficient for YY entanglers (Σ/Δ mix). Defaults to 0.5.
        epsilon (float, optional): deterministic dithering strength for ΣΔ modulation. Defaults to 0.005.
        tilt (float, optional): small RY tilt to break symmetries. Defaults to np.pi / 16.
        Q (int, optional): rationalization base used implicitly in tone planning; not trained, kept for reproducibility
            and potential downstream collision checks. Defaults to 257.
        seed (int, optional): seed controlling deterministic dithers. Defaults to 777.
    """

    # Fixed design constants (not exposed as __init__ args)
    _SHIFT1: int = 13  # feature index shift for RX linear mix
    _SHIFT2: int = 29  # feature index shift for RZ linear mix
    _BETA1: float = 0.6180339887498949  # golden ratio conjugate
    _BETA2: float = 0.41421356237309503  # 1/sqrt(2)

    def __init__(
        self,
        n_qubits: int,
        depth_blocks: Optional[int] = None,
        layers_per_block: int = 2,
        alpha_single: float = 1.0,
        alpha_pair_zz: float = 0.7,
        alpha_pair_xx: float = 0.5,
        alpha_pair_yy: float = 0.5,
        epsilon: float = 0.005,
        tilt: float = float(np.pi / 16.0),
        Q: int = 257,
        seed: int = 777,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.layers_per_block: int = int(layers_per_block)
        self.alpha_single: float = float(alpha_single)
        self.alpha_pair_zz: float = float(alpha_pair_zz)
        self.alpha_pair_xx: float = float(alpha_pair_xx)
        self.alpha_pair_yy: float = float(alpha_pair_yy)
        self.epsilon: float = float(epsilon)
        self.tilt: float = float(tilt)
        self.Q: int = int(Q)
        self.seed: int = int(seed)
        # blocks selected to at least cover all features once by default
        self.depth_blocks: Optional[int] = int(depth_blocks) if depth_blocks is not None else None

    # ---------- helpers ----------
    @staticmethod
    def _frac(u: float) -> float:
        """Fractional part in [0,1)."""
        return u - np.floor(u)

    def _dither(self, p: int, q: int, k: int, l: int) -> float:
        """Deterministic quasi-random value in [-0.5, 0.5] for ΣΔ-style dithering.
        Uses incommensurate constants; no RNG state needed.
        Args:
            p: block index
            q: qubit index
            k: channel index (0=RX,1=RZ,2=ZZ,3=XX,4=YY)
            l: layer index inside block
        """
        # distinct irrational-based coefficients to avoid short cycles
        c1 = 0.7548776662466927
        c2 = 0.5698402909980532
        c3 = 0.4380170000000000
        c4 = 0.8172340000000000
        c5 = 0.0707963267948966  # ~1/(2*pi)
        u = (
            (p + 1) * c1
            + (q + 1) * c2
            + (k + 1) * c3
            + (l + 1) * c4
            + (self.seed + self.Q) * c5
        )
        return 2.0 * self._frac(u) - 0.5

    def _phase(self, coeff: float, linform: float, dither: float) -> float:
        """Map linear form and dither to a 2π-wrapped phase."""
        # wrap on unit circle before scaling by 2π to respect periodicity
        wrapped = self._frac(coeff * linform + self.epsilon * dither)
        return 2.0 * np.pi * wrapped

    def _pair_list_ring(self, n: int):
        """Unique nearest-neighbor ring pairs (q,(q+1)%n), no duplicates."""
        pairs = []
        if n <= 1:
            return pairs
        for q in range(n):
            i = q
            j = (q + 1) % n
            if (i < j) or (i == n - 1 and j == 0):
                pairs.append((i, j))
        return pairs

    # ---------- feature map ----------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of the DTA-ΣΔ-XPZZ-ILC v3 feature map.
        The input data is one PCA-compressed MNIST sample with values in [0,1].

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        n = int(self.n_qubits)
        Nf = int(x.shape[0])
        # choose number of blocks: cover every feature at least once
        p_min = int(np.ceil(Nf / max(1, n)))
        P = self.depth_blocks if self.depth_blocks is not None else p_min

        # small initial tilt to break symmetries
        for q in range(n):
            sgn = -1.0 if ((q % 2) == 1) else 1.0
            qml.RY(phi=self.tilt * sgn, wires=q)

        # block schedule
        for p in range(P):
            # L layers per block
            for l in range(self.layers_per_block):
                # single-qubit XP encoders (noncommuting)
                for q in range(n):
                    idx = (p * n + q) % Nf
                    idx_s1 = (idx + self._SHIFT1) % Nf
                    idx_s2 = (idx + self._SHIFT2) % Nf

                    # Linear combinations (ILC): main + shifted features
                    lin_rx = x[idx] + self._BETA1 * x[idx_s1]
                    lin_rz = x[idx] + self._BETA2 * x[idx_s2]

                    # ΣΔ-style dithers per channel
                    d_rx = self._dither(p=p, q=q, k=0, l=l)
                    d_rz = self._dither(p=p, q=q, k=1, l=l)

                    # Phases (wrapped on unit circle)
                    phi_x = self._phase(coeff=self.alpha_single, linform=lin_rx, dither=d_rx)
                    phi_z = self._phase(coeff=self.alpha_single * 0.75, linform=lin_rz, dither=d_rz)

                    # Apply noncommuting single-qubit rotations
                    qml.RX(phi=phi_x, wires=q)
                    qml.RZ(phi=phi_z, wires=q)

                # two-qubit entanglers (commuting within each basis family)
                if n > 1:
                    pairs = self._pair_list_ring(n)
                    for (i, j) in pairs:
                        idx_i = (p * n + i) % Nf
                        idx_j = (p * n + j) % Nf
                        # Σ and Δ combinations of paired features
                        sig = x[idx_i] + x[idx_j]
                        dif = x[idx_i] - x[idx_j]

                        # ZZ uses Δ to emphasize odd parity; XX/YY use Σ/mixtures
                        d_zz = self._dither(p=p, q=i + j, k=2, l=l)
                        d_xx = self._dither(p=p, q=i + j, k=3, l=l)
                        d_yy = self._dither(p=p, q=i + j, k=4, l=l)

                        phi_zz = self._phase(coeff=self.alpha_pair_zz, linform=dif, dither=d_zz)
                        phi_xx = self._phase(coeff=self.alpha_pair_xx, linform=sig, dither=d_xx)
                        # YY mixes Σ and Δ to further enrich noncommuting content
                        lin_yy = 0.5 * sig + 0.5 * dif
                        phi_yy = self._phase(coeff=self.alpha_pair_yy, linform=lin_yy, dither=d_yy)

                        # Apply Ising entanglers
                        qml.IsingZZ(phi=phi_zz, wires=[i, j])
                        qml.IsingXX(phi=phi_xx, wires=[i, j])
                        qml.IsingYY(phi=phi_yy, wires=[i, j])

            # mild inter-block mixer to avoid layer-wise resonance
            for q in range(n):
                sgn = -1.0 if (((p + q) % 2) == 1) else 1.0
                qml.RY(phi=0.5 * self.tilt * sgn, wires=q)

        # no measurements here; feature map prepares the state only
        return None
