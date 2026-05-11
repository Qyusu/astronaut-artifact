import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from math import gcd


class TriCycleLinSDZXtiledFeatureMap(BaseFeatureMap):
    """TriCycle-Lin-SD-ZXtiled feature map.

    Core principles implemented:
    - Strict linear data encoding (non-trainable angles).
    - Two micro-steps per cycle: (A) single-qubit channel, (B) ZX-tiled entanglers.
    - Tri-cycle scheduling over channel types to enrich expressivity.
    - Long-range ZX couplings via ring offsets with conflict-free matchings per cycle.

    The circuit scales to any number of qubits (n>=1). Defaults target strong performance
    on a 10-qubit noiseless simulator.

    Args:
        n_qubits (int): number of qubits
        cycles (int, optional): number of channel cycles (depth knob). Default: 3.
        alpha_single (float, optional): single-qubit encoding strength. Default: pi/2.
        alpha_pair (float, optional): two-qubit ZX coupling strength for local edges. Default: pi/8.
        long_range_k (int, optional): number of distinct long-range offsets to include. If None,
            a heuristic based on n_qubits is used. Default: None.
        include_long_range (bool, optional): whether to include long-range ZX couplings. Default: True.
    """

    def __init__(
        self,
        n_qubits: int,
        cycles: int = 3,
        alpha_single: float | None = None,
        alpha_pair: float | None = None,
        long_range_k: int | None = None,
        include_long_range: bool = True,
    ) -> None:
        """Initialize the TriCycle-Lin-SD-ZXtiled feature map class."""
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.cycles: int = int(cycles)
        self.alpha_single: float = float(np.pi / 2 if alpha_single is None else alpha_single)
        self.alpha_pair: float = float(np.pi / 8 if alpha_pair is None else alpha_pair)
        self.include_long_range: bool = bool(include_long_range)

        # derived defaults
        if long_range_k is None:
            # heuristic: ~ n/5 long-range offsets, clipped to [1, 4]
            lrk = max(1, n_qubits // 5)
            long_range_k = min(lrk, 4)
        self.long_range_k: int = int(long_range_k)

        # choose long-range offsets (D_pool) deterministically, excluding nearest neighbor (d=1)
        # and avoiding duplicates due to symmetry (d and n-d).
        self.long_range_offsets: list[int] = (
            self._default_long_range_offsets(n_qubits, self.long_range_k) if self.include_long_range else []
        )

        # internal small coefficients for mixing (fixed, non-trainable)
        self._w_primary: float = 0.85
        self._w_aux: float = 0.15
        self._lr_scale: float = 0.6  # long-range angle is slightly weaker than local

        # hashing primes for deterministic feature-to-gate mapping (fixed constants)
        self._p1, self._p2, self._p3, self._p4, self._p5 = 37, 73, 11, 17, 19
        self._p6, self._p7 = 23, 29

    # -------------------------- helpers --------------------------
    def _default_long_range_offsets(self, n: int, k: int) -> list[int]:
        if n <= 2:
            return []
        # candidate offsets: odd, coprime with n, exclude 1 and n-1, deduplicate by symmetry
        cand = []
        seen = set()
        for d in range(2, n):
            if gcd(d, n) != 1:
                continue
            base = min(d, n - d)
            if base == 1 or base in seen:
                continue
            if base % 2 == 0 and n % 2 == 0:
                # prefer odd offsets for even n to reduce pattern overlaps
                continue
            seen.add(base)
            cand.append(base)
        cand.sort()
        # ensure at least one offset if possible
        if not cand:
            # fallback: take d=2 if available
            if n > 3:
                cand = [2]
            else:
                cand = []
        return cand[:k]

    def _mix_single(self, y: np.ndarray, i: int, c: int) -> float:
        # Linear mixing of two features, deterministic indices
        M = y.shape[0]
        idx1 = (i * self._p1 + c * self._p2) % M
        idx2 = (idx1 + self._p7) % M
        return self._w_primary * y[idx1] + self._w_aux * y[idx2]

    def _mix_pair(self, y: np.ndarray, i: int, j: int, c: int, t: int) -> float:
        # Linear mix for pairwise angle + small antisymmetric component
        M = y.shape[0]
        idx = (i * self._p3 + j * self._p4 + c * self._p5 + t * self._p6) % M
        idx_b = (idx + self._p7) % M
        base = self._w_primary * y[idx] + self._w_aux * y[idx_b]
        # antisymmetric add-on (still linear in y)
        ya = y[(i + c) % M]
        yb = y[(j + t) % M]
        return 0.9 * base + 0.1 * (ya - yb)

    def _apply_zx(self, theta: float, wz: int, wx: int) -> None:
        # Implement exp(-i theta/2 Z \otimes X) via H on X then IsingZZ then H on X
        qml.Hadamard(wires=wx)
        qml.IsingZZ(theta, wires=[wz, wx])
        qml.Hadamard(wires=wx)

    # ----------------------- feature map -------------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of the TriCycle-Lin-SD-ZXtiled feature map.
        The input data is a sample of MNIST image data, decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,), each value in [0.0, 1.0].
        """
        n = self.n_qubits
        if n <= 0:
            return

        # center to [-1, 1]
        y = 2.0 * x.astype(float) - 1.0

        # Cycle over channels; each cycle has two micro-steps
        for c in range(self.cycles):
            # Micro-step A: single-qubit linear encodings (channel cycling)
            for i in range(n):
                angle = self.alpha_single * self._mix_single(y, i=i, c=c)
                ch = c % 3
                if ch == 0:
                    qml.RZ(phi=angle, wires=i)
                elif ch == 1:
                    qml.RX(phi=angle, wires=i)
                else:
                    # split between Z and X
                    qml.RZ(phi=0.5 * angle, wires=i)
                    qml.RX(phi=0.5 * angle, wires=i)

            # Micro-step B: ZX entanglers
            if n >= 2:
                # Local nearest-neighbor ring, conflict-free parity alternates by cycle
                parity = c % 2
                for i in range(parity, n, 2):
                    j = (i + 1) % n
                    theta_loc = self.alpha_pair * self._mix_pair(y, i=i, j=j, c=c, t=0)
                    self._apply_zx(theta=theta_loc, wz=i, wx=j)

                # Long-range ZX with selected offsets; one matching per offset per cycle
                if self.include_long_range and self.long_range_offsets:
                    for d in self.long_range_offsets:
                        start = (c + d) % 2  # choose a matching based on cycle and offset
                        for i in range(start, n, 2):
                            j = (i + d) % n
                            if j == i:
                                continue
                            theta_lr = (self.alpha_pair * self._lr_scale) * self._mix_pair(
                                y, i=i, j=j, c=c, t=d
                            )
                            self._apply_zx(theta=theta_lr, wz=i, wx=j)
        # No measurements here; BaseFeatureMap manages device/QNode context.
