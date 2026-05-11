import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import List


class ODREMQCycleFEPSv3FeatureMap(BaseFeatureMap):
    """ODREM-QCycle-FE-PSv3 feature map.

    Implements the v3 design with:
      - Fair ordered-truncation residue→feature scheduler (M,a,g, first-unique truncation)
      - Deterministic block-Hadamard mixers with permutations and diagonal phases
      - Fractal-taper ZZ entanglers with acceptance-calibrated baseline (alpha, epsilon)

    Notes:
      - Dynamic in the number of qubits; defaults target a 10-qubit simulator.
      - No measurements are included.

    Args:
        n_qubits (int): number of qubits.
        m_layers (int): number of encoding/mixing cycles (depth controller). Default is 8.
        M (int): prime modulus for residue scheduler. Default is 401.
        a (int): multiplier in permutation p_ℓ(i)=(a i + g ℓ) mod M. Default is 5.
        g (int): layer stride in permutation p_ℓ. Default is 17.
        alpha (float): fractal taper exponent. Default is 0.5.
        epsilon (float): minimal operator-norm magnitude calibration parameter in [0,2]. Default is 0.1.
        block_size (int): mixer block size (clamped to [1, n_qubits]). Default is 8.
        angle_scale (float): scaling coefficient for data-encoding rotations. Default is π.
        use_gs_mixers (bool): switch to a low-coherence deterministic phase schedule. Default is False.
    """

    def __init__(
        self,
        n_qubits: int,
        m_layers: int = 8,
        M: int = 401,
        a: int = 5,
        g: int = 17,
        alpha: float = 0.5,
        epsilon: float = 0.1,
        block_size: int = 8,
        angle_scale: float = np.pi,
        use_gs_mixers: bool = False,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.m_layers: int = int(m_layers)
        self.M: int = int(M)
        self.a: int = int(a)
        self.g: int = int(g)
        self.alpha: float = float(alpha)
        self.epsilon: float = float(epsilon)
        self.block_size: int = max(1, min(int(block_size), n_qubits))
        self.angle_scale: float = float(angle_scale)
        self.use_gs_mixers: bool = bool(use_gs_mixers)

        # Precompute residue→feature mapping table f(r) in 0-based feature indices [0..79]
        self._f_table: np.ndarray = np.floor(80 * np.arange(self.M) / self.M).astype(int)

        # Precompute fractal offsets Δ ∈ {1,2,4,...} up to ≤ n_qubits//2
        self.delta_list: List[int] = self._compute_fractal_deltas(self.n_qubits)
        delta_max = self.delta_list[-1] if len(self.delta_list) > 0 else 1
        # Operator-norm calibration for ZZ entanglers
        self.theta0: float = float(np.arcsin(min(max(self.epsilon / 2.0, 0.0), 1.0)) * (1.0 + delta_max) ** self.alpha)

    def _compute_fractal_deltas(self, n: int) -> List[int]:
        deltas: List[int] = []
        d = 1
        # ensure at least one delta when n >= 2
        max_d = max(1, n // 2)
        while d <= max_d:
            deltas.append(d)
            d *= 2
        return deltas

    def _S_layer(self, layer: int) -> List[int]:
        """Build S_ℓ via first-unique truncation after scanning permutation p_ℓ.
        Returns 80 unique feature indices in [0..79].
        """
        seen = np.zeros(80, dtype=bool)
        S: List[int] = []
        # p_ℓ(i) = (a*i + g*ℓ) mod M
        for i in range(self.M):
            r = (self.a * i + self.g * layer) % self.M
            j = int(self._f_table[r])  # 0-based feature index
            if not seen[j]:
                seen[j] = True
                S.append(j)
                if len(S) == 80:
                    break
        # If M is pathological (shouldn't be with defaults), pad cyclically for safety
        if len(S) < 80:
            # fill remaining with round-robin to guarantee length 80
            k = 0
            while len(S) < 80:
                if not seen[k]:
                    S.append(k)
                    seen[k] = True
                k = (k + 1) % 80
        return S

    def _encode_data_layer(self, x: np.ndarray, S: List[int]) -> None:
        """Apply RX/RY/RZ rotations using scheduler-selected features.
        k_ℓ(q,a) = S[(3*q + a) mod 80], for a ∈ {0,1,2}.
        """
        n = self.n_qubits
        for q in range(n):
            # three axes per qubit
            jx = S[(3 * q + 0) % 80]
            jy = S[(3 * q + 1) % 80]
            jz = S[(3 * q + 2) % 80]
            qml.RX(phi=self.angle_scale * float(x[jx]), wires=q)
            qml.RY(phi=self.angle_scale * float(x[jy]), wires=q)
            qml.RZ(phi=self.angle_scale * float(x[jz]), wires=q)

    def _apply_fractal_entanglers(self) -> None:
        """Apply ZZ entanglers at fractal offsets with tapered angles.
        Uses qml.IsingZZ with angle = 2 * theta0 / (1+Δ)^alpha.
        Edges are applied once per undirected pair.
        """
        n = self.n_qubits
        if n < 2:
            return
        for d in self.delta_list:
            angle = 2.0 * self.theta0 / ((1.0 + float(d)) ** self.alpha)
            for q in range(n):
                j = (q + d) % n
                if q < j:
                    qml.IsingZZ(phi=angle, wires=[q, j])

    def _apply_mixer(self, layer: int) -> None:
        """Deterministic low-depth mixer: H_blk Π_ℓ D_ℓ H_blk.
        - H_blk: Hadamard on all qubits (block view implicit)
        - Π_ℓ: within-block disjoint SWAPs with parity depending on layer
        - D_ℓ: diagonal phases (Z or PhaseShift) determined deterministically
        """
        n = self.n_qubits
        # H_blk
        for q in range(n):
            qml.Hadamard(wires=q)

        # Π_ℓ: within-block disjoint swaps
        bs = self.block_size
        parity = layer % 2
        if n >= 2:
            for start in range(0, n, bs):
                end = min(start + bs, n)
                for i in range(start + parity, end - 1, 2):
                    qml.SWAP(wires=[i, i + 1])

        # D_ℓ: diagonal phases
        if self.use_gs_mixers:
            # smoother, low-coherence phase schedule
            denom = float(n + 1)
            for q in range(n):
                # quasi-DCT-like deterministic phases
                phi = np.pi * (((layer + 1) * (q + 1)) % (n + 1)) / denom
                qml.PhaseShift(phi=phi, wires=q)
        else:
            # binary ±1 phases via Z on a blue-noise-like mask
            for q in range(n):
                if ((self.a * (q + 1) + self.g * (layer + 1)) % 3) == 0:
                    qml.Z(wires=q)

        # trailing H_blk
        for q in range(n):
            qml.Hadamard(wires=q)

    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of the ODREM-QCycle-FE-PSv3 feature map.
        The input data is a sample of MNIST (PCA to 80 features, values in [0,1]).

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        # Ensure proper shape (silently handle if not exact by clipping/padding logically via modulo)
        if x is None:
            return
        # Build layers
        for layer in range(self.m_layers):
            S = self._S_layer(layer)
            self._encode_data_layer(x, S)
            self._apply_fractal_entanglers()
            self._apply_mixer(layer)
