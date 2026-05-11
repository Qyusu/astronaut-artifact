import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import List


class ODREMKDPSFeatureMap(BaseFeatureMap):
    """ODREM-KD-PS (final): Orthogonal Re-upload with Clamped Kronecker Dither,
    Prime-Filter Permutations and Deterministic Coverage Fallbacks.

    Device-agnostic feature map with deterministic, per-n coverage fallback.

    Args:
        n_qubits (int): number of qubits
        depth (int, optional): number of re-upload layers (L0). Defaults to 20.
        provable_coverage (bool, optional): if True, use per-n construction to
            guarantee that all 80 features appear within the first ceil(80/(3n)) layers.
            Defaults to True.
        lambda_coeff (float, optional): global scale for data-encoding angles (\lambda). Defaults to 0.35.
        epsilon (float, optional): clamp for data-encoding angle schedules. Defaults to 0.03.
        theta0 (float, optional): base strength for ZZ entanglers. Defaults to np.pi/32.
        epsilon_theta (float, optional): clamp for entangler angle schedule. Defaults to 0.03.
        dense_entanglers (bool, optional): if True, apply ring and next-nearest neighbor
            entanglers every layer; otherwise alternate ring and NNN. Defaults to False.
    """

    # Fixed design constants (do not expose as __init__ args)
    N_FEAT: int = 80
    SLOTS: int = 240  # 3 * 80
    PRIME_M: int = 241
    PRIME_A: int = 5
    PRIME_B0: int = 7
    PRIME_S: int = 17
    # Dither seeds (irrational-related)
    ALPHA_Z: float = np.sqrt(2.0)
    ALPHA_X: float = (1.0 + np.sqrt(5.0)) / 2.0
    ALPHA_Y: float = np.sqrt(3.0)
    BETA: float = np.sqrt(5.0)

    def __init__(
        self,
        n_qubits: int,
        depth: int = 20,
        provable_coverage: bool = True,
        lambda_coeff: float = 0.35,
        epsilon: float = 0.03,
        theta0: float = np.pi / 32,
        epsilon_theta: float = 0.03,
        dense_entanglers: bool = False,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.depth: int = int(depth)
        self.provable_coverage: bool = bool(provable_coverage)
        self.lambda_coeff: float = float(lambda_coeff)
        self.epsilon: float = float(epsilon)
        self.theta0: float = float(theta0)
        self.epsilon_theta: float = float(epsilon_theta)
        self.dense_entanglers: bool = bool(dense_entanglers)

        # Precompute orthonormal DCT-II matrix Q (80x80)
        self._Q: np.ndarray = self._orthonormal_dct2(self.N_FEAT)

    # -------------------- helpers --------------------
    @staticmethod
    def _orthonormal_dct2(N: int) -> np.ndarray:
        # Orthonormal DCT-II basis matrix (N x N)
        Q = np.zeros((N, N), dtype=float)
        factor0 = 1.0 / np.sqrt(N)
        factor = np.sqrt(2.0 / N)
        for k in range(N):
            alpha = factor0 if k == 0 else factor
            n = np.arange(N, dtype=float)
            Q[k, :] = alpha * np.cos(np.pi / N * (n + 0.5) * k)
        return Q

    @staticmethod
    def _frac(x: float) -> float:
        # fractional part in [0,1)
        return float(x - np.floor(x))

    def _c_axis(self, ell: int) -> tuple:
        # Clamped dither schedules for Z, X, Y
        lam = self.lambda_coeff
        eps = self.epsilon
        cZ = lam * np.pi * (eps + (1.0 - 2.0 * eps) * self._frac(ell * self.ALPHA_Z))
        cX = lam * np.pi * (eps + (1.0 - 2.0 * eps) * self._frac(ell * self.ALPHA_X))
        cY = lam * np.pi * (eps + (1.0 - 2.0 * eps) * self._frac(ell * self.ALPHA_Y))
        return cZ, cX, cY

    def _theta_layer(self, ell: int) -> float:
        # Clamped dither schedule for entangler
        eps = self.epsilon_theta
        return self.theta0 * (eps + (1.0 - 2.0 * eps) * self._frac(ell * self.BETA))

    def _prime_filtered_perm(self, K: int, ell: int) -> List[int]:
        # Affine map p_ell(i) = (a i + b_ell) mod M, filter p_ell(i) < K
        a = self.PRIME_A
        M = self.PRIME_M
        b = (self.PRIME_B0 + self.PRIME_S * ell) % M
        seq = []
        for i in range(M):
            p = (a * i + b) % M
            if p < K:
                seq.append(int(p))
            if len(seq) == K:
                break
        # seq is a permutation of {0..K-1}
        return seq

    def _build_S_list(self, n_layers: int) -> List[List[int]]:
        # Build S_ell permutations for each layer (length = SLOTS)
        S_list: List[List[int]] = []
        n = self.n_qubits
        L_min = int(np.ceil(self.N_FEAT / (3.0 * n))) if self.provable_coverage else 0
        for ell in range(n_layers):
            U = self._prime_filtered_perm(self.SLOTS, ell)  # canonical device-agnostic sequence
            if self.provable_coverage and ell < L_min:
                # Build head covering a disjoint feature block B_ell of size <= 3n
                head: List[int] = []
                start = ell * 3 * n
                end = min(self.N_FEAT, (ell + 1) * 3 * n)
                block = list(range(start, end))
                # Map k -> feature f with axis = k % 3; encode slot as axis*80 + f
                for k in range(3 * n):
                    if k < len(block):
                        f = block[k]
                        axis = k % 3
                        head.append(axis * self.N_FEAT + f)
                    else:
                        break
                # Pad head to length 3n with unused entries from U
                used = set(head)
                for u in U:
                    if len(head) >= 3 * n:
                        break
                    if u not in used:
                        head.append(u)
                        used.add(u)
                # Complete S_ell by appending the remaining entries from U not in head
                rest = [u for u in U if u not in used]
                S = head + rest
            else:
                S = U
            S_list.append(S)
        return S_list

    # -------------------- main circuit --------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create the ODREM-KD-PS feature map circuit.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        # Ensure x has length 80 (pad/crop deterministically)
        x = np.asarray(x, dtype=float).ravel()
        if x.size < self.N_FEAT:
            x = np.pad(x, (0, self.N_FEAT - x.size), mode="constant", constant_values=0.0)
        elif x.size > self.N_FEAT:
            x = x[: self.N_FEAT]

        # Orthogonal preprocessing y = Q x (DCT-II)
        y = self._Q @ x

        # Build layer-wise slot permutations (S_ell)
        S_layers = self._build_S_list(self.depth)

        n = self.n_qubits
        # Apply layers
        for ell in range(self.depth):
            cZ, cX, cY = self._c_axis(ell)
            S_ell = S_layers[ell]

            # Single-qubit data re-uploading: 3 slots per qubit in fixed Z->X->Y order
            for q in range(n):
                kZ = 3 * q + 0
                kX = 3 * q + 1
                kY = 3 * q + 2

                vZ = S_ell[kZ] % self.N_FEAT
                vX = S_ell[kX] % self.N_FEAT
                vY = S_ell[kY] % self.N_FEAT

                phiZ = cZ * y[vZ]
                phiX = cX * y[vX]
                phiY = cY * y[vY]

                qml.RZ(phi=phiZ, wires=q)
                qml.RX(phi=phiX, wires=q)
                qml.RY(phi=phiY, wires=q)

            # Entangling layer: local and shallow; ring and/or NNN per layer
            theta = self._theta_layer(ell)
            angle = 2.0 * theta  # MultiRZ implements exp(-i angle/2 Z⊗Z)

            def ring_pairs(m: int):
                return [(i, (i + 1) % m) for i in range(m)]

            def nnn_pairs(m: int):
                return [(i, (i + 2) % m) for i in range(m)]

            if self.dense_entanglers:
                pairs = ring_pairs(n) + nnn_pairs(n)
            else:
                if ell % 2 == 0:
                    pairs = ring_pairs(n)
                else:
                    pairs = nnn_pairs(n)

            for i, j in pairs:
                qml.MultiRZ(theta=angle, wires=[i, j])
