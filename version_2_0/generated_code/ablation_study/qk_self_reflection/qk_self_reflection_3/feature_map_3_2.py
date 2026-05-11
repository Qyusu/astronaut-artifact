import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from math import gcd
from typing import List, Tuple


class CSCRAMOGPSxFeatureMap(BaseFeatureMap):
    """C‑SCRAM OGP‑Sx: Orthogonal Parity Lift with Scale Dither (Final Refinement).

    Deterministic QSVM feature map with:
    - Local linear uploads (RY/RZ)
    - Parity lift via CNOT ladders U_P (conjugated RZ)
    - Brickwork CZ entangler conjugated by a tiny Clifford scrambler
    - Orthonormal transform ensemble for parity inputs {I, DCT-II, Block-Hadamard}
    - Deterministic balanced sign masks from an LFSR (m-sequence)

    Angles are strictly linear in coordinates: theta = alpha * sign * coordinate.
    Works for any number of qubits (Q = n_qubits). Default evaluation: Q=10.
    """

    def __init__(
        self,
        n_qubits: int,
        r: int = 13,
        Delta: int = 21,
        delta: int = 7,
        masks_seed: int = 2024,
        use_parity_mix: bool = True,
        strength_y: float = 1.0,
        strength_z: float = 1.0,
        strength_p: float = 1.0,
    ) -> None:
        """Initialize the OGP-Sx feature map.

        Args:
            n_qubits (int): number of qubits Q.
            r (int, optional): coprime multiplier for sigma index map. Defaults to 13.
            Delta (int, optional): block stride for sigma map. Defaults to 21.
            delta (int, optional): parity shift for tau map. Defaults to 7.
            masks_seed (int, optional): integer seed for deterministic LFSR sign masks. Defaults to 2024.
            use_parity_mix (bool, optional): if True, alternate blocks using transformed parity inputs and raw x. Defaults to True.
            strength_y (float, optional): global scale multiplier for RY angles. Defaults to 1.0.
            strength_z (float, optional): global scale multiplier for RZ (local) angles. Defaults to 1.0.
            strength_p (float, optional): global scale multiplier for parity angles. Defaults to 1.0.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits

        # Index-map hyperparameters (validated per input dimension F)
        self._r_pref: int = int(r)
        self._Delta_pref: int = int(Delta)
        self._delta_pref: int = int(delta)
        self._t_offset: int = 0

        # Deterministic sign mask seed
        self._seed: int = int(masks_seed) & 0xFFFFFFFF

        # Parity mixing schedule flag
        self._use_parity_mix: bool = bool(use_parity_mix)

        # Fixed non-trainable base scales (design constants)
        self._alpha_y_base: float = np.pi               # alpha_y
        self._alpha_z_base: float = np.pi / np.sqrt(2)  # alpha_z
        # parity scales per transform (incommensurate set)
        phi = (1.0 + np.sqrt(5.0)) / 2.0
        self._alpha_p_bases: List[float] = [
            np.pi / phi,            # for S0 (Identity)
            np.pi / np.sqrt(3.0),   # for S1 (DCT-II)
            np.pi / np.e,           # for S2 (Block-Hadamard)
        ]

        # Optional global multipliers (kept at 1.0 by default)
        self._gain_y: float = float(strength_y)
        self._gain_z: float = float(strength_z)
        self._gain_p: float = float(strength_p)

        # Scrambler schedule (tiny, conservative): alternate I and H_alt (H on even wires)
        self._scramble_schedule: List[str] = ["I", "Halt"]

    # ----------------------- utilities -----------------------
    def _choose_coprime(self, F: int, preferred: int) -> int:
        if gcd(preferred, F) == 1:
            return preferred
        for v in [5, 7, 9, 11, 13, 17, 19, 23, 29, 31, 37]:
            if gcd(v, F) == 1:
                return v
        return 1

    def _dct2_orthonormal(self, n: int) -> np.ndarray:
        # Orthonormal DCT-II (rows orthonormal)
        C = np.zeros((n, n), dtype=float)
        factor0 = np.sqrt(1.0 / n)
        factor = np.sqrt(2.0 / n)
        j = np.arange(n, dtype=float)
        for k in range(n):
            if k == 0:
                C[k, :] = factor0 * np.cos((np.pi / n) * (j + 0.5) * 0.0)
            else:
                C[k, :] = factor * np.cos((np.pi / n) * (j + 0.5) * k)
        return C

    def _block_hadamard(self, n: int) -> np.ndarray:
        # Block-diagonal H2 along the diagonal -> orthonormal for any n
        H = np.eye(n, dtype=float)
        h2 = (1.0 / np.sqrt(2.0)) * np.array([[1.0, 1.0], [1.0, -1.0]], dtype=float)
        i = 0
        while i + 1 < n:
            H[i:i+2, i:i+2] = h2
            i += 2
        return H

    def _build_transforms(self, F: int) -> List[np.ndarray]:
        # Ensemble {I, DCT-II, Block-Hadamard}
        S0 = np.eye(F, dtype=float)
        S1 = self._dct2_orthonormal(F)
        S2 = self._block_hadamard(F)
        return [S0, S1, S2]

    def _lfsr_bits(self, length: int, seed: int, taps: Tuple[int, ...]) -> np.ndarray:
        # 32-bit LFSR, taps are 1-based bit positions (e.g., (32,22,2,1))
        reg = seed if seed != 0 else 0xACE1
        out = np.empty(length, dtype=np.int8)
        for i in range(length):
            bit = 0
            for t in taps:
                bit ^= (reg >> (t - 1)) & 1
            reg = ((reg >> 1) | (bit << 31)) & 0xFFFFFFFF
            out[i] = 1 if (reg & 1) else 0
        return out

    def _make_sign_masks(self, B: int, Q: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        L = B * Q
        # Use different taps/seed offsets for decorrelation across masks
        bits_y = self._lfsr_bits(L, (self._seed ^ 0x9E3779B1) & 0xFFFFFFFF, (32, 22, 2, 1))
        bits_z = self._lfsr_bits(L, (self._seed ^ 0x243F6A88) & 0xFFFFFFFF, (32, 30, 26, 25))
        bits_p = self._lfsr_bits(L, (self._seed ^ 0xB7E15162) & 0xFFFFFFFF, (32, 28, 27, 1))
        s_y = (2 * bits_y - 1).reshape(B, Q)
        s_z = (2 * bits_z - 1).reshape(B, Q)
        s_p = (2 * bits_p - 1).reshape(B, Q)
        return s_y.astype(np.int8), s_z.astype(np.int8), s_p.astype(np.int8)

    def _ladder(self, kind: str, reverse: bool = False) -> None:
        # kind in {"even","odd"}; nearest-neighbor CNOTs on a ring
        Q = self.n_qubits
        start = 0 if kind == "even" else 1
        for i in range(start, start + Q, 2):
            a = i % Q
            b = (i + 1) % Q
            ctrl, tgt = (b, a) if reverse else (a, b)
            if Q > 1:
                qml.CNOT(wires=[ctrl, tgt])

    def _UP(self) -> None:
        # U_P = L_odd L_even L_odd
        self._ladder("odd", reverse=False)
        self._ladder("even", reverse=False)
        self._ladder("odd", reverse=False)

    def _scrambler(self, tag: str) -> None:
        # tag in {"I","Halt"}; Halt applies H on even wires
        if tag == "Halt":
            for w in range(0, self.n_qubits, 2):
                qml.H(wires=w)
        # tag == "I": do nothing

    def _entangler(self, b: int) -> None:
        # Two-sublayer brickwork CZ on ring, parity toggled by block index
        Q = self.n_qubits
        if Q < 2:
            return
        start = b % 2
        for i in range(start, start + Q, 2):
            a = i % Q
            t = (i + 1) % Q
            qml.CZ(wires=[a, t])

    # ----------------------- main feature map -----------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of the OGP-Sx feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (F,).
        """
        F = int(x.shape[0])
        Q = self.n_qubits
        B = int(np.ceil(F / (2 * Q)))

        # Validate/choose coprime parameters for index maps
        r = self._choose_coprime(F, self._r_pref)
        Delta = self._choose_coprime(F, self._Delta_pref)
        delta = self._choose_coprime(F, self._delta_pref)
        t0 = self._t_offset % F

        # Fixed scales (with optional global gains)
        alpha_y = self._gain_y * self._alpha_y_base
        alpha_z = self._gain_z * self._alpha_z_base
        alpha_p_list = [self._gain_p * a for a in self._alpha_p_bases]

        # Deterministic sign masks
        s_y, s_z, s_p = self._make_sign_masks(B, Q)

        # Build transform ensemble and transformed coordinates
        S_list = self._build_transforms(F)
        Y_list = [S @ x for S in S_list]
        K = len(S_list)

        # Index maps
        def sigma(b: int, q: int) -> int:
            return (r * q + t0 + b * Delta) % F

        def tau(b: int, q: int) -> int:
            return (sigma(b, (q + 1) % Q) + (b * delta) % F) % F

        # Block schedule for transform selection and parity mixing
        # k_b cycles through transforms; p_b alternates if enabled
        def k_of_b(b: int) -> int:
            return b % K

        def p_mix(b: int) -> int:
            return 1 if (self._use_parity_mix and (b % 2 == 0)) else 0

        # Construct blocks
        for b in range(B):
            kb = k_of_b(b)
            mix_flag = p_mix(b)
            # Local uploads per qubit
            for q in range(Q):
                idx_y = sigma(b, q)
                idx_z = tau(b, q)
                theta_y = float(alpha_y * s_y[b, q] * x[idx_y])
                phi_z = float(alpha_z * s_z[b, q] * x[idx_z])
                qml.RZ(phi=phi_z, wires=q)
                qml.RY(phi=theta_y, wires=q)

            # Parity-lifted RZ via U_P conjugation
            if mix_flag == 1:
                # use transformed coordinates for parity
                coords = Y_list[kb]
            else:
                # use raw x (identity transform implicitly)
                coords = x
            alpha_p = float(alpha_p_list[kb])
            angles_parity = [float(alpha_p * s_p[b, q] * coords[tau(b, q)]) for q in range(Q)]

            # Implement U_P^\dagger RZ(...) U_P by applying U_P, RZ, adjoint(U_P)
            self._UP()
            for q in range(Q):
                qml.RZ(phi=angles_parity[q], wires=q)
            qml.adjoint(self._UP)()

            # Conjugated brickwork entangler
            scr_tag = self._scramble_schedule[b % len(self._scramble_schedule)]
            self._scrambler(scr_tag)
            self._entangler(b)
            qml.adjoint(self._scrambler)(scr_tag)
