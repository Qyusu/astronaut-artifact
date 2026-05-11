import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import Iterable, List, Optional, Tuple
import math


class OGPSxP235CZPreSyncSWAPOutPLFSRDScaleFeatureMap(BaseFeatureMap):
    """OGP-Sx-P235-CZ-PreSync-SWAPOut-PLFSR-DScale feature map.

    Deterministic, depth-controlled, parity-augmented linear feature map with:
    - Uploads via RY/RZ with diagonal scaling D_x
    - Structured MultiRZ parity injections with deterministic window sizes
    - CZ brickwork entanglement and post-block SWAP ring shifts
    - Deterministic LFSR sign masks and incommensurate parity multipliers
    - Device-independent logical-ring definition (maps logical lanes to physical wires modulo n_qubits)

    Args:
        n_qubits (int): number of physical qubits
        omega_max (int, optional): max parity window support used to set logical lane count Q0 = ceil(F/omega_max). Defaults to 5.
        cz_layers_per_block (int, optional): number of CZ brickwork sublayers per block (1 or 2 recommended). Defaults to 2.
        extra_blocks (int, optional): additional repeats of the fundamental block depth beyond minimal B. Defaults to 0.
        use_dct (bool, optional): if True, use DCT-II as the orthonormal transform S_b for parity input on even blocks; odd blocks use identity. Defaults to True.
        q95_upload (Optional[np.ndarray], optional): offline 95th percentiles per feature for upload scaling (D_x). If None, assumes 1.0. Defaults to None.
        q95_parity (Optional[np.ndarray], optional): offline 95th percentiles per feature for parity scaling (D_p). If None, assumes 1.0. Defaults to None.

    Notes:
        - The circuit contains no measurements; it is suitable for kernel methods.
        - All angles are deterministic linear functions of x; there are no trainable parameters.
    """

    def __init__(
        self,
        n_qubits: int,
        omega_max: int = 5,
        cz_layers_per_block: int = 2,
        extra_blocks: int = 0,
        use_dct: bool = True,
        q95_upload: Optional[np.ndarray] = None,
        q95_parity: Optional[np.ndarray] = None,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.omega_max: int = int(max(1, omega_max))
        self.cz_layers_per_block: int = int(max(1, cz_layers_per_block))
        self.extra_blocks: int = int(max(0, extra_blocks))
        self.use_dct: bool = bool(use_dct)

        # Offline scaling inputs (95th percentiles). If None, treated as ones at call time
        self.q95_upload: Optional[np.ndarray] = q95_upload
        self.q95_parity: Optional[np.ndarray] = q95_parity

        # Fixed encoding multipliers
        self.alpha_y: float = math.pi / 2.0
        self.alpha_z: float = math.pi / (2.0 * math.sqrt(2.0))
        # Parity multipliers set (incommensurate)
        phi = (1.0 + math.sqrt(5.0)) / 2.0
        self.parity_alphas: Tuple[float, ...] = (
            math.pi / phi,
            math.pi / math.sqrt(7.0),
            math.pi / math.sqrt(11.0),
        )
        self.alpha_p_global: float = float(max(self.parity_alphas))

        # Angle cap for scaling
        self.theta_max: float = math.pi / 4.0

        # Deterministic schedule for parity window sizes per block
        self.window_choices: Tuple[int, ...] = (2, 3, 5)
        self._u_mod3: int = 2  # coprime to 3
        self._v_mod3: int = 1

        # Ring step for T_b selection
        self.s0: int = 0
        self.r_ring_default: int = 1  # gcd(1, Q0) = 1 always

        # Seeds for deterministic generators (fixed constants)
        self._seed_lfsr_y: int = 0x1
        self._seed_lfsr_z: int = 0x5A5A5A5
        self._seed_lfsr_p: int = 0x7F7F7F
        self._lcg_seed: int = 0xC0FFEE01

    # --------------------------- Helper utilities ---------------------------
    @staticmethod
    def _pick_coprime(base_candidates: Iterable[int], modulus: int) -> int:
        for a in base_candidates:
            if math.gcd(a, modulus) == 1:
                return a
        # fallback: search sequentially from 2 upward
        a = 2
        while True:
            if math.gcd(a, modulus) == 1:
                return a
            a += 1

    @staticmethod
    def _dct_ii(x: np.ndarray) -> np.ndarray:
        # Orthonormal DCT-II (type-II) with unitary scaling
        N = int(x.shape[0])
        out = np.zeros_like(x, dtype=float)
        if N == 0:
            return out
        scale0 = math.sqrt(1.0 / N)
        scalek = math.sqrt(2.0 / N)
        n = np.arange(N, dtype=float)
        for k in range(N):
            ck = scale0 if k == 0 else scalek
            out[k] = ck * np.sum(x * np.cos(math.pi / N * (n + 0.5) * k))
        return out

    @staticmethod
    def _lcg_step(state: int) -> int:
        # 32-bit LCG (Numerical Recipes)
        a = 1664525
        c = 1013904223
        m = 2 ** 32
        return (a * state + c) % m

    @staticmethod
    def _lfsr_left_step(state: int, nbits: int, taps_zi: Tuple[int, ...]) -> Tuple[int, int]:
        # Fibonacci LFSR with left shift. taps_zi: zero-indexed positions
        # Returns (new_state, output_bit). Output bit is the newly injected LSB
        newbit = 0
        for pos in taps_zi:
            newbit ^= (state >> pos) & 1
        mask = (1 << nbits) - 1
        state = ((state << 1) & mask) | newbit
        return state, newbit

    @staticmethod
    def _gen_lfsr_signs(count: int, nbits: int, taps_zi: Tuple[int, ...], seed: int) -> List[int]:
        state = seed & ((1 << nbits) - 1)
        if state == 0:
            state = 1
        signs: List[int] = []
        for _ in range(count):
            state, bit = OGPSxP235CZPreSyncSWAPOutPLFSRDScaleFeatureMap._lfsr_left_step(state=state, nbits=nbits, taps_zi=taps_zi)
            signs.append(1 if bit == 1 else -1)
        return signs

    # --------------------------- Core circuit ---------------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map for input sample x (shape (F,)).

        Args:
            x (np.ndarray): input data shape is (F,), original PCA-compressed MNIST features in [0,1].
        """
        F = int(x.shape[0])
        if F <= 0:
            return

        # Logical lane count and block depth
        Q0: int = int(math.ceil(F / float(self.omega_max)))
        # minimal B s.t. 2*Q0*B >= F, plus optional extra blocks
        B_min = int(math.ceil(F / float(2 * Q0)))
        B = B_min + self.extra_blocks

        # Prepare diagonal scalings D_x and D_p based on q95 percentiles (deterministic)
        q95_u = self.q95_upload if (self.q95_upload is not None and len(self.q95_upload) == F) else np.ones(F, dtype=float)
        q95_p = self.q95_parity if (self.q95_parity is not None and len(self.q95_parity) == F) else np.ones(F, dtype=float)
        # Avoid division by zero
        q95_u = np.where(q95_u <= 0.0, 1.0, q95_u)
        q95_p = np.where(q95_p <= 0.0, 1.0, q95_p)
        d_vec = np.minimum(1.0, self.theta_max / (self.alpha_y * q95_u))
        p_vec = np.minimum(1.0, self.theta_max / (self.alpha_p_global * q95_p))

        # Permutation maps parameters chosen coprime to F deterministically
        coprime_pool = [3, 5, 7, 11, 13, 17, 19, 23]
        r = self._pick_coprime(coprime_pool, F)
        r2 = self._pick_coprime(coprime_pool[1:] + [29, 31], F)
        r3 = self._pick_coprime(coprime_pool[2:] + [37, 41], F)
        # Shifts also coprime (for progression across blocks)
        Delta = self._pick_coprime([7, 9, 13, 15, 17, 21], F)
        Delta2 = self._pick_coprime([9, 11, 13, 19, 25], F)
        Delta3 = self._pick_coprime([13, 17, 19, 23, 27], F)
        # constant offsets
        t = 11 % F
        t2 = 17 % F
        t3 = 19 % F

        # LFSR sign masks: lengths needed up to index (B*Q0)
        total_indices = B * Q0
        # Taps (zero-indexed) for maximal-length sets
        signs_y = self._gen_lfsr_signs(count=total_indices, nbits=31, taps_zi=(30, 27), seed=self._seed_lfsr_y)
        signs_z = self._gen_lfsr_signs(count=total_indices, nbits=29, taps_zi=(28, 26), seed=self._seed_lfsr_z)
        signs_p = self._gen_lfsr_signs(count=total_indices, nbits=23, taps_zi=(22, 17), seed=self._seed_lfsr_p)

        # LCG for choosing parity alpha per block
        lcg_state = self._lcg_seed

        # Ring parameters
        r_ring = self.r_ring_default  # gcd(1, Q0)=1

        Q = self.n_qubits
        wires_all = list(range(Q))

        # Main blocks
        for b in range(B):
            # PreSync: alternating Hadamards to increase Clifford content
            for q in range(Q0):
                phys = q % Q
                if ((q + b) % 2) == 0:
                    qml.Hadamard(wires=phys)

            # Uploads: local RY and RZ with permutations and LFSR signs
            for q in range(Q0):
                phys = q % Q
                idx_sign = b * Q0 + q
                # sigma_b and tau_b (mod F)
                idx_y = int((r * q + t + b * Delta) % F)
                idx_z = int((r2 * q + t2 + b * Delta2) % F)
                # angles
                phi_y = float(self.alpha_y * signs_y[idx_sign] * d_vec[idx_y] * float(x[idx_y]))
                phi_z = float(self.alpha_z * signs_z[idx_sign] * d_vec[idx_z] * float(x[idx_z]))
                qml.RY(phi=phi_y, wires=phys)
                qml.RZ(phi=phi_z, wires=phys)

            # Parity preparation input y_b = S_b D_p x
            dx_par = p_vec * x
            if self.use_dct and (b % 2 == 0):
                y_b = self._dct_ii(dx_par)
            else:
                y_b = dx_par

            # Choose parity multiplier alpha_p(b) deterministically
            lcg_state = self._lcg_step(lcg_state)
            alpha_p_b = self.parity_alphas[int(lcg_state % len(self.parity_alphas))]

            # Tail set selection T_b on logical ring
            s_b = (self.s0 + b * r_ring) % Q0
            parity_class = b % 2  # even/odd alternation
            T_b: List[int] = [q for q in range(Q0) if ((q - s_b) % 2) == parity_class]

            # Window schedule w_b from {2,3,5}
            w_idx = (b * self._u_mod3 + self._v_mod3) % 3
            w_b = self.window_choices[w_idx]

            # Parity injections (MultiRZ over window starting at q in T_b)
            for q in T_b:
                idx_sign = b * Q0 + q
                idx_p = int((r3 * q + t3 + b * Delta3) % F)
                phi_p = float(alpha_p_b * signs_p[idx_sign] * float(y_b[idx_p]))
                # Determine logical window of size w_b on ring and map to physical wires; deduplicate to avoid self-targeting
                logical_wires = [((q + k) % Q0) for k in range(w_b)]
                phys_wires_ordered: List[int] = []
                for lw in logical_wires:
                    pw = lw % Q
                    if len(phys_wires_ordered) == 0 or pw not in phys_wires_ordered:
                        phys_wires_ordered.append(pw)
                if len(phys_wires_ordered) >= 2:
                    qml.MultiRZ(theta=phi_p, wires=phys_wires_ordered)
                else:
                    # Fallback to local RZ when window collapses on single physical wire
                    qml.RZ(phi=phi_p, wires=phys_wires_ordered[0])

            # CZ brickwork entanglement (1-2 sublayers)
            for layer in range(self.cz_layers_per_block):
                offset = layer % 2  # 0: (0,1),(2,3),... ; 1: (1,2),(3,4),...
                start = offset
                while start + 1 < Q0:
                    p0 = (start) % Q
                    p1 = (start + 1) % Q
                    if p0 != p1:
                        qml.CZ(wires=[p0, p1])
                    start += 2

            # Post-block scrambler W_b: alternating Hadamards on complementary pattern
            for q in range(Q0):
                phys = q % Q
                if ((q + b) % 2) == 1:
                    qml.Hadamard(wires=phys)

            # SWAPOut: nearest-neighbor ring swaps on physical device to reshuffle lanes
            for i in range(0, Q, 2):
                j = (i + 1) % Q
                if i != j:
                    qml.SWAP(wires=[i, j])
