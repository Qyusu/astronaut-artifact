import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
import math
from typing import Dict, List


class OGPSxP235CZRSAlphaPCycFeatureMap(BaseFeatureMap):
    """OGP‑Sx‑P235‑CZ‑RS‑αpCyc: Single Parity Before CZ with Ring‑Step Tails and
    Block‑Cycled Parity Scale (Final Refinement).

    Deterministic, qubit‑agnostic feature map with:
    - Local uploads: RY then local RZ (angles linear in x)
    - Single conjugated parity RZ per block via CNOT ladders (no ancilla)
    - Fixed CZ brickwork sandwiched by a deterministic Clifford scrambler
    - Parity scale α_p alternates per block to diversify frequencies

    Args:
        n_qubits (int): number of qubits Q
        blocks (int | None): number of blocks B; if None, computed as ceil(F/(2Q)) from input x
        beta (float): global scale multiplier for all angles
        theta_max (float): clipping threshold for rotation angles
        lfsr_seed (int): base seed for deterministic LFSR sign masks
    """

    def __init__(
        self,
        n_qubits: int,
        blocks: int | None = None,
        beta: float = 1.0,
        theta_max: float = 5 * np.pi,
        lfsr_seed: int = 0xACE1,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.blocks: int | None = int(blocks) if blocks is not None else None
        self.beta: float = float(beta)
        self.theta_max: float = float(theta_max)
        self.lfsr_seed: int = int(lfsr_seed) & 0xFFFF or 1

        # Fixed angle coefficients (non-trainable)
        phi = (1.0 + math.sqrt(5.0)) / 2.0
        self.alpha_y: float = math.pi / 2.0
        self.alpha_z: float = math.pi / (2.0 * math.sqrt(2.0))
        self.alpha_p_even: float = math.pi / phi
        self.alpha_p_odd: float = math.pi / math.sqrt(7.0)

        # Deterministic seeds/params
        self._s0: int = 0  # parity tail start offset

        # Caches
        self._dct_cache: Dict[int, np.ndarray] = {}

    # --------------------- Linear transforms and helpers ---------------------
    def _dct_ii_matrix(self, F: int) -> np.ndarray:
        if F in self._dct_cache:
            return self._dct_cache[F]
        k = np.arange(F)[:, None]
        n = np.arange(F)[None, :]
        M = np.cos(np.pi * (n + 0.5) * k / F)
        M[0, :] *= 1.0 / math.sqrt(F)
        if F > 1:
            M[1:, :] *= math.sqrt(2.0 / F)
        self._dct_cache[F] = M
        return M

    @staticmethod
    def _gcd(a: int, b: int) -> int:
        while b:
            a, b = b, a % b
        return a

    @staticmethod
    def _primes_list() -> List[int]:
        return [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31]

    def _choose_coprime_prime(self, modulus: int, used: set | None = None) -> int:
        if used is None:
            used = set()
        for p in self._primes_list():
            if self._gcd(p, modulus) == 1 and p not in used:
                return p
        return 1 if modulus != 1 else 1

    # --------------------- Deterministic masks (LFSR) ---------------------
    def _lfsr16_step(self, state: int) -> int:
        # taps: 16,14,13,11 -> bits (0,2,3,5) in LSb indexing for XOR feedback
        bit = ((state >> 0) ^ (state >> 2) ^ (state >> 3) ^ (state >> 5)) & 1
        state = (state >> 1) | (bit << 15)
        return state & 0xFFFF

    def _lfsr_mask(self, length: int, seed: int) -> np.ndarray:
        state = seed & 0xFFFF or 1
        out = np.empty(length, dtype=float)
        for i in range(length):
            state = self._lfsr16_step(state)
            out[i] = 1.0 if (state & 1) else -1.0
        return out

    # --------------------- Parity ladders U_P^{(w)} ---------------------
    def _layer_even(self) -> None:
        Q = self.n_qubits
        if Q <= 1:
            return
        for i in range(0, Q, 2):
            j = (i + 1) % Q
            if i != j:
                qml.CNOT(wires=[i, j])

    def _layer_odd(self) -> None:
        Q = self.n_qubits
        if Q <= 1:
            return
        for i in range(1, Q, 2):
            j = (i + 1) % Q
            if i != j:
                qml.CNOT(wires=[i, j])

    def _apply_UP(self, w_step: int, s_b: int) -> None:
        # w=2: staggered adjacent layer chosen by s_b parity
        if w_step == 2:
            if (s_b % 2) == 0:
                self._layer_even()
            else:
                self._layer_odd()
        elif w_step == 3:
            self._layer_odd(); self._layer_even(); self._layer_odd()
        else:  # w_step == 5
            self._layer_odd(); self._layer_even(); self._layer_odd(); self._layer_even(); self._layer_odd()

    # --------------------- CZ brickwork and scrambler ---------------------
    def _apply_cz_brickwork(self, offset: int = 0) -> None:
        Q = self.n_qubits
        if Q <= 1:
            return
        a = offset % 2
        for i in range(a, Q - 1, 2):
            qml.CZ(wires=[i, i + 1])
        b = (1 - a) % 2
        for i in range(b, Q - 1, 2):
            qml.CZ(wires=[i, i + 1])

    def _apply_scrambler_C(self, b: int) -> None:
        Q = self.n_qubits
        # Local phase S^k with small deterministic k
        for q in range(Q):
            k = (b + 3 * q) % 4
            for _ in range(k):
                qml.S(wires=q)
        # Sparse SWAPs (disjoint)
        for i in range((b % 2), Q - 2, 4):
            qml.SWAP(wires=[i, i + 2])
        # Sparse CZs (self-inverse)
        for i in range(0, Q - 2, 3):
            qml.CZ(wires=[i, i + 2])

    def _apply_scrambler_C_dagger(self, b: int) -> None:
        Q = self.n_qubits
        for i in reversed(range(0, Q - 2, 3)):
            qml.CZ(wires=[i, i + 2])
        for i in reversed(range((b % 2), Q - 2, 4)):
            qml.SWAP(wires=[i, i + 2])
        for q in range(Q):
            k = (b + 3 * q) % 4
            inv_k = (4 - k) % 4
            for _ in range(inv_k):
                qml.S(wires=q)

    # --------------------- Core feature map ---------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit implementing OGP‑Sx‑P235‑CZ‑RS‑αpCyc.

        Args:
            x (np.ndarray): input data, shape (F,), typically F=80 with values in [0,1].
        """
        Q = self.n_qubits
        F = int(x.size)
        assert Q >= 1, "n_qubits must be >= 1"

        # Dynamic block count if not preset: B := ceil(F/(2Q))
        B = self.blocks if self.blocks is not None else int(math.ceil(F / max(1, 2 * Q)))
        B = max(1, B)

        # Preprocess: center and DCT-II for parity channel (linear, orthonormal)
        x_centered = x.astype(float) - 0.5
        D = self._dct_ii_matrix(F)
        y = D @ x_centered

        # Global scales
        aY = self.beta * self.alpha_y
        aZ = self.beta * self.alpha_z
        TH = self.theta_max

        # Deterministic index parameters
        usedF: set = set()
        usedQ: set = set()
        r_q = self._choose_coprime_prime(Q, usedQ)  # for s_b tail advance (mod Q)
        r_f = self._choose_coprime_prime(F, usedF)  # for sigma/tau linear maps (mod F)
        Delta = self._choose_coprime_prime(F, usedF)
        t_off = 1 % F
        delta = self._choose_coprime_prime(F, usedF)
        # δ_w per support size
        delta_w = {
            2: self._choose_coprime_prime(F, usedF),
            3: self._choose_coprime_prime(F, usedF),
            5: self._choose_coprime_prime(F, usedF),
        }

        # Sign masks per block/channel via LFSR
        def mask_channel(block_index: int, chan_id: int) -> np.ndarray:
            seed = (self.lfsr_seed ^ (block_index * 0x9E37) ^ (chan_id * 0x85EB)) & 0xFFFF
            if seed == 0:
                seed = 1
            return self._lfsr_mask(Q, seed)

        for b in range(B):
            # Parity scale alternation per block
            aP = self.beta * (self.alpha_p_even if (b % 2 == 0) else self.alpha_p_odd)

            # Support size cycle w_b ∈ {2,3,5}
            w_b = [2, 3, 5][b % 3]

            # Tail start and set T_b using ring step w_b
            s_b = (self._s0 + b * r_q) % Q
            T_b = set()
            if Q > 0:
                g = self._gcd(w_b, Q)
                Lcyc = Q // g
                for k in range(Lcyc):
                    T_b.add((s_b + k * w_b) % Q)

            # Masks
            mY = mask_channel(b, 1)
            mZ = mask_channel(b, 2)
            mP = mask_channel(b, 3)

            # Dedicated per-qubit scales (non-trainable, emulate dedicated parametrization)
            s_scale = np.array([2.0 ** (((b + q) % 3) - 1) for q in range(Q)], dtype=float)

            # Index maps
            sigma = np.array([(r_f * q + t_off + b * Delta) % F for q in range(Q)], dtype=int)
            d_b = (b * delta) % F
            tau = np.array([((r_f * ((q + 1) % Q) + t_off + b * Delta) % F + d_b) % F for q in range(Q)], dtype=int)

            dw = (b * delta_w[w_b]) % F
            if w_b == 2:
                tauS = np.array([((r_f * ((q + 1) % Q) + t_off + b * Delta) % F + dw) % F for q in range(Q)], dtype=int)
            elif w_b == 3:
                tauS = np.array([((r_f * q + t_off + b * Delta) % F + dw) % F for q in range(Q)], dtype=int)
            else:  # w_b == 5
                tauS = np.array([((r_f * ((q + 2) % Q) + t_off + b * Delta) % F + dw) % F for q in range(Q)], dtype=int)

            # Angles
            theta_y = np.zeros(Q, dtype=float)
            theta_z = np.zeros(Q, dtype=float)
            theta_p = np.zeros(Q, dtype=float)
            for q in range(Q):
                ty = mY[q] * aY * s_scale[q] * x_centered[sigma[q]]
                tz = mZ[q] * aZ * s_scale[q] * x_centered[tau[q]]
                m_tail = 1.0 if q in T_b else 0.0
                tp = mP[q] * aP * s_scale[q] * m_tail * y[tauS[q]]
                theta_y[q] = float(np.clip(ty, -TH, TH))
                theta_z[q] = float(np.clip(tz, -TH, TH))
                theta_p[q] = float(np.clip(tp, -TH, TH))

            # ----------------- Block unitary -----------------
            # Local upload: RY then local RZ
            for q in range(Q):
                if theta_y[q] != 0.0:
                    qml.RY(phi=theta_y[q], wires=q)
                if theta_z[q] != 0.0:
                    qml.RZ(phi=theta_z[q], wires=q)

            # Conjugated parity RZ: U_P^† RZ_parity U_P (here U_P is self-inverse)
            self._apply_UP(w_step=w_b, s_b=s_b)
            for q in range(Q):
                if theta_p[q] != 0.0:
                    qml.RZ(phi=theta_p[q], wires=q)
            self._apply_UP(w_step=w_b, s_b=s_b)

            # Scrambler‑sandwiched CZ brickwork
            self._apply_scrambler_C(b=b)
            self._apply_cz_brickwork(offset=b % 2)
            self._apply_scrambler_C_dagger(b=b)
