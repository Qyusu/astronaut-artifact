import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import List, Optional, Iterable, Tuple
import math


class OGPSxP235CZPreSyncSWAPAlignPLFSRFeatureMap(BaseFeatureMap):
    """OGP-Sx-P235-CZ-PreSync-SWAPAlign-PLFSR feature map (refined).

    Deterministic, device-independent linear feature map for QSVM kernels.
    - Local uploads: RY/RZ with deterministic permutations and LFSR sign masks
    - Parity channel: explicit CNOT ladders that mix local parity onto tail qubits,
      apply a single-qubit RZ with a deterministic incommensurate scale, then uncompute
    - SWAPAlign: deterministic routing before CZ brickwork to diversify adjacency
    - CZ brickwork: two sublayers per repetition with order set by block parity

    Args:
        n_qubits (int): number of physical qubits Q.
        cz_layers_per_block (int, optional): number of CZ brickwork repetitions per block. Defaults to 2.
        extra_blocks (int, optional): additional blocks beyond the minimum B = ceil(F/(2Q)). Defaults to 0.
        use_dct (bool, optional): if True, use DCT-II for parity transform on even blocks; odd blocks use identity. Defaults to True.
    """

    def __init__(
        self,
        n_qubits: int,
        cz_layers_per_block: int = 2,
        extra_blocks: int = 0,
        use_dct: bool = True,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = int(n_qubits)
        self.cz_layers_per_block: int = int(max(1, cz_layers_per_block))
        self.extra_blocks: int = int(max(0, extra_blocks))
        self.use_dct: bool = bool(use_dct)

        # Fixed rotation scales (non-trainable)
        self.alpha_y: float = math.pi / 2.0
        self.alpha_z: float = math.pi / 3.0
        phi = (1.0 + math.sqrt(5.0)) / 2.0
        self.parity_alphas: Tuple[float, ...] = (
            math.pi / phi,
            math.pi / math.sqrt(7.0),
            math.pi / math.sqrt(11.0),
        )

        # Deterministic schedule params
        self._u_mod3: int = 2  # coprime to 3 for window cycle
        self._v_mod3: int = 1
        self._lcg_seed: int = 0xC0FFEE01  # for choosing parity alpha per block

        # Fixed seeds for channel-specific LFSR sign masks
        self._seed_lfsr_y: int = 0x1
        self._seed_lfsr_z: int = 0x5A5A5A5
        self._seed_lfsr_p: int = 0x7F7F7F

    # --------------------------- Helpers ---------------------------
    @staticmethod
    def _pick_coprime(cands: Iterable[int], m: int) -> int:
        for a in cands:
            if math.gcd(a, m) == 1:
                return a
        a = 2
        while True:
            if math.gcd(a, m) == 1:
                return a
            a += 1

    @staticmethod
    def _lcg_step(state: int) -> int:
        a = 1664525
        c = 1013904223
        return (a * state + c) % (2 ** 32)

    @staticmethod
    def _lfsr_left_step(state: int, nbits: int, taps_zi: Tuple[int, ...]) -> Tuple[int, int]:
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
        out: List[int] = []
        for _ in range(count):
            state, bit = OGPSxP235CZPreSyncSWAPAlignPLFSRFeatureMap._lfsr_left_step(state=state, nbits=nbits, taps_zi=taps_zi)
            out.append(1 if bit else -1)
        return out

    @staticmethod
    def _dct_ii(x: np.ndarray) -> np.ndarray:
        N = int(x.shape[0])
        if N == 0:
            return np.array([], dtype=float)
        out = np.zeros(N, dtype=float)
        n = np.arange(N, dtype=float)
        scale0 = math.sqrt(1.0 / N)
        scalek = math.sqrt(2.0 / N)
        for k in range(N):
            ck = scale0 if k == 0 else scalek
            out[k] = ck * np.sum(x * np.cos(math.pi / N * (n + 0.5) * k))
        return out

    # --------------------------- Core circuit ---------------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum feature map circuit.

        Args:
            x (np.ndarray): input data of shape (F,), values in [0,1].
        """
        F = int(x.shape[0])
        if F <= 0:
            return
        Q = int(self.n_qubits)
        if Q <= 0:
            return

        # Minimal number of blocks to cover features with RY/RZ uploads
        B_min = int(math.ceil(F / float(2 * Q)))
        B = B_min + self.extra_blocks

        # Permutation parameters (coprime to F)
        r = self._pick_coprime([3, 5, 7, 11, 13, 17, 19, 23], F)
        Delta = self._pick_coprime([7, 9, 13, 15, 17, 21, 25], F)
        t = 11 % F

        # Secondary neighbor-aligned offsets per block (deterministic)
        def tau_index(b: int, q: int) -> int:
            if (b % 2) == 0:
                base = (r * ((q + 1) % Q) + t + b * Delta) % F
                return (base + (b % F)) % F
            base = (r * ((q - 1) % Q) + t + b * Delta) % F
            return (base + ((2 * b) % F)) % F

        # Parity support-aware target index mapping τ^S
        def tauS_index(b: int, q: int, w: int) -> int:
            if w == 2:
                return (r * ((q + 1) % Q) + t + b * Delta + (3 * b) % F) % F
            if w == 3:
                return (r * (q % Q) + t + b * Delta + (5 * b + 1) % F) % F
            return (r * ((q + 2) % Q) + t + b * Delta + (7 * b + 2) % F) % F

        # LFSR sign masks sized for all placements B*Q
        total = B * Q
        signs_y = self._gen_lfsr_signs(count=total, nbits=31, taps_zi=(30, 27), seed=self._seed_lfsr_y)
        signs_z = self._gen_lfsr_signs(count=total, nbits=29, taps_zi=(28, 26), seed=self._seed_lfsr_z)
        signs_p = self._gen_lfsr_signs(count=total, nbits=23, taps_zi=(22, 17), seed=self._seed_lfsr_p)

        # Parity window cycle and alpha schedule
        window_choices = (2, 3, 5)
        lcg_state = self._lcg_seed

        # Blocks
        for b in range(B):
            # 1) Local uploads (RY then RZ)
            for q in range(Q):
                idx_sign = b * Q + q
                idx_y = int((r * q + t + b * Delta) % F)
                idx_z = int(tau_index(b=b, q=q))
                theta_y = float(self.alpha_y * signs_y[idx_sign] * float(x[idx_y]))
                theta_z = float(self.alpha_z * signs_z[idx_sign] * float(x[idx_z]))
                qml.RY(phi=theta_y, wires=q)
                qml.RZ(phi=theta_z, wires=q)

            # 2) Parity transform y_b = S_b x (linear, deterministic)
            if self.use_dct and (b % 2 == 0):
                y_b = self._dct_ii(x)
            else:
                y_b = x

            # 3) Tail selection on logical ring and axis pre-rotation Q_b|_{T_b}
            s_b = b % Q  # r_step=1 ensures gcd(r_step,Q)=1
            if (b % 2) == 0:
                offsets = list(range(1, Q, 2))  # odd offsets
            else:
                offsets = list(range(0, Q, 2))  # even offsets
            T_b = [((s_b + h) % Q) for h in offsets]

            # Axis pre-rotation on tails
            for tq in T_b:
                if (b % 2) == 0:
                    qml.Hadamard(wires=tq)
                else:
                    qml.S(wires=tq)
                    qml.Hadamard(wires=tq)

            # 4) Parity mixer + RZ on tails + uncompute
            # Choose window size and parity alpha for this block
            w_idx = (b * self._u_mod3 + self._v_mod3) % 3
            w_b = window_choices[w_idx]
            lcg_state = self._lcg_step(lcg_state)
            alpha_p_b = self.parity_alphas[int(lcg_state % len(self.parity_alphas))]

            for tq in T_b:
                # logical support window
                support = [((tq + k) % Q) for k in range(w_b)]
                # deduplicate while preserving order
                seen = set()
                supp_unique: List[int] = []
                for s in support:
                    if s not in seen:
                        seen.add(s)
                        supp_unique.append(s)
                if len(supp_unique) < 2:
                    # degenerate case: fallback to local parity RZ
                    idx_p = int(tauS_index(b=b, q=tq, w=w_b))
                    idx_sign = b * Q + tq
                    theta_p = float(alpha_p_b * signs_p[idx_sign] * float(y_b[idx_p]))
                    qml.RZ(phi=theta_p, wires=tq)
                else:
                    target = supp_unique[-1]
                    # mix parity onto target
                    for ctrl in supp_unique[:-1]:
                        if ctrl != target:
                            qml.CNOT(wires=[ctrl, target])
                    # parity phase
                    idx_p = int(tauS_index(b=b, q=tq, w=w_b))
                    idx_sign = b * Q + tq
                    theta_p = float(alpha_p_b * signs_p[idx_sign] * float(y_b[idx_p]))
                    qml.RZ(phi=theta_p, wires=target)
                    # uncompute
                    for ctrl in reversed(supp_unique[:-1]):
                        if ctrl != target:
                            qml.CNOT(wires=[ctrl, target])

            # 5) Axis post-rotation Q_b|_{T_b}^†
            for tq in T_b:
                if (b % 2) == 0:
                    qml.Hadamard(wires=tq)
                else:
                    qml.Hadamard(wires=tq)
                    qml.adjoint(qml.S)(wires=tq)

            # 6) Pre-CZ SWAPAlign routing
            if (b % 2) == 0:
                # even block: (0,1),(2,3),...
                for i in range(0, Q - 1, 2):
                    qml.SWAP(wires=[i, i + 1])
            else:
                # odd block: (1,2),(3,4),...
                for i in range(1, Q - 1, 2):
                    qml.SWAP(wires=[i, i + 1])

            # 7) CZ brickwork (repeat per block as specified)
            even_pairs = [(i, i + 1) for i in range(0, Q - 1, 2)]
            odd_pairs = [(i, i + 1) for i in range(1, Q - 1, 2)]
            for _ in range(self.cz_layers_per_block):
                if (b % 2) == 0:
                    for (i, j) in even_pairs:
                        qml.CZ(wires=[i, j])
                    for (i, j) in odd_pairs:
                        qml.CZ(wires=[i, j])
                else:
                    for (i, j) in odd_pairs:
                        qml.CZ(wires=[i, j])
                    for (i, j) in even_pairs:
                        qml.CZ(wires=[i, j])
