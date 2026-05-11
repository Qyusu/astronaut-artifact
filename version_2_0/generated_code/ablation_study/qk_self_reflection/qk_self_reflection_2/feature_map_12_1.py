import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from math import gcd, sqrt
from typing import List, Tuple


class HCXXZEchoLatinLCGFeatureMap(BaseFeatureMap):
    """HC‑XXZ‑Echo‑Latin‑LCG feature map.

    Fixed-depth, device-independent, deterministic feature map with:
    - Head-conditioned encoders
    - In-encoder Z and XX phases from linear forms of the input
    - Ancilla–work echo (Z and ZZ phases with opposite sign)
    - Latin-scheduled controlled-X taps
    - Deterministic low-coherence LCG masks (sparse ±1 with small fan-in)

    Args:
        n_qubits (int): number of qubits
        layers (int): encoder depth (recommended 1..3; default 2)
        heads (int): number of heads (small integer; default 4)
        latin_J (int): number of Latin X-tap offsets per side (coverage multiplicity; default 2)
        expander_degree (int): number of additional sparse expander matchings per layer (0..2; default 1)
        strength (float): global multiplicative scale on all data angles (default 1.0)
    """

    def __init__(
        self,
        n_qubits: int,
        layers: int = 2,
        heads: int = 4,
        latin_J: int = 2,
        expander_degree: int = 1,
        strength: float = 1.0,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.layers: int = max(1, int(layers))
        self.heads: int = max(1, int(heads))
        self.latin_J: int = max(1, int(latin_J))
        self.expander_degree: int = max(0, int(expander_degree))
        self.strength: float = float(strength)

        # wire layout: 1 ancilla + remaining work qubits (device independent)
        self.ancilla: int = 0
        self.work_wires: List[int] = list(range(1, max(1, self.n_qubits)))

        # base scales (conservative; help avoid kernel concentration)
        base_cycle = [1.0, 0.5, 1.0 / sqrt(2.0)]
        # single-qubit encoder scales (cyclic and incommensurate across axes)
        self.alpha_z = [(np.pi / 8.0) * base_cycle[(l + 0) % 3] for l in range(self.layers)]
        self.alpha_x = [(np.pi / 8.0) * base_cycle[(l + 1) % 3] for l in range(self.layers)]
        self.alpha_y = [(np.pi / 8.0) * base_cycle[(l + 2) % 3] for l in range(self.layers)]
        # two-qubit in-encoder scales
        beta_z0 = np.pi / 64.0
        beta_x0 = np.pi / 120.0
        self.beta_z = [beta_z0 * base_cycle[l % 3] for l in range(self.layers)]
        self.beta_x = [beta_x0 * base_cycle[(l + 1) % 3] for l in range(self.layers)]
        # ancilla echo and X-tap scales
        self.delta_x = np.pi / 144.0  # Latin CRX taps
        self.delta_aa = np.pi / 32.0  # optional ancilla self-phase scale (not used as a gate here)
        self.delta_c = beta_z0 / 4.0  # ancilla Z coin
        self.delta_cw = beta_z0 / 4.0  # ancilla–work ZZ coupling

    # ------------------------
    # Deterministic utilities
    # ------------------------
    @staticmethod
    def _coprime_stride(n: int) -> int:
        if n <= 2:
            return 1
        for s in range(2, n + 2):
            if gcd(s, n) == 1:
                return s
        return 1

    @staticmethod
    def _is_prime(num: int) -> bool:
        if num <= 1:
            return False
        if num <= 3:
            return True
        if num % 2 == 0 or num % 3 == 0:
            return False
        i = 5
        while i * i <= num:
            if num % i == 0 or num % (i + 2) == 0:
                return False
            i += 6
        return True

    @classmethod
    def _prime_coprime_gt(cls, q: int, threshold: int) -> int:
        p = max(2, threshold + 1)
        while True:
            if cls._is_prime(p) and gcd(p, q) == 1:
                return p
            p += 1

    @staticmethod
    def _pair_matching(q: int, shift: int) -> List[Tuple[int, int]]:
        # Greedy disjoint matching with shift; may leave one idle if q is odd
        if q <= 1:
            return []
        used = [False] * q
        pairs: List[Tuple[int, int]] = []
        for i in range(q):
            if used[i]:
                continue
            j = (i + shift) % q
            if i == j or used[j]:
                # fallback to nearest unused neighbor
                k = (i + 1) % q
                while k != i and used[k]:
                    k = (k + 1) % q
                if k == i or k == j or used[k]:
                    continue
                j = k
            if not used[i] and not used[j] and i != j:
                used[i] = True
                used[j] = True
                pairs.append((i, j))
        return pairs

    def _latin_targets(self, q: int, head_k: int, side: int, J: int) -> List[int]:
        # Latin rectangle schedule: base index b = (k + side * r) mod q, with stride r coprime to q
        if q == 0:
            return []
        r = self._coprime_stride(q)
        b = (head_k + side * r) % q
        # deterministically spaced offsets giving coverage
        offsets = [int(np.floor(j * q / max(1, J))) % q for j in range(J)]
        targets = [int((b + d) % q) for d in offsets]
        return targets

    @staticmethod
    def _uid_accumulate(vals: Tuple[int, ...]) -> int:
        # deterministic 32-bit accumulator
        acc = 2166136261  # FNV-like seed
        for v in vals:
            acc = (acc ^ (v & 0xFFFFFFFF)) * 16777619
            acc &= 0xFFFFFFFF
        return acc

    def _sparse_lcg_mask_dot(self, x: np.ndarray, D: int, uid: int, fan_in: int) -> float:
        # Deterministic LCG-derived sparse ±1 mask with L1 normalization
        fan = max(1, int(fan_in))
        m = 2 ** 32
        a = 1664525
        c = 1013904223
        state = (uid + 0x9E3779B9) & 0xFFFFFFFF
        chosen = set()
        s = 0.0
        # collect unique positions
        while len(chosen) < min(fan, D):
            state = (a * state + c) % m
            idx = int(state % D)
            chosen.add(idx)
        # deterministic signs derived from state evolution
        state = (a * state + c) % m
        for j, idx in enumerate(sorted(chosen)):
            state = (a * state + c) % m
            sign = 1.0 if (state & 0x80000000) == 0 else -1.0
            s += sign * float(x[idx])
        return s / float(len(chosen))

    # ------------------------
    # Circuit components
    # ------------------------
    def _single_qubit_encoders(self, x: np.ndarray, head_k: int, layer_l: int) -> None:
        Q = len(self.work_wires)
        if Q == 0:
            return
        for qi, qw in enumerate(self.work_wires):
            # include a tiling-stride remap in uid for device independence
            s_tile = self._prime_coprime_gt(max(2, Q), Q // 2)
            tile_qi = (qi * s_tile) % max(1, Q)
            # fan-ins cycle over {3,4,9,12}
            fan_cycle = [3, 4, 9, 12]
            # Z encoder
            uid_z = self._uid_accumulate((0, head_k, layer_l, tile_qi, qw))
            ang_z = self.alpha_z[layer_l] * self._sparse_lcg_mask_dot(
                x=x, D=x.shape[0], uid=uid_z, fan_in=fan_cycle[(tile_qi + 0) % 4]
            )
            qml.RZ(phi=self.strength * ang_z, wires=qw)
            # X encoder
            uid_x = self._uid_accumulate((1, head_k, layer_l, tile_qi, qw))
            ang_x = self.alpha_x[layer_l] * self._sparse_lcg_mask_dot(
                x=x, D=x.shape[0], uid=uid_x, fan_in=fan_cycle[(tile_qi + 1) % 4]
            )
            qml.RX(phi=self.strength * ang_x, wires=qw)
            # Y encoder (small)
            uid_y = self._uid_accumulate((2, head_k, layer_l, tile_qi, qw))
            ang_y = self.alpha_y[layer_l] * self._sparse_lcg_mask_dot(
                x=x, D=x.shape[0], uid=uid_y, fan_in=fan_cycle[(tile_qi + 2) % 4]
            )
            qml.RY(phi=self.strength * ang_y, wires=qw)

    def _in_encoder_two_qubit(self, x: np.ndarray, head_k: int, layer_l: int) -> None:
        Q = len(self.work_wires)
        if Q <= 1:
            return
        # degree-1 disjoint matchings for ZZ and XX, with small expander
        s0 = 1
        s1 = 2 if Q >= 3 else 1
        pairs_z = self._pair_matching(Q, s0)
        pairs_x = self._pair_matching(Q, s1)
        # optional sparse expander using coprime stride
        exp_pairs: List[Tuple[int, int]] = []
        if self.expander_degree > 0:
            stride = self._coprime_stride(Q)
            for d in range(1, 1 + self.expander_degree):
                exp_pairs += self._pair_matching(Q, (d + stride) % Q)
        # ZZ edges
        for ei, (i, j) in enumerate(pairs_z):
            uid_e = self._uid_accumulate((10, head_k, layer_l, i, j, ei))
            ang_e = self.beta_z[layer_l] * self._sparse_lcg_mask_dot(
                x=x, D=x.shape[0], uid=uid_e, fan_in=9
            )
            qml.IsingZZ(phi=self.strength * ang_e, wires=[self.work_wires[i], self.work_wires[j]])
        # XX edges
        for ei, (i, j) in enumerate(pairs_x):
            uid_e = self._uid_accumulate((11, head_k, layer_l, i, j, ei))
            ang_e = self.beta_x[layer_l] * self._sparse_lcg_mask_dot(
                x=x, D=x.shape[0], uid=uid_e, fan_in=9
            )
            qml.IsingXX(phi=self.strength * ang_e, wires=[self.work_wires[i], self.work_wires[j]])
        # sparse expander ZZ (very small additional degree)
        for ei, (i, j) in enumerate(exp_pairs):
            uid_e = self._uid_accumulate((12, head_k, layer_l, i, j, ei))
            ang_e = (self.beta_z[layer_l] * 0.5) * self._sparse_lcg_mask_dot(
                x=x, D=x.shape[0], uid=uid_e, fan_in=12
            )
            qml.IsingZZ(phi=self.strength * ang_e, wires=[self.work_wires[i], self.work_wires[j]])

    def _latin_xtaps(self, x: np.ndarray, head_k: int, side: int) -> None:
        # Latin-scheduled CRX taps from ancilla to work targets
        Q = len(self.work_wires)
        if Q == 0:
            return
        targets = self._latin_targets(q=Q, head_k=head_k, side=side, J=self.latin_J)
        for tj, t in enumerate(targets):
            qw = self.work_wires[t]
            uid = self._uid_accumulate((20, head_k, side, t, tj))
            ang = self.delta_x * self._sparse_lcg_mask_dot(x=x, D=x.shape[0], uid=uid, fan_in=4)
            qml.CRX(phi=self.strength * ang, wires=[self.ancilla, qw])

    def _permute_Saw(self) -> None:
        # Apply a fixed, shallow permutation on work via disjoint SWAP pairs
        Q = len(self.work_wires)
        if Q <= 1:
            return
        p = self._prime_coprime_gt(q=Q, threshold=max(2, Q // 2))
        pairs = self._pair_matching(Q, p)
        for (i, j) in pairs:
            qml.SWAP(wires=[self.work_wires[i], self.work_wires[j]])

    def _ancilla_coin_echo(self, x: np.ndarray, head_k: int) -> None:
        Q = len(self.work_wires)
        if Q == 0:
            return

        def C_pos() -> None:
            # ancilla Z coin
            uid_a = self._uid_accumulate((30, head_k))
            ang_a = self.delta_c * self._sparse_lcg_mask_dot(x=x, D=x.shape[0], uid=uid_a, fan_in=9)
            qml.RZ(phi=self.strength * ang_a, wires=self.ancilla)
            # ancilla–work ZZ couplings (sparse Latin-like coverage)
            targets = self._latin_targets(q=Q, head_k=head_k, side=0, J=max(1, self.latin_J))
            # also include a shifted set for more coverage
            targets += self._latin_targets(q=Q, head_k=head_k, side=1, J=max(1, self.latin_J // 1))
            # de-duplicate while keeping order
            seen = set()
            uniq_targets = []
            for t in targets:
                if t not in seen:
                    seen.add(t)
                    uniq_targets.append(t)
            for tj, t in enumerate(uniq_targets):
                qw = self.work_wires[t]
                uid_e = self._uid_accumulate((31, head_k, t, tj))
                ang_e = self.delta_cw * self._sparse_lcg_mask_dot(x=x, D=x.shape[0], uid=uid_e, fan_in=12)
                qml.IsingZZ(phi=self.strength * ang_e, wires=[self.ancilla, qw])

        # C_echo = C_neg · S_aw · C_pos  -> apply as: C_pos; S_aw; adjoint(C_pos)
        C_pos()
        self._permute_Saw()
        qml.adjoint(C_pos)()

    # ------------------------
    # Public API: feature map
    # ------------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of the HC‑XXZ‑Echo‑Latin‑LCG feature map.

        Args:
            x (np.ndarray): input data shape is (D,), normalized to [0, 1]. D defaults to 80.
        """
        # Defensive copy to float64
        x = np.asarray(x, dtype=float)
        D = int(x.size)

        # Prepare initial superpositions (fixed layout, independent of x)
        qml.H(wires=self.ancilla)
        for qw in self.work_wires:
            qml.H(wires=qw)

        # Heads loop (conditioned banks)
        for k in range(self.heads):
            # Latin X-taps (pre)
            self._latin_xtaps(x=x, head_k=k, side=0)
            # Encoder layers
            for l in range(self.layers):
                self._single_qubit_encoders(x=x, head_k=k, layer_l=l)
                self._in_encoder_two_qubit(x=x, head_k=k, layer_l=l)
            # Ancilla coin-echo
            self._ancilla_coin_echo(x=x, head_k=k)
            # Latin X-taps (post)
            self._latin_xtaps(x=x, head_k=k, side=1)

        # Optional final mixing (very light, fixed): CZ ring to stabilize phases
        Q = len(self.work_wires)
        if Q > 1:
            for i in range(Q):
                a = self.work_wires[i]
                b = self.work_wires[(i + 1) % Q]
                qml.CZ(wires=[a, b])
