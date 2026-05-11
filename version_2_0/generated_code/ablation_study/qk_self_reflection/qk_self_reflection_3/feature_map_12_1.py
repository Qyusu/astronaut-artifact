import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import List, Tuple, Optional, Dict
import math


class OGPSxP235CZPreSyncSWAPAlignFeatureMap(BaseFeatureMap):
    """OGP-Sx-P235-CZ-PreSync-SWAPAlign feature map.

    Depth-efficient pre-CZ single-parity encoding with pair-aligned supports,
    orthonormal classical pre-transforms (DCT-II and Walsh-like), and deterministic
    boundary SWAP layers. Angles are strictly linear in x.

    Args:
        n_qubits (int): number of qubits
        alpha_y (float, optional): amplitude for RY uploads. Defaults to pi/2.
        alpha_z (float, optional): amplitude for neighbor-aligned RZ uploads. Defaults to pi/(2*sqrt(2)).
        alpha_p_even (float, optional): parity RZ amplitude for even blocks. Defaults to pi/phi.
        alpha_p_odd (float, optional): parity RZ amplitude for odd blocks. Defaults to pi/sqrt(7).
        seed (int, optional): LFSR seed for fixed sign masks. Defaults to 12345.
        enable_scrambler (bool, optional): enable/disable Clifford scrambler around CZ. Defaults to True.
        enable_boundary_swap (bool, optional): enable/disable boundary SWAP layer. Defaults to True.
        use_ancilla_bus (bool, optional): reserved flag for optional ancilla-bus parity (not used by default). Defaults to False.
    """

    def __init__(
        self,
        n_qubits: int,
        alpha_y: float = float(np.pi / 2.0),
        alpha_z: float = float(np.pi / (2.0 * np.sqrt(2.0))),
        alpha_p_even: float = float(np.pi / ((1.0 + np.sqrt(5.0)) / 2.0)),
        alpha_p_odd: float = float(np.pi / np.sqrt(7.0)),
        seed: int = 12345,
        enable_scrambler: bool = True,
        enable_boundary_swap: bool = True,
        use_ancilla_bus: bool = False,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        # encoding strengths (key hyperparameters)
        self.alpha_y: float = float(alpha_y)
        self.alpha_z: float = float(alpha_z)
        self.alpha_p_even: float = float(alpha_p_even)
        self.alpha_p_odd: float = float(alpha_p_odd)
        # flags
        self.enable_scrambler: bool = bool(enable_scrambler)
        self.enable_boundary_swap: bool = bool(enable_boundary_swap)
        self.use_ancilla_bus: bool = bool(use_ancilla_bus)  # optional path (off by default)
        # deterministic mask seed
        self.seed: int = int(seed)

        # fixed deterministic structural constants (not exposed)
        self._support_cycle: Tuple[int, int, int] = (2, 3, 5)
        self._sigma_r_default: int = 3   # gcd(r, F) = 1 will be enforced at runtime
        self._sigma_t_default: int = 11
        self._sigma_Delta_default: int = 7
        self._tau_delta_default: int = 13
        self._tau_delta_prime_default: int = 17
        self._tauS_shift_default: int = 11

        # caches keyed by (F, ...)
        self._transform_cache: Dict[Tuple[int, str], np.ndarray] = {}
        self._mask_cache: Dict[Tuple[int, int, int], Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}

    # -------------------------- Helpers: arithmetic & schedules --------------------------
    @staticmethod
    def _gcd(a: int, b: int) -> int:
        while b:
            a, b = b, a % b
        return abs(a)

    @staticmethod
    def _is_power_of_two(n: int) -> bool:
        return n > 0 and (n & (n - 1)) == 0

    @staticmethod
    def _next_power_of_two(n: int) -> int:
        if n < 1:
            return 1
        return 1 << (n - 1).bit_length()

    def _choose_coprime(self, m: int, start: int = 3) -> int:
        k = max(1, start)
        for t in range(k, k + 2 * m + 10):
            if self._gcd(t, m) == 1:
                return t
        return 1

    # -------------------------- Helpers: orthonormal transforms --------------------------
    def _hadamard_matrix(self, n: int) -> np.ndarray:
        # Sylvester construction (n must be power of two)
        H = np.array([[1.0]], dtype=float)
        m = 1
        while m < n:
            H = np.block([[H, H], [H, -H]])
            m *= 2
        return H / np.sqrt(n)

    def _walsh_like_orthonormal(self, F: int) -> np.ndarray:
        # If F is a power of two, return the normalized Hadamard
        if self._is_power_of_two(F):
            return self._hadamard_matrix(F)
        # else, embed in next power-of-two Hadamard, crop, then QR to orthonormalize deterministically
        M = self._next_power_of_two(F)
        H = self._hadamard_matrix(M)
        A = H[:F, :F].copy()
        # Deterministic QR (NumPy's QR is deterministic for fixed input)
        Q, _ = np.linalg.qr(A)
        return Q

    def _dct2_matrix(self, F: int) -> np.ndarray:
        # Orthonormal DCT-II matrix
        n = np.arange(F, dtype=float)
        D = np.zeros((F, F), dtype=float)
        for k in range(F):
            alpha = np.sqrt(1.0 / F) if k == 0 else np.sqrt(2.0 / F)
            D[k, :] = alpha * np.cos((np.pi / F) * (n + 0.5) * k)
        return D

    def _get_transform(self, F: int, kind: str) -> np.ndarray:
        key = (F, kind)
        if key in self._transform_cache:
            return self._transform_cache[key]
        if kind == "dct":
            S = self._dct2_matrix(F)
        elif kind == "walsh":
            S = self._walsh_like_orthonormal(F)
        else:
            S = np.eye(F)
        self._transform_cache[key] = S
        return S

    # -------------------------- Helpers: masks via LFSR --------------------------
    def _lfsr_signs(self, length: int, seed: int) -> np.ndarray:
        # 32-bit Galois LFSR with taps at 32, 22, 2, 1 (poly 0x80000057)
        state = np.uint32(seed if seed != 0 else 0xACE1)
        signs = np.empty(length, dtype=float)
        for i in range(length):
            lsb = state & np.uint32(1)
            state >>= np.uint32(1)
            if lsb:
                state ^= np.uint32(0x80200003)  # a valid 32-bit tap mask
            signs[i] = 1.0 if lsb else -1.0
        return signs

    def _get_masks(self, B: int, Q: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        # Return masks of shape (B, Q) for y, z, p
        key = (B, Q, self.seed)
        if key in self._mask_cache:
            return self._mask_cache[key]
        total = 3 * B * Q
        seq = self._lfsr_signs(total, self.seed)
        m = seq.reshape(3, B, Q)
        s_y, s_z, s_p = m[0], m[1], m[2]
        self._mask_cache[key] = (s_y, s_z, s_p)
        return s_y, s_z, s_p

    # -------------------------- Helpers: index schedules --------------------------
    def _effective_sigma_params(self, F: int) -> Tuple[int, int, int]:
        r = self._sigma_r_default
        Delta = self._sigma_Delta_default
        t = self._sigma_t_default
        if self._gcd(r, F) != 1:
            r = self._choose_coprime(F, start=3)
        if self._gcd(Delta, F) != 1:
            Delta = self._choose_coprime(F, start=5)
        # t can be any shift
        t = t % F
        return r, t, Delta

    def _effective_tau_params(self, F: int) -> Tuple[int, int]:
        delta = self._tau_delta_default
        delta_p = self._tau_delta_prime_default
        if self._gcd(delta, F) != 1:
            delta = self._choose_coprime(F, start=7)
        if self._gcd(delta_p, F) != 1:
            delta_p = self._choose_coprime(F, start=9)
        return delta, delta_p

    def _sigma_index(self, b: int, q: int, F: int, r: int, t: int, Delta: int) -> int:
        return int((r * q + t + b * Delta) % F)

    def _tau_index(self, b: int, q: int, F: int, r: int, t: int, Delta: int, delta: int, delta_p: int) -> int:
        if b % 2 == 0:
            return int((self._sigma_index(b, (q + 1) % self.n_qubits, F, r, t, Delta) + b * delta) % F)
        else:
            return int((self._sigma_index(b, (q - 1) % self.n_qubits, F, r, t, Delta) + b * delta_p) % F)

    def _tauS_index(self, b: int, q: int, F: int, r: int, t: int, Delta: int) -> int:
        shift = self._tauS_shift_default
        return int((self._sigma_index(b, q, F, r, t, Delta) + (b + 1) * shift) % F)

    # -------------------------- Helpers: tails, SWAPs, entangler, scrambler --------------------------
    def _ring_step(self, Q: int) -> int:
        # choose step co-prime to Q
        return self._choose_coprime(Q, start=3)

    def _tails_indices(self, b: int) -> List[int]:
        Q = self.n_qubits
        step = self._ring_step(Q)
        s_b = (0 + b * step) % Q
        if b % 2 == 0:
            H = [2 * k + 1 for k in range(Q // 2)]  # odd positions
        else:
            H = [2 * k for k in range((Q + 1) // 2)]  # even positions
        return [int((s_b + h) % Q) for h in H]

    def _boundary_swap_layer(self, b: int) -> None:
        Q = self.n_qubits
        if not self.enable_boundary_swap:
            return
        if b % 2 == 0:
            # SWAP(0,1),(2,3),...
            for k in range(Q // 2):
                i, j = 2 * k, 2 * k + 1
                if j < Q:
                    qml.SWAP(wires=[i, j])
        else:
            # SWAP(1,2),(3,4),..., wrap at end with (Q-1,0)
            for k in range(Q // 2):
                i = 2 * k + 1
                j = (2 * k + 2) % Q
                if i < Q:
                    qml.SWAP(wires=[i, j])

    def _apply_scrambler(self, b: int) -> None:
        if not self.enable_scrambler:
            return
        for q in range(self.n_qubits):
            if ((b + q) % 2) == 0:
                qml.Hadamard(wires=q)
            else:
                qml.S(wires=q)

    def _entangler_cz_brickwork(self, b: int) -> None:
        Q = self.n_qubits
        # Determine sublayer order: even then odd if b even; else odd then even
        def even_pairs():
            for k in range(Q // 2):
                i, j = 2 * k, 2 * k + 1
                if j < Q:
                    qml.CZ(wires=[i, j])
        def odd_pairs():
            for k in range((Q - 1) // 2):
                i, j = 2 * k + 1, 2 * k + 2
                if j < Q:
                    qml.CZ(wires=[i, j])
        if b % 2 == 0:
            even_pairs()
            odd_pairs()
        else:
            odd_pairs()
            even_pairs()

    def _apply_Q_on_tails(self, tails: List[int], b: int) -> None:
        # Tail-only Clifford sandwich
        for q in tails:
            if b % 2 == 0:
                qml.Hadamard(wires=q)
            else:
                qml.S(wires=q)
                qml.Hadamard(wires=q)

    def _apply_Q_dagger_on_tails(self, tails: List[int], b: int) -> None:
        for q in tails:
            if b % 2 == 0:
                qml.Hadamard(wires=q)  # self-adjoint
            else:
                qml.Hadamard(wires=q)
                qml.adjoint(qml.S)(wires=q)

    def _first_cz_pairs(self, b: int) -> List[Tuple[int, int]]:
        Q = self.n_qubits
        pairs = []
        if b % 2 == 0:
            # even pairs first
            for k in range(Q // 2):
                i, j = 2 * k, 2 * k + 1
                if j < Q:
                    pairs.append((i, j))
        else:
            # odd pairs first
            for k in range((Q - 1) // 2):
                i, j = 2 * k + 1, 2 * k + 2
                if j < Q:
                    pairs.append((i, j))
        return pairs

    def _pair_partner(self, p: int, pairs: List[Tuple[int, int]]) -> Optional[int]:
        for (i, j) in pairs:
            if i == p:
                return j
            if j == p:
                return i
        return None

    def _parity_support_for_target(self, p: int, w: int, b: int) -> List[int]:
        Q = self.n_qubits
        support: List[int] = []
        partner = self._pair_partner(p, self._first_cz_pairs(b))
        if partner is None:
            partner = (p + 1) % Q
        support.append(partner)
        # Fill remaining with alternating offsets around p to diversify adjacency
        offsets = [2, -1, 3, -2, 4, -3, 5, -4]
        idx = 0
        while len(support) < w:
            off = offsets[idx % len(offsets)]
            cand = (p + off) % Q
            if cand != p and cand not in support:
                support.append(cand)
            idx += 1
        return support[:w]

    # -------------------------- Helpers: parity compute/uncompute (log-depth tree) --------------------------
    def _parity_tree_compute(self, support: List[int], target: int) -> Tuple[List[List[Tuple[int, int]]], Optional[int]]:
        # Build a balanced-parity tree using in-place pairwise XOR reductions
        work = list(support)
        levels: List[List[Tuple[int, int]]] = []
        if len(work) == 0:
            return levels, None
        while len(work) > 1:
            pairs: List[Tuple[int, int]] = []
            new_work: List[int] = []
            i = 0
            while i + 1 < len(work):
                a, b = work[i], work[i + 1]
                qml.CNOT(wires=[a, b])
                pairs.append((a, b))
                new_work.append(b)
                i += 2
            if i < len(work):  # carry leftover forward
                new_work.append(work[-1])
            levels.append(pairs)
            work = new_work
        # parity now in pivot 'work[0]'
        pivot = work[0]
        qml.CNOT(wires=[pivot, target])
        return levels, pivot

    def _parity_tree_uncompute(self, levels: List[List[Tuple[int, int]]], pivot: Optional[int], target: int) -> None:
        if pivot is not None:
            qml.CNOT(wires=[pivot, target])
        for pairs in reversed(levels):
            for (a, b) in reversed(pairs):
                qml.CNOT(wires=[a, b])

    # -------------------------- Main feature map --------------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        Q = self.n_qubits
        F = int(x.shape[0])
        # number of blocks
        B = int(np.ceil(F / float(2 * Q)))

        # precompute masks and schedules
        s_y, s_z, s_p = self._get_masks(B, Q)
        r, t, Delta = self._effective_sigma_params(F)
        delta, delta_p = self._effective_tau_params(F)

        # precompute orthonormal transforms
        S_dct = self._get_transform(F, kind="dct")
        S_walsh = self._get_transform(F, kind="walsh")
        y_dct = S_dct @ x
        y_walsh = S_walsh @ x

        # block loop (rightmost first in math, but we implement 0..B-1)
        for b in range(B):
            # 1) Local uploads: RY then RZ (neighbor-aligned)
            for q in range(Q):
                sigma_idx = self._sigma_index(b=b, q=q, F=F, r=r, t=t, Delta=Delta)
                tau_idx = self._tau_index(b=b, q=q, F=F, r=r, t=t, Delta=Delta, delta=delta, delta_p=delta_p)
                phi_y = float(self.alpha_y * s_y[b, q] * float(x[sigma_idx]))
                phi_z = float(self.alpha_z * s_z[b, q] * float(x[tau_idx]))
                qml.RY(phi=phi_y, wires=q)
                qml.RZ(phi=phi_z, wires=q)

            # 2) Tail-only Clifford pre-rotation Q_b
            tails = self._tails_indices(b)
            self._apply_Q_on_tails(tails=tails, b=b)

            # 3) Parity compute-tree -> RZ on tail -> uncompute-tree, for each tail
            alpha_p = self.alpha_p_even if (b % 2 == 0) else self.alpha_p_odd
            # choose orthonormal transform for this block
            y_block = y_dct if (b % 2 == 0) else y_walsh
            # support size cycles deterministically
            w = self._support_cycle[b % len(self._support_cycle)]
            for p in tails:
                support = self._parity_support_for_target(p=p, w=w, b=b)
                levels, pivot = self._parity_tree_compute(support=support, target=p)
                tauS_idx = self._tauS_index(b=b, q=p, F=F, r=r, t=t, Delta=Delta)
                phi_p = float(alpha_p * s_p[b, p] * float(y_block[tauS_idx]))
                qml.RZ(phi=phi_p, wires=p)
                self._parity_tree_uncompute(levels=levels, pivot=pivot, target=p)

            # 4) Tail-only Clifford post-rotation Q_b^\dagger
            self._apply_Q_dagger_on_tails(tails=tails, b=b)

            # 5) Boundary SWAP layer
            self._boundary_swap_layer(b=b)

            # 6) Clifford scrambler, CZ brickwork, then inverse scrambler
            if self.enable_scrambler:
                self._apply_scrambler(b=b)
                self._entangler_cz_brickwork(b=b)
                qml.adjoint(self._apply_scrambler)(b=b)
            else:
                self._entangler_cz_brickwork(b=b)
