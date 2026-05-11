import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import List, Tuple, Optional, Dict


class OGPSxP235CZPreSyncSWAPOutFeatureMap(BaseFeatureMap):
    """OGP-Sx-P235-CZ-PreSync-SWAPOut feature map.

    Pre-CZ single-parity encoding with coprime support scheduler, alternating
    orthonormal (DCT-II / Walsh-like) classical transforms, long-period sign masks,
    and post-block SWAPOut. Angles are linear in x.

    Args:
        n_qubits (int): number of qubits
        alpha_y (float, optional): amplitude for RY uploads. Default: pi/2.
        alpha_z (float, optional): amplitude for neighbor-aligned RZ uploads. Default: pi/(2*sqrt(2)).
        alpha_p_even (float, optional): parity RZ amplitude for even blocks. Default: pi/phi.
        alpha_p_odd (float, optional): parity RZ amplitude for odd blocks. Default: pi/sqrt(7).
        seed (int, optional): seed for deterministic LFSR masks. Default: 20240517.
        topology (str, optional): parity accumulation template, one of {"line","ladder","grid","alltoall"}.
            Default: "line" (ancilla-free staircase).
        blocks (Optional[int], optional): number of encoding blocks to apply; if None, uses ceil(F/(2Q)). Default: None.
        norm_scale (float, optional): constant input scaling factor applied to x. Default: 1.0.
        enable_swapout (bool, optional): apply post-block SWAP permutation. Default: True.
    """

    def __init__(
        self,
        n_qubits: int,
        alpha_y: float = float(np.pi / 2.0),
        alpha_z: float = float(np.pi / (2.0 * np.sqrt(2.0))),
        alpha_p_even: float = float(np.pi / ((1.0 + np.sqrt(5.0)) / 2.0)),
        alpha_p_odd: float = float(np.pi / np.sqrt(7.0)),
        seed: int = 20240517,
        topology: str = "line",
        blocks: Optional[int] = None,
        norm_scale: float = 1.0,
        enable_swapout: bool = True,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        # encoding strengths
        self.alpha_y: float = float(alpha_y)
        self.alpha_z: float = float(alpha_z)
        self.alpha_p_even: float = float(alpha_p_even)
        self.alpha_p_odd: float = float(alpha_p_odd)
        # deterministic controls
        self.seed: int = int(seed)
        self.topology: str = str(topology).lower()
        self.blocks: Optional[int] = int(blocks) if blocks is not None else None
        self.norm_scale: float = float(norm_scale)
        self.enable_swapout: bool = bool(enable_swapout)

        # fixed scheduler constants (not exposed)
        self._w_cycle: Tuple[int, int, int] = (2, 3, 5)  # coprime support sizes
        self._w_u: int = 2  # coprime to 3
        self._w_v: int = 0
        # sigma schedule defaults (coprime choices adjusted at runtime)
        self._sigma_r_default: int = 5
        self._sigma_t_default: int = 19
        self._sigma_Delta_default: int = 7
        # tau neighbor shifts
        self._tau_delta_default: int = 13
        self._tau_delta_prime_default: int = 17
        # tauS support-aware shifts (adjusted to be coprime)
        self._tauS_d2_default: int = 19
        self._tauS_d3_default: int = 23
        self._tauS_d5_default: int = 29

        # caches
        self._transform_cache: Dict[Tuple[int, str], np.ndarray] = {}
        self._mask_cache: Dict[Tuple[int, int, int], Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}

    # ---------------------- small utilities ----------------------
    @staticmethod
    def _gcd(a: int, b: int) -> int:
        while b:
            a, b = b, a % b
        return abs(a)

    @staticmethod
    def _is_power_of_two(n: int) -> bool:
        return n > 0 and (n & (n - 1)) == 0

    @staticmethod
    def _next_pow2(n: int) -> int:
        return 1 << (n - 1).bit_length() if n > 0 else 1

    def _choose_coprime(self, m: int, start: int = 3) -> int:
        t = max(2, start)
        for k in range(t, t + 3 * m + 7):
            if self._gcd(k, m) == 1:
                return k
        return 1

    # ---------------------- orthonormal transforms ----------------------
    def _hadamard(self, n: int) -> np.ndarray:
        H = np.array([[1.0]], dtype=float)
        m = 1
        while m < n:
            H = np.block([[H, H], [H, -H]])
            m *= 2
        return H / np.sqrt(n)

    def _walsh_like(self, F: int) -> np.ndarray:
        if self._is_power_of_two(F):
            return self._hadamard(F)
        M = self._next_pow2(F)
        H = self._hadamard(M)[:F, :F].copy()
        Q, _ = np.linalg.qr(H)
        return Q

    def _dct2(self, F: int) -> np.ndarray:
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
            S = self._dct2(F)
        elif kind == "walsh":
            S = self._walsh_like(F)
        else:
            S = np.eye(F)
        self._transform_cache[key] = S
        return S

    # ---------------------- masks (LFSR-based) ----------------------
    def _lfsr_signs(self, length: int, seed: int) -> np.ndarray:
        # 32-bit Galois LFSR (primitive-like tap mask)
        state = np.uint32(seed if seed != 0 else 0xACE1)
        taps = np.uint32(0x80200003)
        out = np.empty(length, dtype=float)
        for i in range(length):
            lsb = state & np.uint32(1)
            state >>= np.uint32(1)
            if lsb:
                state ^= taps
            out[i] = 1.0 if lsb else -1.0
        return out

    def _get_masks(self, B: int, Q: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        key = (B, Q, self.seed)
        if key in self._mask_cache:
            return self._mask_cache[key]
        seq = self._lfsr_signs(3 * B * Q, self.seed).reshape(3, B, Q)
        s_y, s_z, s_p = seq[0], seq[1], seq[2]
        self._mask_cache[key] = (s_y, s_z, s_p)
        return s_y, s_z, s_p

    # ---------------------- schedules and indices ----------------------
    def _effective_sigma(self, F: int) -> Tuple[int, int, int]:
        r = self._sigma_r_default if self._gcd(self._sigma_r_default, F) == 1 else self._choose_coprime(F, 3)
        Delta = self._sigma_Delta_default if self._gcd(self._sigma_Delta_default, F) == 1 else self._choose_coprime(F, 5)
        t = self._sigma_t_default % F
        return r, t, Delta

    def _effective_tau(self, F: int) -> Tuple[int, int]:
        d = self._tau_delta_default if self._gcd(self._tau_delta_default, F) == 1 else self._choose_coprime(F, 7)
        dp = self._tau_delta_prime_default if self._gcd(self._tau_delta_prime_default, F) == 1 else self._choose_coprime(F, 9)
        return d, dp

    def _effective_tauS_shifts(self, F: int) -> Tuple[int, int, int]:
        d2 = self._tauS_d2_default if self._gcd(self._tauS_d2_default, F) == 1 else self._choose_coprime(F, 11)
        d3 = self._tauS_d3_default if self._gcd(self._tauS_d3_default, F) == 1 else self._choose_coprime(F, 13)
        d5 = self._tauS_d5_default if self._gcd(self._tauS_d5_default, F) == 1 else self._choose_coprime(F, 17)
        return d2, d3, d5

    def _sigma_index(self, b: int, q: int, F: int, r: int, t: int, Delta: int) -> int:
        return int((r * q + t + b * Delta) % F)

    def _tau_index(self, b: int, q: int, F: int, r: int, t: int, Delta: int, d: int, dp: int) -> int:
        if b % 2 == 0:
            return int((self._sigma_index(b, (q + 1) % self.n_qubits, F, r, t, Delta) + b * d) % F)
        else:
            return int((self._sigma_index(b, (q - 1) % self.n_qubits, F, r, t, Delta) + b * dp) % F)

    def _tauS_index(self, b: int, q: int, w: int, F: int, r: int, t: int, Delta: int, d2: int, d3: int, d5: int) -> int:
        if w == 2:
            base_q = (q + 1) % self.n_qubits
            shift = d2
        elif w == 3:
            base_q = q
            shift = d3
        else:  # w == 5
            base_q = (q + 2) % self.n_qubits
            shift = d5
        return int((self._sigma_index(b, base_q, F, r, t, Delta) + b * shift) % F)

    def _ring_step(self, Q: int, B: int) -> int:
        # choose smallest step >1, coprime to Q and not dividing B
        for s in range(2, Q + 2):
            if self._gcd(s, Q) == 1 and (B == 0 or (s == 1 or (B % s != 0))):
                return s
        return 1

    def _tails(self, b: int, Q: int, r_step: int) -> List[int]:
        s_b = (0 + b * r_step) % Q
        if b % 2 == 0:
            H = [2 * k + 1 for k in range(Q // 2)]
        else:
            H = [2 * k for k in range((Q + 1) // 2)]
        return [int((s_b + h) % Q) for h in H]

    # ---------------------- parity supports and accumulators ----------------------
    def _support_scheduler(self, p: int, w: int, r_step: int) -> List[int]:
        # deterministic, coprime ring-step based support (exclude target p)
        Q = self.n_qubits
        supp: List[int] = []
        k = 1
        while len(supp) < w:
            cand = (p + k * r_step) % Q
            if cand != p and cand not in supp:
                supp.append(cand)
            k += 1
        return supp

    def _parity_compute_ops_line(self, support: List[int], target: int) -> List[Tuple[int, int]]:
        ops: List[Tuple[int, int]] = []
        if not support:
            return ops
        # staircase reduce to last element then to target
        for i in range(len(support) - 1):
            ops.append((support[i], support[i + 1]))
        ops.append((support[-1], target))
        # apply
        for c, t in ops:
            qml.CNOT(wires=[c, t])
        return ops

    def _parity_compute_ops_tree(self, support: List[int], target: int) -> List[Tuple[int, int]]:
        # balanced binary tree accumulation into temporary pivots, then into target
        ops_all: List[Tuple[int, int]] = []
        work = list(support)
        if len(work) == 0:
            return ops_all
        while len(work) > 1:
            new_work: List[int] = []
            i = 0
            while i + 1 < len(work):
                a, b = work[i], work[i + 1]
                qml.CNOT(wires=[a, b])
                ops_all.append((a, b))
                new_work.append(b)
                i += 2
            if i < len(work):
                new_work.append(work[-1])
            work = new_work
        pivot = work[0]
        qml.CNOT(wires=[pivot, target])
        ops_all.append((pivot, target))
        return ops_all

    def _parity_compute_ops_alltoall(self, support: List[int], target: int) -> List[Tuple[int, int]]:
        ops = []
        for s in support:
            qml.CNOT(wires=[s, target])
            ops.append((s, target))
        return ops

    def _parity_compute_ops_ladder(self, support: List[int], target: int) -> List[Tuple[int, int]]:
        # split into two rails, line-reduce each rail, combine, then to target
        if not support:
            return []
        left = support[0::2]
        right = support[1::2]
        ops: List[Tuple[int, int]] = []
        # reduce left rail
        if len(left) >= 2:
            for i in range(len(left) - 1):
                qml.CNOT(wires=[left[i], left[i + 1]])
                ops.append((left[i], left[i + 1]))
            left_pivot = left[-1]
        else:
            left_pivot = left[0] if left else None
        # reduce right rail
        if len(right) >= 2:
            for i in range(len(right) - 1):
                qml.CNOT(wires=[right[i], right[i + 1]])
                ops.append((right[i], right[i + 1]))
            right_pivot = right[-1]
        else:
            right_pivot = right[0] if right else None
        # combine rails
        pivot = right_pivot if right_pivot is not None else left_pivot
        other = left_pivot if pivot is right_pivot else right_pivot
        if other is not None and pivot is not None and other != pivot:
            qml.CNOT(wires=[other, pivot])
            ops.append((other, pivot))
        # to target
        if pivot is not None:
            qml.CNOT(wires=[pivot, target])
            ops.append((pivot, target))
        return ops

    def _parity_compute(self, support: List[int], target: int) -> List[Tuple[int, int]]:
        topo = self.topology
        if topo == "line":
            return self._parity_compute_ops_line(support=support, target=target)
        if topo == "grid":
            return self._parity_compute_ops_tree(support=support, target=target)
        if topo == "ladder":
            return self._parity_compute_ops_ladder(support=support, target=target)
        if topo == "alltoall":
            return self._parity_compute_ops_alltoall(support=support, target=target)
        # fallback
        return self._parity_compute_ops_tree(support=support, target=target)

    def _parity_uncompute(self, ops_compute: List[Tuple[int, int]]) -> None:
        for c, t in reversed(ops_compute):
            qml.CNOT(wires=[c, t])

    # ---------------------- entangler and swapout ----------------------
    def _cz_brickwork(self, b: int) -> None:
        Q = self.n_qubits
        def even_edges():
            for k in range(Q // 2):
                i, j = 2 * k, 2 * k + 1
                if j < Q:
                    qml.CZ(wires=[i, j])
        def odd_edges():
            for k in range((Q - 1) // 2):
                i, j = 2 * k + 1, 2 * k + 2
                if j < Q:
                    qml.CZ(wires=[i, j])
        if b % 2 == 0:
            even_edges(); odd_edges()
        else:
            odd_edges(); even_edges()

    def _swapout_layer(self, b: int) -> None:
        if not self.enable_swapout:
            return
        Q = self.n_qubits
        if b % 2 == 0:
            for k in range(Q // 2):
                i, j = 2 * k, 2 * k + 1
                if j < Q:
                    qml.SWAP(wires=[i, j])
        else:
            for k in range(Q // 2):
                i = 2 * k + 1
                j = (2 * k + 2) % Q
                qml.SWAP(wires=[i, j])

    # ---------------------- tail Clifford sandwiches ----------------------
    def _apply_Q_on_tails(self, tails: List[int], b: int) -> None:
        for q in tails:
            if b % 2 == 0:
                qml.Hadamard(wires=q)
            else:
                qml.S(wires=q)
                qml.Hadamard(wires=q)

    def _apply_Q_dagger_on_tails(self, tails: List[int], b: int) -> None:
        for q in tails:
            if b % 2 == 0:
                qml.Hadamard(wires=q)
            else:
                qml.Hadamard(wires=q)
                qml.adjoint(qml.S)(wires=q)

    # ---------------------- feature map ----------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        Q = self.n_qubits
        F = int(x.shape[0])
        # blocks
        B_default = int(np.ceil(F / float(2 * Q)))
        B = int(self.blocks) if self.blocks is not None else B_default

        # normalize inputs linearly
        x_sc = self.norm_scale * x

        # transforms
        S_dct = self._get_transform(F, kind="dct")
        S_wal = self._get_transform(F, kind="walsh")
        y_dct = S_dct @ x_sc
        y_wal = S_wal @ x_sc

        # masks and schedules
        s_y, s_z, s_p = self._get_masks(B=B, Q=Q)
        r, t, Delta = self._effective_sigma(F)
        d, dp = self._effective_tau(F)
        d2, d3, d5 = self._effective_tauS_shifts(F)
        r_step = self._ring_step(Q=Q, B=B)

        # blocks
        for b in range(B):
            # local uploads per qubit
            for q in range(Q):
                i_sigma = self._sigma_index(b=b, q=q, F=F, r=r, t=t, Delta=Delta)
                i_tau = self._tau_index(b=b, q=q, F=F, r=r, t=t, Delta=Delta, d=d, dp=dp)
                phi_y = float(self.alpha_y * s_y[b, q] * float(x_sc[i_sigma]))
                phi_z = float(self.alpha_z * s_z[b, q] * float(x_sc[i_tau]))
                qml.RY(phi=phi_y, wires=q)
                qml.RZ(phi=phi_z, wires=q)

            # tails and tail Clifford
            tails = self._tails(b=b, Q=Q, r_step=r_step)
            self._apply_Q_on_tails(tails=tails, b=b)

            # parity stage (pre-CZ)
            alpha_p = self.alpha_p_even if (b % 2 == 0) else self.alpha_p_odd
            y_block = y_dct if (b % 2 == 0) else y_wal
            # support size via coprime scheduler
            w = self._w_cycle[(b * self._w_u + self._w_v) % 3]
            for p in tails:
                support = self._support_scheduler(p=p, w=w, r_step=r_step)
                ops_compute = self._parity_compute(support=support, target=p)
                i_tauS = self._tauS_index(b=b, q=p, w=w, F=F, r=r, t=t, Delta=Delta, d2=d2, d3=d3, d5=d5)
                phi_p = float(alpha_p * s_p[b, p] * float(y_block[i_tauS]))
                qml.RZ(phi=phi_p, wires=p)
                self._parity_uncompute(ops_compute=ops_compute)

            # undo tail Clifford
            self._apply_Q_dagger_on_tails(tails=tails, b=b)

            # CZ entangler
            self._cz_brickwork(b=b)

            # SWAPOut post-block
            self._swapout_layer(b=b)
