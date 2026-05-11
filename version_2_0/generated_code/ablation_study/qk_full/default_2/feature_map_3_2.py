import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math
import pennylane as qml
from typing import List, Tuple


class PH2H_LR_FD3P_RxRzRx_QFM(BaseFeatureMap):
    """PH2H-LR-FD3P-RxRzRx-QFM feature map.

    Mixed-supports primary mode with deterministic multiplicity control and
    Rx-Rz-Rx micro-blocks per wire, interleaved with balanced CZ patterns and
    deterministic wire permutations. An optional singleton-reserve mode
    injects one singleton RZ and one singleton RX occurrence per feature.

    Design highlights
    - Deterministic PH-signed sparse linear encodings per subslot (x1, z, x2).
    - Per-layer attenuation to stabilize angles (alpha_l = 1/sqrt(l+1)).
    - Pairwise-balanced entanglers cycling distances (1, 2, coprime(Q)).
    - Head decorrelation via head-dependent phase ramps on feature indices.

    Args:
        n_qubits (int): number of data qubits (works for any Q >= 1; default eval uses Q=10).
        f (int, optional): sparse support size per subslot. Default 5.
        depth_repeats (int, optional): repeats of L(Q) layers per head. Default 1.
        gamma_base (float, optional): base scale for RZ subslot (per-layer attenuated). If None,
            set to 0.9*(pi/2)/sqrt(f) to cap |theta| <= ~0.9*pi/2 worst-case. Default None.
        eta_base (float, optional): base scale for RX subslots (per-layer attenuated). If None,
            set to 0.9*(pi/2)/sqrt(f). Default None.
        singleton_mode (bool, optional): if True, reserve 2F singleton subslots (one RX, one RZ per feature)
            before filling remaining subslots with mixed supports. Default False.
        use_permute (bool, optional): apply deterministic wire permutations between subslots. Default True.
        use_entanglers (bool, optional): apply CZ entanglers after each subslot. Default True.
    """

    def __init__(
        self,
        n_qubits: int,
        f: int = 5,
        depth_repeats: int = 1,
        gamma_base: float | None = None,
        eta_base: float | None = None,
        singleton_mode: bool = False,
        use_permute: bool = True,
        use_entanglers: bool = True,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = int(n_qubits)
        self.f: int = int(max(1, f))
        self.depth_repeats: int = int(max(1, depth_repeats))
        self.singleton_mode: bool = bool(singleton_mode)
        self.use_permute: bool = bool(use_permute)
        self.use_entanglers: bool = bool(use_entanglers)

        # data dimension and PH pool size (fixed)
        self._F: int = 80
        self._N_PH: int = 128  # power of two >= F

        # default base scales chosen to satisfy |theta| <= ~0.9*pi/2 worst-case
        if gamma_base is None:
            gamma_base = 0.9 * (np.pi / 2.0) / math.sqrt(self.f)
        if eta_base is None:
            eta_base = 0.9 * (np.pi / 2.0) / math.sqrt(self.f)
        self.gamma_base: float = float(gamma_base)
        self.eta_base: float = float(eta_base)

        # heads = 2 (conceptual); implemented sequentially with head-dependent phase ramps
        self._H: int = 2
        # layer count L(Q) in mixed mode, singleton mode uses L_singleton(Q)
        self._L_mixed: int | None = None  # computed on demand
        self._L_singleton: int | None = None  # computed on demand

        # Build PH pool P = D H_N Pi, then prune to F columns (features)
        self._P: np.ndarray = self._build_ph_pool(self._N_PH, self._F)

        # Precompute head-dependent real phase ramps r_h[j] = cos(2π k_h j / F)
        self._k_head: Tuple[int, int] = (0, max(1, self._F // 4))
        self._ramp: List[np.ndarray] = [
            np.cos(2.0 * np.pi * self._k_head[h] * np.arange(self._F) / float(self._F)).astype(float)
            for h in range(self._H)
        ]

        # Permutation library for wire redistribution
        self._perm_lib: Tuple[str, ...] = ("identity", "rotate1", "reverse", "shuffle")

    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of the feature map.

        The input data is compressed to 80 features by PCA and normalized to [0,1].

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        x = np.asarray(x, dtype=float).reshape(-1)
        if x.size != self._F:
            raise ValueError(f"Input x must have shape (80,), got {x.shape}.")
        x = np.clip(x, 0.0, 1.0)

        Q = self.n_qubits
        if Q <= 0:
            return

        # Initial Hadamards
        for w in range(Q):
            qml.Hadamard(wires=w)

        # Determine layer counts
        L_mixed = math.ceil(self._F / (Q * self._H))
        L_single = math.ceil((2 * self._F) / (3 * Q * self._H))
        L_base = L_single if self.singleton_mode else L_mixed
        L = int(max(1, L_base) * self.depth_repeats)

        # Singleton allocation state (if enabled)
        rx_assigned = np.zeros(self._F, dtype=bool)  # union of x1/x2 singletons
        rz_assigned = np.zeros(self._F, dtype=bool)
        rx_ptr = 0
        rz_ptr = 0

        # Iterate heads, layers, and wires
        for h in range(self._H):
            for ell in range(L):
                # per-layer attenuation alpha_ell = 1/sqrt(ell+1)
                alpha = 1.0 / math.sqrt(float(ell + 1))
                k_rz = self.gamma_base * alpha
                k_rx = self.eta_base * alpha

                # subslot x1 (RX)
                for q in range(Q):
                    slot_id = self._slot_index(h=h, ell=ell, q=q, Q=Q, L=L)
                    support = self._select_support(
                        slot_id=slot_id,
                        subslot=0,
                        head=h,
                        L=L,
                        rx_assigned=rx_assigned,
                        rz_assigned=rz_assigned,
                        rx_ptr_ref=[rx_ptr],
                        rz_ptr_ref=[rz_ptr],
                    )
                    rx_ptr = self._maybe_update_ptr(rx_ptr, rx_assigned)
                    theta = self._sparse_angle(
                        x=x,
                        support=support,
                        ph_row=self._ph_row(slot_id=slot_id, subslot=0),
                        head=h,
                        scale=k_rx,
                        subslot=0,
                    )
                    qml.RX(phi=theta, wires=q)
                if self.use_entanglers:
                    self._entangler_layer(layer_index=self._lin_layer_index(h, ell, 0))
                if self.use_permute:
                    self._apply_permutation(layer_index=self._lin_layer_index(h, ell, 0))

                # subslot z (RZ)
                for q in range(Q):
                    slot_id = self._slot_index(h=h, ell=ell, q=q, Q=Q, L=L)
                    support = self._select_support(
                        slot_id=slot_id,
                        subslot=1,
                        head=h,
                        L=L,
                        rx_assigned=rx_assigned,
                        rz_assigned=rz_assigned,
                        rx_ptr_ref=[rx_ptr],
                        rz_ptr_ref=[rz_ptr],
                    )
                    rz_ptr = self._maybe_update_ptr(rz_ptr, rz_assigned)
                    theta = self._sparse_angle(
                        x=x,
                        support=support,
                        ph_row=self._ph_row(slot_id=slot_id, subslot=1),
                        head=h,
                        scale=k_rz,
                        subslot=1,
                    )
                    qml.RZ(phi=theta, wires=q)
                if self.use_entanglers:
                    self._entangler_layer(layer_index=self._lin_layer_index(h, ell, 1))
                if self.use_permute:
                    self._apply_permutation(layer_index=self._lin_layer_index(h, ell, 1))

                # subslot x2 (RX)
                for q in range(Q):
                    slot_id = self._slot_index(h=h, ell=ell, q=q, Q=Q, L=L)
                    support = self._select_support(
                        slot_id=slot_id,
                        subslot=2,
                        head=h,
                        L=L,
                        rx_assigned=rx_assigned,
                        rz_assigned=rz_assigned,
                        rx_ptr_ref=[rx_ptr],
                        rz_ptr_ref=[rz_ptr],
                    )
                    rx_ptr = self._maybe_update_ptr(rx_ptr, rx_assigned)
                    theta = self._sparse_angle(
                        x=x,
                        support=support,
                        ph_row=self._ph_row(slot_id=slot_id, subslot=2),
                        head=h,
                        scale=k_rx,
                        subslot=2,
                    )
                    qml.RX(phi=theta, wires=q)
                if self.use_entanglers:
                    self._entangler_layer(layer_index=self._lin_layer_index(h, ell, 2))
                if self.use_permute:
                    self._apply_permutation(layer_index=self._lin_layer_index(h, ell, 2))

    # ------------------------ Angle and support utilities ------------------------
    def _sparse_angle(
        self,
        x: np.ndarray,
        support: np.ndarray,
        ph_row: int,
        head: int,
        scale: float,
        subslot: int,
    ) -> float:
        # PH signs for selected features
        signs = self._P[ph_row, support].astype(float)
        # head-dependent real phase ramp multiplier
        ramp = self._ramp[head][support]
        # deterministic slot sign dither to reduce correlations
        slot_sign = 1.0 if ((ph_row + head + subslot) % 2 == 0) else -1.0
        val = float(np.dot(signs * ramp, x[support]))
        theta = slot_sign * scale * (val / math.sqrt(float(self.f)))
        return float(theta)

    def _select_support(
        self,
        slot_id: int,
        subslot: int,
        head: int,
        L: int,
        rx_assigned: np.ndarray,
        rz_assigned: np.ndarray,
        rx_ptr_ref: List[int],
        rz_ptr_ref: List[int],
    ) -> np.ndarray:
        # singleton reserve logic (deterministic allocation)
        if self.singleton_mode:
            # Assign RX singleton once overall across x1/x2; assign RZ singleton once
            if subslot in (0, 2):  # RX
                if not np.all(rx_assigned):
                    j = self._next_unassigned(rx_assigned, start=rx_ptr_ref[0])
                    if j is not None:
                        rx_assigned[j] = True
                        rx_ptr_ref[0] = (j + 1) % self._F
                        return np.array([j], dtype=int)
            else:  # RZ
                if not np.all(rz_assigned):
                    j = self._next_unassigned(rz_assigned, start=rz_ptr_ref[0])
                    if j is not None:
                        rz_assigned[j] = True
                        rz_ptr_ref[0] = (j + 1) % self._F
                        return np.array([j], dtype=int)
        # mixed-supports deterministic construction
        return self._mixed_support(slot_id=slot_id, subslot=subslot, head=head, L=L, f=self.f)

    def _mixed_support(self, slot_id: int, subslot: int, head: int, L: int, f: int) -> np.ndarray:
        # Use coprime strides to cover features uniformly and control multiplicity
        F = self._F
        # derive a start index that mixes head, layer-span, and subslot
        # slot_id already encodes (h, ell, q)
        a = 17  # coprime-ish offset
        b = 7   # stride for subslot separation
        c = 23  # head separation
        start = (a * slot_id + b * subslot + c * head) % F
        step = 11  # step must be coprime to many F; works well for F=80
        supp = [(start + k * step) % F for k in range(f)]
        return np.array(sorted(set(supp))[:f], dtype=int)

    @staticmethod
    def _next_unassigned(mask: np.ndarray, start: int = 0) -> int | None:
        F = mask.size
        for k in range(F):
            j = (start + k) % F
            if not mask[j]:
                return j
        return None

    def _ph_row(self, slot_id: int, subslot: int) -> int:
        # distinct PH rows per subslot, wrap in N_PH
        return int((3 * slot_id + subslot) % self._N_PH)

    @staticmethod
    def _slot_index(h: int, ell: int, q: int, Q: int, L: int) -> int:
        # linear slot id per head/layer/wire
        return int(h * Q * L + ell * Q + q)

    @staticmethod
    def _lin_layer_index(h: int, ell: int, subslot: int) -> int:
        # for pattern cycling across heads, layers, and subslots
        return int(3 * ell + subslot + 7 * h)

    # ------------------------ Entanglers and permutations ------------------------
    def _entangler_layer(self, layer_index: int) -> None:
        Q = self.n_qubits
        if Q <= 1:
            return
        pattern = layer_index % 3
        if pattern == 0:
            d = 1
        elif pattern == 1:
            d = 2 % Q
        else:
            d = self._coprime_step(Q)
            if d % Q == 0:
                d = 1
        # start offset rotates to distribute edge usage
        start = (2 * layer_index + 1) % Q
        used = set()
        for i in range(Q):
            u = (start + i) % Q
            v = (u + d) % Q
            if u == v or (u in used) or (v in used):
                continue
            qml.CZ(wires=(u, v))
            used.add(u)
            used.add(v)

    def _apply_permutation(self, layer_index: int) -> None:
        if not self.use_permute:
            return
        Q = self.n_qubits
        if Q <= 2:
            return
        scheme = self._perm_lib[layer_index % len(self._perm_lib)]
        if scheme == "identity":
            return
        if scheme == "rotate1":
            perm = [(i + 1) % Q for i in range(Q)]
        elif scheme == "reverse":
            perm = list(reversed(range(Q)))
        else:  # shuffle
            perm = self._perfect_shuffle(Q)
        qml.Permute(permutation=perm, wires=list(range(Q)))

    # ------------------------ PH pool and combinatorics ------------------------
    def _build_ph_pool(self, N: int, F: int) -> np.ndarray:
        H = self._hadamard_matrix(N).astype(np.int8)
        # permutation Pi of columns
        pi = self._perfect_shuffle(N)
        keep_cols = pi[:F]
        P = H[:, keep_cols]
        # diagonal D: Legendre-like alternating sign pattern for decorrelation
        d = np.ones((N, 1), dtype=np.int8)
        d[1::2, 0] = -1
        return (d * P).astype(np.int8)

    @staticmethod
    def _hadamard_matrix(n: int) -> np.ndarray:
        if n == 1:
            return np.array([[1]], dtype=np.int8)
        if (n & (n - 1)) != 0:
            raise ValueError("Hadamard size must be power of two.")
        H = np.array([[1]], dtype=np.int8)
        k = 1
        while k < n:
            H = np.block([[H, H], [H, -H]]).astype(np.int8)
            k *= 2
        return H

    @staticmethod
    def _perfect_shuffle(n: int) -> List[int]:
        if n <= 1:
            return list(range(n))
        if n % 2 == 1:
            return [(2 * i) % n for i in range(n)]
        first = list(range(0, n // 2))
        second = list(range(n // 2, n))
        out: List[int] = []
        for i in range(n // 2):
            out.append(first[i])
            out.append(second[i])
        return out

    @staticmethod
    def _coprime_step(q: int) -> int:
        for d in range(2, max(3, q)):
            if math.gcd(d, q) == 1:
                return d
        return 1

    @staticmethod
    def _maybe_update_ptr(ptr: int, assigned: np.ndarray) -> int:
        # advance pointer to next unassigned if possible (no side effects if already all True)
        F = assigned.size
        for k in range(F):
            j = (ptr + k) % F
            if not assigned[j]:
                return j
        return ptr
