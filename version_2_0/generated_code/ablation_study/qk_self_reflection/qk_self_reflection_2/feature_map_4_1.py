import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import List, Tuple
import math


class C2ZZHISLISFeatureMap(BaseFeatureMap):
    """C2ZZ‑HIS‑LIS: True Head‑Selector with Circulant‑ZZ Mixer, Head‑Indexed Shifts,
    and Layer‑Incommensurate Scales.

    Deterministic, non-trainable quantum feature map implementing:
      - Head selection with ancilla qubits and coprime-stride head-indexed shifts
      - Linear RX/RZ/RY encoders from Walsh/Hadamard-derived sparse banks
      - Layer-incommensurate scale cycle
      - Structured entanglers (ring, distance-2, expander-like CZs with deterministic permutations)
      - Ancilla mixer with RZ and IsingZZ (circulant neighbor pairs)

    All angles are linear functions of input x in [0,1]^80, and construction is
    independent of qubit count (dynamically adapts to n_qubits).

    Args:
        n_qubits (int): Number of device qubits.
        depth (int, optional): Encoder depth (number of encoder layers before/after the mixer). Defaults to 2.
        delta2 (float, optional): ZZ mixer coupling scale (offline-tuned suggestion). Defaults to np.pi/8.
        ancilla_qubits (int, optional): Number of ancilla (heads = 2**m). Defaults chosen by rule-of-thumb; if None, set deterministically from n_qubits.
    """

    def __init__(self, n_qubits: int, depth: int = 2, delta2: float = np.pi / 8, ancilla_qubits: int | None = None) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.depth: int = int(max(1, depth))
        self.delta1: float = np.pi / 3  # fixed single-ancilla-phase scale
        self.delta2: float = float(delta2)

        # choose ancilla count deterministically if not provided
        if ancilla_qubits is None:
            # heuristic: up to ~20% of qubits for ancilla, but at least 1 if possible
            if n_qubits >= 6:
                m = 2
            elif n_qubits >= 3:
                m = 1
            else:
                m = 0
        else:
            m = max(0, int(ancilla_qubits))
        m = min(m, max(0, n_qubits - 1))  # ensure at least 1 work qubit remains if possible
        self.m: int = m
        self.Q: int = max(0, n_qubits - self.m)  # number of work qubits

        # encoder scale cycle (layer-incommensurate)
        self.scale_cycle: List[float] = [1.0, np.sqrt(2) / 2.0, np.sqrt(3) / 2.0, np.sqrt(5) / 3.0]

        # build deterministic banks from Walsh/Hadamard rows, truncated/sparsified, L1-normalized
        self.input_dim: int = 80
        self.D: int = 1
        while self.D < self.input_dim:
            self.D *= 2  # smallest power of two >= 80 -> 128

        # number of base rows per axis; ensure diversity even for small Q
        self.B: int = max(8, self.Q if self.Q > 0 else 8)
        self._ms_k_choices: List[int] = [3, 4, 9, 10, 11, 12]

        # precompute row banks for t, s, u axes and ancilla banks
        H = self._walsh_hadamard(self.D)  # shape (D, D), entries +-1
        # choose disjoint deterministic row indices for t, s, u
        t_idxs = [(1 + i) % self.D for i in range(self.B)]
        s_idxs = [(1 + self.B + i) % self.D for i in range(self.B)]
        u_idxs = [(1 + 2 * self.B + i) % self.D for i in range(self.B)]

        # construct sparse, truncated, L1-normalized row banks (length = input_dim)
        self.bank_t = np.stack([self._sparsify_and_norm(H[idx, :self.input_dim], i) for i, idx in enumerate(t_idxs)], axis=0)
        self.bank_s = np.stack([self._sparsify_and_norm(H[idx, :self.input_dim], i) for i, idx in enumerate(s_idxs)], axis=0)
        self.bank_u = np.stack([self._sparsify_and_norm(H[idx, :self.input_dim], i) for i, idx in enumerate(u_idxs)], axis=0)

        # ancilla banks (w_a) and pair rows (v_{a,a+1}) for mixer
        self.anc_w_rows: List[np.ndarray] = []
        self.anc_v_rows: List[np.ndarray] = []  # length m, each couples a with a+1 mod m
        if self.m > 0:
            base_idx = 1 + 3 * self.B  # continue deterministically after t/s/u
            for a in range(self.m):
                row = H[(base_idx + a) % self.D, :self.input_dim]
                self.anc_w_rows.append(self._sparsify_and_norm(row, a))
            # build pair rows via sparse XOR-like combination and L1-normalize
            for a in range(self.m):
                w_a = self.anc_w_rows[a]
                w_b = self.anc_w_rows[(a + 1) % self.m]
                w_b_shift = np.roll(w_b, 1)  # deterministic 1-step head-index shift
                combo = np.sign(w_a + w_b_shift)  # in {-1, 0, 1}
                # ensure sparsity and L1 normalization
                self.anc_v_rows.append(self._sparsify_and_norm(combo, a + 17))

        # stride for head-indexed shift (largest prime < B), used when m > 0
        self._stride_r: int = self._largest_prime_less_than(self.B) if self.B > 2 else 1

    # ------------------------- core helpers -------------------------
    def _walsh_hadamard(self, D: int) -> np.ndarray:
        H = np.array([[1]], dtype=int)
        while H.shape[0] < D:
            H = np.block([[H, H], [H, -H]])
        return H

    def _sparsify_and_norm(self, row: np.ndarray, seed_index: int) -> np.ndarray:
        # choose k from multi-scale set deterministically by seed
        k = self._ms_k_choices[seed_index % len(self._ms_k_choices)]
        # positions where row == +1 (prefer), else use absolute ones deterministically
        pos_idx = np.where(row > 0)[0].tolist()
        neg_idx = np.where(row < 0)[0].tolist()
        # interleave local/global by mixing contiguous and strided picks
        chosen: List[int] = []
        # local chunk from positives
        for j in range(min(k // 2, len(pos_idx))):
            chosen.append(pos_idx[j])
        # global chunk via stride from negatives
        stride = max(1, (self.input_dim // max(1, k)))
        for j in range(k - len(chosen)):
            idx = (j * stride) % len(neg_idx) if len(neg_idx) > 0 else (j % self.input_dim)
            chosen.append(neg_idx[idx] if len(neg_idx) > 0 else (j % self.input_dim))
        mask = np.zeros_like(row, dtype=float)
        mask[chosen] = 1.0
        sparse = np.where(mask > 0, row.astype(float), 0.0)
        l1 = float(np.sum(np.abs(sparse)))
        if l1 == 0.0:
            # fallback to evenly spread small support
            fallback_idx = np.arange(min(k, self.input_dim))
            sparse = np.zeros(self.input_dim, dtype=float)
            sparse[fallback_idx] = 1.0
            l1 = float(np.sum(np.abs(sparse)))
        return sparse / l1

    def _largest_prime_less_than(self, B: int) -> int:
        def is_prime(v: int) -> bool:
            if v < 2:
                return False
            if v % 2 == 0:
                return v == 2
            r = int(math.sqrt(v))
            for p in range(3, r + 1, 2):
                if v % p == 0:
                    return False
            return True
        for r in range(B - 1, 1, -1):
            if is_prime(r):
                return r
        return 1

    def _permute_indices(self, order: List[int], p: int) -> List[int]:
        # map i -> (p * i) mod Q, applied to index positions (0..Q-1);
        # order is a list of wire indices; we return permuted order
        Q = len(order)
        return [order[(p * i) % Q] for i in range(Q)]

    def _entangler_block(self, work_wires: List[int]) -> None:
        Q = len(work_wires)
        if Q <= 1:
            return
        # choose permutation multiplier p: smallest integer >1 coprime to Q
        p = 2
        while math.gcd(p, Q) != 1 and p < 10:
            p += 1
        order = list(work_wires)
        # CZ ring
        for i in range(Q):
            q1 = order[i]
            q2 = order[(i + 1) % Q]
            qml.CZ(wires=[q1, q2])
        # permute and CZ at distance 2
        order = self._permute_indices(order, p)
        if Q > 2:
            for i in range(Q):
                q1 = order[i]
                q2 = order[(i + 2) % Q]
                qml.CZ(wires=[q1, q2])
        # permute again and apply expander-like CZs (distances 3 and 5)
        order = self._permute_indices(order, p)
        for dist in (3, 5):
            if Q > dist:
                for i in range(Q):
                    q1 = order[i]
                    q2 = order[(i + dist) % Q]
                    qml.CZ(wires=[q1, q2])

    def _apply_mixer(self, x: np.ndarray, anc_wires: List[int]) -> None:
        if len(anc_wires) == 0:
            return
        m = len(anc_wires)
        # H^{⊗m}
        for w in anc_wires:
            qml.Hadamard(wires=w)
        # single-ancilla phases
        for a, w in enumerate(anc_wires):
            phi = float(self.delta1 * float(np.dot(self.anc_w_rows[a], x)))
            qml.RZ(phi=phi, wires=w)
        # circulant IsingZZ couplings
        for a in range(m):
            w1 = anc_wires[a]
            w2 = anc_wires[(a + 1) % m]
            chi = float(self.delta2 * float(np.dot(self.anc_v_rows[a], x)))
            qml.IsingZZ(phi=chi, wires=[w1, w2])
        # H^{⊗m}
        for w in anc_wires:
            qml.Hadamard(wires=w)

    def _head_bits(self, k: int, m: int) -> List[int]:
        return [((k >> b) & 1) for b in range(m)]  # little-endian controls

    def _apply_controlled_rotations(self, x: np.ndarray, head_k: int, work_wires: List[int], layer: int) -> None:
        # compute head-indexed shift sigma_k via coprime stride
        sigma = (head_k * self._stride_r) % self.B if self.m > 0 else 0
        # scales per layer with cycle offset
        c0 = self.scale_cycle[(layer) % len(self.scale_cycle)]
        c1 = self.scale_cycle[(layer + 1) % len(self.scale_cycle)]
        c2 = self.scale_cycle[(layer + 2) % len(self.scale_cycle)]
        # controls
        anc_wires = list(range(self.m))
        ctrl_vals = self._head_bits(head_k, self.m) if self.m > 0 else []

        for qi, w in enumerate(work_wires):
            idx = (qi + layer) % self.B
            t_vec = np.roll(self.bank_t[idx], sigma)
            s_vec = np.roll(self.bank_s[idx], sigma)
            u_vec = np.roll(self.bank_u[idx], sigma)
            dot_t = float(np.dot(t_vec, x))
            dot_s = float(np.dot(s_vec, x))
            dot_u = float(np.dot(u_vec, x))
            theta_x = (np.pi / 2.0) * c0 * dot_t
            theta_z = np.pi * c1 * dot_s
            theta_y = (np.pi / np.sqrt(2.0)) * c2 * dot_u

            if self.m == 0:
                qml.RX(phi=theta_x, wires=w)
                qml.RZ(phi=theta_z, wires=w)
                qml.RY(phi=theta_y, wires=w)
            else:
                # controlled rotations conditioned on ancilla state == head bits
                RXc = qml.ctrl(qml.RX, control=anc_wires, control_values=ctrl_vals)
                RZc = qml.ctrl(qml.RZ, control=anc_wires, control_values=ctrl_vals)
                RYc = qml.ctrl(qml.RY, control=anc_wires, control_values=ctrl_vals)
                RXc(phi=theta_x, wires=w)
                RZc(phi=theta_z, wires=w)
                RYc(phi=theta_y, wires=w)

    # ------------------------- main feature map -------------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of the C2ZZ‑HIS‑LIS feature map.

        Args:
            x (np.ndarray): input data shape is (80,), values in [0, 1].
        """
        # sanitize input
        x = np.asarray(x, dtype=float).reshape(-1)
        if x.size != self.input_dim:
            # pad or truncate deterministically to 80 dims if needed
            if x.size < self.input_dim:
                x = np.pad(x, (0, self.input_dim - x.size), mode="constant")
            else:
                x = x[: self.input_dim]

        # wire layout: first m ancilla, remaining Q work wires
        anc_wires = list(range(self.m))
        work_wires = list(range(self.m, self.m + self.Q))

        # If no work qubits, nothing to encode
        if self.Q == 0:
            # still may apply mixer phases on ancilla (define-only transform)
            self._apply_mixer(x=x, anc_wires=anc_wires)
            return

        K = 1 << self.m  # number of heads

        # Pre-mixer encoder: depth layers with entanglers and controlled single-qubit rotations
        for layer in range(self.depth):
            self._entangler_block(work_wires=work_wires)
            for k in range(K):
                self._apply_controlled_rotations(x=x, head_k=k, work_wires=work_wires, layer=layer)

        # Ancilla mixer M(x)
        self._apply_mixer(x=x, anc_wires=anc_wires)

        # Post-mixer encoder (mirror of pre-mixer)
        for layer in range(self.depth):
            self._entangler_block(work_wires=work_wires)
            for k in range(K):
                self._apply_controlled_rotations(x=x, head_k=k, work_wires=work_wires, layer=layer)
