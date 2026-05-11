import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from math import ceil, log2, gcd
from typing import List, Sequence, Optional, Tuple


class AIE1FCHSFeatureMap(BaseFeatureMap):
    """AIE‑1F‑CHS: Axis‑Interleaved Echo with 1‑Factor Matching and Coherent Head Superposition.

    Qubit-agnostic feature map implementing axis interleaving, echo ordering, thin commuting
    CZ entanglers (1-factorization), sparse Paley–Latin uploads, and optional coherent
    multi-head superposition via ancillas. All data encodings are strictly linear in x.

    Args:
        n_qubits (int): total number of qubits (data + optional ancillas)
        heads (int, optional): number of coherent heads H. Requires ancillas m = ceil(log2(H)).
            If ancillas would exceed available qubits, falls back to H=1. Default: 2.
        sparsity_m (int, optional): number of nonzero entries per sparse weight vector (≈6).
            Default: 6.
        latin_stride (int, optional): coprime stride for Latin scheduling modulo 80 features.
            If not coprime to 80, a nearby coprime will be chosen. Default: 7.
        perm_stride (int, optional): permutation stride for logical reindexing π_ℓ.
            If not coprime to Q, a nearby coprime will be chosen. Default: 3.
        perm_shift (int, optional): permutation shift per layer for π_ℓ. Default: 1.
        gamma (float, optional): Z-axis scale γ. Default: np.pi.
        eta (float, optional): X/Y-axis scale η. Default: np.pi/2.
        layers (Optional[int], optional): number of layers L. If None, set to ceil(80/(2Q)).
            Default: None.
        delta_cycle (Optional[Sequence[int]], optional): cycle of CZ pair distances Δ_ℓ.
            If None, uses [1, 2, 3, max(1, Q//4)]. Default: None.
    """

    def __init__(
        self,
        n_qubits: int,
        heads: int = 2,
        sparsity_m: int = 6,
        latin_stride: int = 7,
        perm_stride: int = 3,
        perm_shift: int = 1,
        gamma: float = np.pi,
        eta: float = np.pi / 2.0,
        layers: Optional[int] = None,
        delta_cycle: Optional[Sequence[int]] = None,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits

        # coherent heads via ancillas
        req_anc = int(ceil(max(1, heads).bit_length() - 1)) if heads > 1 else 0
        if req_anc >= n_qubits:
            # fallback if not enough qubits for ancillas
            self.heads: int = 1
            self.ancilla_count: int = 0
        else:
            self.heads = max(1, heads)
            self.ancilla_count = req_anc

        # number of data-carrying qubits
        self.Q: int = max(0, n_qubits - self.ancilla_count)

        # sparsity and schedules
        self.sparsity_m: int = max(1, int(sparsity_m))
        # enforce latin stride coprime with 80
        self.latin_stride: int = int(latin_stride)
        if gcd(self.latin_stride, 80) != 1:
            # find nearest coprime to 80
            for a in range(self.latin_stride, self.latin_stride + 80):
                if gcd(a, 80) == 1:
                    self.latin_stride = a
                    break
        # logical reindexing parameters
        self.perm_stride: int = max(1, int(perm_stride)) if self.Q > 0 else 1
        if self.Q > 0 and gcd(self.perm_stride, self.Q) != 1:
            for a in range(self.perm_stride, self.perm_stride + max(3, self.Q)):
                if gcd(a, self.Q) == 1:
                    self.perm_stride = a
                    break
        self.perm_shift: int = int(perm_shift)

        # axis scales
        self.gamma: float = float(gamma)  # Z
        self.eta: float = float(eta)      # X/Y

        # layer count
        if layers is None:
            # coverage target: both axes use all 80 features before reuse
            self.layers: int = max(1, int(ceil(80.0 / (2.0 * max(1, self.Q)))))
        else:
            self.layers = max(1, int(layers))

        # CZ 1-factor distances cycle
        if delta_cycle is None:
            base_d = [1, 2, 3]
            q4 = max(1, self.Q // 4) if self.Q > 0 else 1
            cyc = base_d + [q4]
            # sanitize to be within [1, Q-1] if Q>1
            if self.Q > 1:
                cyc = [int(d) % self.Q or 1 for d in cyc]
            else:
                cyc = [1]
            # remove duplicates while preserving order
            seen = set()
            dd = []
            for d in cyc:
                if d not in seen:
                    dd.append(d)
                    seen.add(d)
            self.delta_cycle: List[int] = dd
        else:
            dlist = list(int(d) for d in delta_cycle)
            if self.Q > 1:
                dlist = [d % self.Q or 1 for d in dlist]
            else:
                dlist = [1]
            self.delta_cycle = dlist if len(dlist) > 0 else [1]

    # ------------------------- internal helpers -------------------------
    @staticmethod
    def _bit_list(value: int, width: int) -> List[bool]:
        return [bool((value >> i) & 1) for i in range(width)]

    @staticmethod
    def _popcount(x: int) -> int:
        return bin(x).count("1")

    def _walsh_sign(self, idx: int, row: int) -> int:
        # Use sequency Walsh on 6-bit domain; map feature index to 6-bit coordinate via modulo 64
        i = idx & 0x3F
        r = row & 0x3F
        if r == 0:
            r = 1
        return 1 if (self._popcount(i & r) % 2 == 0) else -1

    def _walsh_row_id(self, head: int, layer: int, q: int, tag: int) -> int:
        # Derive a deterministic row id in [1,63] from (head, layer, qubit, tag)
        val = (head * 1315423911) ^ (layer * 2654435761) ^ (q * 97531) ^ (tag * 4099)
        return (val & 0x3F) or 1

    def _latin_indices(self, start: int, stride: int, m: int, exclude: set) -> List[int]:
        # Deterministically select m distinct indices in [0,80) using Latin stride, skipping excludes
        out: List[int] = []
        k = 0
        # Upper bound steps to ensure termination
        while len(out) < m and k < 80 * 3:
            idx = (start + k * stride) % 80
            if idx not in exclude:
                out.append(idx)
            k += 1
        # If still short due to pathological excludes, fill sequentially
        if len(out) < m:
            for t in range(80):
                if t not in exclude and t not in out:
                    out.append(t)
                if len(out) >= m:
                    break
        return out[:m]

    def _axis_mask(self, logical_q: int) -> str:
        # Even: X, Odd: Y
        return 'X' if (logical_q % 2 == 0) else 'Y'

    # ---------------------------- feature map ----------------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        # Safety: ensure x is 1D length 80 (silently adapt if not exact)
        if x is None:
            return
        x = np.asarray(x).reshape(-1)
        if x.size < 80:
            # pad zeros
            x = np.pad(x, (0, 80 - x.size))
        elif x.size > 80:
            x = x[:80]

        Q = self.Q
        anc = self.ancilla_count

        # Wire layout: first ancillas [0..anc-1], then data wires [anc..n_qubits-1]
        ancilla_wires: List[int] = list(range(anc))
        data_wires: List[int] = list(range(anc, anc + Q))

        # Prepare coherent head superposition (H heads via m ancillas)
        if anc > 0:
            for w in ancilla_wires:
                qml.Hadamard(wires=w)

        # Precompute layer-wise permutations π_ℓ
        def permuted_index(q: int, layer: int) -> int:
            # π_ℓ(q) = (q * perm_stride + layer * perm_shift) mod Q
            if Q == 0:
                return 0
            return (q * self.perm_stride + layer * self.perm_shift) % Q

        # Encoding half (A or B) for a specific head and layer
        def apply_encoding_half(x_arr: np.ndarray, head: int, layer: int, half_tag: str) -> None:
            # For each logical qubit q
            for q in range(Q):
                axis = self._axis_mask(q)  # 'X' or 'Y'
                # Independent starts for A/B and Z/axis parts
                base = (37 * layer + 17 * q + 23 * head) % 80
                if half_tag == 'A':
                    start_Z = (base + 5) % 80
                    start_AX = (base + 11) % 80  # axis half
                else:
                    start_Z = (base + 19) % 80
                    start_AX = (base + 31) % 80

                # Build disjoint index sets for halves A and B using Latin scheduling
                exclude: set = set()
                idxs_Z = self._latin_indices(start=start_Z, stride=self.latin_stride, m=self.sparsity_m, exclude=exclude)
                exclude.update(idxs_Z)
                idxs_A = self._latin_indices(start=start_AX, stride=self.latin_stride, m=self.sparsity_m, exclude=exclude)

                # Walsh signs (independent rows)
                row_Z = self._walsh_row_id(head=head, layer=layer, q=q, tag=(1 if half_tag == 'A' else 2))
                row_A = self._walsh_row_id(head=head, layer=layer, q=q, tag=(3 if (axis == 'X') else 4) + (0 if half_tag == 'A' else 8))

                # Weighted sums (balanced ±1 on sparse support)
                sumZ = 0.0
                for i in idxs_Z:
                    sumZ += float(self._walsh_sign(i, row_Z)) * float(x_arr[i])
                sumA = 0.0
                for i in idxs_A:
                    sumA += float(self._walsh_sign(i, row_A)) * float(x_arr[i])

                # Half-angles per design (γ/2, η/2) and L1 normalization by m
                theta = 0.5 * self.gamma * (sumZ / float(self.sparsity_m))
                phi = 0.5 * self.eta * (sumA / float(self.sparsity_m))

                # Physical wire after logical reindexing π_ℓ
                w_phys = data_wires[permuted_index(q, layer)] if Q > 0 else None

                # Apply gates in echo order for each half
                if half_tag == 'A':
                    # Half A: RZ then Rχ
                    qml.RZ(phi=theta, wires=w_phys)
                    if axis == 'X':
                        qml.RX(phi=phi, wires=w_phys)
                    else:
                        qml.RY(phi=phi, wires=w_phys)
                else:
                    # Half B: Rχ then RZ
                    if axis == 'X':
                        qml.RX(phi=phi, wires=w_phys)
                    else:
                        qml.RY(phi=phi, wires=w_phys)
                    qml.RZ(phi=theta, wires=w_phys)

        # Entangler for a given layer: one commuting CZ matching (degree 1)
        def apply_entangler(layer: int) -> None:
            if Q < 2:
                return
            delta = self.delta_cycle[layer % len(self.delta_cycle)]
            # build matching E_ℓ = {(π_ℓ(2k), π_ℓ(2k)+Δ mod Q)}
            for k in range(Q // 2):
                i_log = 2 * k
                j_log = (i_log + delta) % Q
                wi = data_wires[permuted_index(i_log, layer)]
                wj = data_wires[permuted_index(j_log, layer)]
                qml.CZ(wires=[wi, wj])

        # Apply layers with coherent head branching
        H = self.heads
        if anc == 0 or H == 1:
            # Single head path (no ancilla controls)
            for layer in range(self.layers):
                apply_encoding_half(x, head=0, layer=layer, half_tag='A')
                apply_entangler(layer)
                apply_encoding_half(x, head=0, layer=layer, half_tag='B')
        else:
            # Multi-head: apply each head's encoder controlled on ancilla bit pattern
            for layer in range(self.layers):
                # Half A for all heads (controlled)
                for h in range(H):
                    ctrl_vals = self._bit_list(h, anc)
                    qml.ctrl(apply_encoding_half, control=ancilla_wires, control_values=ctrl_vals)(x, h, layer, 'A')
                # Shared entangler (head-independent)
                apply_entangler(layer)
                # Half B for all heads (controlled)
                for h in range(H):
                    ctrl_vals = self._bit_list(h, anc)
                    qml.ctrl(apply_encoding_half, control=ancilla_wires, control_values=ctrl_vals)(x, h, layer, 'B')

        # No measurements here; BaseFeatureMap handles measurement elsewhere if needed.
