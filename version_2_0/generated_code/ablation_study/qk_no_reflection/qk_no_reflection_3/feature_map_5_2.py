import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from math import ceil, gcd
from typing import List, Optional, Sequence, Tuple, Dict


class HOAIE1FFeatureMap(BaseFeatureMap):
    """HO‑AIE‑1F: Head‑Orthogonal Axis‑Interleaved Echo with 1‑Factor Scheduling.

    Implements a qubit‑agnostic, strictly linear data encoding with coherent multi‑head
    superposition, axis‑interleaved echo ordering, and thin commuting CZ entanglers
    via 1‑factorization. All parameters are data‑independent and deterministic.

    Args:
        n_qubits (int): total number of qubits (data + optional ancillas).
        heads (int, optional): desired number of coherent heads. Defaults to 2. Internally,
            heads are realized using m=ceil(log2(H)) ancillas and we activate all 2^m heads.
        sparsity_m (int, optional): nonzero count per sparse projection. Defaults to 6.
        latin_stride (int, optional): coprime stride for Latin scheduling over 80 features.
            Defaults to 7; adjusted to nearest coprime to 80 if needed.
        perm_stride_base (int, optional): base stride for logical reindexing π_{h,ℓ}; per head
            we adjust to a head‑specific coprime stride. Defaults to 3.
        perm_shift_base (int, optional): base layer shift for π_{h,ℓ}. Defaults to 1.
        gamma (float, optional): Z‑axis scale γ. Defaults to np.pi.
        eta (float, optional): X/Y‑axis scale η. Defaults to np.pi/2.
        layers (Optional[int], optional): number of layers L; if None, uses ceil(80/(2Q)).
        delta_cycle_heads (Optional[Sequence[Sequence[int]]], optional): per‑head CZ distance
            cycles; if None, head h uses [1+h, 3+h] modulo Q (sanitized to nonzero).
    """

    def __init__(
        self,
        n_qubits: int,
        heads: int = 2,
        sparsity_m: int = 6,
        latin_stride: int = 7,
        perm_stride_base: int = 3,
        perm_shift_base: int = 1,
        gamma: float = np.pi,
        eta: float = np.pi / 2.0,
        layers: Optional[int] = None,
        delta_cycle_heads: Optional[Sequence[Sequence[int]]] = None,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits

        # Ancillas to realize coherent heads; activate all 2^m heads
        req_heads = max(1, int(heads))
        anc_guess = 0 if req_heads <= 1 else int(np.ceil(np.log2(req_heads)))
        if anc_guess >= n_qubits:
            self.ancilla_count: int = 0
        else:
            self.ancilla_count = anc_guess
        self.heads_eff: int = 1 << self.ancilla_count  # use all head bitstrings

        # Data qubits count
        self.Q: int = max(0, n_qubits - self.ancilla_count)

        # Latin stride, ensure coprime with 80
        self.sparsity_m: int = max(1, int(sparsity_m))
        self.latin_stride: int = int(latin_stride)
        if gcd(self.latin_stride, 80) != 1:
            for a in range(self.latin_stride, self.latin_stride + 80):
                if gcd(a, 80) == 1:
                    self.latin_stride = a
                    break

        # Logical reindexing base params
        self.perm_stride_base: int = max(1, int(perm_stride_base)) if self.Q > 0 else 1
        self.perm_shift_base: int = int(perm_shift_base)

        # Axis scales
        self.gamma: float = float(gamma)
        self.eta: float = float(eta)

        # Layers: cover all 80 features on both axes before reuse
        if layers is None:
            self.layers: int = max(1, int(ceil(80.0 / (2.0 * max(1, self.Q)))))
        else:
            self.layers = max(1, int(layers))

        # Per-head delta cycles for 1-factor entangler
        self.delta_cycles: List[List[int]] = []
        if delta_cycle_heads is None:
            for h in range(max(1, self.heads_eff)):
                base = [1 + h, 3 + h]
                if self.Q > 1:
                    cyc = [d % self.Q or 1 for d in base]
                else:
                    cyc = [1]
                # remove duplicates preserving order
                seen = set()
                dd: List[int] = []
                for d in cyc:
                    if d not in seen:
                        dd.append(d)
                        seen.add(d)
                self.delta_cycles.append(dd)
        else:
            for cyc in delta_cycle_heads:
                dlist = list(int(d) for d in cyc)
                if self.Q > 1:
                    dlist = [d % self.Q or 1 for d in dlist]
                else:
                    dlist = [1]
                self.delta_cycles.append(dlist if len(dlist) > 0 else [1])
            # if provided fewer than heads_eff, repeat pattern
            while len(self.delta_cycles) < max(1, self.heads_eff):
                self.delta_cycles.append(self.delta_cycles[-1])

    # ------------------------- helpers -------------------------
    @staticmethod
    def _bit_list(value: int, width: int) -> List[bool]:
        return [bool((value >> i) & 1) for i in range(width)]

    @staticmethod
    def _popcount(x: int) -> int:
        return bin(x).count("1")

    def _walsh_sign(self, idx: int, row: int) -> int:
        # Walsh sequency sign using bitwise dot parity over 6-bit domain
        i = idx & 0x3F
        r = row & 0x3F
        if r == 0:
            r = 1
        return 1 if (self._popcount(i & r) % 2 == 0) else -1

    def _walsh_row_id(self, head: int, layer: int, q: int, tag: int) -> int:
        # Deterministic row id in [1,63]
        val = (head * 11400714819323198485 & 0xFFFFFFFF) ^ (layer * 2654435761) ^ (q * 97531) ^ (tag * 4099)
        rid = (val & 0x3F)
        return rid if rid != 0 else 1

    def _latin_indices_exclusive(self, start: int, stride: int, m: int, exclude: set) -> List[int]:
        out: List[int] = []
        k = 0
        while len(out) < m and k < 80 * 3:
            idx = (start + k * stride) % 80
            if idx not in exclude:
                out.append(idx)
                exclude.add(idx)
            k += 1
        # fallback fill if needed
        if len(out) < m:
            for t in range(80):
                if t not in exclude:
                    out.append(t)
                    exclude.add(t)
                if len(out) >= m:
                    break
        return out[:m]

    def _axis_mask_head(self, head: int, logical_q: int) -> str:
        # Base mask: even -> X, odd -> Y; head-orthogonalization via parity shift by head%2
        shift = head & 1
        return 'X' if ((logical_q + shift) % 2 == 0) else 'Y'

    def _perm_params_for_head(self, head: int) -> Tuple[int, int]:
        if self.Q <= 0:
            return 1, 0
        # head-specific stride: perm_stride_base + 2*head, adjusted to coprime with Q
        stride = max(1, self.perm_stride_base + 2 * head)
        if gcd(stride, self.Q) != 1:
            for a in range(stride, stride + max(3, self.Q)):
                if gcd(a, self.Q) == 1:
                    stride = a
                    break
        shift = (self.perm_shift_base + head) % max(1, self.Q)
        return stride, shift

    def _permuted_index(self, q: int, layer: int, head: int) -> int:
        if self.Q == 0:
            return 0
        s, sh = self._perm_params_for_head(head)
        return (q * s + layer * sh) % self.Q

    def _indices_for_hlq(self, head: int, layer: int, q: int) -> Dict[str, List[int]]:
        # Produce disjoint sets for halves A and B, separately for Z and axis parts
        base = (37 * layer + 17 * q + 23 * head) % 80
        # Z-part
        exclZ: set = set()
        zA_start = (base + 5) % 80
        zB_start = (zA_start + 13) % 80
        Z_A = self._latin_indices_exclusive(zA_start, self.latin_stride, self.sparsity_m, exclZ)
        Z_B = self._latin_indices_exclusive(zB_start, self.latin_stride, self.sparsity_m, exclZ)
        # axis-part
        exclA: set = set()
        aA_start = (base + 11) % 80
        aB_start = (aA_start + 19) % 80
        AX_A = self._latin_indices_exclusive(aA_start, self.latin_stride, self.sparsity_m, exclA)
        AX_B = self._latin_indices_exclusive(aB_start, self.latin_stride, self.sparsity_m, exclA)
        return {'Z_A': Z_A, 'Z_B': Z_B, 'AX_A': AX_A, 'AX_B': AX_B}

    # ---------------------------- feature map ----------------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        if x is None:
            return
        x = np.asarray(x).reshape(-1)
        if x.size < 80:
            x = np.pad(x, (0, 80 - x.size))
        elif x.size > 80:
            x = x[:80]

        Q = self.Q
        anc = self.ancilla_count
        ancilla_wires: List[int] = list(range(anc))
        data_wires: List[int] = list(range(anc, anc + Q))

        # Prepare coherent superposition over ancillas (uniform over 2^m states)
        if anc > 0:
            for w in ancilla_wires:
                qml.Hadamard(wires=w)

        # Helper: apply one encoding half (A/B) for head and layer
        def apply_encoding_half(x_arr: np.ndarray, head: int, layer: int, half_tag: str) -> None:
            for q in range(Q):
                axis = self._axis_mask_head(head, q)
                idxs = self._indices_for_hlq(head, layer, q)
                # Walsh rows per slot
                rowZ = self._walsh_row_id(head=head, layer=layer, q=q, tag=(11 if half_tag == 'A' else 12))
                rowA = self._walsh_row_id(head=head, layer=layer, q=q, tag=(21 if (axis == 'X') else 22) + (0 if half_tag == 'A' else 8))
                if half_tag == 'A':
                    iz = idxs['Z_A']
                    ia = idxs['AX_A']
                else:
                    iz = idxs['Z_B']
                    ia = idxs['AX_B']
                sumZ = 0.0
                for i in iz:
                    sumZ += float(self._walsh_sign(i, rowZ)) * float(x_arr[i])
                sumA = 0.0
                for i in ia:
                    sumA += float(self._walsh_sign(i, rowA)) * float(x_arr[i])
                theta = 0.5 * self.gamma * (sumZ / float(self.sparsity_m))
                phi = 0.5 * self.eta * (sumA / float(self.sparsity_m))
                w_phys = data_wires[self._permuted_index(q, layer, head)] if Q > 0 else None
                if half_tag == 'A':
                    qml.RZ(phi=theta, wires=w_phys)
                    if axis == 'X':
                        qml.RX(phi=phi, wires=w_phys)
                    else:
                        qml.RY(phi=phi, wires=w_phys)
                else:
                    if axis == 'X':
                        qml.RX(phi=phi, wires=w_phys)
                    else:
                        qml.RY(phi=phi, wires=w_phys)
                    qml.RZ(phi=theta, wires=w_phys)

        # Head- and layer-specific entangler (one CZ matching)
        def apply_entangler(head: int, layer: int) -> None:
            if Q < 2:
                return
            cyc = self.delta_cycles[head % len(self.delta_cycles)]
            delta = cyc[layer % len(cyc)]
            for k in range(Q // 2):
                i_log = 2 * k
                j_log = (i_log + delta) % Q
                wi = data_wires[self._permuted_index(i_log, layer, head)]
                wj = data_wires[self._permuted_index(j_log, layer, head)]
                qml.CZ(wires=[wi, wj])

        # Apply layers with coherent heads (controlled on ancillas if present)
        H_eff = max(1, self.heads_eff)
        if anc == 0 or H_eff == 1:
            for layer in range(self.layers):
                apply_encoding_half(x, head=0, layer=layer, half_tag='A')
                apply_entangler(head=0, layer=layer)
                apply_encoding_half(x, head=0, layer=layer, half_tag='B')
        else:
            for layer in range(self.layers):
                # Half A per head
                for h in range(H_eff):
                    ctrl_vals = self._bit_list(h, anc)
                    qml.ctrl(apply_encoding_half, control=ancilla_wires, control_values=ctrl_vals)(x, h, layer, 'A')
                # Entangler per head
                for h in range(H_eff):
                    ctrl_vals = self._bit_list(h, anc)
                    qml.ctrl(apply_entangler, control=ancilla_wires, control_values=ctrl_vals)(h, layer)
                # Half B per head
                for h in range(H_eff):
                    ctrl_vals = self._bit_list(h, anc)
                    qml.ctrl(apply_encoding_half, control=ancilla_wires, control_values=ctrl_vals)(x, h, layer, 'B')

        # No measurements in the feature map.
