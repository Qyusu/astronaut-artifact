import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
from typing import Dict, List, Tuple, Optional
import pennylane as qml
import math


class PLCHEDEchoCZ2TriFeatureMap(BaseFeatureMap):
    """PL-CHED-Echo-CZ2Tri feature map.

    Paley–Legendre Coherent-Head Echo with Degree‑2 Tri‑Cycle CZ.

    - Uses m ancilla qubits to create H=2^m coherent heads.
    - Encoders are head-conditioned (multi-controlled) and arranged in echo halves.
    - Per-layer permutation is applied logically to align encoders and entanglers.
    - Degree-2 entangler is a union of two commuting CZ matchings (ring+distance-2 or ring+far).
    - Angles are linear in x with fixed strengths gamma=pi, eta=pi/2.

    Args:
        n_qubits (int): total number of qubits (data + ancilla)
        depth (Optional[int]): number of layers L. If None, set to ceil(80/(2*Q)) with Q=n_qubits-ancillas.
        ancilla_count (int): number of ancilla qubits used for coherent heads. Defaults to 2.
        gamma (float): Z-axis encoding strength. Defaults to pi.
        eta (float): X/Y-axis encoding strength. Defaults to pi/2.
        fan_in (int): number of nonzero feature contributions per slot (must be even). Defaults to 6.
    """

    def __init__(
        self,
        n_qubits: int,
        depth: Optional[int] = None,
        ancilla_count: int = 2,
        gamma: float = math.pi,
        eta: float = math.pi / 2.0,
        fan_in: int = 6,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # basic qubit layout
        self.n_qubits: int = int(n_qubits)

        # choose ancillas ensuring at least 2 data qubits
        anc = int(max(0, ancilla_count))
        if self.n_qubits - anc < 2:
            anc = max(0, self.n_qubits - 2)
        self.ancilla_count: int = anc
        self.H: int = 1 << self.ancilla_count  # number of heads

        # data qubits
        self.Q: int = self.n_qubits - self.ancilla_count
        self.data_wires: List[int] = list(range(self.Q))
        self.ancilla_wires: List[int] = list(range(self.Q, self.Q + self.ancilla_count))

        # hyperparameters
        self.gamma: float = float(gamma)
        self.eta: float = float(eta)
        self.fan_in: int = int(max(2, fan_in + (fan_in % 2 == 1)))  # ensure even and >=2

        # depth default: ceil(80/(2*Q))
        if depth is None:
            self.L: int = int(math.ceil(80.0 / max(1.0, 2.0 * self.Q)))
        else:
            self.L: int = int(max(1, depth))

        # Paley–Legendre H128 and pruned to 80 columns
        self._F128: np.ndarray = self._build_paley_legendre_F128()
        # columns 0..79 will be used for 80 PCA features
        self._F_cols: np.ndarray = self._F128[:, :80].astype(int)

        # layer permutation pi_l and entangler orientation bits
        self._perm_per_layer: List[List[int]] = self._build_permutations(self.Q, self.L)

        # base axis mask chi_0 in {X,Y}, then chi_h(q)=chi_0[(q+h) mod Q]
        self._chi_base: List[bool] = self._build_axis_base_mask(self.Q)

        # DSU ledger with rows and supports per slot (balanced, disjoint halves)
        self._ledger: Dict[Tuple[int, int, int, str, str], Tuple[List[int], List[int], int]] = {}
        # key: (head h, layer l, qubit q, axis_tag in {"Z","CHI"}, half in {"A","B"})
        # value: (plus_indices, minus_indices, row)
        self._build_dsu_ledger()

    # ------------- core builders -------------
    def _build_paley_legendre_F128(self) -> np.ndarray:
        H = self._hadamard_sylvester(128)
        D = np.ones(128, dtype=int)
        p = 127
        for j in range(1, 128):
            # Legendre symbol (j/127) -> 1 or -1
            val = pow(j % p, (p - 1) // 2, p)
            D[j] = 1 if val == 1 else -1
        # F = H * Diag(D)
        F = H * D[np.newaxis, :]
        return F

    def _hadamard_sylvester(self, n: int) -> np.ndarray:
        # n must be power of 2
        assert n and ((n & (n - 1)) == 0), "Sylvester order must be power of 2"
        H = np.array([[1]], dtype=int)
        k = 1
        while k < n:
            H = np.block([[H, H], [H, -H]])
            k *= 2
        return H

    def _find_coprime_step(self, Q: int, preferred: int = 3) -> int:
        def gcd(a: int, b: int) -> int:
            while b:
                a, b = b, a % b
            return a
        if Q <= 1:
            return 1
        if gcd(preferred, Q) == 1:
            return preferred
        for s in range(2, Q):
            if gcd(s, Q) == 1:
                return s
        return 1

    def _build_permutations(self, Q: int, L: int) -> List[List[int]]:
        if Q <= 0:
            return []
        step = self._find_coprime_step(Q, preferred=3)
        perms: List[List[int]] = []
        for l in range(L):
            perm = [int((q * step + l) % Q) for q in range(Q)]
            perms.append(perm)
        return perms

    def _build_axis_base_mask(self, Q: int) -> List[bool]:
        # Build a deterministic pseudo-random balanced mask over {X(True), Y(False)}
        # Using a simple LCG for reproducibility
        mask: List[bool] = []
        seed = (0xC0FFEE ^ (Q * 0x9E3779B1)) & 0x7FFFFFFF
        for _ in range(Q):
            seed = (1103515245 * seed + 12345) & 0x7FFFFFFF
            bit = (seed >> 15) & 1
            mask.append(bool(bit))
        # ensure not all same
        if all(mask) or (not any(mask)):
            for i in range(Q):
                mask[i] = (i % 2 == 0)
        return mask

    def _gcd(self, a: int, b: int) -> int:
        while b:
            a, b = b, a % b
        return a

    def _select_supports(
        self,
        row: int,
        fan_in: int,
        seed: int,
        half_tag: str,
    ) -> Tuple[List[int], List[int]]:
        # positions with +1 / -1 in F[row, 0..79]
        row_vals = self._F_cols[row]
        plus_pos = [i for i in range(80) if row_vals[i] > 0]
        minus_pos = [i for i in range(80) if row_vals[i] < 0]
        half = fan_in // 2
        # choose coprime stride
        cop_candidates = [1, 3, 5, 7, 9, 11, 13, 17, 19, 21, 23, 27, 29, 31, 33, 37, 39, 41, 43, 47, 49, 51, 53, 57, 59, 61, 63, 67, 69, 71, 73, 77, 79]
        stride = cop_candidates[(seed + (1 if half_tag == 'B' else 0)) % len(cop_candidates)]
        # offsets per half to encourage disjointness
        off_plus = (seed * 37 + (0 if half_tag == 'A' else 13)) % max(1, len(plus_pos))
        off_minus = (seed * 53 + (0 if half_tag == 'A' else 17)) % max(1, len(minus_pos))
        sel_plus: List[int] = []
        sel_minus: List[int] = []
        for k in range(half):
            if plus_pos:
                sel_plus.append(plus_pos[(off_plus + k * stride) % len(plus_pos)])
            if minus_pos:
                sel_minus.append(minus_pos[(off_minus + k * stride) % len(minus_pos)])
        return sel_plus, sel_minus

    def _build_dsu_ledger(self) -> None:
        if self.Q <= 0:
            return
        for h in range(self.H):
            for l in range(self.L):
                for q in range(self.Q):
                    base_seed = (h * 1315423911 + l * 2654435761 + q * 97531) & 0x7FFFFFFF
                    # Z, half A
                    rowA_Z = (base_seed + 17 * l + 31 * q + 13 * h) % 128
                    rowB_Z = rowA_Z ^ 64
                    pA_Z, mA_Z = self._select_supports(rowA_Z, self.fan_in, base_seed ^ 0x5555, 'A')
                    pB_Z, mB_Z = self._select_supports(rowB_Z, self.fan_in, base_seed ^ 0xAAAA, 'B')
                    self._ledger[(h, l, q, 'Z', 'A')] = (pA_Z, mA_Z, rowA_Z)
                    self._ledger[(h, l, q, 'Z', 'B')] = (pB_Z, mB_Z, rowB_Z)

                    # CHI (X/Y), independent rows, halves paired via xor 64
                    rowA_C = (base_seed ^ 0x9E3779B9) % 128
                    rowB_C = rowA_C ^ 64
                    pA_C, mA_C = self._select_supports(rowA_C, self.fan_in, base_seed ^ 0xDEADBEEF, 'A')
                    pB_C, mB_C = self._select_supports(rowB_C, self.fan_in, base_seed ^ 0xA5A5A5A5, 'B')
                    self._ledger[(h, l, q, 'CHI', 'A')] = (pA_C, mA_C, rowA_C)
                    self._ledger[(h, l, q, 'CHI', 'B')] = (pB_C, mB_C, rowB_C)

    # ------------- entangler edges -------------
    def _ring_matching(self, phys: List[int], start: int) -> List[Tuple[int, int]]:
        Q = len(phys)
        edges: List[Tuple[int, int]] = []
        for i in range(start, Q, 2):
            a = phys[i]
            b = phys[(i + 1) % Q]
            edges.append((a, b))
        return edges

    def _dist2_matching(self, phys: List[int], start: int) -> List[Tuple[int, int]]:
        Q = len(phys)
        edges: List[Tuple[int, int]] = []
        for i in range(start, Q, 2):
            a = phys[i]
            b = phys[(i + 2) % Q]
            if a != b:
                edges.append((a, b))
        return edges

    def _far_matching(self, phys: List[int], delta: int) -> List[Tuple[int, int]]:
        Q = len(phys)
        used = set()
        edges: List[Tuple[int, int]] = []
        # build a pairing using even anchors to avoid duplicates
        for i in range(0, Q, 2):
            j = (i + delta) % Q
            a, b = phys[i], phys[j]
            key = tuple(sorted((a, b)))
            if a == b or (a in used) or (b in used):
                continue
            if key in used:
                continue
            used.add(a)
            used.add(b)
            edges.append((a, b))
        return edges

    def _primitive_like(self, Q: int) -> int:
        # find small g coprime to Q
        for g in [3, 5, 7, 11, 13, 17, 19]:
            if self._gcd(g, Q) == 1:
                return g
        for g in range(2, max(3, Q)):
            if self._gcd(g, Q) == 1:
                return g
        return 1

    def _layer_entangler_edges(self, l: int, perm_phys: List[int]) -> List[Tuple[int, int]]:
        Q = len(perm_phys)
        edges_set = set()
        # orientation bits
        o_ring = l % 2
        if l % 2 == 0:
            # even: ring + distance-2
            m1 = self._ring_matching(perm_phys, start=o_ring)
            m2 = self._dist2_matching(perm_phys, start=(1 - o_ring))
        else:
            # odd: ring + far
            g = self._primitive_like(Q)
            delta = pow(g, l + 1, Q)
            if delta in (0, 1, 2):
                delta = (delta + 3) % Q if Q > 3 else 1
            m1 = self._ring_matching(perm_phys, start=o_ring)
            m2 = self._far_matching(perm_phys, delta=delta)
        for (a, b) in m1 + m2:
            if a == b:
                continue
            key = tuple(sorted((a, b)))
            if key not in edges_set:
                edges_set.add(key)
        return [e for e in edges_set]

    # ------------- angle computation -------------
    def _angle_from_supports(self, x: np.ndarray, plus_idx: List[int], minus_idx: List[int], strength: float) -> float:
        sp = float(np.sum(x[plus_idx])) if plus_idx else 0.0
        sm = float(np.sum(x[minus_idx])) if minus_idx else 0.0
        return float(strength * (sp - sm) / float(self.fan_in))

    # ------------- encoder blocks -------------
    def _apply_encoder_half(
        self,
        x: np.ndarray,
        h: int,
        l: int,
        half: str,
        perm_phys: List[int],
        axis_mask_head: List[bool],
    ) -> None:
        # Apply RZ then Rχ on half A; on half B apply Rχ then RZ (echo ordering)
        for q in range(self.Q):
            wire = perm_phys[q]
            # ledger keys
            pZ, mZ, _ = self._ledger[(h, l, q, 'Z', half)]
            pC, mC, _ = self._ledger[(h, l, q, 'CHI', half)]

            theta = self._angle_from_supports(x, pZ, mZ, strength=self.gamma / 2.0)  # theta^{half}
            phi = self._angle_from_supports(x, pC, mC, strength=self.eta / 2.0)      # phi^{half}

            # axis choice
            use_X = axis_mask_head[q]
            if half == 'A':
                # Half A: RZ(theta/2) then Rχ(phi/2)
                qml.RZ(phi=0.5 * theta, wires=wire)
                if use_X:
                    qml.RX(phi=0.5 * phi, wires=wire)
                else:
                    qml.RY(phi=0.5 * phi, wires=wire)
            else:
                # Half B: Rχ(phi/2) then RZ(theta/2)
                if use_X:
                    qml.RX(phi=0.5 * phi, wires=wire)
                else:
                    qml.RY(phi=0.5 * phi, wires=wire)
                qml.RZ(phi=0.5 * theta, wires=wire)

    # ------------- main feature map -------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        # safety: ensure float vector of length 80
        x = np.asarray(x, dtype=float).reshape(-1)
        if x.shape[0] != 80:
            # pad or crop deterministically if needed
            if x.shape[0] < 80:
                pad = np.zeros(80, dtype=float)
                pad[: x.shape[0]] = x
                x = pad
            else:
                x = x[:80]

        # Prepare coherent heads on ancillas: uniform superposition via H^{\otimes m}
        for w in self.ancilla_wires:
            qml.Hadamard(wires=w)

        # Single H^{\otimes Q} on data qubits prior to echo halves
        for w in self.data_wires:
            qml.Hadamard(wires=w)

        # Per-layer processing
        for l in range(self.L):
            # logical permutation for this layer
            perm = self._perm_per_layer[l]
            perm_phys = [self.data_wires[idx] for idx in perm]

            # build axis mask for head h on this layer (chi_h)
            # chi_h(q) = chi_0[(q + h) mod Q] on half A, and complement on half B

            # Define per-head controlled encoder functions
            def make_halfA(hh: int):
                axis_mask_head = [self._chi_base[(q + hh) % self.Q] for q in range(self.Q)]

                def _encA():
                    self._apply_encoder_half(x=x, h=hh, l=l, half='A', perm_phys=perm_phys, axis_mask_head=axis_mask_head)

                return _encA

            def make_halfB(hh: int):
                axis_mask_head = [not self._chi_base[(q + hh) % self.Q] for q in range(self.Q)]

                def _encB():
                    self._apply_encoder_half(x=x, h=hh, l=l, half='B', perm_phys=perm_phys, axis_mask_head=axis_mask_head)

                return _encB

            # Half A: apply all head-conditioned encoders
            if self.ancilla_count > 0:
                for h in range(self.H):
                    encA = make_halfA(h)
                    ctrl_bits = [(h >> i) & 1 for i in range(self.ancilla_count)]
                    qml.ctrl(encA, control=self.ancilla_wires, control_values=ctrl_bits)()
            else:
                # no ancillas: single head
                encA = make_halfA(0)
                encA()

            # Entangler for this layer (uncontrolled), degree-2 union
            edges = self._layer_entangler_edges(l, perm_phys)
            for (a, b) in edges:
                qml.CZ(wires=(a, b))

            # Half B: apply all head-conditioned encoders with complemented axis masks
            if self.ancilla_count > 0:
                for h in range(self.H):
                    encB = make_halfB(h)
                    ctrl_bits = [(h >> i) & 1 for i in range(self.ancilla_count)]
                    qml.ctrl(encB, control=self.ancilla_wires, control_values=ctrl_bits)()
            else:
                encB = make_halfB(0)
                encB()
