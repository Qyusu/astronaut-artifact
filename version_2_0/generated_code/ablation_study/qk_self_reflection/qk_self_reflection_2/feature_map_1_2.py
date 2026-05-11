import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import List, Tuple, Dict, Optional
import math


class PHLSQFMFeatureMap(BaseFeatureMap):
    """PHLS-QFM: Paley–Hadamard Low‑Coherence Superposed Feature Map with Wire Permutations.

    Deterministic, linear encodings with ancilla-controlled multi-head superposition.
    Works for arbitrary n_qubits. Defaults tuned for a 10-qubit noiseless simulator.
    """

    def __init__(
        self,
        n_qubits: int,
        m_ancillas: Optional[int] = None,
        depth_L: Optional[int] = None,
        gamma: float = np.pi,
        eta: float = np.pi / 2,
        fan_in: int = 5,
        seed: int = 23,
    ) -> None:
        """Initialize PHLS-QFM.

        Args:
            n_qubits (int): total qubits (ancillas + work)
            m_ancillas (Optional[int], optional): number of ancillas (heads = 2**m). Defaults to 2 for n_qubits=10.
            depth_L (Optional[int], optional): layers; defaults to ceil(80/(2*Q)).
            gamma (float, optional): RZ scale. Defaults to pi.
            eta (float, optional): RX scale. Defaults to pi/2.
            fan_in (int, optional): sparsity per slot (3–6 recommended). Defaults to 5.
            seed (int, optional): deterministic tiebreak seed. Defaults to 23.
        """
        super().__init__(platform=PENNYLANE_PLATFORM, n_qubits=n_qubits)

        # basic config
        self.n_qubits: int = int(n_qubits)
        self.n_features: int = 80
        self.seed: int = int(seed)

        # choose ancillas so that Q remains reasonably large; default m=2 at n=10 -> Q=8
        if m_ancillas is None:
            m_guess = 2 if self.n_qubits >= 6 else 1
        else:
            m_guess = int(m_ancillas)
        m_guess = max(1, min(self.n_qubits - 2, m_guess))
        self.m: int = m_guess
        self.M: int = 1 << self.m

        # allocate wires: ancillas first, then work
        self.ancilla_wires: List[int] = list(range(self.m))
        self.work_wires: List[int] = list(range(self.m, self.n_qubits))
        self.Q: int = len(self.work_wires)
        if self.Q < 2:
            # ensure minimal working register
            self.m = max(1, self.n_qubits - 2)
            self.ancilla_wires = list(range(self.m))
            self.work_wires = list(range(self.m, self.n_qubits))
            self.Q = len(self.work_wires)
            self.M = 1 << self.m

        # depth per rule
        if depth_L is None:
            self.L: int = int(np.ceil(self.n_features / (2 * max(1, self.Q))))
        else:
            self.L: int = int(depth_L)
        self.L = max(1, self.L)

        # encoding scales and sparsity
        self.gamma: float = float(gamma)
        self.eta: float = float(eta)
        self.fan_in: int = max(1, int(fan_in))

        # build deterministic Paley–Hadamard frame (rows) and precompute sparse slot specs
        self._H128 = self._sylvester_hadamard(n=128)
        self._D = self._paley_legendre_diagonal(n=128, prime=127)
        self._F0 = (self._D[:, None] * self._H128)[:, : self.n_features].astype(int)  # 128 x 80 in {±1}

        # Precompute low-coherence row ordering (greedy) once
        self._row_order = self._greedy_select_rows(k=min(128, self.M * self.Q * self.L))

        # Build axis-specific sparse specs (coverage-aware sparsification), then tile to all slots
        self._axis_specs_z: List[Tuple[np.ndarray, np.ndarray]] = self._build_axis_specs(axis="z")
        self._axis_specs_x: List[Tuple[np.ndarray, np.ndarray]] = self._build_axis_specs(axis="x")

        # Map specs to all heads/layers/qubits deterministically
        self._specs_z: Dict[Tuple[int, int, int], Tuple[np.ndarray, np.ndarray]] = {}
        self._specs_x: Dict[Tuple[int, int, int], Tuple[np.ndarray, np.ndarray]] = {}
        self._assign_slot_specs()

    # ---------------- Frame and selection helpers ----------------
    def _sylvester_hadamard(self, n: int) -> np.ndarray:
        H = np.array([[1]], dtype=int)
        while H.shape[0] < n:
            H = np.block([[H, H], [H, -H]])
        return H

    def _paley_legendre_diagonal(self, n: int, prime: int = 127) -> np.ndarray:
        # Build Legendre symbol sequence modulo prime for indices 0..n-1
        D = np.ones((n,), dtype=int)
        # indices 1..prime-1 use Legendre symbol (i|p) in {±1}
        for i in range(1, min(n, prime)):
            ls = pow(i, (prime - 1) // 2, prime)
            D[i] = 1 if ls == 1 else -1
        # remaining indices (>= prime) set to +1 deterministically
        return D

    def _normalized_row(self, idx: int) -> np.ndarray:
        r = self._F0[idx].astype(float)
        return r / np.linalg.norm(r)

    def _tentative_sparse_cols(self, row_idx: int, cov: np.ndarray, f: int) -> Tuple[np.ndarray, np.ndarray]:
        signs_full = self._F0[row_idx]
        pos = np.where(signs_full > 0)[0]
        neg = np.where(signs_full < 0)[0]
        need_pos = int(math.ceil(f / 2))
        need_neg = f - need_pos
        # pick least-covered indices first
        pos_sorted = pos[np.argsort(cov[pos], kind="stable")]
        neg_sorted = neg[np.argsort(cov[neg], kind="stable")]
        chosen_pos = pos_sorted[: min(need_pos, len(pos_sorted))]
        chosen_neg = neg_sorted[: min(need_neg, len(neg_sorted))]
        # if imbalance, fill from the other sign
        remaining = f - (len(chosen_pos) + len(chosen_neg))
        if remaining > 0:
            rest_pool = np.setdiff1d(np.arange(self.n_features), np.concatenate([chosen_pos, chosen_neg]), assume_unique=False)
            rest_sorted = rest_pool[np.argsort(cov[rest_pool], kind="stable")]
            extra = rest_sorted[:remaining]
            # signs from full row
            cols = np.concatenate([chosen_pos, chosen_neg, extra])
        else:
            cols = np.concatenate([chosen_pos, chosen_neg])
        signs = signs_full[cols]
        return cols.astype(int), signs.astype(int)

    def _greedy_select_rows(self, k: int) -> List[int]:
        # Greedy mutual-coherence minimization with light coverage penalty
        candidates = list(range(self._F0.shape[0]))
        selected: List[int] = []
        cov = np.zeros((self.n_features,), dtype=float)
        lam = 0.01
        # pre-normalize rows
        rows_norm = {i: self._normalized_row(i) for i in candidates}
        for _ in range(k):
            best_i = None
            best_score = float("inf")
            for i in candidates:
                if i in selected:
                    continue
                # coherence term
                if not selected:
                    coh = 0.0
                else:
                    coh = max(abs(float(rows_norm[i] @ rows_norm[j])) for j in selected)
                # tentative coverage penalty after sparsification
                cols, _ = self._tentative_sparse_cols(row_idx=i, cov=cov, f=self.fan_in)
                penalty = float(np.mean(cov[cols])) if cols.size > 0 else 0.0
                score = coh + lam * penalty
                if score < best_score:
                    best_score = score
                    best_i = i
            if best_i is None:
                break
            selected.append(best_i)
            # update tentative coverage
            cols, _ = self._tentative_sparse_cols(row_idx=best_i, cov=cov, f=self.fan_in)
            cov[cols] += 1.0
            if len(selected) >= k:
                break
        return selected

    def _build_axis_specs(self, axis: str) -> List[Tuple[np.ndarray, np.ndarray]]:
        # Coverage-aware sparsification for a single axis
        cov = np.zeros((self.n_features,), dtype=int)
        specs: List[Tuple[np.ndarray, np.ndarray]] = []
        for ri in self._row_order:
            cols, signs = self._tentative_sparse_cols(row_idx=ri, cov=cov.astype(float), f=self.fan_in)
            specs.append((cols, signs))
            cov[cols] += 1
        return specs

    def _assign_slot_specs(self) -> None:
        # Assign specs to slots (k,l,q) deterministically, tiling if needed
        per_axis_slots = self.M * self.L * self.Q
        nz = len(self._axis_specs_z)
        nx = len(self._axis_specs_x)
        for k in range(self.M):
            for l in range(self.L):
                for qi in range(self.Q):
                    idx = (k * self.L + l) * self.Q + qi
                    cols_z, signs_z = self._axis_specs_z[idx % nz]
                    cols_x, signs_x = self._axis_specs_x[(idx + per_axis_slots // 3) % nx]  # offset to decorrelate
                    self._specs_z[(k, l, qi)] = (cols_z.copy(), signs_z.copy())
                    self._specs_x[(k, l, qi)] = (cols_x.copy(), signs_x.copy())

    # ---------------- Entanglers and permutations ----------------
    def _edges_ring(self, order: List[int]) -> List[Tuple[int, int]]:
        Q = len(order)
        if Q <= 1:
            return []
        edges = []
        for i in range(Q):
            j = (i + 1) % Q
            if i < j:
                edges.append((order[i], order[j]))
        return edges

    def _edges_dist2(self, order: List[int]) -> List[Tuple[int, int]]:
        Q = len(order)
        if Q <= 2:
            return self._edges_ring(order)
        edges = []
        for i in range(Q):
            j = (i + 2) % Q
            if i < j:
                edges.append((order[i], order[j]))
        return edges

    def _coprime_generator(self, Q: int) -> int:
        for g in [2, 3, 5, 7, 11, 13]:
            if math.gcd(g, Q) == 1:
                return g
        # fallback
        for g in range(2, Q):
            if math.gcd(g, Q) == 1:
                return g
        return 1

    def _edges_expander(self, order: List[int]) -> List[Tuple[int, int]]:
        Q = len(order)
        if Q <= 1:
            return []
        g = self._coprime_generator(Q)
        edges = set()
        # map positions by modular multiplier on positions, then translate to physical wires via order list
        for i in range(Q):
            j1 = (g * i) % Q
            j2 = (pow(g, 2, Q) * i) % Q
            a, b = min(i, j1), max(i, j1)
            c, d = min(i, j2), max(i, j2)
            if a != b:
                edges.add((order[a], order[b]))
            if c != d:
                edges.add((order[c], order[d]))
        return sorted(list(edges))

    def _apply_entangler(self, order: List[int], pattern: int) -> None:
        if pattern == 0:
            edges = self._edges_ring(order)
        elif pattern == 1:
            edges = self._edges_dist2(order)
        else:
            edges = self._edges_expander(order)
        for u, v in edges:
            qml.CZ(wires=[u, v])

    def _permute_order(self, order: List[int], layer: int) -> List[int]:
        # Modular affine permutation on positions: new_pos = (a*i + b) mod Q, with gcd(a,Q)=1
        Q = len(order)
        if Q <= 1:
            return order
        a_candidates = [2 + (layer % 3), 3, 5, 7]
        a = next((aa for aa in a_candidates if math.gcd(aa, Q) == 1), self._coprime_generator(Q))
        b = (layer + 1) % Q
        new_order = [0] * Q
        for i in range(Q):
            new_pos = (a * i + b) % Q
            new_order[new_pos] = order[i]
        return new_order

    # ---------------- Encoding utilities ----------------
    def _bitstring(self, k: int, m: int) -> List[bool]:
        return [bool((k >> i) & 1) for i in range(m)]

    def _angle(self, x: np.ndarray, cols: np.ndarray, signs: np.ndarray, scale: float) -> float:
        # linear encoding with l1 normalization
        s = float(np.dot(signs.astype(float), x[cols]))
        return scale * (s / float(len(cols) if len(cols) > 0 else 1))

    # ---------------- Feature map circuit ----------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit for the PHLS-QFM feature map.

        Args:
            x (np.ndarray): input vector of shape (80,), normalized to [0,1].
        """
        # ancilla superposition
        for a in self.ancilla_wires:
            qml.Hadamard(wires=a)

        # local working order (logical) for this call
        order = list(self.work_wires)

        # controlled encoding across heads and layers
        for l in range(self.L):
            # apply controlled single-qubit encodings per head
            for k in range(self.M):
                bits = self._bitstring(k=k, m=self.m)

                def layer_ops():
                    for qi in range(self.Q):
                        w = order[qi]
                        cols_z, signs_z = self._specs_z[(k, l, qi)]
                        cols_x, signs_x = self._specs_x[(k, l, qi)]
                        phiz = self._angle(x=x, cols=cols_z, signs=signs_z, scale=self.gamma)
                        phix = self._angle(x=x, cols=cols_x, signs=signs_x, scale=self.eta)
                        qml.RZ(phi=phiz, wires=w)
                        qml.RX(phi=phix, wires=w)

                qml.ctrl(layer_ops, control=self.ancilla_wires, control_values=bits)()

            # entangle and permute wires (data-independent)
            self._apply_entangler(order=order, pattern=l % 3)
            order = self._permute_order(order=order, layer=l)
