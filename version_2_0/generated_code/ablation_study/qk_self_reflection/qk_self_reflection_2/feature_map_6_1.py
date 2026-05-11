import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from math import pi, sqrt
from typing import List, Tuple


class HOSEncZZHCWFeatureMap(BaseFeatureMap):
    """HOS-EncZZ-HCW feature map.

    Head-Orthogonal Sign Coding + In-Encoder ZZ on Head-Conditioned Walk Mixer (refined).
    Non-trainable, data-linear angles; scalable to any number of qubits. The total qubit
    register is split into ancillas (head selectors) and work qubits (encoders).
    """

    def __init__(self, n_qubits: int, depth: int = 2, ancilla_qubits: int | None = None, beta0: float = pi / 10, bank_size: int = 257) -> None:
        """Initialize feature map.

        Args:
            n_qubits (int): total number of qubits (ancilla + work)
            depth (int, optional): encoder depth L. Defaults to 2.
            ancilla_qubits (int | None, optional): number of ancilla head qubits. If None,
                chosen deterministically from n_qubits. Defaults to None.
            beta0 (float, optional): base ZZ encoding scale for in-encoder RZZ. Defaults to pi/10.
            bank_size (int, optional): size of the projection bank. Defaults to 257.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.depth: int = max(1, int(depth))
        # determine ancilla qubits (>=1 if possible, <=3 by default for practicality)
        if ancilla_qubits is None:
            self.m_anc: int = max(1, min(3, n_qubits // 4)) if n_qubits >= 3 else 1
        else:
            self.m_anc = max(1, min(int(ancilla_qubits), max(1, n_qubits - 1)))
        # work qubits
        self.Q: int = max(1, n_qubits - self.m_anc)
        # number of heads (2^m)
        self.H: int = 1 << self.m_anc

        # scales
        self.beta0: float = float(beta0)
        self.C_scales: List[float] = [1.0, sqrt(2) / 2.0, sqrt(3) / 2.0, sqrt(5) / 3.0]
        # mixer/ancilla scales (fixed constants chosen from offline heuristics)
        self.delta_c: float = pi / 12  # ancilla coin RZ
        self.delta_cw: float = pi / 10  # ancilla-work ZZ
        self.delta_aa: float = pi / 12  # ancilla-ancilla ZZ
        self.delta_tap: float = pi / 16  # weak H-RZ-H tap on ancilla
        self.entangler_strength: float = 0.35  # constant IsingZZ entangler in E_{k,ℓ}

        # deterministic mapping constants
        self._seed0: int = 911
        self._A: int = 131
        self._B: int = 197
        self._C: int = 239
        self._seed0_e: int = 733
        self._A2: int = 149
        self._B2: int = 173
        self._C2: int = 181

        # feature space size (PCA reduced)
        self.F: int = 80

        # bank size
        self.N_bank: int = int(bank_size)

        # precompute Hadamard H_128 and truncated candidates for heads
        H128 = self._hadamard_sylvester(128)
        self._hadamard_trunc80 = H128[:, : self.F].astype(np.int8)

        # build head masks (H rows selected to minimize coherence after truncation)
        self.head_masks: np.ndarray = self._build_head_masks(self.H)  # shape (H, 80), entries in {+1,-1}/80 L1-normed

        # build projection bank with low coherence and certified coverage
        self.bank_rows: np.ndarray = self._build_projection_bank(self.N_bank)  # shape (N_bank, 80)

        # precompute supports for bank rows (for fast dot if needed)
        self.bank_supports: List[np.ndarray] = [np.nonzero(np.abs(r) > 0)[0] for r in self.bank_rows]

    # -------------------------------------------------------
    # Public API: feature map circuit
    # -------------------------------------------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of the feature map. Input x in [0,1]^80.

        Args:
            x (np.ndarray): one sample, shape (80,)
        """
        x = np.asarray(x, dtype=float)
        if x.shape[0] != self.F:
            # pad or truncate deterministically if any mismatch
            if x.shape[0] < self.F:
                x = np.pad(x, (0, self.F - x.shape[0]), mode="constant")
            else:
                x = x[: self.F]

        anc_wires = list(range(self.m_anc))
        work_wires = list(range(self.m_anc, self.m_anc + self.Q))

        # prepare equal superposition over heads (ancillas)
        for a in anc_wires:
            qml.Hadamard(wires=a)

        # First C-U(x)
        for k in range(self.H):
            def apply_head_unitary_k(k_idx: int = k):
                self._apply_encoder_block(x=x, head_index=k_idx, work_wires=work_wires)

            ctrl_vals = self._head_bits(k)
            qml.ctrl(apply_head_unitary_k, control=anc_wires, control_values=ctrl_vals)()

        # Mixer M(x): ancilla taps, ancilla-ancilla ZZ ring, and ancilla-work ZZ couplings
        self._apply_mixer(x=x, anc_wires=anc_wires, work_wires=work_wires)

        # Second C-U(x)
        for k in range(self.H):
            def apply_head_unitary_k2(k_idx: int = k):
                self._apply_encoder_block(x=x, head_index=k_idx, work_wires=work_wires)

            ctrl_vals = self._head_bits(k)
            qml.ctrl(apply_head_unitary_k2, control=anc_wires, control_values=ctrl_vals)()

    # -------------------------------------------------------
    # Encoder block per head
    # -------------------------------------------------------
    def _apply_encoder_block(self, x: np.ndarray, head_index: int, work_wires: List[int]) -> None:
        Hmask = self.head_masks[head_index]
        Q = len(work_wires)
        for l in range(self.depth):
            # RX angles
            cX = self.C_scales[l % len(self.C_scales)]
            for q in range(Q):
                idx_t = self._idx(q=q, l=l, k=head_index)
                row = self._head_mask_row(self.bank_rows[idx_t], Hmask)
                theta_x = (pi / 2.0) * cX * self._dot_row(row, x)
                qml.RX(phi=theta_x, wires=work_wires[q])

            # RZ angles
            cZ = self.C_scales[(l + 1) % len(self.C_scales)]
            for q in range(Q):
                idx_s = self._idx(q=q + 13, l=l, k=head_index)  # offset for decorrelation
                row = self._head_mask_row(self.bank_rows[idx_s], Hmask)
                theta_z = pi * cZ * self._dot_row(row, x)
                qml.RZ(phi=theta_z, wires=work_wires[q])

            # In-encoder ZZ expander
            edges = self._expander_edges(Q=Q, layer=l, head=head_index)
            cZZ = self.C_scales[(l + 3) % len(self.C_scales)]
            for e_idx, (qa, qb) in enumerate(edges):
                idx_e = self._idx_edge(e_idx=e_idx, l=l, k=head_index)
                row_e = self._head_mask_row(self.bank_rows[idx_e], Hmask)
                zeta = (self.beta0 * cZZ) * self._dot_row(row_e, x)
                qml.IsingZZ(phi=zeta, wires=[work_wires[qa], work_wires[qb]])

            # RY angles
            cY = self.C_scales[(l + 2) % len(self.C_scales)]
            for q in range(Q):
                idx_u = self._idx(q=q + 29, l=l, k=head_index)  # offset for decorrelation
                row = self._head_mask_row(self.bank_rows[idx_u], Hmask)
                theta_y = (pi / sqrt(2.0)) * cY * self._dot_row(row, x)
                qml.RY(phi=theta_y, wires=work_wires[q])

            # Deterministic lightweight entanglement block E_{k,ℓ}
            if Q >= 2 and self.entangler_strength != 0.0:
                for q in range(Q):
                    qml.IsingZZ(phi=self.entangler_strength, wires=[work_wires[q], work_wires[(q + 1) % Q]])

    # -------------------------------------------------------
    # Mixer M(x)
    # -------------------------------------------------------
    def _apply_mixer(self, x: np.ndarray, anc_wires: List[int], work_wires: List[int]) -> None:
        m = len(anc_wires)
        Q = len(work_wires)
        if m == 0:
            return
        # weak H-RZ-H tap on ancillas
        for a in range(m):
            qml.Hadamard(wires=anc_wires[a])
            idx = self._idx(q=a + 101, l=0, k=0)
            phi = self.delta_tap * self._dot_row(self.bank_rows[idx], x)
            qml.RZ(phi=phi, wires=anc_wires[a])
            qml.Hadamard(wires=anc_wires[a])

        # ancilla-ancilla ZZ ring with data-dependent phases
        if m >= 2:
            for a in range(m):
                idx = self._idx(q=200 + a, l=1, k=1)
                phi = self.delta_aa * self._dot_row(self.bank_rows[idx], x)
                qml.IsingZZ(phi=phi, wires=[anc_wires[a], anc_wires[(a + 1) % m]])

        # ancilla coin and ancilla-work ZZ couplings
        for a in range(m):
            # coin on ancilla a: H-RZ-H with data-dependent angle
            qml.Hadamard(wires=anc_wires[a])
            idx_c = self._idx(q=300 + a, l=2, k=2)
            phi_c = self.delta_c * self._dot_row(self.bank_rows[idx_c], x)
            qml.RZ(phi=phi_c, wires=anc_wires[a])
            qml.Hadamard(wires=anc_wires[a])

            # ancilla-work ZZs (sparse, strided by a)
            for j, q in enumerate(work_wires):
                if (j + a) % m == 0:
                    idx_cw = self._idx(q=400 + j, l=a, k=3)
                    phi_cw = self.delta_cw * self._dot_row(self.bank_rows[idx_cw], x)
                    qml.IsingZZ(phi=phi_cw, wires=[anc_wires[a], q])

    # -------------------------------------------------------
    # Deterministic helper constructions
    # -------------------------------------------------------
    def _head_bits(self, k: int) -> List[int]:
        # little-endian bit order over ancilla wires in ascending index
        return [((k >> b) & 1) for b in range(self.m_anc)]

    def _idx(self, q: int, l: int, k: int) -> int:
        return (self._seed0 + q * self._A + l * self._B + k * self._C) % self.N_bank

    def _idx_edge(self, e_idx: int, l: int, k: int) -> int:
        return (self._seed0_e + e_idx * self._A2 + l * self._B2 + k * self._C2) % self.N_bank

    def _expander_edges(self, Q: int, layer: int, head: int) -> List[Tuple[int, int]]:
        if Q <= 1:
            return []
        # base ring + optional gap g (degree <=2)
        edges = [(q, (q + 1) % Q) for q in range(Q)]
        g = max(0, Q // 4)
        if g % 2 == 0:
            g += 1
        if g >= 1 and Q >= 3:
            edges += [(q, (q + g) % Q) for q in range(Q)]
        # deterministic rotation/permutation per head/layer
        s = (7 * head + 11 * layer) % Q
        edges = [((a + s) % Q, (b + s) % Q) for (a, b) in edges]
        # deduplicate undirected edges
        norm = set()
        out = []
        for a, b in edges:
            if a == b:
                continue
            key = (min(a, b), max(a, b))
            if key not in norm:
                norm.add(key)
                out.append((a, b))
        return out

    # -------------------------------------------------------
    # Linear functionals and masks
    # -------------------------------------------------------
    @staticmethod
    def _dot_row(row: np.ndarray, x: np.ndarray) -> float:
        return float(np.dot(row, x))

    @staticmethod
    def _head_mask_row(row: np.ndarray, mask: np.ndarray) -> np.ndarray:
        # both L1-normalized; elementwise sign flip preserves L1 norm
        return row * mask

    # -------------------------------------------------------
    # Head mask construction via truncated H_128 greedy low-coherence selection
    # -------------------------------------------------------
    def _build_head_masks(self, H: int) -> np.ndarray:
        # candidates: all 128 rows, truncated to 80, then L1-normalized
        cand = self._hadamard_trunc80.astype(float)
        cand = cand / np.sum(np.abs(cand), axis=1, keepdims=True)  # L1 norm -> 1
        # Gray code order for tie-breaking determinism
        gray = np.array([i ^ (i >> 1) for i in range(128)], dtype=int)
        available = list(range(128))
        # seed with the first non-trivial gray index
        seed_idx = int(gray[1])
        chosen = [seed_idx]
        available.remove(seed_idx)
        # greedy: minimize max coherence with chosen
        while len(chosen) < min(H, 128):
            best_i = None
            best_score = np.inf
            for i in available:
                v = cand[i]
                coh = 0.0
                for j in chosen:
                    coh = max(coh, abs(float(np.dot(v, cand[j]))))
                    if coh >= best_score:
                        break
                if coh < best_score:
                    best_score = coh
                    best_i = i
            chosen.append(best_i)
            available.remove(best_i)
        masks = cand[np.array(chosen[:H])]
        return masks.astype(float)

    # -------------------------------------------------------
    # Low-coherence greedy bank with deterministic sparse supports and coverage
    # -------------------------------------------------------
    def _build_projection_bank(self, N_bank: int) -> np.ndarray:
        # prototype generation with fan-ins and modular supports
        fanins = [3, 4, 9, 12]
        steps = {3: 7, 4: 9, 9: 11, 12: 13}  # all coprime to 80
        protos = []
        supports = []
        # sign templates from truncated H rows
        Hrows = self._hadamard_trunc80
        for f in fanins:
            p = steps[f]
            # enumerate seeds to ensure every feature appears multiple times across bank
            for s in range(self.F):
                supp = np.array([(s + j * p) % self.F for j in range(f)], dtype=int)
                # deterministic sign row id
                r_id = (s * 37 + f * 53) % 128
                sign_row = Hrows[r_id]
                v = np.zeros(self.F, dtype=float)
                v[supp] = np.sign(sign_row[supp]).astype(float)
                # replace zeros (rare if sign_row has zeros; it doesn't) with +1
                v[supp] = np.where(v[supp] == 0.0, 1.0, v[supp])
                v /= np.sum(np.abs(v))  # L1 normalize
                protos.append(v)
                supports.append(supp)
        protos = np.stack(protos, axis=0)
        supports = list(supports)

        # greedy selection minimizing max coherence; tie-break by coverage improvement
        chosen_rows = []
        chosen_supps = []
        coverage = np.zeros(self.F, dtype=int)

        # helper: coverage score preference (aim >=2 per feature)
        def cover_score(supp: np.ndarray) -> int:
            return int(np.sum(np.maximum(0, 2 - coverage[supp])))

        # pick first deterministically
        chosen_rows.append(protos[0])
        chosen_supps.append(supports[0])
        coverage[supports[0]] += 1

        # select until N_bank or prototypes exhausted
        for _ in range(1, min(N_bank, len(protos))):
            best_i = None
            best_score = np.inf
            best_cover = -1
            for i in range(len(protos)):
                if any(np.allclose(protos[i], r) for r in chosen_rows):
                    continue
                v = protos[i]
                coh = 0.0
                for r in chosen_rows:
                    coh = max(coh, abs(float(np.dot(v, r))))
                    if coh > best_score:
                        break
                if coh < best_score:
                    best_score = coh
                    best_i = i
                    best_cover = cover_score(supports[i])
                elif abs(coh - best_score) < 1e-12:
                    cscore = cover_score(supports[i])
                    if cscore > best_cover:
                        best_i = i
                        best_cover = cscore
            if best_i is None:
                break
            chosen_rows.append(protos[best_i])
            chosen_supps.append(supports[best_i])
            coverage[supports[best_i]] += 1
            if len(chosen_rows) >= N_bank:
                break

        bank = np.stack(chosen_rows, axis=0)
        # ensure L1 normalization exactly
        bank = bank / np.sum(np.abs(bank), axis=1, keepdims=True)
        return bank.astype(float)

    # -------------------------------------------------------
    # Utility: Sylvester Hadamard (size 2^k)
    # -------------------------------------------------------
    @staticmethod
    def _hadamard_sylvester(n: int) -> np.ndarray:
        assert (n & (n - 1)) == 0 and n > 0, "n must be a power of 2"
        H = np.array([[1]], dtype=int)
        while H.shape[0] < n:
            H = np.block([[H, H], [H, -H]])
        return H
