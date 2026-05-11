import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from math import pi, sqrt
from typing import List, Tuple


class DBHCWHOSTWFeatureMap(BaseFeatureMap):
    """DB-HCW-HOS-TW feature map.

    Dual-Basis Ancilla↔Work Walk with Head-Orthogonal Sign coding and
    Topological-Walk-inspired X-step. Non-trainable, linear-in-x angles; scalable to any qubit count.
    """

    def __init__(
        self,
        n_qubits: int,
        depth: int = 2,
        ancilla_qubits: int | None = None,
        jx_taps: int = 2,
        bank_size: int = 257,
    ) -> None:
        """Initialize the feature map.

        Args:
            n_qubits (int): total number of qubits (ancilla + work)
            depth (int, optional): encoder depth L. Defaults to 2.
            ancilla_qubits (int | None, optional): number of ancilla (head) qubits.
                If None, chosen deterministically from n_qubits. Defaults to None.
            jx_taps (int, optional): number of X-walk taps J_small. Defaults to 2.
            bank_size (int, optional): projection bank size. Defaults to 257.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # core hyperparameters
        self.n_qubits: int = int(n_qubits)
        self.depth: int = max(1, int(depth))
        self.jx_taps: int = max(1, int(jx_taps))

        # ancilla/work split (keep at least 1 ancilla if possible)
        if ancilla_qubits is None:
            self.m_anc: int = max(1, min(3, self.n_qubits // 4)) if self.n_qubits >= 3 else 1
        else:
            self.m_anc = max(1, min(int(ancilla_qubits), max(1, self.n_qubits - 1)))
        self.Q: int = max(1, self.n_qubits - self.m_anc)
        self.H: int = 1 << self.m_anc  # number of heads

        # fixed scales (chosen by offline heuristics)
        self.C_scales: List[float] = [1.0, sqrt(2) / 2.0, sqrt(3) / 2.0, sqrt(5) / 3.0]
        # Z-basis split-step scales (two splits)
        self.delta_c: List[float] = [pi / 5.0, pi / 5.0]
        self.delta_cw: List[float] = [pi / 12.0, pi / 11.0]
        # X-walk tap scales (coins and ZZ taps)
        # If jx_taps > len(defaults), cycle
        base_gamma = [pi / 24.0, pi / 20.0]
        base_eta = [pi / 20.0, pi / 16.0]
        self.gamma_list: List[float] = [base_gamma[j % len(base_gamma)] for j in range(self.jx_taps)]
        self.eta_list: List[float] = [base_eta[j % len(base_eta)] for j in range(self.jx_taps)]
        # ancilla ring
        self.delta_aa: float = pi / 14.0

        # entangler schedule uses CZ (parameterless) with deterministic patterns
        # no trainable parameters

        # deterministic mapping constants for bank indexing
        self._seed0: int = 1109
        self._A: int = 137
        self._B: int = 193
        self._C: int = 251
        self._seed0_e: int = 709
        self._A2: int = 97
        self._B2: int = 173
        self._C2: int = 211

        # PCA feature count
        self.F: int = 80

        # bank size and construction
        self.N_bank: int = int(bank_size)

        # construct truncated Hadamard candidates for head masks
        H128 = self._hadamard_sylvester(128)
        self._hadamard_trunc80 = H128[:, : self.F].astype(np.int8)

        # head masks via low-coherence greedy selection (ℓ1-normalized)
        self.head_masks: np.ndarray = self._build_head_masks(self.H)

        # low-coherence greedy projection bank with coverage multiplicity
        self.bank_rows: np.ndarray = self._build_projection_bank(self.N_bank)

    # ======================================================
    # Public API: circuit
    # ======================================================
    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum feature map circuit. x is in [0,1]^80.

        Args:
            x (np.ndarray): input vector of shape (80,)
        """
        x = np.asarray(x, dtype=float)
        if x.shape[0] != self.F:
            if x.shape[0] < self.F:
                x = np.pad(x, (0, self.F - x.shape[0]), mode="constant")
            else:
                x = x[: self.F]

        anc_wires = list(range(self.m_anc))
        work_wires = list(range(self.m_anc, self.m_anc + self.Q))

        # prepare equal superposition over heads
        for a in anc_wires:
            qml.Hadamard(wires=a)

        # First C-U(x)
        for k in range(self.H):
            def _apply_for_head(k_idx: int = k):
                self._apply_encoder_block(x=x, head_index=k_idx, work_wires=work_wires)

            qml.ctrl(
                _apply_for_head,
                control=anc_wires,
                control_values=self._head_bits(k),
            )()

        # Mixer M(x): light ancilla ring, Z-split step, X-walk step
        self._apply_mixer(x=x, anc_wires=anc_wires, work_wires=work_wires)

        # Second C-U(x)
        for k in range(self.H):
            def _apply_for_head2(k_idx: int = k):
                self._apply_encoder_block(x=x, head_index=k_idx, work_wires=work_wires)

            qml.ctrl(
                _apply_for_head2,
                control=anc_wires,
                control_values=self._head_bits(k),
            )()

    # ======================================================
    # Encoder per head: E · Π_q RY RZ RX
    # ======================================================
    def _apply_encoder_block(self, x: np.ndarray, head_index: int, work_wires: List[int]) -> None:
        Hmask = self.head_masks[head_index]
        Q = len(work_wires)
        for l in range(self.depth):
            # RX
            cX = self.C_scales[l % len(self.C_scales)]
            for q in range(Q):
                idx_t = self._idx(q=q, l=l, k=head_index)
                row = self._head_mask_row(self.bank_rows[idx_t], Hmask)
                theta_x = (pi / 2.0) * cX * self._dot_row(row, x)
                qml.RX(phi=theta_x, wires=work_wires[q])
            # RZ
            cZ = self.C_scales[(l + 1) % len(self.C_scales)]
            for q in range(Q):
                idx_s = self._idx(q=q + 31, l=l, k=head_index)
                row = self._head_mask_row(self.bank_rows[idx_s], Hmask)
                theta_z = pi * cZ * self._dot_row(row, x)
                qml.RZ(phi=theta_z, wires=work_wires[q])
            # RY
            cY = self.C_scales[(l + 2) % len(self.C_scales)]
            for q in range(Q):
                idx_u = self._idx(q=q + 67, l=l, k=head_index)
                row = self._head_mask_row(self.bank_rows[idx_u], Hmask)
                theta_y = (pi / sqrt(2.0)) * cY * self._dot_row(row, x)
                qml.RY(phi=theta_y, wires=work_wires[q])
            # Structured CZ entangler schedule E_{k,l}
            self._entangler_schedule(work_wires=work_wires, head_index=head_index, layer=l)

    # ======================================================
    # Mixer: M_aa · M_Z · M_X
    # ======================================================
    def _apply_mixer(self, x: np.ndarray, anc_wires: List[int], work_wires: List[int]) -> None:
        m = len(anc_wires)
        Q = len(work_wires)
        if m == 0:
            return
        # Ancilla-ancilla light ZZ ring (data-dependent)
        if m >= 2:
            for a in range(m):
                idx = self._idx(q=500 + a, l=0, k=0)
                phi = self.delta_aa * self._dot_row(self.bank_rows[idx], x)
                qml.IsingZZ(phi=phi, wires=[anc_wires[a], anc_wires[(a + 1) % m]])

        # Z-basis split-step: H^{⊗m} · (C1 S1) · (C2 S2) · H^{⊗m}
        for a in range(m):
            qml.Hadamard(wires=anc_wires[a])
        for j in range(2):
            # ancilla Z coins
            for a in range(m):
                idx_c = self._idx(q=600 + a, l=j, k=1)
                phi_c = self.delta_c[j % len(self.delta_c)] * self._dot_row(self.bank_rows[idx_c], x)
                qml.RZ(phi=phi_c, wires=anc_wires[a])
            # ancilla-work ZZ blocks over E_Z_j
            edges_z = self._edges_aw_Z(m=m, Q=Q, split=j)
            for e_i, (a, q) in enumerate(edges_z):
                idx_e = self._idx_edge(e_idx=800 + e_i, l=j, k=2)
                phi_e = self.delta_cw[j % len(self.delta_cw)] * self._dot_row(self.bank_rows[idx_e], x)
                qml.IsingZZ(phi=phi_e, wires=[anc_wires[a], work_wires[q]])
        for a in range(m):
            qml.Hadamard(wires=anc_wires[a])

        # X-walk step over all work qubits W_X (H · [Π_j ZZ·RZ_a] · H)
        for w in work_wires:
            qml.Hadamard(wires=w)
        for j in range(self.jx_taps):
            # simultaneous ancilla-work ZZ blocks (disjoint per j)
            edges_x = self._edges_aw_X(m=m, Q=Q, tap=j)
            for e_i, (a, q) in enumerate(edges_x):
                idx_ex = self._idx_edge(e_idx=1000 + e_i, l=j, k=3)
                phi_ex = self.eta_list[j] * self._dot_row(self.bank_rows[idx_ex], x)
                qml.IsingZZ(phi=phi_ex, wires=[anc_wires[a], work_wires[q]])
            # ancilla coin after ZZ block
            for a in range(m):
                idx_ax = self._idx(q=1200 + a, l=j, k=4)
                phi_ax = self.gamma_list[j] * self._dot_row(self.bank_rows[idx_ax], x)
                qml.RZ(phi=phi_ax, wires=anc_wires[a])
        for w in work_wires:
            qml.Hadamard(wires=w)

    # ======================================================
    # Entangler schedule (CZ ring -> distance-2 -> expander-like CZ)
    # ======================================================
    def _entangler_schedule(self, work_wires: List[int], head_index: int, layer: int) -> None:
        Q = len(work_wires)
        if Q < 2:
            return
        # ring CZ with rotation s1
        s1 = (7 * head_index + 11 * layer) % Q
        for q in range(Q):
            a = (q + s1) % Q
            b = ((q + 1) + s1) % Q
            qml.CZ(wires=[work_wires[a], work_wires[b]])
        # distance-2 CZ with rotation s2
        if Q >= 3:
            s2 = (13 * head_index + 17 * layer) % Q
            for q in range(Q):
                a = (q + s2) % Q
                b = ((q + 2) + s2) % Q
                qml.CZ(wires=[work_wires[a], work_wires[b]])
        # expander-like extra CZ with small gap g
        g = max(1, (Q // 4) | 1)  # next odd >= Q//4
        s3 = (19 * head_index + 23 * layer) % Q
        if g % Q != 0 and Q >= 3:
            for q in range(Q):
                a = (q + s3) % Q
                b = ((q + g) + s3) % Q
                if a != b:
                    qml.CZ(wires=[work_wires[a], work_wires[b]])

    # ======================================================
    # Edge builders for ancilla↔work couplings
    # ======================================================
    @staticmethod
    def _edges_aw_Z(m: int, Q: int, split: int) -> List[Tuple[int, int]]:
        # partition work by parity; assign to ancilla by modulo m
        edges: List[Tuple[int, int]] = []
        if m == 0 or Q == 0:
            return edges
        for q in range(Q):
            if (q % 2) == (split % 2):
                a = q % m
                edges.append((a, q))
        return edges

    @staticmethod
    def _edges_aw_X(m: int, Q: int, tap: int) -> List[Tuple[int, int]]:
        # disjoint-ish partitions by (q + tap) % m mapping
        edges: List[Tuple[int, int]] = []
        if m == 0 or Q == 0:
            return edges
        for q in range(Q):
            a = (q + tap) % m
            edges.append((a, q))
        return edges

    # ======================================================
    # Deterministic indexing and helpers
    # ======================================================
    def _head_bits(self, k: int) -> List[int]:
        return [((k >> b) & 1) for b in range(self.m_anc)]

    def _idx(self, q: int, l: int, k: int) -> int:
        return (self._seed0 + q * self._A + l * self._B + k * self._C) % self.N_bank

    def _idx_edge(self, e_idx: int, l: int, k: int) -> int:
        return (self._seed0_e + e_idx * self._A2 + l * self._B2 + k * self._C2) % self.N_bank

    @staticmethod
    def _dot_row(row: np.ndarray, x: np.ndarray) -> float:
        return float(np.dot(row, x))

    @staticmethod
    def _head_mask_row(row: np.ndarray, mask: np.ndarray) -> np.ndarray:
        return row * mask

    # ======================================================
    # Head mask construction via truncated Hadamard greedy selection
    # ======================================================
    def _build_head_masks(self, H: int) -> np.ndarray:
        cand = self._hadamard_trunc80.astype(float)
        cand = cand / np.sum(np.abs(cand), axis=1, keepdims=True)
        gray = np.array([i ^ (i >> 1) for i in range(128)], dtype=int)
        pool = list(range(128))
        seed_idx = int(gray[1])
        chosen = [seed_idx]
        pool.remove(seed_idx)
        while len(chosen) < min(H, 128):
            best_i = None
            best_coh = np.inf
            for i in pool:
                v = cand[i]
                coh = 0.0
                for j in chosen:
                    coh = max(coh, abs(float(np.dot(v, cand[j]))))
                    if coh >= best_coh:
                        break
                if coh < best_coh:
                    best_coh = coh
                    best_i = i
            chosen.append(best_i)
            pool.remove(best_i)
        masks = cand[np.array(chosen[:H])]
        return masks.astype(float)

    # ======================================================
    # Low-coherence greedy projection bank with coverage
    # ======================================================
    def _build_projection_bank(self, N_bank: int) -> np.ndarray:
        fanins = [3, 4, 9, 12]
        steps = {3: 7, 4: 9, 9: 11, 12: 13}
        Hrows = self._hadamard_trunc80
        protos = []
        supports = []
        for f in fanins:
            p = steps[f]
            for s in range(self.F):
                supp = np.array([(s + j * p) % self.F for j in range(f)], dtype=int)
                r_id = (s * 41 + f * 59) % 128
                sign_row = Hrows[r_id]
                v = np.zeros(self.F, dtype=float)
                v[supp] = np.sign(sign_row[supp]).astype(float)
                v[supp] = np.where(v[supp] == 0.0, 1.0, v[supp])
                v = v / np.sum(np.abs(v))
                protos.append(v)
                supports.append(supp)
        protos = np.stack(protos, axis=0)
        coverage = np.zeros(self.F, dtype=int)

        chosen: List[np.ndarray] = []
        # seed deterministically
        chosen.append(protos[0])
        coverage[np.nonzero(protos[0])[0]] += 1
        # greedy selection
        def cover_gain(v: np.ndarray) -> int:
            idxs = np.nonzero(v)[0]
            return int(np.sum(np.maximum(0, 2 - coverage[idxs])))

        for _ in range(1, min(N_bank, protos.shape[0])):
            best_i = None
            best_coh = np.inf
            best_gain = -1
            for i in range(protos.shape[0]):
                vi = protos[i]
                # skip if identical to a chosen vector
                skip = False
                for c in chosen:
                    if np.allclose(c, vi):
                        skip = True
                        break
                if skip:
                    continue
                coh = 0.0
                for c in chosen:
                    coh = max(coh, abs(float(np.dot(vi, c))))
                    if coh >= best_coh:
                        break
                gain = cover_gain(vi)
                if coh < best_coh or (abs(coh - best_coh) < 1e-12 and gain > best_gain):
                    best_coh = coh
                    best_gain = gain
                    best_i = i
            if best_i is None:
                break
            chosen.append(protos[best_i])
            coverage[np.nonzero(protos[best_i])[0]] += 1
            if len(chosen) >= N_bank:
                break
        bank = np.stack(chosen, axis=0)
        bank = bank / np.sum(np.abs(bank), axis=1, keepdims=True)
        return bank.astype(float)

    # ======================================================
    # Utility: Sylvester Hadamard (2^k)
    # ======================================================
    @staticmethod
    def _hadamard_sylvester(n: int) -> np.ndarray:
        assert (n & (n - 1)) == 0 and n > 0, "n must be a power of 2"
        H = np.array([[1]], dtype=int)
        while H.shape[0] < n:
            H = np.block([[H, H], [H, -H]])
        return H
