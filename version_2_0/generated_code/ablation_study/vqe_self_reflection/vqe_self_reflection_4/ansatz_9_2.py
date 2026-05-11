from typing import List, Tuple, Optional, cast

import math
import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class DistanceBinnedDualMatchingSandwichesRank3GlobalZZRank1GeminalTransferOrthogonalSupportsBrickworkD1to4AlternatingSignTrainableStirs(BaseVQEAnsatz):
    """Distance‑Binned Dual‑Matching Sandwiches + Rank‑3 Global ZZ + Rank‑1 Geminal Transfer (Orthogonal Supports)
    + Brickwork d=1–4 + Alternating‑Sign Trainable Stirs (Optimized for Training & Sampling)

    This ansatz prepares an HF reference, applies a gradient‑safe minimal Gaussian pre‑mix, then a sequence of
    structured, number‑conserving Givens exchanges and ZZ Jastrow phases organized by distance bins. It includes a
    low‑rank (k≤3) global ZZ block, a rank‑1 geminal double‑excitation transfer, brickwork exchanges up to distance 4,
    a ZZ ring phase, and alternating‑sign diagonal stirs per bin to improve trainability.

    Hyperparameters have robust defaults guided by the design principles and scale automatically with system size.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        mapping: str = "jw",
        use_minimal_gaussian: bool = True,
        bins: Optional[int] = None,
        max_brickwork_depth: Optional[int] = None,
        L_dual: Optional[int] = None,
        k_rank3: Optional[int] = None,
        include_ring: bool = True,
        include_pair: bool = True,
        jastrow_max_distance: Optional[int] = None,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # System sizes via allowed getters
        N = int(self.hamiltonian.get_n_qubits())
        try:
            n_active_e = int(self.hamiltonian.get_active_electrons())
        except Exception:
            n_active_e = 0
        if n_active_e <= 0:
            n_active_e = int(self.hamiltonian.get_electrons())
        try:
            n_act_so = int(self.hamiltonian.get_active_spin_orbitals())
        except Exception:
            n_act_so = 0
        if n_act_so <= 0:
            n_act_so = int(self.hamiltonian.get_spin_orbitals())
        m_spatial = max(1, n_act_so // 2)

        self.n_qubits = N
        self.mapping = mapping
        self.use_minimal_gaussian = bool(use_minimal_gaussian)
        self.include_ring = bool(include_ring)
        self.include_pair = bool(include_pair)

        # Default bins: 2 if m<=8, 3 if 9<=m<=20, else 4 (cap 4)
        if bins is None:
            if m_spatial <= 8:
                bins = 2
            elif m_spatial <= 20:
                bins = 3
            else:
                bins = 4
        self.n_bins = int(max(1, min(4, bins)))

        # Brickwork depth (d=1..D), default ~3 (cap 4)
        if max_brickwork_depth is None:
            max_brickwork_depth = min(4, max(2, int(math.ceil(max(1.0, math.log2(max(2, m_spatial)))))))
        self.max_brickwork_depth = int(max(1, min(4, max_brickwork_depth)))

        # Dual-matching layers: L_dual = min(4, max(2, ceil(m/6)))
        if L_dual is None:
            L_dual = min(4, max(2, int(math.ceil(m_spatial / 6.0))))
        self.L_dual = int(max(2, min(6, L_dual)))
        self.n_sandwich_layers = max(0, self.L_dual - 1)

        # Rank-3 components (k<=3) based on size
        if k_rank3 is None:
            if N <= 8:
                k_rank3 = 1
            elif N <= 16:
                k_rank3 = 2
            else:
                k_rank3 = 3
        self.k_rank3 = int(max(0, min(3, k_rank3)))

        # Jastrow distances per sandwich (cap 4)
        if jastrow_max_distance is None:
            jastrow_max_distance = min(4, max(1, int(math.ceil(max(1.0, math.log2(max(2, N)))))))
        self.jastrow_max_distance = int(max(1, min(4, jastrow_max_distance, max(1, N - 1))))

        # HF reference occupation: occupy first n_active_e spin-orbitals
        self.hf_occ: List[int] = list(range(min(N, max(0, n_active_e))))

        # Bin segmentation (contiguous by wire index)
        self.bins: List[List[int]] = []
        if self.n_bins <= 1 or N <= 1:
            self.bins = [list(range(N))]
        else:
            base = N // self.n_bins
            rem = N % self.n_bins
            start = 0
            for b in range(self.n_bins):
                sz = base + (1 if b < rem else 0)
                if sz > 0:
                    self.bins.append(list(range(start, start + sz)))
                    start += sz
            if len(self.bins) == 0:
                self.bins = [list(range(N))]

        # Alternating sign pattern per bin (for diagonal stirs)
        self.alt_signs: List[List[int]] = []
        for seg in self.bins:
            s = [1 if (idx % 2 == 0) else -1 for idx in range(len(seg))]
            self.alt_signs.append(s)

        # L1_full within-bin nearest-neighbor exchanges (untied)
        self.l1_edges: List[Tuple[int, int]] = []
        for seg in self.bins:
            for i in range(len(seg) - 1):
                self.l1_edges.append((seg[i], seg[i + 1]))

        # Even/odd global matchings for G layers
        self.match_even: List[Tuple[int, int]] = [(i, i + 1) for i in range(0, max(0, N - 1), 2)]
        self.match_odd: List[Tuple[int, int]] = [(i, i + 1) for i in range(1, max(0, N - 1), 2)]

        # Brickwork pairs by distance (shared angle per distance)
        self.bw_pairs_by_d: List[List[Tuple[int, int]]] = []
        for d in range(1, self.max_brickwork_depth + 1):
            self.bw_pairs_by_d.append([(i, i + d) for i in range(0, max(0, N - d))])

        # Jastrow pairs by distance for dual sandwiches (shared angle per distance per layer)
        self.jastrow_pairs_by_d: List[List[Tuple[int, int]]] = []
        for d in range(1, self.jastrow_max_distance + 1):
            self.jastrow_pairs_by_d.append([(i, i + d) for i in range(0, max(0, N - d))])

        # ZZ ring edges
        self.ring_edges: List[Tuple[int, int]] = []
        if self.include_ring and N >= 2:
            for i in range(N - 1):
                self.ring_edges.append((i, i + 1))
            if N > 2:
                self.ring_edges.append((N - 1, 0))

        # Geminal quartets (adjacent spatial orbitals)
        self.geminal_quartets: List[Tuple[int, int, int, int]] = []
        if self.include_pair and N >= 4:
            m = N // 2
            for r in range(m - 1):
                a_p = 2 * r
                b_p = 2 * r + 1
                a_q = 2 * (r + 1)
                b_q = 2 * (r + 1) + 1
                if max(a_p, b_p, a_q, b_q) < N:
                    self.geminal_quartets.append((a_p, b_p, a_q, b_q))

        # Rank-3 global ZZ vectors: build k orthonormal modes (cos/sin seeds + Gram-Schmidt)
        self.rank3_vecs: List[qml.numpy.ndarray] = []
        if self.k_rank3 > 0 and N > 0:
            seeds: List[qml.numpy.ndarray] = []
            for t in range(max(2 * self.k_rank3, 1)):
                freq = t + 1
                vec = qml.numpy.array(
                    [math.cos(2.0 * math.pi * freq * (i + 0.5) / max(1, N)) for i in range(N)], dtype=float
                )
                seeds.append(vec)
            # Gram-Schmidt
            ortho: List[qml.numpy.ndarray] = []
            for v in seeds:
                w = v.copy()
                for u in ortho:
                    w = w - (float(qml.numpy.dot(u, w)) / (float(qml.numpy.dot(u, u)) + 1e-12)) * u
                nrm = float(qml.numpy.linalg.norm(w))
                if nrm > 1e-10:
                    ortho.append(w / nrm)
                if len(ortho) >= self.k_rank3:
                    break
            self.rank3_vecs = ortho[: self.k_rank3]

        # Count parameters
        n_params = 0
        # Minimal Gaussian pre-mix (shared angle)
        if self.use_minimal_gaussian and N >= 2:
            n_params += 1
        # Alternating-sign stirs (one trainable per bin)
        n_params += max(1, len(self.bins))
        # L1_full untied exchanges
        n_params += len(self.l1_edges)
        # Brickwork: shared per distance
        n_params += self.max_brickwork_depth
        # Rank-3 global ZZ (k angles)
        n_params += self.k_rank3
        # Geminal (shared)
        if len(self.geminal_quartets) > 0:
            n_params += 1
        # Ring ZZ (shared)
        if len(self.ring_edges) > 0:
            n_params += 1
        # Dual-matching sandwiches: per layer [even G] + [Jastrow distances] + [odd G]
        n_params += self.n_sandwich_layers * (2 + self.jastrow_max_distance)

        self.n_params = int(n_params)

    # ------------------------- helper ops -------------------------
    @staticmethod
    def _givens_single_excitation(i: int, j: int, theta) -> None:
        # Number-conserving exchange (acts on |01>,|10| subspace)
        qml.SingleExcitation(phi=theta, wires=[i, j])

    @staticmethod
    def _zz_phase(i: int, j: int, theta) -> None:
        qml.PauliRot(theta=theta, pauli_word="ZZ", wires=[i, j])

    # --------------------------- circuit --------------------------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the ansatz.

        Args:
            params (qml.numpy.ndarray): parameters to be optimized, shape (n_params,)
        """
        N = self.n_qubits
        p = 0

        # HF reference
        for w in self.hf_occ:
            if 0 <= w < N:
                qml.PauliX(wires=w)

        # Minimal Gaussian pre-mix on even matching (shared angle)
        if self.use_minimal_gaussian and len(self.match_even) > 0:
            theta_g = params[p]
            p += 1
            for (i, j) in self.match_even:
                self._givens_single_excitation(i, j, theta_g)

        # Alternating-sign diagonal stirs per bin (one param per bin)
        for b_idx, seg in enumerate(self.bins):
            phi_b = params[p]
            p += 1
            signs = self.alt_signs[b_idx]
            for local_idx, w in enumerate(seg):
                qml.RZ(phi=phi_b * float(signs[local_idx]), wires=w)

        # L1_full within-bin exchanges (untied)
        for (i, j) in self.l1_edges:
            theta_ij = params[p]
            p += 1
            self._givens_single_excitation(i, j, theta_ij)

        # Brickwork exchanges: shared angle per distance d
        for d, pairs_d in enumerate(self.bw_pairs_by_d, start=1):
            theta_d = params[p]
            p += 1
            for (i, j) in pairs_d:
                self._givens_single_excitation(i, j, theta_d)

        # Rank-3 global ZZ block: k shared angles, orthonormal mode vectors
        for v_t in self.rank3_vecs:
            gamma_t = params[p]
            p += 1
            # Implement exp(-i gamma_t * sum_{i<j} 2 v_i v_j Z_i Z_j)
            for i in range(N):
                vi = float(v_t[i])
                if vi == 0.0:
                    continue
                for j in range(i + 1, N):
                    coeff = 2.0 * vi * float(v_t[j])
                    if coeff != 0.0:
                        self._zz_phase(i, j, gamma_t * coeff)

        # Rank-1 geminal transfer (shared)
        if len(self.geminal_quartets) > 0:
            theta_gem = params[p]
            p += 1
            for (a_p, b_p, a_q, b_q) in self.geminal_quartets:
                qml.DoubleExcitation(phi=theta_gem, wires=[a_p, b_p, a_q, b_q])

        # ZZ ring (shared)
        if len(self.ring_edges) > 0:
            phi_ring = params[p]
            p += 1
            for (i, j) in self.ring_edges:
                self._zz_phase(i, j, phi_ring)

        # Distance-binned dual-matching sandwiches (ell = 2..L_dual)
        for _ in range(self.n_sandwich_layers):
            # Left G on even matching (shared)
            if len(self.match_even) > 0:
                theta_even = params[p]
                p += 1
                for (i, j) in self.match_even:
                    self._givens_single_excitation(i, j, theta_even)
            else:
                # still advance pointer consistency if empty set: nothing to do
                pass

            # Jastrow ZZ by distance within layer (shared per distance; normalize by pair count)
            for d_idx, pairs_d in enumerate(self.jastrow_pairs_by_d, start=1):
                phi_d = params[p]
                p += 1
                Ld = float(len(pairs_d)) if len(pairs_d) > 0 else 1.0
                scale = 1.0 / Ld
                for (i, j) in pairs_d:
                    self._zz_phase(i, j, phi_d * scale)

            # Right G on odd matching (shared)
            if len(self.match_odd) > 0:
                theta_odd = params[p]
                p += 1
                for (i, j) in self.match_odd:
                    self._givens_single_excitation(i, j, theta_odd)
            else:
                pass
