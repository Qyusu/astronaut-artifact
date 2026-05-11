from typing import List, Tuple, Optional, cast

import math
import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class DualMatchingSandwichCoreRank3GlobalZZRank1GeminalTransferBrickworkD1to4FullyUntiedL1GradientSafe(BaseVQEAnsatz):
    """Dual-Matching Sandwich Core + Rank-3 Global ZZ + Rank-1 Geminal Transfer + Brickwork d=1–4 + Fully-Untied L1 (Gradient-Safe)

    Args:
        device: QXMT device wrapper
        hamiltonian: MolecularHamiltonian (use get_* methods only)
        mapping: fermion-to-qubit mapping label (reserved for future use)
        use_minimal_gaussian: include a single shared-angle Givens pre-mix (gradient-safe entrance)
        bins: number of bins for diagonal/within-bin coupling (default computed from active spatial orbitals)
        max_brickwork_depth: brickwork coupling depth d in {1..D} (default computed)
        L_layers: total layer count, with (L-1) dual-matching G–J–G sandwiches (default computed)
        k_rank3: low-rank components for global ZZ block (default 1–3 based on size)
        include_ring: include a shared-angle ZZ ring pass
        include_pair: include rank-1 geminal transfer with shared angle
        epsilon_energy_mHa: target energy sensitivity threshold (placeholder knob; used for default k selection)
        seed: RNG seed for any deterministic tie-breaking (not used for angles)

    Notes:
        - Parameters (params) are provided externally by the optimizer. Do not reassign them.
        - n_params is computed from the chosen hyperparameters and system size.
        - The circuit prepares the HF reference deterministically and applies number-conserving/unitary blocks.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        mapping: str = "jw",
        use_minimal_gaussian: bool = True,
        bins: Optional[int] = None,
        max_brickwork_depth: Optional[int] = None,
        L_layers: Optional[int] = None,
        k_rank3: Optional[int] = None,
        include_ring: bool = True,
        include_pair: bool = True,
        epsilon_energy_mHa: float = 0.5,
        seed: int = 13,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # System sizes via allowed accessors only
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
        self.epsilon_energy_mHa = float(epsilon_energy_mHa)
        self.seed = int(seed)

        # Practical default knobs (deterministic choices)
        # bins default: 2 if m<=8, 3 if 9<=m<=20, else 4 (cap 4)
        if bins is None:
            if m_spatial <= 8:
                bins = 2
            elif m_spatial <= 20:
                bins = 3
            else:
                bins = 4
        self.n_bins = int(max(1, min(4, bins)))

        # brickwork depth default: max(2, min(3, ceil(log2(m)))) capped at 4
        if max_brickwork_depth is None:
            d_default = max(2, min(3, math.ceil(max(1.0, math.log2(max(2, m_spatial))))))
            max_brickwork_depth = min(4, d_default)
        self.max_brickwork_depth = int(max(1, min(4, max_brickwork_depth)))

        # layers default: 1 + ceil(0.5 log2(m)), clamp 2–6
        if L_layers is None:
            L_layers = 1 + math.ceil(0.5 * max(1.0, math.log2(max(2, m_spatial))))
            L_layers = max(2, min(6, int(L_layers)))
        self.L_layers = int(max(2, min(6, L_layers)))
        # number of dual-sandwich layers (ell=2..L)
        self.n_sandwich_layers = max(0, self.L_layers - 1)

        # k_rank3 default by size: <=8 ->1, <=16 ->2, else 3 (cap 3)
        if k_rank3 is None:
            if N <= 8:
                k_rank3 = 1
            elif N <= 16:
                k_rank3 = 2
            else:
                k_rank3 = 3
        self.k_rank3 = int(max(0, min(3, k_rank3)))

        # HF reference: occupy first n_active_e spin-orbitals (clamped to N)
        self.hf_occ: List[int] = list(range(min(N, max(0, n_active_e))))

        # Binning: contiguous segmentation to preserve locality
        self.bins: List[List[int]] = []
        if self.n_bins >= 1:
            base = N // self.n_bins
            rem = N % self.n_bins
            start = 0
            for b in range(self.n_bins):
                size_b = base + (1 if b < rem else 0)
                if size_b > 0:
                    seg = list(range(start, start + size_b))
                    self.bins.append(seg)
                    start += size_b
            if len(self.bins) == 0:
                self.bins = [list(range(N))]
        else:
            self.bins = [list(range(N))]

        # L1 edges: within-bin nearest-neighbor chains (fully-untied exchanges)
        self.l1_edges: List[Tuple[int, int]] = []
        for seg in self.bins:
            for i in range(len(seg) - 1):
                self.l1_edges.append((seg[i], seg[i + 1]))

        # Dual matchings for sandwich layers
        self.match_even: List[Tuple[int, int]] = [(i, i + 1) for i in range(0, N - 1, 2)]
        self.match_odd: List[Tuple[int, int]] = [(i, i + 1) for i in range(1, N - 1, 2)]

        # Bin-local edges reused for Jastrow (nearest neighbors inside bins)
        self.bin_edges: List[List[Tuple[int, int]]] = []
        for seg in self.bins:
            edges_b = [(seg[i], seg[i + 1]) for i in range(len(seg) - 1)]
            self.bin_edges.append(edges_b)

        # Brickwork edges for distances d=1..D
        self.bw_edges_by_d: List[List[Tuple[int, int]]] = []
        for d in range(1, self.max_brickwork_depth + 1):
            pairs_d = [(i, i + d) for i in range(0, N - d)]
            self.bw_edges_by_d.append(pairs_d)

        # Rank-3 (low-rank) vectors: deterministic cosine modes, L2-normalized
        self.rank3_vecs: List[qml.numpy.ndarray] = []
        if self.k_rank3 > 0 and N > 1:
            for t in range(self.k_rank3):
                freq = t + 1
                vec = qml.numpy.array(
                    [math.cos(2.0 * math.pi * freq * (p + 0.5) / max(1, N)) for p in range(N)], dtype=float
                )
                norm = float(qml.numpy.linalg.norm(vec))
                if norm > 0:
                    vec = vec / norm
                self.rank3_vecs.append(vec)

        # Ring ZZ edges (unique, including closing edge for N>2)
        self.ring_edges: List[Tuple[int, int]] = []
        if N >= 2 and self.include_ring:
            for i in range(N - 1):
                self.ring_edges.append((i, i + 1))
            if N > 2:
                self.ring_edges.append((N - 1, 0))

        # Geminal (pair) wires: adjacent spatial orbital pair transfers (rank-1 shared angle)
        self.geminal_wires: List[Tuple[int, int, int, int]] = []
        if self.include_pair and N >= 4:
            m = N // 2
            for r in range(m - 1):
                a_p = 2 * r
                b_p = 2 * r + 1
                a_q = 2 * (r + 1)
                b_q = 2 * (r + 1) + 1
                if max(a_p, b_p, a_q, b_q) < N:
                    self.geminal_wires.append((a_p, b_p, a_q, b_q))

        # Count trainable parameters
        n_params = 0
        # Minimal Gaussian pre-mix (shared angle)
        if self.use_minimal_gaussian and N >= 2:
            n_params += 1
        # L1 fully-untied: per-qubit Z stir + within-bin exchanges
        n_params += N  # Z stir per qubit
        n_params += len(self.l1_edges)
        # Brickwork exchanges by distance
        for pairs_d in self.bw_edges_by_d:
            n_params += len(pairs_d)
        # Rank-3 global ZZ (k angles)
        n_params += self.k_rank3
        # Rank-1 geminal transfer (shared across all geminal pairs)
        if len(self.geminal_wires) > 0:
            n_params += 1
        # ZZ ring (shared angle)
        if len(self.ring_edges) > 0:
            n_params += 1
        # Dual-matching G–J–G sandwiches
        per_sandwich = len(self.match_even) + self.n_bins + len(self.match_odd)
        n_params += self.n_sandwich_layers * per_sandwich

        self.n_params = int(n_params)

    # ------------------------- helper blocks -------------------------
    @staticmethod
    def _givens_exchange(i: int, j: int, theta) -> None:
        # Number-conserving exchange via XX+YY rotation
        qml.PauliRot(theta=theta, pauli_word="XX", wires=[i, j])
        qml.PauliRot(theta=theta, pauli_word="YY", wires=[i, j])

    @staticmethod
    def _zz_phase(i: int, j: int, theta) -> None:
        qml.PauliRot(theta=theta, pauli_word="ZZ", wires=[i, j])

    # --------------------------- circuit ----------------------------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the ansatz circuit.

        Args:
            params (qml.numpy.ndarray): flat array of shape (n_params,)
        """
        N = self.n_qubits
        p = 0  # parameter index pointer

        # Prepare HF reference (first n_e active occupied)
        for w in self.hf_occ:
            if w < N:
                qml.PauliX(wires=w)

        # Minimal Gaussian pre-mix (shared angle on even matching)
        if self.use_minimal_gaussian and len(self.match_even) > 0:
            theta = params[p]
            p += 1
            for (i, j) in self.match_even:
                self._givens_exchange(i, j, theta)

        # L1 fully-untied: Z stir per qubit
        for i in range(N):
            phi_i = params[p]
            p += 1
            qml.RZ(phi=phi_i, wires=i)
        # L1 within-bin exchanges (untied)
        for (i, j) in self.l1_edges:
            theta_ij = params[p]
            p += 1
            self._givens_exchange(i, j, theta_ij)

        # Brickwork exchanges for distances d=1..D
        for pairs_d in self.bw_edges_by_d:
            for (i, j) in pairs_d:
                theta_d = params[p]
                p += 1
                self._givens_exchange(i, j, theta_d)

        # Rank-3 global ZZ: k shared angles with pre-defined low-rank vectors
        for t, v_t in enumerate(self.rank3_vecs):
            gamma_t = params[p]
            p += 1
            # Implement exp(-i gamma_t sum_{p<q} 2 v_p v_q Zp Zq)
            for i in range(N):
                for j in range(i + 1, N):
                    coeff = 2.0 * float(v_t[i]) * float(v_t[j])
                    if coeff != 0.0:
                        self._zz_phase(i, j, gamma_t * coeff)

        # Rank-1 geminal transfer (shared angle across adjacent spatial pairs)
        if len(self.geminal_wires) > 0:
            theta_gem = params[p]
            p += 1
            for (a_p, b_p, a_q, b_q) in self.geminal_wires:
                qml.DoubleExcitation(phi=theta_gem, wires=[a_p, b_p, a_q, b_q])

        # ZZ ring with shared angle
        if len(self.ring_edges) > 0:
            phi_ring = params[p]
            p += 1
            for (i, j) in self.ring_edges:
                self._zz_phase(i, j, phi_ring)

        # Dual-matching G–J–G sandwiches (ell=2..L)
        for _ in range(self.n_sandwich_layers):
            # Left G on even matching (untied)
            for (i, j) in self.match_even:
                th = params[p]
                p += 1
                self._givens_exchange(i, j, th)
            # Jastrow-like within-bin ZZ, one shared param per bin
            for b_idx, edges_b in enumerate(self.bin_edges):
                phi_b = params[p]
                p += 1
                if len(edges_b) == 0:
                    continue
                # Distribute phase uniformly across bin-local commuting ZZ terms
                scale = 1.0 / float(len(edges_b))
                for (i, j) in edges_b:
                    self._zz_phase(i, j, phi_b * scale)
            # Right G on odd matching (untied)
            for (i, j) in self.match_odd:
                th = params[p]
                p += 1
                self._givens_exchange(i, j, th)
