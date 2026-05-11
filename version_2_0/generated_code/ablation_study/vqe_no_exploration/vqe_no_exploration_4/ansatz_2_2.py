from typing import Dict, List, Tuple, cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class EdgeCrunchV3Ansatz(BaseVQEAnsatz):
    """EDGE-CRUNCH v3: Ensemble-ranked hybrid sharing with budget-aware gradients and multi-objective matching.

    Fixed-architecture, number- and Sz-preserving ansatz featuring:
      - HF initialization in JW with interleaved spins.
      - Start/End Z phases tied across spin per spatial orbital.
      - Parameter-shared interaction-graph (IG) entanglers over a chain with bin/color sharing.
      - Sparse geminal boosts (local 4-qubit template) shared per bin, per layer.
      - Optional half-FSWAP routing layers (disabled by default for stable mapping).
      - Optional per-edge delta amplitudes for top-M edges (applied to exchange part only).

    The design is independent of qubit count; schedules and indexing are created at init.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        cycles: int = 1,
        n_bins: int = 2,
        m_fraction: float = 0.5,
        use_half_fswap: bool = False,
        include_zz: bool = True,
        w_I: float = 0.35,
        w_N: float = 0.25,
        w_A: float = 0.25,
        w_M: float = 0.15,
        seed: int | None = 123,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # Problem sizing strictly via allowed methods
        n_qubits_req = int(self.hamiltonian.get_n_qubits())
        n_spin_orbs = int(self.hamiltonian.get_spin_orbitals())
        try:
            n_act_so = int(self.hamiltonian.get_active_spin_orbitals())
            if n_act_so > 0:
                n_spin_orbs = n_act_so
        except Exception:
            pass
        self.n_qubits = n_spin_orbs if n_spin_orbs > 0 else n_qubits_req
        self.Ns = max(1, self.n_qubits // 2)  # spatial orbitals
        self.n_elec = int(self.hamiltonian.get_electrons())

        # Depth schedule
        self.cycles = max(1, int(cycles))
        ceil_log2 = (self.Ns - 1).bit_length()  # ceil(log2 Ns), 0 if Ns=1
        self.L = max(1, self.cycles * ceil_log2)

        # Hyperparameters
        self.n_bins = max(1, int(n_bins))
        self.m_fraction = float(m_fraction)
        self.use_half_fswap = bool(use_half_fswap)
        self.include_zz = bool(include_zz)
        self.w_I = float(w_I)
        self.w_N = float(w_N)
        self.w_A = float(w_A)
        self.w_M = float(w_M)
        self.seed = None if seed is None else int(seed)

        # Wire helpers (interleaved spins per spatial orbital)
        self._a = lambda p: 2 * p
        self._b = lambda p: 2 * p + 1

        # HF bitstring (fill lowest spin-orbitals in JW order)
        self.hf = qml.numpy.zeros(self.n_qubits, dtype=int)
        occ = min(self.n_elec, self.n_qubits)
        if occ > 0:
            self.hf[:occ] = 1

        # 1D chain interaction graph over spatial orbitals
        self.edges: List[Tuple[int, int]] = [(p, p + 1) for p in range(max(0, self.Ns - 1))]
        # Two-coloring for the chain: color 0 => p even, color 1 => p odd
        self.edges_by_color: List[List[Tuple[int, int]]] = [
            [(p, q) for (p, q) in self.edges if p % 2 == 0],
            [(p, q) for (p, q) in self.edges if p % 2 == 1],
        ]

        # Bin assignment per edge using source orbital modulo n_bins
        def bin_of(p: int, q: int) -> int:
            return p % self.n_bins

        # Group edges per color and bin
        self.edges_by_color_bin: List[List[List[Tuple[int, int]]]] = [
            [[] for _ in range(self.n_bins)] for _ in range(2)
        ]
        for c in range(2):
            for (p, q) in self.edges_by_color[c]:
                self.edges_by_color_bin[c][bin_of(p, q)].append((p, q))

        # Ensemble scoring proxies to choose top-M untied edges (U_final)
        # Spatial occupancies from HF: n_p in {0,1,2}
        n_dbl = min(self.Ns, self.n_elec // 2)
        rem = self.n_elec - 2 * n_dbl
        occ_spatial = [0] * self.Ns
        for p in range(self.Ns):
            if p < n_dbl:
                occ_spatial[p] = 2
            elif rem > 0 and p == n_dbl:
                occ_spatial[p] = 1
            else:
                occ_spatial[p] = 0

        # Components S^I, S^N, S^A, S^M with simple, deterministic proxies
        comp_I: Dict[Tuple[int, int], float] = {}
        comp_N: Dict[Tuple[int, int], float] = {}
        comp_A: Dict[Tuple[int, int], float] = {}
        comp_M: Dict[Tuple[int, int], float] = {}
        center = (self.Ns - 1) / 2.0 if self.Ns > 1 else 0.0
        for (p, q) in self.edges:
            # Integral-like proxy: favor central edges mildly
            mid = 0.5 * (p + q)
            comp_I[(p, q)] = 1.0 + 0.25 * (1.0 - abs(mid - center) / (center if center > 0 else 1.0))
            # NOON deviation proxy: frontier emphasis (n in {0,1,2})
            dev_p = min(occ_spatial[p], abs(2 - occ_spatial[p]))
            dev_q = min(occ_spatial[q], abs(2 - occ_spatial[q]))
            comp_N[(p, q)] = float(dev_p + dev_q)
            # MP2 amplitude proxy (fallback to I)
            comp_A[(p, q)] = comp_I[(p, q)]
            # Mutual-info/occupancy covariance proxy: occupied-virtual boundary boost
            ov = (1 if occ_spatial[p] > 0 else 0) + (1 if occ_spatial[q] > 0 else 0)
            comp_M[(p, q)] = 1.0 if ov == 1 else 0.2 if ov == 2 else 0.2

        def normalize(vals: Dict[Tuple[int, int], float]) -> Dict[Tuple[int, int], float]:
            if not vals:
                return {}
            vmin = min(vals.values())
            vmax = max(vals.values())
            if vmax - vmin < 1e-12:
                return {k: 0.0 for k in vals}
            return {k: (v - vmin) / (vmax - vmin) for k, v in vals.items()}

        nI = normalize(comp_I)
        nN = normalize(comp_N)
        nA = normalize(comp_A)
        nM = normalize(comp_M)
        scores: Dict[Tuple[int, int], float] = {
            e: self.w_I * nI[e] + self.w_N * nN[e] + self.w_A * nA[e] + self.w_M * nM[e]
            for e in self.edges
        }

        # Select top-M untied edges
        M = int(round(self.m_fraction * self.Ns))
        M = max(0, min(M, len(self.edges)))
        sorted_edges = sorted(self.edges, key=lambda e: scores[e], reverse=True)
        self.untied_edges: List[Tuple[int, int]] = sorted_edges[:M]
        self.untied_set = set(self.untied_edges)

        # Distribute geminal targets per layer by color to reduce collisions
        self.geminal_edges_by_layer_bin: List[List[List[Tuple[int, int]]]] = [
            [[] for _ in range(self.n_bins)] for _ in range(self.L)
        ]
        for l in range(self.L):
            color = l % 2
            for (p, q) in self.untied_edges:
                if p % 2 == color:
                    b = bin_of(p, q)
                    self.geminal_edges_by_layer_bin[l][b].append((p, q))

        # Parameter indexing
        # Layout: [start_phases (Ns) |
        #          IG per-layer (theta,phi) for each (color in 2, bin in n_bins) => 2 * 2 * n_bins per layer |
        #          Geminal gammas per layer per bin => n_bins per layer |
        #          Deltas per untied edge (M) |
        #          end_phases (Ns)]
        self.ofs_start = 0
        self.n_start = self.Ns
        self.ofs_ig = self.ofs_start + self.n_start
        self.n_ig = self.L * 2 * self.n_bins * 2
        self.ofs_gamma = self.ofs_ig + self.n_ig
        self.n_gamma = self.L * self.n_bins
        self.ofs_delta = self.ofs_gamma + self.n_gamma
        self.n_delta = len(self.untied_edges)
        self.ofs_end = self.ofs_delta + self.n_delta
        self.n_end = self.Ns
        self.n_params = self.ofs_end + self.n_end

        # Build index maps for convenience
        self.theta_index: Dict[Tuple[int, int, int], int] = {}
        self.phi_index: Dict[Tuple[int, int, int], int] = {}
        ptr = self.ofs_ig
        for l in range(self.L):
            for c in range(2):
                for b in range(self.n_bins):
                    self.theta_index[(l, c, b)] = ptr
                    self.phi_index[(l, c, b)] = ptr + 1
                    ptr += 2
        self.gamma_index: Dict[Tuple[int, int], int] = {}
        ptr_gamma = self.ofs_gamma
        for l in range(self.L):
            for b in range(self.n_bins):
                self.gamma_index[(l, b)] = ptr_gamma
                ptr_gamma += 1
        self.delta_index: Dict[Tuple[int, int], int] = {e: self.ofs_delta + i for i, e in enumerate(self.untied_edges)}

    def _ig_block(self, theta: float, phi: float, p: int, q: int) -> None:
        # Exchange (same-spin SingleExcitation) + optional ZZ couplings
        qml.SingleExcitation(phi=theta, wires=[self._a(p), self._a(q)])
        qml.SingleExcitation(phi=theta, wires=[self._b(p), self._b(q)])
        if self.include_zz:
            qml.IsingZZ(phi=0.5 * phi, wires=[self._a(p), self._a(q)])
            qml.IsingZZ(phi=0.5 * phi, wires=[self._b(p), self._b(q)])

    def _pe_adj(self, gamma: float, p: int, q: int) -> None:
        # Local geminal boost template on adjacent spatial orbitals
        qml.SingleExcitation(phi=qml.numpy.pi / 4.0, wires=[self._a(p), self._a(q)])
        qml.SingleExcitation(phi=qml.numpy.pi / 4.0, wires=[self._b(p), self._b(q)])
        qml.IsingZZ(phi=2.0 * gamma, wires=[self._a(q), self._b(q)])
        qml.IsingZZ(phi=-2.0 * gamma, wires=[self._a(p), self._b(p)])
        qml.SingleExcitation(phi=-qml.numpy.pi / 4.0, wires=[self._a(p), self._a(q)])
        qml.SingleExcitation(phi=-qml.numpy.pi / 4.0, wires=[self._b(p), self._b(q)])

    def _half_fswap_stage(self, stage_parity: int) -> None:
        # Apply FSWAPs on alpha and beta for (even,odd) pairs depending on parity
        if self.Ns < 2:
            return
        if stage_parity % 2 == 0:
            pairs = [(p, p + 1) for p in range(0, self.Ns - 1, 2)]
        else:
            pairs = [(p, p + 1) for p in range(1, self.Ns - 1, 2)]
        for (p, q) in pairs:
            qml.FermionicSWAP(phi=qml.numpy.pi, wires=[self._a(p), self._a(q)])
            qml.FermionicSWAP(phi=qml.numpy.pi, wires=[self._b(p), self._b(q)])

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the EDGE-CRUNCH v3 ansatz.

        Args:
            params (qml.numpy.ndarray): flat parameter vector of length self.n_params.
                Layout: [alpha_start (Ns) | IG (L x 2 x B x {theta,phi}) | gammas (L x B) |
                         deltas (|U_final|) | alpha_end (Ns)].
        """
        # HF initialization
        qml.BasisState(state=self.hf, wires=range(self.n_qubits))

        # Start phases (tied across spin)
        for p in range(self.Ns):
            ang = params[self.ofs_start + p]
            qml.RZ(phi=ang, wires=self._a(p))
            qml.RZ(phi=ang, wires=self._b(p))

        # Layers
        for l in range(self.L):
            # IG entanglers by color and bin with per-edge delta on untied edges (exchange only)
            for c in range(2):
                for b in range(self.n_bins):
                    theta_base = params[self.theta_index[(l, c, b)]]
                    phi_base = params[self.phi_index[(l, c, b)]]
                    for (p, q) in self.edges_by_color_bin[c][b]:
                        dlt = params[self.delta_index[(p, q)]] if (p, q) in self.delta_index else 0.0
                        self._ig_block(theta=theta_base + dlt, phi=phi_base, p=p, q=q)

            # Geminal boosts per bin on selected edges for this layer
            for b in range(self.n_bins):
                gamma = params[self.gamma_index[(l, b)]]
                for (p, q) in self.geminal_edges_by_layer_bin[l][b]:
                    self._pe_adj(gamma=gamma, p=p, q=q)

            # Optional half-FSWAP routing
            if self.use_half_fswap:
                self._half_fswap_stage(stage_parity=l)

        # End phases
        for p in range(self.Ns):
            ang = params[self.ofs_end + p]
            qml.RZ(phi=ang, wires=self._a(p))
            qml.RZ(phi=ang, wires=self._b(p))
        # No measurements here
