from typing import Dict, List, Tuple, cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class SCOPEVQEv12Ansatz(BaseVQEAnsatz):
    """SCOPE-VQE v1.2 — Stage‑Aware Geminal Scheduling, CNOT‑native Decompositions, and Single‑Excitation Safeguards

    Layered, seniority-preserving ansatz with:
      - HF initialization (JW, interleaved spin ordering)
      - Start/End spin-complemented local phases (tied by default)
      - Interaction-graph (IG) entanglers (same-spin SingleExcitation + weak ZZ) on a 1D chain with 2-color schedule
      - Stage-aware scheduled geminal pair entanglers (PE_adj) on adjacent spatial neighbors with conflict-free coloring
      - Optional routing with FermionicSWAPs (off by default)
      - Optional same-spin single-excitation mixers as a safeguard (on by default, budgeted)

    Notes:
      - The ansatz structure is independent of the number of qubits; sizing and schedules are created at init.
      - Only MolecularHamiltonian.get_* methods are used as required.
      - Parameters are packed in a flat vector with deterministic offsets computed at init.

    Hyperparameters default to stable/high-accuracy settings consistent with the design.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        s_cycles: int = 1,
        r_cap: int = 2,
        lbda_factor: float = 0.25,
        eta_geminal: float = 0.5,
        add_single_mixers: bool = True,
        mixers_budget: int | None = None,
        route_with_fswap: bool = False,
        tie_spin: bool = True,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # Problem sizing
        self.n_qubits: int = self.hamiltonian.get_n_qubits()
        self.n_spin_orbs: int = self.hamiltonian.get_spin_orbitals()
        self.n_elec: int = self.hamiltonian.get_electrons()
        # Use active spin orbitals if provided else spin orbitals (fall back to spin_orbs)
        try:
            n_act = self.hamiltonian.get_active_spin_orbitals()
            self.n_spin_orbs = int(n_act) if int(n_act) > 0 else self.n_spin_orbs
        except Exception:
            pass

        # Defensive consistency
        self.n_spin_orbs = int(self.n_spin_orbs)
        self.n_qubits = int(self.n_qubits)
        if self.n_qubits != self.n_spin_orbs:
            # Prefer Hamiltonian-reported spin orbitals for wiring
            self.n_qubits = self.n_spin_orbs

        # Spatial orbitals
        self.Ns: int = max(1, self.n_qubits // 2)

        # Scheduling knobs
        self.s_cycles: int = max(1, int(s_cycles))
        self.S: int = max(1, (self.Ns - 1).bit_length())  # ceil(log2 Ns) but defined for Ns=1 too
        self.L: int = self.s_cycles * self.S
        self.r_cap: int = max(1, int(r_cap))
        self.lbda_factor: float = float(lbda_factor)
        self.eta_geminal: float = float(eta_geminal)
        self.add_single_mixers: bool = bool(add_single_mixers)
        self.mixers_budget: int | None = None if mixers_budget is None else max(0, int(mixers_budget))
        self.route_with_fswap: bool = bool(route_with_fswap)
        self.tie_spin: bool = bool(tie_spin)

        # Wire helpers (JW, interleaved: [pα, pβ] per spatial orbital p)
        self._a = lambda p: 2 * p
        self._b = lambda p: 2 * p + 1

        # Build Hartree-Fock bitstring (fill lowest-spin-orbitals under JW ordering)
        self.hf_bitstring = qml.numpy.zeros(self.n_qubits, dtype=int)
        occ = min(self.n_elec, self.n_qubits)
        if occ > 0:
            self.hf_bitstring[:occ] = 1

        # Interaction graph: chain over spatial orbitals with two-coloring
        # Edges are (p, p+1) for p=0..Ns-2
        self.ig_edges: List[Tuple[int, int]] = [(p, p + 1) for p in range(max(0, self.Ns - 1))]
        self.ig_edges_by_color: List[List[Tuple[int, int]]] = [
            [(p, q) for (p, q) in self.ig_edges if p % 2 == 0],
            [(p, q) for (p, q) in self.ig_edges if p % 2 == 1],
        ]

        # Candidate geminal pairs: use nearest neighbors (adjacent blocks) by default
        # Stage adjacency set S_{pq}: we allow any stage (0..S-1) for simplicity and load balancing
        self.candidate_pairs: List[Tuple[int, int]] = list(self.ig_edges)
        # Simple scoring favoring central neighbors slightly (chemically plausible bias)
        def pair_score(p: int, q: int) -> float:
            center = (self.Ns - 1) / 2.0
            mid = (p + q) / 2.0
            # Higher score near center to reduce boundary congestion
            return 1.0 + 0.25 * (1.0 - abs(mid - center) / max(1.0, center))

        scores: Dict[Tuple[int, int], float] = {e: pair_score(*e) for e in self.candidate_pairs}
        max_s = max(scores.values()) if scores else 1.0
        lam = self.lbda_factor * max_s

        # Target number of geminals K
        K_target = int(round(self.eta_geminal * self.Ns))
        K_target = max(0, min(K_target, len(self.candidate_pairs)))

        # Stage-aware greedy assignment with per-orbital cap
        stage_loads: List[List[int]] = [[0 for _ in range(self.Ns)] for _ in range(self.S)]
        stage_pairs: List[List[Tuple[int, int]]] = [[] for _ in range(self.S)]
        pairs_sorted = sorted(self.candidate_pairs, key=lambda e: scores[e], reverse=True)
        assigned = 0
        for (p, q) in pairs_sorted:
            if assigned >= K_target:
                break
            best_s = None
            best_val = None
            # Evaluate all stages for load-aware score
            for s in range(self.S):
                lp = stage_loads[s][p]
                lq = stage_loads[s][q]
                val = scores[(p, q)] - lam * float(lp + lq)
                feasible = (lp < self.r_cap) and (lq < self.r_cap)
                if feasible and (best_val is None or val > best_val):
                    best_val = val
                    best_s = s
            # If no feasible, pick the stage minimizing max-load to keep balance
            if best_s is None:
                best_s = min(range(self.S), key=lambda s: max(stage_loads[s][p], stage_loads[s][q]))
            # Assign
            stage_pairs[best_s].append((p, q))
            stage_loads[best_s][p] += 1
            stage_loads[best_s][q] += 1
            assigned += 1

        # Greedy matching-based coloring per stage (build conflict-free sublayers)
        self.stage_colors: List[List[List[Tuple[int, int]]]] = []  # stage -> [color -> list of pairs]
        for s in range(self.S):
            pool = list(stage_pairs[s])
            colors_s: List[List[Tuple[int, int]]] = []
            while pool:
                used: set[int] = set()
                color: List[Tuple[int, int]] = []
                remain: List[Tuple[int, int]] = []
                for (p, q) in pool:
                    if p not in used and q not in used:
                        color.append((p, q))
                        used.add(p)
                        used.add(q)
                    else:
                        remain.append((p, q))
                colors_s.append(color)
                pool = remain
            self.stage_colors.append(colors_s)

        # Geminal pairs master list and index mapping for parameter block
        self.geminal_pairs: List[Tuple[int, int]] = []
        for s in range(self.S):
            for color in self.stage_colors[s]:
                for pq in color:
                    if pq not in self.geminal_pairs:
                        self.geminal_pairs.append(pq)
        self.gamma_index: Dict[Tuple[int, int], int] = {pq: i for i, pq in enumerate(self.geminal_pairs)}

        # Mixers schedule (optional): budget <= Ns total across all layers by default, spread evenly
        if self.add_single_mixers:
            budget = self.mixers_budget if self.mixers_budget is not None else self.Ns
        else:
            budget = 0
        self.mixers_pairs_by_layer: List[List[Tuple[int, int]]] = [[] for _ in range(self.L)]
        if budget > 0 and self.L > 0 and len(self.ig_edges) > 0:
            total_slots = self.L * len(self.ig_edges)
            budget = min(budget, total_slots)
            per_layer = max(0, budget // self.L)
            # Use 2-color IG to avoid collisions within a layer
            for l in range(self.L):
                color_idx = l % 2
                chosen = self.ig_edges_by_color[color_idx][:per_layer]
                self.mixers_pairs_by_layer[l] = list(chosen)
        # Mixer parameter indexing (per-layer, per-pair)
        self.mixer_param_pos_by_layer: List[List[int]] = [[] for _ in range(self.L)]
        mixer_running = 0
        for l in range(self.L):
            n_this = len(self.mixers_pairs_by_layer[l])
            self.mixer_param_pos_by_layer[l] = list(range(mixer_running, mixer_running + n_this))
            mixer_running += n_this
        self.n_mixers_params = mixer_running

        # Parameter accounting
        self.n_start_phases = self.Ns  # tied on spins
        self.n_ig_params = self.L * len(self.ig_edges) * 2  # theta and phi per edge per layer
        self.n_gammas = len(self.geminal_pairs)
        self.n_end_phases = self.Ns
        self.n_params = (
            self.n_start_phases
            + self.n_ig_params
            + self.n_gammas
            + self.n_end_phases
            + self.n_mixers_params
        )

    def _apply_ig_block(self, theta: float, phi: float, p: int, q: int) -> None:
        # Same-spin exchange mixers and weak ZZ couplings
        qml.SingleExcitation(phi=theta, wires=[self._a(p), self._a(q)])
        qml.SingleExcitation(phi=theta, wires=[self._b(p), self._b(q)])
        # e^{-i/4 phi Z⊗Z} per spin => IsingZZ(phi/2)
        qml.IsingZZ(phi=0.5 * phi, wires=[self._a(p), self._a(q)])
        qml.IsingZZ(phi=0.5 * phi, wires=[self._b(p), self._b(q)])

    def _apply_pe_adj(self, gamma: float, p: int, q: int) -> None:
        # Local 4-qubit PE template acting on adjacent spatial orbitals p and q
        # U_ex^{α}(π/4), U_ex^{β}(π/4)
        qml.SingleExcitation(phi=qml.numpy.pi / 4.0, wires=[self._a(p), self._a(q)])
        qml.SingleExcitation(phi=qml.numpy.pi / 4.0, wires=[self._b(p), self._b(q)])
        # RZZ(qα, qβ)(2γ) and RZZ(pα, pβ)(-2γ)
        qml.IsingZZ(phi=2.0 * gamma, wires=[self._a(q), self._b(q)])
        qml.IsingZZ(phi=-2.0 * gamma, wires=[self._a(p), self._b(p)])
        # U_ex^{α}(-π/4), U_ex^{β}(-π/4)
        qml.SingleExcitation(phi=-qml.numpy.pi / 4.0, wires=[self._a(p), self._a(q)])
        qml.SingleExcitation(phi=-qml.numpy.pi / 4.0, wires=[self._b(p), self._b(q)])

    def _apply_fswap_stage(self, stage: int) -> None:
        # Simple 2-pattern swap network; repeated if S>2
        if self.Ns < 2:
            return
        if stage % 2 == 0:
            pairs = [(p, p + 1) for p in range(0, self.Ns - 1, 2)]
        else:
            pairs = [(p, p + 1) for p in range(1, self.Ns - 1, 2)]
        for (p, q) in pairs:
            # spin-complemented FSWAPs on α and β
            qml.FermionicSWAP(phi=qml.numpy.pi, wires=[self._a(p), self._a(q)])
            qml.FermionicSWAP(phi=qml.numpy.pi, wires=[self._b(p), self._b(q)])

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the SCOPE-VQE v1.2 circuit.

        Args:
            params (qml.numpy.ndarray): flat parameter vector of length self.n_params.
                The order is [start_phases | IG (per layer, per edge: theta then phi) | gammas (per pair) |
                end_phases | mixers (per layer, per pair)].
        """
        # Initialize HF reference state
        qml.BasisState(state=self.hf_bitstring, wires=range(self.n_qubits))

        # Parameter offsets
        ofs_start = 0
        ofs_ig = ofs_start + self.n_start_phases
        ofs_gamma = ofs_ig + self.n_ig_params
        ofs_end = ofs_gamma + self.n_gammas
        ofs_mix = ofs_end + self.n_end_phases

        # Start phases (tied across spins of each spatial orbital)
        for p in range(self.Ns):
            angle = params[ofs_start + p]
            qml.RZ(phi=angle, wires=self._a(p))
            qml.RZ(phi=angle, wires=self._b(p))

        # Layers
        ig_ptr = ofs_ig
        for l in range(self.L):
            # IG entanglers in 2 colors to avoid collisions
            for color in range(2):
                for (p, q) in self.ig_edges_by_color[color]:
                    theta = params[ig_ptr]
                    phi = params[ig_ptr + 1]
                    ig_ptr += 2
                    self._apply_ig_block(theta=theta, phi=phi, p=p, q=q)

            # Geminals for the stage s(l) with coloring
            sidx = l % self.S
            if sidx < len(self.stage_colors):
                for color_pairs in self.stage_colors[sidx]:
                    for (p, q) in color_pairs:
                        # Access the per-pair gamma parameter
                        gidx = self.gamma_index[(p, q)] if (p, q) in self.gamma_index else self.gamma_index[(q, p)]
                        gamma = params[ofs_gamma + gidx]
                        self._apply_pe_adj(gamma=gamma, p=p, q=q)

            # Optional routing (FSWAP network)
            if self.route_with_fswap:
                self._apply_fswap_stage(stage=sidx)

        # End phases (tied across spins)
        for p in range(self.Ns):
            angle = params[ofs_end + p]
            qml.RZ(phi=angle, wires=self._a(p))
            qml.RZ(phi=angle, wires=self._b(p))

        # Optional same-spin single-excitation mixers as a safeguard
        mix_ptr_base = ofs_mix
        for l in range(self.L):
            pairs = self.mixers_pairs_by_layer[l]
            pos_list = self.mixer_param_pos_by_layer[l] if l < len(self.mixer_param_pos_by_layer) else []
            for k, (p, q) in enumerate(pairs):
                xi = params[mix_ptr_base + pos_list[k]]
                qml.SingleExcitation(phi=xi, wires=[self._a(p), self._a(q)])
                qml.SingleExcitation(phi=xi, wires=[self._b(p), self._b(q)])
        # No measurements here
