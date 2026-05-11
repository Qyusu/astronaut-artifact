from typing import cast, List, Tuple, Dict, Optional

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class I3CSJsCPbPL(BaseVQEAnsatz):
    """Interleaved 3-Cycle with Star-Jastrow, shared-angle Cross-Plaquettes, and bucketed Pair-Ladder (final refinement).

    Fixed-structure, particle-number and spin-adapted ansatz with O(N) parameters per layer.

    Blocks (per layer):
      - Backbone 3-cycle singles (spin-tied)
      - Pair-doubles (seniority-zero), spin-tied
      - Shared-angle cross-plaquettes (three shared angles per layer if present)
      - Star-Jastrow (single scalar per layer)
      - Split sparse mixer (two colors A/B, one shared angle per color per layer)
      - Content phases (per spatial orbital, spin-tied)
      - Bucketed pair-ladder (OrbitalRotation) with B buckets (one angle per bucket per layer)
      - Optional two-pass FermionicSWAP ladders (spin-tied)
    Pre-layer:
      - HF-kick (single shared angle over a sparse occ→vir tiling) to escape stationary points.

    Hyperparameters have robust defaults; all angles are optimized via params.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        layers: Optional[int] = None,
        pairs_per_occ: int = 1,
        mixer_per_occ: int = 1,
        include_cross_plaquettes: bool = True,
        include_star_jastrow: bool = True,
        include_content_phases: bool = True,
        include_pair_ladder: bool = True,
        include_pfswap: bool = True,
        include_dimer_rescue: bool = True,
        bucket_count: Optional[int] = None,
        star_top_k: Optional[int] = None,
        apply_hf_state: bool = True,
        use_hf_kick: bool = True,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # Sizes via allowed API only
        n_qubits = int(self.hamiltonian.get_n_qubits())
        n_spin_orb = int(self.hamiltonian.get_spin_orbitals())
        self.n_qubits: int = min(n_qubits, n_spin_orb) if n_spin_orb > 0 else n_qubits

        n_active_e = self.hamiltonian.get_active_electrons()
        if n_active_e is None or n_active_e <= 0:
            n_active_e = self.hamiltonian.get_electrons()
        self.n_electrons: int = int(max(0, min(self.n_qubits, n_active_e)))

        # Spatial view (alpha=even, beta=odd)
        self.n_spatial: int = max(0, self.n_qubits // 2)
        self.alpha_wires: List[int] = [2 * s for s in range(self.n_spatial) if 2 * s < self.n_qubits]
        self.beta_wires: List[int] = [2 * s + 1 for s in range(self.n_spatial) if 2 * s + 1 < self.n_qubits]

        # Occupied/virtual partition (closed-shell default)
        self.n_occ_spatial: int = min(self.n_spatial, self.n_electrons // 2)
        self.n_vir_spatial: int = max(0, self.n_spatial - self.n_occ_spatial)

        # Defaults for layers per heuristic: L = clamp(ceil(0.35*N/12), 2, 6)
        if layers is None:
            Nact = max(1, self.n_spatial)
            L = int((0.35 * Nact + 12 - 1) // 12)
            L = max(2, min(6, L))
            self.layers = L
        else:
            self.layers = max(0, int(layers))

        # Buckets for pair-ladder
        if bucket_count is None:
            self.bucket_count: int = 2 if self.n_spatial <= 10 else 3
        else:
            self.bucket_count = max(1, int(bucket_count))

        # Star-Jastrow Top-k virtuals per occupied (if used for target selection)
        if star_top_k is None:
            # k = min(max(1, floor(0.03 * #spatial)), 6); ensure at least 2 if available
            k = min(6, max(1, int(0.03 * max(1, self.n_spatial))))
            if self.n_spatial > 2:
                k = max(2, k)
            self.star_top_k: int = k
        else:
            self.star_top_k = max(1, int(star_top_k))

        # Other toggles
        self.pairs_per_occ: int = max(0, min(int(pairs_per_occ), self.n_vir_spatial))
        self.mixer_per_occ: int = max(0, min(int(mixer_per_occ), self.n_vir_spatial))
        self.include_cross_plaquettes: bool = bool(include_cross_plaquettes)
        self.include_star_jastrow: bool = bool(include_star_jastrow)
        self.include_content_phases: bool = bool(include_content_phases)
        self.include_pair_ladder: bool = bool(include_pair_ladder)
        self.include_pfswap: bool = bool(include_pfswap)
        self.include_dimer_rescue: bool = bool(include_dimer_rescue)
        self.apply_hf_state: bool = bool(apply_hf_state)
        self.use_hf_kick: bool = bool(use_hf_kick)

        # Precompute selections and layout per layer
        self._layout: Dict[str, List] = {
            "kick_edges": [],                # [(i,a), ...] (single tiling)
            "backbone_edges": [],            # per layer: [(i,a), ...]
            "pair_doubles": [],              # per layer: [(i,a), ...]
            "cross_plaquettes": [],          # per layer: [(i,j,a,b), ...]
        }
        # Mixer edges are static across layers, split into two colors
        self._mixer_A_edges: List[Tuple[int, int]] = []
        self._mixer_B_edges: List[Tuple[int, int]] = []
        # Pair-ladder buckets: list of lists of edges (s, s+1) per bucket
        self._ladder_buckets: List[List[Tuple[int, int]]] = [[] for _ in range(max(1, self.bucket_count))]

        # Helper lambdas
        def aw(s: int) -> int:
            return self.alpha_wires[s]

        def bw(s: int) -> int:
            return self.beta_wires[s]

        # HF-kick edges (use first 3-cycle tiling if available)
        kick_edges: List[Tuple[int, int]] = []
        if self.n_occ_spatial > 0 and self.n_vir_spatial > 0:
            for i in range(self.n_occ_spatial):
                a = self.n_occ_spatial + (i % self.n_vir_spatial)
                if a < self.n_spatial:
                    kick_edges.append((i, a))
        self._layout["kick_edges"] = kick_edges

        # Backbone and pair-doubles per layer (3-cycle over virtual index)
        for l in range(self.layers):
            color = l % 3
            bb_edges: List[Tuple[int, int]] = []
            pd_edges: List[Tuple[int, int]] = []
            if self.n_occ_spatial > 0 and self.n_vir_spatial > 0:
                for i in range(self.n_occ_spatial):
                    a = self.n_occ_spatial + ((i + color) % self.n_vir_spatial)
                    if a < self.n_spatial:
                        bb_edges.append((i, a))
                # pair-doubles rotate virtuals across layers for coverage
                for i in range(self.n_occ_spatial):
                    for k in range(self.pairs_per_occ):
                        a = self.n_occ_spatial + ((i + l + k) % self.n_vir_spatial)
                        if a < self.n_spatial:
                            pd_edges.append((i, a))
            self._layout["backbone_edges"].append(bb_edges)
            self._layout["pair_doubles"].append(pd_edges)

        # Mixer edges (sparse: first mixer_per_occ virtuals per occupied) and two-color split
        mix_edges_all: List[Tuple[int, int]] = []
        if self.n_occ_spatial > 0 and self.n_vir_spatial > 0 and self.mixer_per_occ > 0:
            for i in range(self.n_occ_spatial):
                for k in range(self.mixer_per_occ):
                    a = self.n_occ_spatial + ((i + 1 + k) % self.n_vir_spatial)
                    if a < self.n_spatial:
                        mix_edges_all.append((i, a))
        for (i, a) in mix_edges_all:
            # Two-color partition by parity of (i+a)
            if ((i + a) % 2) == 0:
                self._mixer_A_edges.append((i, a))
            else:
                self._mixer_B_edges.append((i, a))

        # Cross-plaquettes per layer: disjoint occ pairs x vir pairs
        for l in range(self.layers):
            cps: List[Tuple[int, int, int, int]] = []
            if self.n_occ_spatial >= 2 and self.n_vir_spatial >= 2 and self.include_cross_plaquettes:
                occ_pairs = [(i, i + 1) for i in range(0, self.n_occ_spatial - 1, 2)]
                vlist = [self.n_occ_spatial + ((l + t) % self.n_vir_spatial) for t in range(self.n_vir_spatial)]
                vir_pairs = [(vlist[t], vlist[t + 1]) for t in range(0, len(vlist) - 1, 2) if vlist[t + 1] < self.n_spatial]
                q = min(len(occ_pairs), len(vir_pairs))
                for t in range(q):
                    i, j = occ_pairs[t]
                    a, b = vir_pairs[t]
                    cps.append((i, j, a, b))
            self._layout["cross_plaquettes"].append(cps)

        # Ladder buckets over adjacent spatial pairs
        if self.n_spatial >= 2:
            for s in range(self.n_spatial - 1):
                b = s % max(1, self.bucket_count)
                self._ladder_buckets[b].append((s, s + 1))

        # Star-Jastrow hub and targets
        self._star_hub: Optional[int] = aw(0) if len(self.alpha_wires) > 0 else (0 if self.n_qubits > 0 else None)
        self._star_targets: List[int] = []
        if self._star_hub is not None and self.include_star_jastrow:
            # Prefer virtual spatial orbitals as targets, up to star_top_k
            targets_spatial = list(range(self.n_occ_spatial, self.n_spatial))
            # Limit to top-k
            targets_spatial = targets_spatial[: self.star_top_k]
            for a_sp in targets_spatial:
                for w in (aw(a_sp), bw(a_sp) if a_sp < len(self.beta_wires) else None):
                    if w is not None and w != self._star_hub and 0 <= w < self.n_qubits:
                        self._star_targets.append(w)
            # Fallback to all others if empty
            if not self._star_targets:
                for w in range(self.n_qubits):
                    if w != self._star_hub:
                        self._star_targets.append(w)

        # Dimer condition
        self._is_dimer: bool = self.n_occ_spatial == 1 and self.n_vir_spatial == 1

        # Parameter counting
        total = 0
        # HF-kick: 1 shared angle if any edges exist and enabled
        if self.use_hf_kick and len(self._layout["kick_edges"]) > 0:
            total += 1
        for l in range(self.layers):
            # Backbone: one angle per backbone edge (spin-tied internally)
            total += len(self._layout["backbone_edges"][l])
            # Pair-doubles: one angle per pair edge
            total += len(self._layout["pair_doubles"][l])
            # Cross-plaquettes: three shared angles per layer if present
            if self.include_cross_plaquettes and len(self._layout["cross_plaquettes"][l]) > 0:
                total += 3
            # Star-Jastrow: one scalar per layer if any targets
            if self.include_star_jastrow and len(self._star_targets) > 0:
                total += 1
            # Mixer A/B: one angle each if edges present
            if len(self._mixer_A_edges) > 0:
                total += 1
            if len(self._mixer_B_edges) > 0:
                total += 1
            # Content phases: one per spatial orbital (spin-tied)
            if self.include_content_phases and self.n_spatial > 0:
                total += self.n_spatial
            # Bucketed pair-ladder
            if self.include_pair_ladder and self.n_spatial >= 2:
                total += self.bucket_count
            # pFSWAP two passes (spin-tied): 2 angles per layer
            if self.include_pfswap and self.n_spatial >= 2:
                total += 2
            # Dimer rescue (tiny sectors): two angles
            if self.include_dimer_rescue and self._is_dimer:
                total += 2
        self.n_params = int(total)

    def _prepare_hf(self) -> None:
        """Prepare Hartree-Fock occupation with alpha/beta pairing per spatial orbital."""
        if self.n_qubits == 0:
            return
        occ = [0] * self.n_qubits
        ne = self.n_electrons
        s = 0
        while ne > 1 and s < self.n_spatial:
            a = self.alpha_wires[s]
            b = self.beta_wires[s] if s < len(self.beta_wires) else None
            occ[a] = 1
            if b is not None:
                occ[b] = 1
                ne -= 2
            else:
                ne -= 1
            s += 1
        if ne == 1:
            if s < self.n_spatial:
                occ[self.alpha_wires[s]] = 1
            elif self.n_qubits > 0:
                occ[0] = 1
        qml.BasisState(state=qml.numpy.array(occ, dtype=int), wires=range(self.n_qubits))

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Build the I3C-SJ-sCP-bPL ansatz circuit.

        Args:
            params (qml.numpy.ndarray): flat parameter vector, length self.n_params
        """
        if self.apply_hf_state:
            self._prepare_hf()
        if self.n_qubits == 0:
            return

        def aw(s: int) -> int:
            return self.alpha_wires[s]

        def bw(s: int) -> int:
            return self.beta_wires[s]

        p = 0

        # Pre-layer HF-kick (single shared angle over sparse occ→vir tiling)
        if self.use_hf_kick and len(self._layout["kick_edges"]) > 0:
            delta = params[p]
            for (i_sp, a_sp) in self._layout["kick_edges"]:
                if i_sp < len(self.alpha_wires) and a_sp < len(self.alpha_wires):
                    qml.SingleExcitation(phi=delta, wires=[aw(i_sp), aw(a_sp)])
                if i_sp < len(self.beta_wires) and a_sp < len(self.beta_wires):
                    qml.SingleExcitation(phi=delta, wires=[bw(i_sp), bw(a_sp)])
            p += 1

        # Per-layer structure
        for l in range(self.layers):
            # A) Backbone 3-cycle singles (per-edge angles)
            for (i_sp, a_sp) in self._layout["backbone_edges"][l]:
                theta = params[p]
                if i_sp < len(self.alpha_wires) and a_sp < len(self.alpha_wires):
                    qml.SingleExcitation(phi=theta, wires=[aw(i_sp), aw(a_sp)])
                if i_sp < len(self.beta_wires) and a_sp < len(self.beta_wires):
                    qml.SingleExcitation(phi=theta, wires=[bw(i_sp), bw(a_sp)])
                p += 1

            # B) Pair-doubles (seniority-zero)
            for (i_sp, a_sp) in self._layout["pair_doubles"][l]:
                kappa = params[p]
                if (
                    i_sp < len(self.alpha_wires)
                    and i_sp < len(self.beta_wires)
                    and a_sp < len(self.alpha_wires)
                    and a_sp < len(self.beta_wires)
                ):
                    qml.FermionicDoubleExcitation(
                        weight=kappa,
                        wires1=[aw(i_sp), bw(i_sp)],
                        wires2=[aw(a_sp), bw(a_sp)],
                    )
                p += 1

            # C) Shared-angle cross-plaquettes (three shared angles per layer)
            if self.include_cross_plaquettes and len(self._layout["cross_plaquettes"][l]) > 0:
                eta = params[p]
                zeta = params[p + 1]
                chi = params[p + 2]
                for (i_sp, j_sp, a_sp, b_sp) in self._layout["cross_plaquettes"][l]:
                    # XY along (i,a) and (j,b)
                    if i_sp < len(self.alpha_wires) and a_sp < len(self.alpha_wires):
                        qml.SingleExcitation(phi=eta, wires=[aw(i_sp), aw(a_sp)])
                    if j_sp < len(self.alpha_wires) and b_sp < len(self.alpha_wires):
                        qml.SingleExcitation(phi=eta, wires=[aw(j_sp), aw(b_sp)])
                    if i_sp < len(self.beta_wires) and a_sp < len(self.beta_wires):
                        qml.SingleExcitation(phi=eta, wires=[bw(i_sp), bw(a_sp)])
                    if j_sp < len(self.beta_wires) and b_sp < len(self.beta_wires):
                        qml.SingleExcitation(phi=eta, wires=[bw(j_sp), bw(b_sp)])
                    # Differential ZZ-like diagonal: + on occ pair, - on vir pair (spin-tied)
                    if i_sp < len(self.alpha_wires) and j_sp < len(self.alpha_wires):
                        qml.PauliRot(theta=zeta, pauli_word="ZZ", wires=[aw(i_sp), aw(j_sp)])
                    if i_sp < len(self.beta_wires) and j_sp < len(self.beta_wires):
                        qml.PauliRot(theta=zeta, pauli_word="ZZ", wires=[bw(i_sp), bw(j_sp)])
                    if a_sp < len(self.alpha_wires) and b_sp < len(self.alpha_wires):
                        qml.PauliRot(theta=-zeta, pauli_word="ZZ", wires=[aw(a_sp), aw(b_sp)])
                    if a_sp < len(self.beta_wires) and b_sp < len(self.beta_wires):
                        qml.PauliRot(theta=-zeta, pauli_word="ZZ", wires=[bw(a_sp), bw(b_sp)])
                    # Cross XY (i,b) and (j,a)
                    if i_sp < len(self.alpha_wires) and b_sp < len(self.alpha_wires):
                        qml.SingleExcitation(phi=chi, wires=[aw(i_sp), aw(b_sp)])
                    if j_sp < len(self.alpha_wires) and a_sp < len(self.alpha_wires):
                        qml.SingleExcitation(phi=chi, wires=[aw(j_sp), aw(a_sp)])
                    if i_sp < len(self.beta_wires) and b_sp < len(self.beta_wires):
                        qml.SingleExcitation(phi=chi, wires=[bw(i_sp), bw(b_sp)])
                    if j_sp < len(self.beta_wires) and a_sp < len(self.beta_wires):
                        qml.SingleExcitation(phi=chi, wires=[bw(j_sp), bw(a_sp)])
                p += 3

            # D) Star-Jastrow (single scalar)
            if self.include_star_jastrow and self._star_hub is not None and len(self._star_targets) > 0:
                z_star = params[p]
                for t in self._star_targets:
                    qml.PauliRot(theta=z_star, pauli_word="ZZ", wires=[self._star_hub, t])
                p += 1

            # E) Mixer split: A
            if len(self._mixer_A_edges) > 0:
                phiA = params[p]
                for (i_sp, a_sp) in self._mixer_A_edges:
                    if i_sp < len(self.alpha_wires) and a_sp < len(self.alpha_wires):
                        qml.SingleExcitation(phi=phiA, wires=[aw(i_sp), aw(a_sp)])
                    if i_sp < len(self.beta_wires) and a_sp < len(self.beta_wires):
                        qml.SingleExcitation(phi=phiA, wires=[bw(i_sp), bw(a_sp)])
                p += 1

            # F) Content phases (per spatial orbital), spin-tied
            if self.include_content_phases and self.n_spatial > 0:
                for s in range(self.n_spatial):
                    phi = params[p]
                    if s < len(self.alpha_wires):
                        qml.RZ(phi=phi, wires=aw(s))
                    if s < len(self.beta_wires):
                        qml.RZ(phi=phi, wires=bw(s))
                    p += 1

            # G) Mixer split: B
            if len(self._mixer_B_edges) > 0:
                phiB = params[p]
                for (i_sp, a_sp) in self._mixer_B_edges:
                    if i_sp < len(self.alpha_wires) and a_sp < len(self.alpha_wires):
                        qml.SingleExcitation(phi=phiB, wires=[aw(i_sp), aw(a_sp)])
                    if i_sp < len(self.beta_wires) and a_sp < len(self.beta_wires):
                        qml.SingleExcitation(phi=phiB, wires=[bw(i_sp), bw(a_sp)])
                p += 1

            # H) Bucketed pair-ladder (OrbitalRotation) with shared angle per bucket
            if self.include_pair_ladder and self.n_spatial >= 2:
                for b in range(self.bucket_count):
                    omega = params[p]
                    for (s0, s1) in self._ladder_buckets[b]:
                        if s1 < len(self.alpha_wires) and s1 < len(self.beta_wires):
                            qml.OrbitalRotation(phi=omega, wires=[aw(s0), bw(s0), aw(s1), bw(s1)])
                    p += 1

            # I) Two-pass pFSWAP ladders (spin-tied)
            if self.include_pfswap and self.n_spatial >= 2:
                eta1 = params[p]
                # alpha chain
                for s in range(self.n_spatial - 1):
                    qml.FermionicSWAP(phi=eta1, wires=[aw(s), aw(s + 1)])
                # beta chain
                for s in range(self.n_spatial - 1):
                    qml.FermionicSWAP(phi=eta1, wires=[bw(s), bw(s + 1)])
                p += 1
                eta2 = params[p]
                for s in range(self.n_spatial - 1):
                    qml.FermionicSWAP(phi=eta2, wires=[aw(s), aw(s + 1)])
                for s in range(self.n_spatial - 1):
                    qml.FermionicSWAP(phi=eta2, wires=[bw(s), bw(s + 1)])
                p += 1

            # J) Dimer rescue for |occ|=|vir|=1 sectors (two parameters)
            if self.include_dimer_rescue and self._is_dimer:
                # Spatial indices: i=0, a=1
                if len(self.alpha_wires) >= 2 and len(self.beta_wires) >= 2:
                    theta_dim = params[p]
                    kappa_dim = params[p + 1]
                    # strong double mixing
                    qml.FermionicDoubleExcitation(
                        weight=kappa_dim,
                        wires1=[aw(0), bw(0)],
                        wires2=[aw(1), bw(1)],
                    )
                    # matched singles
                    qml.SingleExcitation(phi=theta_dim, wires=[aw(0), aw(1)])
                    qml.SingleExcitation(phi=theta_dim, wires=[bw(0), bw(1)])
                    p += 2

        # End of ansatz (no measurements)
