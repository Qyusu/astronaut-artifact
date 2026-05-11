from typing import cast, List, Tuple, Dict, Optional

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class HK3CSJSEPPLRefined(BaseVQEAnsatz):
    """HK-3C-SJ-SEP-PL (refined) ansatz.

    Structure per layer (number-of-qubits independent):
        - Content phases (identical RZ on alpha/beta within each spatial orbital)
        - Star-Jastrow ZZ star centered at a hub qubit
        - Backbone spin-adapted singles (alpha/beta tied)
        - Seniority-zero pair doubles (FermionicDoubleExcitation)
        - Cross-plaquette ZZ couplings (3 parameters per plaquette)
        - Sparse mixer singles (alpha/beta tied)
        - Pair-space Givens ladder (OrbitalRotation along spatial chain)
        - Two passes of parameterized FermionicSWAP along alpha and beta chains

    Hyperparameters are automatically adapted to system size; all defaults are set
    to robust values.

    Args:
        device: quantum device wrapper
        hamiltonian: MolecularHamiltonian (use only get_* methods)
        layers: number of repeating layers (default 4)
        singles_per_occ: number of virtual targets per occupied (if None, set adaptively)
        pairs_per_occ: number of pair-doubles per occupied spatial (default 1)
        mixer_per_occ: number of mixer singles per occupied (default 1)
        include_cross_plaquettes: include cross-plaquette ZZ couplings
        include_pfswap: include two passes of FermionicSWAP ladders
        include_pair_ladder: include OrbitalRotation ladder
        include_content_phases: include per-spatial RZ content phases
        include_star_jastrow: include star-shaped ZZ Jastrow per layer
        hf_initialize: prepare Hartree-Fock state at circuit start
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        layers: int = 4,
        singles_per_occ: Optional[int] = None,
        pairs_per_occ: int = 1,
        mixer_per_occ: int = 1,
        include_cross_plaquettes: bool = True,
        include_pfswap: bool = True,
        include_pair_ladder: bool = True,
        include_content_phases: bool = True,
        include_star_jastrow: bool = True,
        hf_initialize: bool = True,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # System sizes via allowed methods only
        self.n_qubits: int = self.hamiltonian.get_n_qubits()
        n_spin_orb: int = self.hamiltonian.get_spin_orbitals()
        # Use the smaller of provided counts to remain safe
        self.n_qubits = min(self.n_qubits, n_spin_orb)

        # Electron count: prefer active if available
        n_active_e = self.hamiltonian.get_active_electrons()
        if n_active_e is None or n_active_e <= 0:
            n_active_e = self.hamiltonian.get_electrons()
        self.n_electrons: int = int(min(max(n_active_e, 0), self.n_qubits))

        # Spatial-orbital view with alpha/beta adjacency per spatial orbital
        self.n_spatial: int = max(self.n_qubits // 2, 0)
        self.alpha_wires: List[int] = [2 * s for s in range(self.n_spatial) if 2 * s < self.n_qubits]
        self.beta_wires: List[int] = [2 * s + 1 for s in range(self.n_spatial) if 2 * s + 1 < self.n_qubits]

        # Occupied/virtual partition in spatial indices (closed-shell by default)
        self.n_occ_spatial: int = min(self.n_electrons // 2, self.n_spatial)
        self.n_vir_spatial: int = max(self.n_spatial - self.n_occ_spatial, 0)

        # Hyperparameters
        self.layers: int = max(int(layers), 0)
        # Adaptive defaults for selection sizes
        if singles_per_occ is None:
            # Gentle scaling with virtual count, capped by 4 as suggested
            if self.n_vir_spatial <= 0:
                self.singles_per_occ = 0
            elif self.n_vir_spatial <= 4:
                self.singles_per_occ = min(2, self.n_vir_spatial)
            else:
                self.singles_per_occ = min(3, self.n_vir_spatial)
        else:
            self.singles_per_occ = max(0, min(int(singles_per_occ), self.n_vir_spatial))
        self.pairs_per_occ: int = max(0, min(int(pairs_per_occ), self.n_vir_spatial))
        self.mixer_per_occ: int = max(0, min(int(mixer_per_occ), self.n_vir_spatial))

        self.include_cross_plaquettes: bool = bool(include_cross_plaquettes)
        self.include_pfswap: bool = bool(include_pfswap)
        self.include_pair_ladder: bool = bool(include_pair_ladder)
        self.include_content_phases: bool = bool(include_content_phases)
        self.include_star_jastrow: bool = bool(include_star_jastrow)
        self.hf_initialize: bool = bool(hf_initialize)

        # Precompute selection structures per layer (deterministic, rotation by layer index)
        self._layout: Dict[str, List] = {
            "backbone_singles": [],  # list per layer: [(i_spat, a_spat), ...]
            "pair_doubles": [],      # list per layer: [(i_spat, a_spat), ...]
            "mixer_singles": [],     # list per layer: [(i_spat, a_spat), ...]
            "cross_plaquettes": [],  # list per layer: [(i,j,a,b), ...]
        }

        for l in range(self.layers):
            offset = (l % max(1, self.n_vir_spatial)) if self.n_vir_spatial > 0 else 0

            # Backbone singles: first k virtuals with rotating offset
            bb_edges: List[Tuple[int, int]] = []
            for i in range(self.n_occ_spatial):
                for k in range(self.singles_per_occ):
                    a = self.n_occ_spatial + ((offset + k) % max(1, self.n_vir_spatial))
                    if a < self.n_spatial:
                        bb_edges.append((i, a))
            self._layout["backbone_singles"].append(bb_edges)

            # Pair-doubles: first pairs_per_occ virtuals with different offset
            pd_edges: List[Tuple[int, int]] = []
            pd_offset = (offset + 1) % max(1, self.n_vir_spatial) if self.n_vir_spatial > 0 else 0
            for i in range(self.n_occ_spatial):
                for k in range(self.pairs_per_occ):
                    a = self.n_occ_spatial + ((pd_offset + k) % max(1, self.n_vir_spatial))
                    if a < self.n_spatial:
                        pd_edges.append((i, a))
            self._layout["pair_doubles"].append(pd_edges)

            # Mixer singles: sparse set with another offset
            mix_edges: List[Tuple[int, int]] = []
            mx_offset = (offset + 2) % max(1, self.n_vir_spatial) if self.n_vir_spatial > 0 else 0
            for i in range(self.n_occ_spatial):
                for k in range(self.mixer_per_occ):
                    a = self.n_occ_spatial + ((mx_offset + k) % max(1, self.n_vir_spatial))
                    if a < self.n_spatial:
                        mix_edges.append((i, a))
            self._layout["mixer_singles"].append(mix_edges)

            # Cross-plaquettes: disjoint adjacent pairs in occ and vir partitions
            cp_list: List[Tuple[int, int, int, int]] = []
            occ_pairs = [(i, i + 1) for i in range(0, max(0, self.n_occ_spatial - 1), 2)]
            vir_indices = [self.n_occ_spatial + ((offset + j) % max(1, self.n_vir_spatial)) for j in range(self.n_vir_spatial)]
            vir_pairs = [(v, w) for v, w in zip(vir_indices[0::2], vir_indices[1::2]) if w < self.n_spatial]
            q = min(len(occ_pairs), len(vir_pairs))
            for t in range(q):
                i, j = occ_pairs[t]
                a, b = vir_pairs[t]
                cp_list.append((i, j, a, b))
            self._layout["cross_plaquettes"].append(cp_list)

        # Parameter count per layer
        per_layer_params = 0
        if self.include_content_phases:
            per_layer_params += self.n_spatial
        if self.include_star_jastrow:
            per_layer_params += 1
        # One parameter per spin-adapted single (shared alpha/beta)
        per_layer_params += sum(len(x) for x in self._layout["backbone_singles"]) // max(self.layers, 1)
        # One parameter per pair-double
        per_layer_params += sum(len(x) for x in self._layout["pair_doubles"]) // max(self.layers, 1)
        # Cross-plaquettes: 3 params each if included
        if self.include_cross_plaquettes:
            per_layer_params += 3 * (sum(len(x) for x in self._layout["cross_plaquettes"]) // max(self.layers, 1))
        # Mixer singles
        per_layer_params += sum(len(x) for x in self._layout["mixer_singles"]) // max(self.layers, 1)
        # Pair-ladder across spatial chain
        if self.include_pair_ladder and self.n_spatial >= 2:
            per_layer_params += (self.n_spatial - 1)
        # Two passes of FermionicSWAP ladders (alpha and beta)
        if self.include_pfswap and self.n_spatial >= 2:
            per_layer_params += 2 * (self.n_spatial - 1)

        self.n_params = int(self.layers * max(per_layer_params, 0))

    def _apply_hf_state(self) -> None:
        """Prepare a Hartree-Fock occupation state with alpha/beta pairing per spatial orbital."""
        if self.n_qubits <= 0:
            return
        occ_vec = [0] * self.n_qubits
        # Fill pairs of alpha/beta per spatial up to available electrons
        ne = self.n_electrons
        s = 0
        while ne > 1 and s < self.n_spatial:
            a = self.alpha_wires[s]
            b = self.beta_wires[s] if s < len(self.beta_wires) else None
            occ_vec[a] = 1
            if b is not None:
                occ_vec[b] = 1
                ne -= 2
            else:
                ne -= 1
            s += 1
        if ne == 1:
            # If odd electron remains, place on next alpha if exists
            if s < self.n_spatial:
                occ_vec[self.alpha_wires[s]] = 1
            elif self.n_qubits > 0:
                occ_vec[0] = 1
        qml.BasisState(state=qml.numpy.array(occ_vec, dtype=int), wires=range(self.n_qubits))

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the HK-3C-SJ-SEP-PL (refined) ansatz circuit.

        Args:
            params: flat parameter vector of length self.n_params
        """
        # Optional HF reference preparation
        if self.hf_initialize:
            self._apply_hf_state()

        if self.layers == 0 or self.n_qubits == 0:
            return

        # Convenience accessors
        def aw(s_: int) -> int:
            return self.alpha_wires[s_]

        def bw(s_: int) -> int:
            return self.beta_wires[s_]

        # Choose star-Jastrow hub
        hub_wire = aw(0) if len(self.alpha_wires) > 0 else 0

        idx = 0
        for l in range(self.layers):
            # Content phases: identical angle on alpha/beta for each spatial orbital
            if self.include_content_phases:
                for s in range(self.n_spatial):
                    theta = params[idx]
                    qml.RZ(phi=theta, wires=aw(s))
                    if s < len(self.beta_wires):
                        qml.RZ(phi=theta, wires=bw(s))
                    idx += 1

            # Star-Jastrow (ZZ star)
            if self.include_star_jastrow and self.n_qubits >= 2:
                zeta_star = params[idx]
                for j in range(self.n_qubits):
                    if j == hub_wire:
                        continue
                    qml.PauliRot(theta=zeta_star, pauli_word="ZZ", wires=[hub_wire, j])
                idx += 1

            # Backbone singles (spin-adapted: same angle applied to alpha/beta)
            for (i_sp, a_sp) in self._layout["backbone_singles"][l]:
                phi = params[idx]
                if i_sp < len(self.alpha_wires) and a_sp < len(self.alpha_wires):
                    qml.SingleExcitation(phi=phi, wires=[aw(i_sp), aw(a_sp)])
                if i_sp < len(self.beta_wires) and a_sp < len(self.beta_wires):
                    qml.SingleExcitation(phi=phi, wires=[bw(i_sp), bw(a_sp)])
                idx += 1

            # Seniority-zero pair doubles
            for (i_sp, a_sp) in self._layout["pair_doubles"][l]:
                kappa = params[idx]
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
                idx += 1

            # Cross-plaquette ZZ couplings (3 parameters per plaquette)
            if self.include_cross_plaquettes:
                for (i_sp, j_sp, a_sp, b_sp) in self._layout["cross_plaquettes"][l]:
                    eta = params[idx]
                    zeta = params[idx + 1]
                    chi = params[idx + 2]
                    # Two ZZ couplings along the two edges and one across betas
                    if i_sp < len(self.alpha_wires) and a_sp < len(self.alpha_wires):
                        qml.PauliRot(theta=eta, pauli_word="ZZ", wires=[aw(i_sp), aw(a_sp)])
                    if j_sp < len(self.alpha_wires) and b_sp < len(self.alpha_wires):
                        qml.PauliRot(theta=zeta, pauli_word="ZZ", wires=[aw(j_sp), aw(b_sp)])
                    if i_sp < len(self.beta_wires) and b_sp < len(self.beta_wires):
                        qml.PauliRot(theta=chi, pauli_word="ZZ", wires=[bw(i_sp), bw(b_sp)])
                    idx += 3

            # Mixer singles (spin-adapted)
            for (i_sp, a_sp) in self._layout["mixer_singles"][l]:
                phi = params[idx]
                if i_sp < len(self.alpha_wires) and a_sp < len(self.alpha_wires):
                    qml.SingleExcitation(phi=phi, wires=[aw(i_sp), aw(a_sp)])
                if i_sp < len(self.beta_wires) and a_sp < len(self.beta_wires):
                    qml.SingleExcitation(phi=phi, wires=[bw(i_sp), bw(a_sp)])
                idx += 1

            # Pair-space Givens ladder (adjacent spatial orbitals)
            if self.include_pair_ladder and self.n_spatial >= 2:
                for s in range(self.n_spatial - 1):
                    omega = params[idx]
                    if (
                        s + 1 < len(self.alpha_wires)
                        and s < len(self.alpha_wires)
                        and s + 1 < len(self.beta_wires)
                        and s < len(self.beta_wires)
                    ):
                        qml.OrbitalRotation(phi=omega, wires=[aw(s), bw(s), aw(s + 1), bw(s + 1)])
                    idx += 1

            # Two passes of parameterized FermionicSWAPs along alpha and beta chains
            if self.include_pfswap and self.n_spatial >= 2:
                # Alpha chain
                for s in range(self.n_spatial - 1):
                    phi = params[idx]
                    if s + 1 < len(self.alpha_wires):
                        qml.FermionicSWAP(phi=phi, wires=[aw(s), aw(s + 1)])
                    idx += 1
                # Beta chain
                for s in range(self.n_spatial - 1):
                    phi = params[idx]
                    if s + 1 < len(self.beta_wires):
                        qml.FermionicSWAP(phi=phi, wires=[bw(s), bw(s + 1)])
                    idx += 1

        # End of ansatz (no measurements here)
