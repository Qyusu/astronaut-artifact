from typing import cast, Dict, List, Tuple, Optional

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class SAGE2MR2Ansatz(BaseVQEAnsatz):
    """SAGE-2M-R2: Spin-adapted Givens backbone with intra-space matchings,
    sparse mixer, and echoed micro-Jastrow core (circuit-level implementation).

    Layer order per formula:
      [ RZ phases ] -> U_occ(gamma_occ) -> U_backbone (alternating primary/secondary)
      -> exp(-i (zeta/2) J) -> U_mix(gamma_mix) -> exp(-i (zeta/2) J) -> U_vir(gamma_vir)

    Spin adaptation is enforced by applying identical fermionic single-excitation
    rotations on alpha and beta channels for each spatial pair.

    Args:
        device: Execution device
        hamiltonian: MolecularHamiltonian (only get_* methods are used)
        n_layers: number of layers L (default 4 for higher accuracy)
        k_primary: primary backbone partners per occupied orbital (default 2)
        k_secondary: secondary backbone partners per occupied orbital (default 1)
        mixer_sparsity: number of mixer edges per occupied orbital (default 2)
        n_energy_bins: share backbone angles across this many occupied-energy bins
            (default None -> max(1, round(n_occ/4)))
        spin_ordering: 'interleaved' or 'alpha_beta_block' wire layout (default 'interleaved')
        use_ring_matchings: if True, use ring-alternating intra-space matchings; else linear (default True)
        mixer_weight_mode: 'mp2_like' (1/(1+|p-q|)) or 'uniform' (default 'mp2_like')
        j_pair_mode: 'max_contrast' or 'max_c' (here both fallback to local ring due to lack of integrals) (default 'max_contrast')
        gamma_max: clamp for XY-family angles (default 0.5)
        zeta_max: clamp for Jastrow angle (default 0.25)
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        n_layers: int = 4,
        k_primary: int = 2,
        k_secondary: int = 1,
        mixer_sparsity: int = 2,
        n_energy_bins: Optional[int] = None,
        spin_ordering: str = "interleaved",
        use_ring_matchings: bool = True,
        mixer_weight_mode: str = "mp2_like",
        j_pair_mode: str = "max_contrast",
        gamma_max: float = 0.5,
        zeta_max: float = 0.25,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # System sizes via allowed getters
        self.n_qubits: int = int(self.hamiltonian.get_n_qubits())
        # Ensure internal spin-orbital count matches device/hamiltonian qubit count
        # to avoid addressing wires not present on the device.
        self.n_spin_orbitals: int = int(self.n_qubits)
        self.n_electrons: int = int(self.hamiltonian.get_electrons())

        # Spatial orbitals and occupations (closed-shell assumption)
        self.N_sp: int = max(0, self.n_spin_orbitals // 2)
        self.n_occ_spatial: int = max(0, min(self.N_sp, self.n_electrons // 2))
        self.n_virt_spatial: int = max(0, self.N_sp - self.n_occ_spatial)

        # Hyperparameters with safe defaults
        self.n_layers: int = int(max(1, n_layers))
        self.k_primary: int = int(max(0, k_primary))
        self.k_secondary: int = int(max(0, k_secondary))
        self.mixer_sparsity: int = int(max(0, mixer_sparsity))
        self.spin_ordering: str = spin_ordering
        self.use_ring_matchings: bool = bool(use_ring_matchings)
        self.mixer_weight_mode: str = mixer_weight_mode
        self.j_pair_mode: str = j_pair_mode
        self.gamma_max: float = float(max(0.0, gamma_max))
        self.zeta_max: float = float(max(0.0, zeta_max))

        # Spatial index sets
        self.occ_orbs: List[int] = list(range(self.n_occ_spatial))
        self.virt_orbs: List[int] = list(range(self.n_occ_spatial, self.N_sp))

        # Energy bins for occupied orbitals (shared angles)
        if n_energy_bins is None:
            B_guess = max(1, round(self.n_occ_spatial / 4))
            self.n_bins: int = int(B_guess)
        else:
            self.n_bins = int(max(1, n_energy_bins))
        self.bin_of_occ: Dict[int, int] = self._build_bins(self.n_occ_spatial, self.n_bins)

        # Intra-space alternating matchings (two phases)
        self.occ_match_0: List[Tuple[int, int]] = self._build_matching_edges(self.n_occ_spatial, base_offset=0, phase=0)
        self.occ_match_1: List[Tuple[int, int]] = self._build_matching_edges(self.n_occ_spatial, base_offset=0, phase=1)
        self.vir_match_0: List[Tuple[int, int]] = (
            self._build_matching_edges(self.n_virt_spatial, base_offset=self.n_occ_spatial, phase=0)
            if self.n_virt_spatial > 0 else []
        )
        self.vir_match_1: List[Tuple[int, int]] = (
            self._build_matching_edges(self.n_virt_spatial, base_offset=self.n_occ_spatial, phase=1)
            if self.n_virt_spatial > 0 else []
        )

        # Backbone targets (primary/secondary alternating by layer)
        self.primary_targets: Dict[int, List[int]] = self._build_backbone_targets(offset=0, k=self.k_primary)
        self.secondary_targets: Dict[int, List[int]] = self._build_backbone_targets(offset=1, k=self.k_secondary)

        # Mixer edges E_ov and normalized weights per occupied
        self.E_ov: List[Tuple[int, int]] = self._build_mixer_edges(self.mixer_sparsity)
        self.mix_weights: Dict[Tuple[int, int], float] = self._build_mixer_weights(self.E_ov, mode=self.mixer_weight_mode)

        # Jastrow pairs T (echoed around the mixer); default to local ring for stability
        self.T_pairs: List[Tuple[int, int]] = self._build_ring_edges(self.N_sp)

        # Parameter count per layer
        per_layer = (
            self.n_qubits                 # RZ phases
            + 1                            # gamma_occ
            + self.n_bins * self.k_primary # primary backbone shared angles
            + self.n_bins * self.k_secondary # secondary backbone shared angles
            + 1                            # zeta (echoed)
            + 1                            # gamma_mix
            + 1                            # gamma_vir
        )
        self.n_params = self.n_layers * per_layer

    # -------------------- helper builders --------------------
    def _build_bins(self, n_occ: int, n_bins: int) -> Dict[int, int]:
        bin_of: Dict[int, int] = {}
        if n_occ <= 0:
            return bin_of
        for p in range(n_occ):
            # deterministic uniform assignment by index as proxy for energy ordering
            b = min(n_bins - 1, (p * n_bins) // n_occ)
            bin_of[p] = int(b)
        return bin_of

    def _build_ring_edges(self, n_nodes: int, base_offset: int = 0) -> List[Tuple[int, int]]:
        edges: List[Tuple[int, int]] = []
        if n_nodes <= 1:
            return edges
        for i in range(n_nodes):
            p = base_offset + i
            q = base_offset + ((i + 1) % n_nodes)
            if p != q:
                edges.append((min(p, q), max(p, q)))
        # unique
        return list(dict.fromkeys(edges))

    def _build_matching_edges(self, n_nodes: int, base_offset: int, phase: int) -> List[Tuple[int, int]]:
        edges: List[Tuple[int, int]] = []
        if n_nodes <= 1:
            return edges
        if self.use_ring_matchings:
            start = phase % 2
            idxs = list(range(n_nodes))
            used = [False] * n_nodes
            for i in range(start, n_nodes - 1, 2):
                a, b = i, (i + 1) % n_nodes
                used[a] = used[b] = True
                pa = base_offset + a
                pb = base_offset + b
                edges.append((min(pa, pb), max(pa, pb)))
            # if odd node count, pair the leftover with its next (ring)
            if n_nodes % 2 == 1:
                leftover = None
                for i in range(n_nodes):
                    if not used[i]:
                        leftover = i
                        break
                if leftover is not None:
                    b = (leftover + 1) % n_nodes
                    pa = base_offset + leftover
                    pb = base_offset + b
                    edges.append((min(pa, pb), max(pa, pb)))
        else:
            # linear alternating matching
            start = phase % 2
            for i in range(start, n_nodes - 1, 2):
                pa = base_offset + i
                pb = base_offset + i + 1
                edges.append((min(pa, pb), max(pa, pb)))
        return list(dict.fromkeys(edges))

    def _build_backbone_targets(self, offset: int, k: int) -> Dict[int, List[int]]:
        targets: Dict[int, List[int]] = {}
        if self.n_virt_spatial <= 0 or k <= 0:
            return {p: [] for p in self.occ_orbs}
        for p in self.occ_orbs:
            lst: List[int] = []
            for i in range(k):
                q = self.n_occ_spatial + ((p + offset + i) % self.n_virt_spatial)
                lst.append(q)
            targets[p] = lst
        return targets

    def _build_mixer_edges(self, s: int) -> List[Tuple[int, int]]:
        edges: List[Tuple[int, int]] = []
        if self.n_virt_spatial <= 0 or s <= 0:
            return edges
        for p in self.occ_orbs:
            for j in range(s):
                q = self.n_occ_spatial + ((p + j) % self.n_virt_spatial)
                e = (min(p, q), max(p, q))
                edges.append(e)
        # unique
        return list(dict.fromkeys(edges))

    def _build_mixer_weights(self, edges: List[Tuple[int, int]], mode: str) -> Dict[Tuple[int, int], float]:
        # per-occupied normalization: sum_q w_{p|q} = 1
        per_p: Dict[int, List[Tuple[int, int]]] = {p: [] for p in self.occ_orbs}
        for (p, q) in edges:
            per_p[p].append((p, q))
        weights: Dict[Tuple[int, int], float] = {}
        for p in self.occ_orbs:
            e_list = per_p.get(p, [])
            if not e_list:
                continue
            if mode == "mp2_like":
                raw = []
                for ((_, q)) in e_list:
                    # proxy for MP2-like chemistry weight: closer spatial indices -> larger weight
                    s_val = 1.0 / (1.0 + abs(p - (q - self.n_occ_spatial)))
                    raw.append(s_val)
            else:
                raw = [1.0 for _ in e_list]
            total = sum(raw) if sum(raw) > 0 else 1.0
            for r, (pp, qq) in zip(raw, e_list):
                weights[(pp, qq)] = r / total
        return weights

    # -------------------- state prep & primitives --------------------
    def _wire_index(self, p: int, spin: str) -> int:
        if self.spin_ordering == "interleaved":
            return 2 * p + (0 if spin == "alpha" else 1)
        # alpha-beta block ordering
        return (0 if spin == "alpha" else self.N_sp) + p

    def _jw_path(self, i: int, j: int) -> List[int]:
        if i <= j:
            return list(range(i, j + 1))
        return list(range(j, i + 1))

    def _spin_adapted_excitation(self, theta, p: int, q: int) -> None:
        # alpha
        ia = self._wire_index(p, "alpha")
        ja = self._wire_index(q, "alpha")
        pa = self._jw_path(ia, ja)
        if len(pa) >= 2:
            qml.FermionicSingleExcitation(weight=theta, wires=pa)
        # beta
        ib = self._wire_index(p, "beta")
        jb = self._wire_index(q, "beta")
        pb = self._jw_path(ib, jb)
        if len(pb) >= 2:
            qml.FermionicSingleExcitation(weight=theta, wires=pb)

    def _apply_density_coupling(self, zeta, p: int, q: int) -> None:
        # Implements exp(-i zeta * (Zpα+Zpβ)(Zqα+Zqβ)/4) via four ZZ terms
        ia = self._wire_index(p, "alpha")
        ib = self._wire_index(p, "beta")
        ja = self._wire_index(q, "alpha")
        jb = self._wire_index(q, "beta")
        # qml.IsingZZ(phi) implements exp(i phi/2 Z⊗Z); choose phi to match -i*zeta/4
        phi = - zeta / 2.0
        qml.IsingZZ(phi=phi, wires=[ia, ja])
        qml.IsingZZ(phi=phi, wires=[ia, jb])
        qml.IsingZZ(phi=phi, wires=[ib, ja])
        qml.IsingZZ(phi=phi, wires=[ib, jb])

    def _prepare_hf(self) -> None:
        bits = [0] * self.n_qubits
        for p in range(self.n_occ_spatial):
            bits[self._wire_index(p, "alpha")] = 1
            bits[self._wire_index(p, "beta")] = 1
        # Pass a plain Python list to avoid numpy array wrapping warnings
        qml.BasisState(state=bits, wires=range(self.n_qubits))

    # -------------------- circuit --------------------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """SAGE-2M-R2 ansatz circuit.

        Args:
            params (qml.numpy.ndarray): shape (n_params,)
        """
        self._prepare_hf()

        idx = 0
        for layer in range(self.n_layers):
            # 1) Per-qubit phases
            phis = params[idx : idx + self.n_qubits]
            idx += self.n_qubits
            for w in range(self.n_qubits):
                qml.RZ(phi=phis[w], wires=w)

            # 2) U_occ on alternating matching
            gamma_occ = qml.numpy.clip(params[idx], -self.gamma_max, self.gamma_max)
            idx += 1
            occ_edges = self.occ_match_0 if (layer % 2 == 0) else self.occ_match_1
            for (p, q) in occ_edges:
                self._spin_adapted_excitation(theta=gamma_occ, p=p, q=q)

            # 3) Backbone (alternating primary/secondary) with bin-shared angles
            # Primary set
            thetas_primary = params[idx : idx + self.n_bins * max(0, self.k_primary)]
            idx += self.n_bins * max(0, self.k_primary)
            # Secondary set
            thetas_secondary = params[idx : idx + self.n_bins * max(0, self.k_secondary)]
            idx += self.n_bins * max(0, self.k_secondary)

            if layer % 2 == 0 and self.k_primary > 0:
                # use primary
                for p in self.occ_orbs:
                    b = self.bin_of_occ.get(p, 0)
                    for i in range(self.k_primary):
                        theta_pi = thetas_primary[b * self.k_primary + i]
                        targets = self.primary_targets.get(p, [])
                        if i < len(targets):
                            self._spin_adapted_excitation(theta=theta_pi, p=p, q=targets[i])
            elif layer % 2 == 1 and self.k_secondary > 0:
                # use secondary
                for p in self.occ_orbs:
                    b = self.bin_of_occ.get(p, 0)
                    for i in range(self.k_secondary):
                        theta_si = thetas_secondary[b * self.k_secondary + i]
                        targets = self.secondary_targets.get(p, [])
                        if i < len(targets):
                            self._spin_adapted_excitation(theta=theta_si, p=p, q=targets[i])

            # 4) Echoed micro-Jastrow around mixer
            zeta = qml.numpy.clip(params[idx], -self.zeta_max, self.zeta_max)
            idx += 1
            zeta_half = 0.5 * zeta
            for (p, q) in self.T_pairs:
                self._apply_density_coupling(zeta=zeta_half, p=p, q=q)

            # 5) Sparse mixer over E_ov with normalized weights
            gamma_mix = qml.numpy.clip(params[idx], -self.gamma_max, self.gamma_max)
            idx += 1
            for (p, q) in self.E_ov:
                w_pq = self.mix_weights.get((p, q), 0.0)
                if w_pq != 0.0:
                    self._spin_adapted_excitation(theta=gamma_mix * w_pq, p=p, q=q)

            # 6) Echo part two
            for (p, q) in self.T_pairs:
                self._apply_density_coupling(zeta=zeta_half, p=p, q=q)

            # 7) U_vir on alternating matching
            gamma_vir = qml.numpy.clip(params[idx], -self.gamma_max, self.gamma_max)
            idx += 1
            vir_edges = self.vir_match_0 if (layer % 2 == 0) else self.vir_match_1
            for (p, q) in vir_edges:
                self._spin_adapted_excitation(theta=gamma_vir, p=p, q=q)

        # no measurements here; VQE wrapper will attach observables
