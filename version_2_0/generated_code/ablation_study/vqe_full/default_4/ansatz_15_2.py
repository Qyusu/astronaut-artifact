from typing import cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
from itertools import combinations
import numpy as np


class S2SigmaPiUG1J_MDSeed_RankkUG2_VSym_Homotopy(BaseVQEAnsatz):
    """S2-σπ-UG1-J + MD-Seed + Rank-k σ↔π UG2 (noise-aware) + V_sym(d) w/ cheap BCH proxies, homotopy.

    Structure (number-independent):
      HF → MD singlet seed → UG1 (spin-tied Givens) → spin-summed ZZ Jastrow → rank-k σ↔π UG2 matchings
      → V_sym(d) symmetric (short/long distance bins) → optional minimal sectorized nearest-neighbour layer.

    All generators are real-angle, particle-number and spin-symmetric by construction.
    Defaults aim for strong performance on typical CAS sizes with modest parameter counts.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        spin_order: str = "interleaved",  # "alpha_beta" or "interleaved"
        enable_jastrow: bool = True,
        enable_rankk: bool = True,
        k_rank: int | None = None,  # auto from CAS size if None
        homotopy_scale: float = 1.0,  # multiplicative scale for UG2 micro-layers (λ in homotopy)
        enable_vsym: bool = True,
        lr_pairs_per_bin: int | None = None,  # low-rank pairs per bin for V_sym; None -> min(3, n_spatial-1)
        enable_sector_layer: bool = True,
        n_sector_layers: int = 1,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # Sizes via allowed API
        self.n_qubits: int = int(self.hamiltonian.get_n_qubits())
        n_spin_act = self.hamiltonian.get_active_spin_orbitals()
        if not isinstance(n_spin_act, int) or n_spin_act <= 0:
            n_spin_act = self.hamiltonian.get_spin_orbitals()
        if not isinstance(n_spin_act, int) or n_spin_act <= 0:
            n_spin_act = self.n_qubits
        if n_spin_act != self.n_qubits:
            n_spin_act = self.n_qubits
        self.n_spatial: int = max(1, n_spin_act // 2)

        n_e_act = self.hamiltonian.get_active_electrons()
        if not isinstance(n_e_act, int) or n_e_act < 0:
            n_e_act = self.hamiltonian.get_electrons()
        if not isinstance(n_e_act, int) or n_e_act < 0:
            n_e_act = 0
        self.n_electrons: int = int(min(self.n_qubits, n_e_act))
        self.n_occ_spatial: int = int(min(self.n_spatial, max(0, self.n_electrons // 2)))

        # Hyperparameters
        self.spin_order: str = spin_order if spin_order in ("alpha_beta", "interleaved") else "interleaved"
        self.enable_jastrow: bool = bool(enable_jastrow)
        self.enable_rankk: bool = bool(enable_rankk)
        self.homotopy_scale: float = float(max(0.0, homotopy_scale))
        self.enable_vsym: bool = bool(enable_vsym)
        self.enable_sector_layer: bool = bool(enable_sector_layer and self.n_spatial >= 2 and n_sector_layers > 0)
        self.n_sector_layers: int = int(max(0, n_sector_layers))

        # Pairs and bins
        self._pairs_all = self._build_all_pairs()
        self._pairs_short, self._pairs_long = self._bin_pairs_by_distance(self._pairs_all)

        # MD seed pairs: frontier occupied i with frontier virtual a (balanced corridor)
        self._seed_pairs = self._build_md_seed_pairs(self.n_occ_spatial, self.n_spatial)

        # σ↔π UG2 candidate pairs: all occupied→virtual pairs, prioritized by frontier proximity
        self._sigma_pi_pairs = self._build_sigma_pi_pairs(self.n_occ_spatial, self.n_spatial)

        # Rank-k selection and disjoint matchings per layer (cheap BCH proxy via matchings)
        max_k_auto = max(1, min(4, int(np.floor(np.log2(max(2, self.n_spatial)))) + 1))
        if k_rank is None:
            # conservative but effective default
            k_rank = min(2, max_k_auto)
        self.k_rank: int = int(max(0, min(6, k_rank)))
        self._ug2_layers = self._build_rankk_matchings(self._sigma_pi_pairs, self.k_rank)

        # V_sym low-rank pair subsets per bin
        if lr_pairs_per_bin is None:
            lr_default = max(0, min(3, self.n_spatial - 1))
        else:
            lr_default = max(0, int(lr_pairs_per_bin))
        self._lr_pairs_short = self._pairs_short[: min(lr_default, len(self._pairs_short))]
        self._lr_pairs_long = self._pairs_long[: min(lr_default, len(self._pairs_long))]

        # Sectorized minimal layer (even/odd nearest neighbours)
        self._sector_even_pairs = [(2 * k, 2 * k + 1) for k in range(self.n_spatial // 2) if 2 * k + 1 < self.n_spatial]
        self._sector_odd_pairs = [(2 * k + 1, 2 * k + 2) for k in range((self.n_spatial - 1) // 2) if 2 * k + 2 < self.n_spatial]

        # Parameter counting
        n_seed = len(self._seed_pairs)
        seed_params = 2 * n_seed  # theta_e and phi_e per MD pair

        ug1_params = len(self._pairs_all)  # one angle per spatial pair (spin-tied)

        jastrow_params = 0
        if self.enable_jastrow and self.n_spatial >= 2:
            if len(self._pairs_short) > 0:
                jastrow_params += 1
            if len(self._pairs_long) > 0:
                jastrow_params += 1

        ug2_params = 0
        if self.enable_rankk and self.k_rank > 0:
            for layer_pairs in self._ug2_layers:
                ug2_params += len(layer_pairs)  # one angle per disjoint σ↔π pair

        vsym_params = 0
        if self.enable_vsym and self.n_spatial >= 2:
            if len(self._lr_pairs_short) > 0:
                vsym_params += 2  # kappa_short, lambda_short
            if len(self._lr_pairs_long) > 0:
                vsym_params += 2  # kappa_long, lambda_long

        sector_params = 0
        if self.enable_sector_layer and self.n_spatial >= 2 and self.n_sector_layers > 0:
            sector_params = 2 * self.n_sector_layers  # even angle and odd angle per sector layer

        self.n_params = seed_params + ug1_params + jastrow_params + ug2_params + vsym_params + sector_params

    # ------------------------ helper utilities ------------------------
    def _alpha_wire(self, p: int) -> int:
        if self.spin_order == "alpha_beta":
            return p
        return 2 * p

    def _beta_wire(self, p: int) -> int:
        if self.spin_order == "alpha_beta":
            return p + self.n_spatial
        return 2 * p + 1

    def _build_all_pairs(self):
        if self.n_spatial < 2:
            return []
        return [(p, q) for p, q in combinations(range(self.n_spatial), 2)]

    def _bin_pairs_by_distance(self, pairs):
        short, longd = [], []
        for (p, q) in pairs:
            if abs(p - q) == 1:
                short.append((p, q))
            else:
                longd.append((p, q))
        return short, longd

    def _build_md_seed_pairs(self, n_occ: int, n_spa: int):
        n_virt = max(0, n_spa - n_occ)
        n_pairs = min(n_occ, n_virt)
        pairs = []
        for k in range(n_pairs):
            i = n_occ - 1 - k  # from HOMO downward
            a = n_occ + k      # from LUMO upward
            if 0 <= i < n_spa and 0 <= a < n_spa and i < a:
                pairs.append((i, a))
        pairs.reverse()  # apply lower-gap first by default
        return pairs

    def _build_sigma_pi_pairs(self, n_occ: int, n_spa: int):
        # Prioritize frontier by distance-to-frontier score
        pairs = []
        for i in range(n_occ):
            for a in range(n_occ, n_spa):
                score = abs(i - (n_occ - 1)) + abs(a - n_occ)
                pairs.append(((i, a), score))
        pairs.sort(key=lambda x: x[1])
        return [p for (p, _) in pairs]

    def _build_rankk_matchings(self, pairs, k: int):
        layers = []
        pool = list(pairs)
        used_global = set()  # remove globally to keep parameter count modest
        for _ in range(max(0, k)):
            used_this = set()
            layer = []
            for (i, a) in list(pool):
                if (i in used_this) or (a in used_this) or (i in used_global) or (a in used_global):
                    continue
                layer.append((i, a))
                used_this.add(i)
                used_this.add(a)
                used_global.add(i)
                used_global.add(a)
            if len(layer) == 0:
                break
            layers.append(layer)
        return layers

    def _apply_spin_summed_single(self, angle: qml.numpy.ndarray | float, p: int, q: int) -> None:
        wa = self._alpha_wire(p)
        wb = self._alpha_wire(q)
        qml.SingleExcitation(phi=angle, wires=[wa, wb])
        wa = self._beta_wire(p)
        wb = self._beta_wire(q)
        qml.SingleExcitation(phi=angle, wires=[wa, wb])

    def _apply_same_spin_zz(self, phi: qml.numpy.ndarray | float, p: int, q: int) -> None:
        wa = self._alpha_wire(p)
        wb = self._alpha_wire(q)
        qml.IsingZZ(phi=phi, wires=[wa, wb])
        wa = self._beta_wire(p)
        wb = self._beta_wire(q)
        qml.IsingZZ(phi=phi, wires=[wa, wb])

    def _apply_intra_orbital_zz(self, phi: qml.numpy.ndarray | float, p: int) -> None:
        wa = self._alpha_wire(p)
        wb = self._beta_wire(p)
        qml.IsingZZ(phi=phi, wires=[wa, wb])

    def _prepare_hf(self) -> None:
        # Closed-shell HF default, with interleaved mapping preferred for locality
        bits = np.zeros((self.n_qubits,), dtype=int)
        n_fill = self.n_occ_spatial
        if self.spin_order == "alpha_beta":
            for s in range(n_fill):
                bits[s] = 1
                idx = self.n_spatial + s
                if idx < self.n_qubits:
                    bits[idx] = 1
            if self.n_electrons - 2 * n_fill == 1 and 2 * n_fill < self.n_qubits:
                bits[2 * n_fill] = 1
        else:
            for s in range(n_fill):
                a = 2 * s
                b = 2 * s + 1
                if a < self.n_qubits:
                    bits[a] = 1
                if b < self.n_qubits:
                    bits[b] = 1
            if self.n_electrons - 2 * n_fill == 1:
                idx = 2 * n_fill
                if idx < self.n_qubits:
                    bits[idx] = 1
        qml.BasisState(state=bits, wires=range(self.n_qubits))

    # ------------------------ circuit ------------------------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Build the ansatz circuit using provided parameters.

        Args:
            params (qml.numpy.ndarray): flat parameter vector of length self.n_params.
        """
        # 0) HF state
        self._prepare_hf()

        pidx = 0

        # 1) MD singlet seed: spin-summed singles + intra-orbital ZZ on both sites
        for (i, a) in self._seed_pairs:
            theta_e = params[pidx]
            pidx += 1
            self._apply_spin_summed_single(angle=theta_e, p=i, q=a)
            phi_e = params[pidx]
            pidx += 1
            self._apply_intra_orbital_zz(phi=phi_e, p=i)
            self._apply_intra_orbital_zz(phi=phi_e, p=a)

        # 2) UG1: full spin-tied Givens mesh over all spatial pairs
        for (p, q) in self._pairs_all:
            ang = params[pidx]
            pidx += 1
            self._apply_spin_summed_single(angle=ang, p=p, q=q)

        # 3) Spin-summed ZZ Jastrow in distance bins
        if self.enable_jastrow and self.n_spatial >= 2:
            if len(self._pairs_short) > 0:
                lam_s = params[pidx]
                pidx += 1
                for (p, q) in self._pairs_short:
                    self._apply_same_spin_zz(phi=lam_s, p=p, q=q)
            if len(self._pairs_long) > 0:
                lam_l = params[pidx]
                pidx += 1
                for (p, q) in self._pairs_long:
                    self._apply_same_spin_zz(phi=lam_l, p=p, q=q)

        # 4) Rank-k σ↔π UG2 micro-layers (disjoint matchings, noise-aware via homotopy_scale)
        if self.enable_rankk and len(self._ug2_layers) > 0:
            for layer_pairs in self._ug2_layers:
                for (i, a) in layer_pairs:
                    vartheta = params[pidx]
                    pidx += 1
                    self._apply_spin_summed_single(angle=self.homotopy_scale * vartheta, p=i, q=a)

        # 5) V_sym(d): symmetric Strang split per bin on low-rank subsets
        if self.enable_vsym and self.n_spatial >= 2:
            if len(self._lr_pairs_short) > 0:
                kappa_s = params[pidx]
                pidx += 1
                lambda_s = params[pidx]
                pidx += 1
                halfA = 0.25 * kappa_s
                for (p, q) in self._lr_pairs_short:
                    self._apply_spin_summed_single(angle=halfA, p=p, q=q)
                for (p, q) in self._pairs_short:
                    self._apply_same_spin_zz(phi=lambda_s, p=p, q=q)
                for (p, q) in self._lr_pairs_short:
                    self._apply_spin_summed_single(angle=halfA, p=p, q=q)
            if len(self._lr_pairs_long) > 0:
                kappa_l = params[pidx]
                pidx += 1
                lambda_l = params[pidx]
                pidx += 1
                halfA = 0.25 * kappa_l
                for (p, q) in self._lr_pairs_long:
                    self._apply_spin_summed_single(angle=halfA, p=p, q=q)
                for (p, q) in self._pairs_long:
                    self._apply_same_spin_zz(phi=lambda_l, p=p, q=q)
                for (p, q) in self._lr_pairs_long:
                    self._apply_spin_summed_single(angle=halfA, p=p, q=q)

        # 6) Optional minimal sectorized nearest-neighbour layer(s)
        if self.enable_sector_layer and self.n_spatial >= 2 and self.n_sector_layers > 0:
            for _ in range(self.n_sector_layers):
                if len(self._sector_even_pairs) > 0:
                    th_even = params[pidx]
                    pidx += 1
                    for (p, q) in self._sector_even_pairs:
                        self._apply_spin_summed_single(angle=th_even, p=p, q=q)
                if len(self._sector_odd_pairs) > 0:
                    th_odd = params[pidx]
                    pidx += 1
                    for (p, q) in self._sector_odd_pairs:
                        self._apply_spin_summed_single(angle=th_odd, p=p, q=q)

        return
