from typing import List, Tuple, Dict, Optional, cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class SBJ_S2_FUSE(BaseVQEAnsatz):
    """SBJ-S2-FUSE ansatz (Non‑Echo Dual‑Channel Fused Distance Entangler with Hybrid Parameterization).

    Per layer b:
        U_mix(Φ1) · [∏_{d∈D} ∏_{|p−q|=d} ( e^{-i θ_{pq}/2 Σσ (X_{pσ}X_{qσ}+Y_{pσ}Y_{qσ})} · e^{-i γ_{pq} n_p n_q} ) ] · U_mix(Φ2)

    Default choices for high accuracy and robustness:
      - n_layers=2, distances D = {1,2} (if available), spin-summed exchanges (α/β tied).
      - Mixers are spin-adapted number-preserving brickwork via qml.OrbitalRotation.
      - Jastrow e^{-i γ n_p n_q} applied per spatial pair by default (untied).
      - Hybrid θ parametrization: base per-distance θ_d plus optional low-rank θ_{pq}≈θ_d+Σ_r u_p^r v_q^r (enabled by default with R=1).

    Args:
        device: device wrapper
        hamiltonian: molecular Hamiltonian wrapper
        n_layers: number of blocks B (default 2)
        distances: list of integer separations d to include; if None, selects [1,2] when possible else [1]
        tie_gammas_by_distance: if True, share one γ_d per distance; else per-pair γ_{p,q} (default False for accuracy)
        use_low_rank: enable θ low-rank correction θ_{pq}=θ_d+Σ_r u_p^r v_q^r (default True)
        rank_R: low-rank order R when use_low_rank=True (default 1)
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        n_layers: int = 2,
        distances: Optional[List[int]] = None,
        tie_gammas_by_distance: bool = False,
        use_low_rank: bool = True,
        rank_R: int = 1,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # System sizes via allowed API
        self.n_qubits: int = int(self.hamiltonian.get_n_qubits())
        n_spin_orb: int = int(self.hamiltonian.get_spin_orbitals())
        n_mo: int = int(self.hamiltonian.get_molecular_orbitals())
        if 2 * n_mo != n_spin_orb or n_spin_orb != self.n_qubits:
            n_mo = self.n_qubits // 2
        self.n_spatial: int = int(n_mo)

        # Hyperparameters
        self.n_layers: int = max(1, int(n_layers))
        self.tie_gammas_by_distance: bool = bool(tie_gammas_by_distance)
        self.use_low_rank: bool = bool(use_low_rank)
        self.rank_R: int = max(1, int(rank_R)) if self.use_low_rank else 0

        # Default distances: [1,2] if possible else [1]
        if distances is None:
            if self.n_spatial >= 4:
                self.distances: List[int] = [1, 2]
            elif self.n_spatial >= 3:
                self.distances = [1, 2]
            elif self.n_spatial >= 2:
                self.distances = [1]
            else:
                self.distances = []
        else:
            # sanitize and cap
            ds = sorted({int(d) for d in distances if 1 <= int(d) <= max(0, self.n_spatial - 1)})
            self.distances = ds

        # Wire layout (interleaved spin ordering assumed)
        self.alpha_wires: List[int] = [2 * p for p in range(self.n_spatial) if 2 * p < self.n_qubits]
        self.beta_wires: List[int] = [2 * p + 1 for p in range(self.n_spatial) if 2 * p + 1 < self.n_qubits]

        # Brickwork mixer edges (spatial indices)
        self.mix_even_edges: List[Tuple[int, int]] = [(i, i + 1) for i in range(0, self.n_spatial - 1, 2)]
        self.mix_odd_edges: List[Tuple[int, int]] = [(i, i + 1) for i in range(1, self.n_spatial - 1, 2)]

        # Fused pairs grouped by distance and ordered deterministically
        self.pairs_by_distance: Dict[int, List[Tuple[int, int]]] = {
            d: [(p, p + d) for p in range(self.n_spatial - d)] for d in self.distances
        }
        self.all_pairs_ordered: List[Tuple[int, int]] = []
        for d in sorted(self.pairs_by_distance.keys()):
            self.all_pairs_ordered.extend(self.pairs_by_distance[d])

        # Parameter counting per layer
        mix1_count = len(self.mix_even_edges)  # Φ1 OrbitalRotation per even edge
        mix2_count = len(self.mix_odd_edges)   # Φ2 OrbitalRotation per odd edge

        theta_base_count = len(self.distances)  # θ_d per distance
        lr_u_count = self.n_spatial * self.rank_R if self.use_low_rank else 0
        lr_v_count = self.n_spatial * self.rank_R if self.use_low_rank else 0
        gamma_count = (len(self.distances) if self.tie_gammas_by_distance else len(self.all_pairs_ordered))

        self._counts_per_layer: Dict[str, int] = {
            "mix1": mix1_count,
            "theta_base": theta_base_count,
            "lowrank_u": lr_u_count,
            "lowrank_v": lr_v_count,
            "gamma": gamma_count,
            "mix2": mix2_count,
        }

        self.n_params_per_layer: int = sum(self._counts_per_layer.values())
        self.n_params: int = self.n_layers * self.n_params_per_layer

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Construct the SBJ-S2-FUSE circuit.

        Param layout per layer b (in this fixed order):
          [ mix1 | theta_base (per d) | lowrank_u (r then p) | lowrank_v (r then p) | gamma (per d or per pair) | mix2 ]
        """
        # Prepare HF reference state |HF> with spin balance
        n_e = int(self.hamiltonian.get_electrons())
        n_alpha = (n_e + 1) // 2
        n_beta = n_e // 2
        for i in range(min(n_alpha, len(self.alpha_wires))):
            qml.PauliX(wires=self.alpha_wires[i])
        for i in range(min(n_beta, len(self.beta_wires))):
            qml.PauliX(wires=self.beta_wires[i])

        idx = 0
        for _ in range(self.n_layers):
            # U_mix(Φ1): even brickwork, spin-adapted
            for (p, q) in self.mix_even_edges:
                if q < self.n_spatial:
                    angle = params[idx]
                    idx += 1
                    wires = [self.alpha_wires[p], self.beta_wires[p], self.alpha_wires[q], self.beta_wires[q]]
                    qml.OrbitalRotation(phi=angle, wires=wires)

            # Base θ per distance
            theta_base: Dict[int, float] = {}
            for d in self.distances:
                theta_base[d] = params[idx]
                idx += 1

            # Low-rank parameters (if enabled)
            if self.use_low_rank:
                # u[p, r] then v[p, r]
                u_vals = []  # length n_spatial * R
                v_vals = []
                for r in range(self.rank_R):
                    for p in range(self.n_spatial):
                        u_vals.append(params[idx])
                        idx += 1
                for r in range(self.rank_R):
                    for p in range(self.n_spatial):
                        v_vals.append(params[idx])
                        idx += 1
            else:
                u_vals = []
                v_vals = []

            # Gamma parameters
            if self.tie_gammas_by_distance:
                gamma_base: Dict[int, float] = {}
                for d in self.distances:
                    gamma_base[d] = params[idx]
                    idx += 1
            else:
                gamma_pairs: Dict[Tuple[int, int], float] = {}
                for d in self.distances:
                    for pair in self.pairs_by_distance.get(d, []):
                        gamma_pairs[pair] = params[idx]
                        idx += 1

            # Fused per-pair unit: exchange (α+β tied) then Jastrow n_p n_q
            for d in self.distances:
                for (p, q) in self.pairs_by_distance.get(d, []):
                    theta_pq = theta_base[d]
                    if self.use_low_rank and self.rank_R > 0:
                        # add Σ_r u[p,r] v[q,r]
                        for r in range(self.rank_R):
                            up = u_vals[r * self.n_spatial + p]
                            vq = v_vals[r * self.n_spatial + q]
                            theta_pq = theta_pq + up * vq

                    # Exchange on α and β (commuting IsingXX/YY realization)
                    if q < len(self.alpha_wires):
                        self._apply_exchange(self.alpha_wires[p], self.alpha_wires[q], theta_pq)
                    if q < len(self.beta_wires):
                        self._apply_exchange(self.beta_wires[p], self.beta_wires[q], theta_pq)

                    # Jastrow
                    gamma_pq = gamma_base[d] if self.tie_gammas_by_distance else gamma_pairs[(p, q)]
                    self._apply_spatial_jastrow(p, q, gamma_pq)

            # U_mix(Φ2): odd brickwork
            for (p, q) in self.mix_odd_edges:
                if q < self.n_spatial:
                    angle = params[idx]
                    idx += 1
                    wires = [self.alpha_wires[p], self.beta_wires[p], self.alpha_wires[q], self.beta_wires[q]]
                    qml.OrbitalRotation(phi=angle, wires=wires)

        return None

    # ---------------- helpers ----------------

    @staticmethod
    def _apply_exchange(wire_i: int, wire_j: int, theta: float) -> None:
        # Implements exp(-i theta/2 (XX + YY)) on two wires
        qml.IsingXX(phi=theta, wires=[wire_i, wire_j])
        qml.IsingYY(phi=theta, wires=[wire_i, wire_j])

    def _apply_spatial_jastrow(self, p: int, q: int, gamma: float) -> None:
        # Implements exp(-i gamma * n_p n_q) with n_p = n_{pα}+n_{pβ}
        pa = self.alpha_wires[p]
        pb = self.beta_wires[p]
        qa = self.alpha_wires[q]
        qb = self.beta_wires[q]
        # Single-qubit Z parts: exp(i gamma/2 Z) -> RZ(-gamma)
        qml.RZ(phi=-gamma, wires=pa)
        qml.RZ(phi=-gamma, wires=pb)
        qml.RZ(phi=-gamma, wires=qa)
        qml.RZ(phi=-gamma, wires=qb)
        # ZZ cross terms: exp(-i gamma/4 Z_i Z_j) -> IsingZZ(phi=gamma/2)
        phi_zz = 0.5 * gamma
        qml.IsingZZ(phi=phi_zz, wires=[pa, qa])
        qml.IsingZZ(phi=phi_zz, wires=[pb, qb])
        qml.IsingZZ(phi=phi_zz, wires=[pa, qb])
        qml.IsingZZ(phi=phi_zz, wires=[pb, qa])
