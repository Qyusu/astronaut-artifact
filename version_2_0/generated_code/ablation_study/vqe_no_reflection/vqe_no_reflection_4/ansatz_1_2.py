from typing import List, Tuple, Dict, cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class S2PairedCASHVADoubleEcho(BaseVQEAnsatz):
    """Spin-adapted paired CAS HVA with double-echo layers and downfolded bridges.

    Assumptions:
    - Interleaved spin-wire ordering: for spatial orbital P, wires are (2*P=alpha, 2*P+1=beta).
    - RHF reference prepared by occupying the lowest N_electrons spin orbitals.

    Defaults target stable high-accuracy performance while remaining device-agnostic.

    Args:
        device: backend device
        hamiltonian: molecular Hamiltonian (restricted interface)
        mmax: max number of active spin orbitals (2*|Csp|). Default 16
        tau_occ: selection threshold placeholder (kept for API completeness). Default 0.05
        L: number of layers (A/B alternation). If None, set to 4 if |Csp|>=6 else 2. Enforced even.
        Kref: number of geminal seed pairs. If None, set to min(4, n_occ_in_cas, n_virt_in_cas).
        kJCAS: Jastrow neighbor range in CAS (separations 1..kJCAS). Default 3
        Bbr: number of bridge bins. Default 2
        kJenv: max environment neighbors per CAS node for bridges. Default 0 (off by default)
        use_gamma: include per-orbital Z phases per layer. Default True
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        mmax: int = 16,
        tau_occ: float = 0.05,
        L: int | None = None,
        Kref: int | None = None,
        kJCAS: int = 3,
        Bbr: int = 2,
        kJenv: int = 0,
        use_gamma: bool = True,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # System sizes
        self.n_qubits: int = self.hamiltonian.get_n_qubits()
        n_spin_orb: int = self.hamiltonian.get_spin_orbitals()
        n_spatial: int = n_spin_orb // 2
        n_elec: int = self.hamiltonian.get_electrons()

        # RHF occupation count (closed shell assumption)
        n_alpha_occ = max(0, n_elec // 2)

        # CAS selection centered around HOMO-LUMO, capped by mmax
        cas_spatial_cap = max(2, min(mmax // 2, n_spatial))
        occ_take = min(n_alpha_occ, cas_spatial_cap // 2)
        virt_take = min(n_spatial - n_alpha_occ, cas_spatial_cap - occ_take)
        while (occ_take + virt_take) < cas_spatial_cap:
            if occ_take < n_alpha_occ:
                occ_take += 1
            elif virt_take < (n_spatial - n_alpha_occ):
                virt_take += 1
            else:
                break
        occ_indices = list(range(max(0, n_alpha_occ - occ_take), n_alpha_occ))
        virt_indices = list(range(n_alpha_occ, min(n_spatial, n_alpha_occ + virt_take)))
        self.cas_spatial: List[int] = occ_indices + virt_indices
        self.env_spatial: List[int] = [p for p in range(n_spatial) if p not in self.cas_spatial]

        # Enforce valid wire mapping
        self._spatial_to_spin_wires: Dict[int, Tuple[int, int]] = {}
        for P in range(n_spatial):
            up = 2 * P
            dn = 2 * P + 1
            if up < self.n_qubits and dn < self.n_qubits:
                self._spatial_to_spin_wires[P] = (up, dn)
        self.cas_spatial = [P for P in self.cas_spatial if P in self._spatial_to_spin_wires]
        self.env_spatial = [P for P in self.env_spatial if P in self._spatial_to_spin_wires]

        # Layer count (even for A/B alternation)
        if L is None:
            L_auto = 4 if len(self.cas_spatial) >= 6 else 2
            self.L: int = max(2, 2 * (L_auto // 2))
        else:
            self.L = max(2, 2 * (int(L) // 2))

        # Seed pair count
        max_pairs_seed = min(len(occ_indices), len(virt_indices))
        if Kref is None:
            self.Kref: int = max(0, min(4, max_pairs_seed))
        else:
            self.Kref = max(0, min(int(Kref), max_pairs_seed))

        # Jastrow neighbor range in CAS
        self.kJCAS: int = max(1, int(kJCAS)) if len(self.cas_spatial) >= 2 else 1

        # Bridges
        self.Bbr_req: int = max(1, int(Bbr))
        self.kJenv: int = max(0, int(kJenv))

        self.use_gamma: bool = bool(use_gamma)

        # Geminal seed pairs (pair top occupied with top virtual by proximity)
        self.seed_pairs: List[Tuple[int, int]] = []
        for t in range(self.Kref):
            if t < len(occ_indices) and t < len(virt_indices):
                i_occ = occ_indices[::-1][t]
                a_virt = virt_indices[t]
                if i_occ in self._spatial_to_spin_wires and a_virt in self._spatial_to_spin_wires:
                    self.seed_pairs.append((i_occ, a_virt))

        # Per-layer CAS matchings (nearest-neighbor disjoint pairs with offset alternation)
        self.layer_matchings: List[List[Tuple[int, int]]] = []
        for ell in range(self.L):
            pairs: List[Tuple[int, int]] = []
            offset = ell % 2  # alternate (0,1),(2,3),... and (1,2),(3,4),...
            for k in range(offset, len(self.cas_spatial) - 1, 2):
                P = self.cas_spatial[k]
                Q = self.cas_spatial[k + 1]
                pairs.append((P, Q))
            self.layer_matchings.append(pairs)

        # CAS Jastrow edges (separations d=1..kJCAS)
        self.cas_jastrow_edges: List[Tuple[int, int]] = []
        for d in range(1, min(self.kJCAS, max(1, len(self.cas_spatial) - 1)) + 1):
            for k in range(0, len(self.cas_spatial) - d):
                P = self.cas_spatial[k]
                Q = self.cas_spatial[k + d]
                self.cas_jastrow_edges.append((P, Q))

        # CAS–environment bridge edges (kJenv nearest env per CAS node)
        bridge_edges_all: List[Tuple[int, int]] = []
        if self.kJenv > 0 and len(self.env_spatial) > 0:
            for P in self.cas_spatial:
                env_sorted = sorted(self.env_spatial, key=lambda e: abs(e - P))
                for Q in env_sorted[: self.kJenv]:
                    bridge_edges_all.append((P, Q))

        # Bridge bins (round-robin across requested bins)
        bins: List[List[Tuple[int, int]]] = [[] for _ in range(max(1, self.Bbr_req))]
        for idx_edge, (P, Q) in enumerate(bridge_edges_all):
            bins[idx_edge % len(bins)].append((P, Q))
        self.bridge_bins: List[List[Tuple[int, int]]] = [b for b in bins if len(b) > 0]
        self.Bbr_eff: int = len(self.bridge_bins)

        # Parameter indexing
        self._idx_seed_theta: List[int] = []
        self._idx_seed_phi: List[int] = []
        self._idx_layer_theta: List[List[int]] = []
        # lambda shared across each (A,B) pair of layers
        self._idx_pair_lambda: List[List[int]] = []  # per layer-pair
        self._layer_to_pair: List[int] = []
        self._idx_layer_gamma: List[List[int]] = []
        self._idx_layer_bridge_theta: List[List[int]] = []
        self._idx_layer_bridge_lambda: List[List[int]] = []

        idx = 0
        # Geminal seed params (theta_k, phi_k)
        for _ in self.seed_pairs:
            self._idx_seed_theta.append(idx)
            idx += 1
            self._idx_seed_phi.append(idx)
            idx += 1

        # Build pair mapping for layers
        n_pairs = self.L // 2
        for ell in range(self.L):
            self._layer_to_pair.append(ell // 2)

        # Per-layer parameters
        for ell in range(self.L):
            # thetas for this layer matching
            th_idx = list(range(idx, idx + len(self.layer_matchings[ell])))
            idx += len(self.layer_matchings[ell])
            self._idx_layer_theta.append(th_idx)

            # gamma per CAS orbital (optional)
            if self.use_gamma:
                g_idx = list(range(idx, idx + len(self.cas_spatial)))
                idx += len(self.cas_spatial)
            else:
                g_idx = []
            self._idx_layer_gamma.append(g_idx)

            # bridges per layer (shared per bin)
            b_theta_idx: List[int] = []
            b_lambda_idx: List[int] = []
            for _b in range(self.Bbr_eff):
                b_theta_idx.append(idx)
                idx += 1
                b_lambda_idx.append(idx)
                idx += 1
            self._idx_layer_bridge_theta.append(b_theta_idx)
            self._idx_layer_bridge_lambda.append(b_lambda_idx)

        # Lambda indices per layer-pair (shared across A,B)
        for _p in range(n_pairs):
            lam_idx = list(range(idx, idx + len(self.cas_jastrow_edges)))
            idx += len(self.cas_jastrow_edges)
            self._idx_pair_lambda.append(lam_idx)

        self.n_params: int = idx

    # ------------------------ helpers ------------------------
    def _wires_of_spatial(self, P: int) -> Tuple[int, int]:
        return self._spatial_to_spin_wires[P]

    def _apply_spin_restricted_exchange(self, phi: float, P: int, Q: int) -> None:
        upP, dnP = self._wires_of_spatial(P)
        upQ, dnQ = self._wires_of_spatial(Q)
        qml.SingleExcitation(phi=phi, wires=[upP, upQ])
        qml.SingleExcitation(phi=phi, wires=[dnP, dnQ])

    def _apply_spin_summed_jastrow(self, lam: float, P: int, Q: int) -> None:
        upP, dnP = self._wires_of_spatial(P)
        upQ, dnQ = self._wires_of_spatial(Q)
        # Linear Z terms
        qml.RZ(phi=-lam, wires=upP)
        qml.RZ(phi=-lam, wires=dnP)
        qml.RZ(phi=-lam, wires=upQ)
        qml.RZ(phi=-lam, wires=dnQ)
        # ZZ quartets
        zz_phi = lam / 2.0
        qml.IsingZZ(phi=zz_phi, wires=[upP, upQ])
        qml.IsingZZ(phi=zz_phi, wires=[upP, dnQ])
        qml.IsingZZ(phi=zz_phi, wires=[dnP, upQ])
        qml.IsingZZ(phi=zz_phi, wires=[dnP, dnQ])

    def _apply_per_orbital_z(self, phi: float, P: int) -> None:
        upP, dnP = self._wires_of_spatial(P)
        qml.RZ(phi=phi, wires=upP)
        qml.RZ(phi=phi, wires=dnP)

    # ------------------------ circuit ------------------------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """S2-Paired-CAS-HVA-DoubleEcho circuit.

        Args:
            params: flat parameter vector of length self.n_params.
        """
        # Prepare RHF reference state
        n_elec = self.hamiltonian.get_electrons()
        occ = qml.numpy.zeros(self.n_qubits, dtype=int)
        n_fill = min(self.n_qubits, max(0, int(n_elec)))
        if n_fill > 0:
            occ[:n_fill] = 1
        qml.BasisState(state=occ, wires=range(self.n_qubits))

        # Geminal seed (singlet-paired exchanges + local pair phases)
        for k, (i_occ, a_virt) in enumerate(self.seed_pairs):
            theta_k = params[self._idx_seed_theta[k]]
            phi_k = params[self._idx_seed_phi[k]]
            self._apply_spin_restricted_exchange(phi=theta_k, P=i_occ, Q=a_virt)
            up_i, dn_i = self._wires_of_spatial(i_occ)
            up_a, dn_a = self._wires_of_spatial(a_virt)
            qml.IsingZZ(phi=phi_k, wires=[up_i, dn_i])
            qml.IsingZZ(phi=phi_k, wires=[up_a, dn_a])

        # Double-echo CAS layers (A,B,A,B,...)
        for ell in range(self.L):
            pair_id = self._layer_to_pair[ell]
            lam_idx_list = self._idx_pair_lambda[pair_id] if len(self._idx_pair_lambda) > 0 else []

            # Layer type
            is_A = (ell % 2 == 0)

            # Fetch theta angles for this layer
            thetas = [params[i] for i in self._idx_layer_theta[ell]]

            # A: XY(θ/2) -> J(λ) -> XY(−θ/2)
            # B: J(λ/2) -> XY(θ) -> J(−λ/2)

            # Pre-Jastrow block
            if is_A:
                # Half-angle exchange
                for (angle, (P, Q)) in zip(thetas, self.layer_matchings[ell]):
                    self._apply_spin_restricted_exchange(phi=angle / 2.0, P=P, Q=Q)
            else:
                # J(λ/2)
                for t, (P, Q) in enumerate(self.cas_jastrow_edges):
                    lam = params[lam_idx_list[t]] if t < len(lam_idx_list) else 0.0
                    self._apply_spin_summed_jastrow(lam=lam / 2.0, P=P, Q=Q)

            # Middle block
            if is_A:
                # Full J(λ)
                for t, (P, Q) in enumerate(self.cas_jastrow_edges):
                    lam = params[lam_idx_list[t]] if t < len(lam_idx_list) else 0.0
                    self._apply_spin_summed_jastrow(lam=lam, P=P, Q=Q)
            else:
                # Full-angle exchange
                for (angle, (P, Q)) in zip(thetas, self.layer_matchings[ell]):
                    self._apply_spin_restricted_exchange(phi=angle, P=P, Q=Q)

            # Post-Jastrow/echo block
            if is_A:
                # Echo: negative half-angle exchange
                for (angle, (P, Q)) in zip(thetas, self.layer_matchings[ell]):
                    self._apply_spin_restricted_exchange(phi=-(angle) / 2.0, P=P, Q=Q)
            else:
                # Echo: J(−λ/2)
                for t, (P, Q) in enumerate(self.cas_jastrow_edges):
                    lam = params[lam_idx_list[t]] if t < len(lam_idx_list) else 0.0
                    self._apply_spin_summed_jastrow(lam=-(lam) / 2.0, P=P, Q=Q)

            # Optional per-orbital Z (residual)
            if self.use_gamma and len(self._idx_layer_gamma[ell]) == len(self.cas_spatial):
                for s, P in enumerate(self.cas_spatial):
                    gamma_p = params[self._idx_layer_gamma[ell][s]]
                    self._apply_per_orbital_z(phi=gamma_p, P=P)

            # CAS–environment bridges (shared angles per bin)
            for b in range(self.Bbr_eff):
                theta_b = params[self._idx_layer_bridge_theta[ell][b]]
                lambda_b = params[self._idx_layer_bridge_lambda[ell][b]]
                for (P, Q) in self.bridge_bins[b]:
                    self._apply_spin_restricted_exchange(phi=theta_b, P=P, Q=Q)
                    self._apply_spin_summed_jastrow(lam=lambda_b, P=P, Q=Q)
