from typing import Dict, List, Sequence, Tuple, cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class SACASUNJEchoGem(BaseVQEAnsatz):
    """Spin-adapted CAS UNJ with geminal seeding and echoed micro-layers (SA-CAS-UNJ-EchoGem).

    This ansatz preserves particle number, Sz, and targets S^2 conservation by tying
    spin-up/down channels in all number-preserving exchange operations and by using
    spin-summed Jastrow factors.

    Assumptions/Notes:
    - Qubit order is assumed interleaved by spin: for spatial orbital P, wires are (2*P, 2*P+1)
      corresponding to (spin-up, spin-down).
    - HF reference is prepared by occupying the lowest `N_electrons` spin orbitals.
    - Active-space (CAS) selection is automatic and centered around the HOMO-LUMO window,
      capped by mmax.

    Hyperparameters default to values aiming at strong, yet stable performance across
    small- to medium-sized molecules, without requiring integral access.

    Args:
        device (BaseDevice): backend device wrapper
        hamiltonian (MolecularHamiltonian): molecular Hamiltonian wrapper (restricted interface)
        mmax (int, optional): max number of active spin orbitals (2*|Csp|). Default: 16
        tau_occ (float, optional): occupancy threshold (not used directly due to limited API,
            kept for interface completeness). Default: 0.05
        L (int, optional): number of CAS layers. If None, set to 3 if |Csp|>=6 else 2. Default: None
        Kref (int, optional): number of geminal seed pairs. If None, set to min(4, n_occ_in_cas, n_virt_in_cas).
            Default: None
        kJCAS (int, optional): Jastrow neighbor range in CAS (include pairs at separations 1..kJCAS). Default: 3
        Bbr (int, optional): number of bridge bins (CAS–environment). Effective bins depend on edges.
            Default: 2
        kJenv (int, optional): max environment neighbors per CAS node for bridges. Default: 1
        use_gamma (bool, optional): include per-orbital Z rotations per layer. Default: True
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
        kJenv: int = 1,
        use_gamma: bool = True,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # System sizes
        self.n_qubits: int = self.hamiltonian.get_n_qubits()
        n_spin_orb: int = self.hamiltonian.get_spin_orbitals()
        n_spatial: int = n_spin_orb // 2
        n_elec: int = self.hamiltonian.get_electrons()

        # Active-space (CAS) selection centered around HOMO-LUMO
        n_alpha_occ = max(0, n_elec // 2)
        homo = max(0, n_alpha_occ - 1)
        lumo = min(n_spatial - 1, n_alpha_occ)

        # Determine CAS spatial orbital count (|Csp|) capped by mmax/2 and available orbitals
        cas_spatial_cap = max(2, min(mmax // 2, n_spatial))
        # Make CAS symmetric around HOMO/LUMO as much as possible
        occ_take = min(n_alpha_occ, cas_spatial_cap // 2)
        virt_take = min(n_spatial - n_alpha_occ, cas_spatial_cap - occ_take)
        # If still room, adjust symmetrically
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

        # Environment spatial indices
        self.env_spatial: List[int] = [p for p in range(n_spatial) if p not in self.cas_spatial]

        # Layer count
        if L is None:
            self.L: int = 3 if len(self.cas_spatial) >= 6 else 2
        else:
            self.L = max(1, int(L))

        # Seed pair count
        max_pairs_seed = min(len(occ_indices), len(virt_indices))
        if Kref is None:
            self.Kref: int = max(0, min(4, max_pairs_seed))
        else:
            self.Kref = max(0, min(int(Kref), max_pairs_seed))

        # Jastrow neighbor range inside CAS
        self.kJCAS: int = max(1, int(kJCAS)) if len(self.cas_spatial) >= 2 else 1

        # Bridge bins and env degree
        self.Bbr_req: int = max(1, int(Bbr))
        self.kJenv: int = max(0, int(kJenv))

        # Per-orbital Z phases
        self.use_gamma: bool = bool(use_gamma)

        # Precompute wire mapping for spatial orbitals
        self._spatial_to_spin_wires: Dict[int, Tuple[int, int]] = {}
        for P in range(n_spatial):
            up = 2 * P
            dn = 2 * P + 1
            if up < self.n_qubits and dn < self.n_qubits:
                self._spatial_to_spin_wires[P] = (up, dn)
        # Filter CAS/env to only those fully mapped
        self.cas_spatial = [P for P in self.cas_spatial if P in self._spatial_to_spin_wires]
        self.env_spatial = [P for P in self.env_spatial if P in self._spatial_to_spin_wires]

        # Geminal seed pairs: pair top occupied with top virtual indices (by proximity)
        seed_pairs: List[Tuple[int, int]] = []
        for t in range(min(self.Kref, max_pairs_seed)):
            i_occ = occ_indices[::-1][t]
            a_virt = virt_indices[t]
            if i_occ in self._spatial_to_spin_wires and a_virt in self._spatial_to_spin_wires:
                seed_pairs.append((i_occ, a_virt))
        self.seed_pairs: List[Tuple[int, int]] = seed_pairs

        # CAS exchange matching: disjoint consecutive pairs within CAS
        self.cas_exchange_pairs: List[Tuple[int, int]] = []
        for k in range(0, len(self.cas_spatial) - 1, 2):
            P = self.cas_spatial[k]
            Q = self.cas_spatial[k + 1]
            self.cas_exchange_pairs.append((P, Q))

        # CAS Jastrow edges: pairs with separation d=1..kJCAS
        self.cas_jastrow_edges: List[Tuple[int, int]] = []
        for d in range(1, min(self.kJCAS, max(1, len(self.cas_spatial) - 1)) + 1):
            for k in range(0, len(self.cas_spatial) - d):
                P = self.cas_spatial[k]
                Q = self.cas_spatial[k + d]
                self.cas_jastrow_edges.append((P, Q))

        # CAS–environment bridge edges (at most kJenv per CAS node): choose nearest env by index distance
        bridge_edges_all: List[Tuple[int, int]] = []
        if self.kJenv > 0 and len(self.env_spatial) > 0:
            for P in self.cas_spatial:
                # find up to kJenv nearest env orbitals by absolute index distance
                env_sorted = sorted(self.env_spatial, key=lambda e: abs(e - P))
                for Q in env_sorted[: self.kJenv]:
                    bridge_edges_all.append((P, Q))

        # Bin edges by simple rule (parity of CAS index) up to requested bins
        bins: List[List[Tuple[int, int]]] = [[] for _ in range(max(1, self.Bbr_req))]
        if len(bins) == 1:
            bins[0] = bridge_edges_all
        else:
            # two-bin split by parity; for >2 bins, round-robin
            for (P, Q) in bridge_edges_all:
                b = P % len(bins)
                bins[b].append((P, Q))
        # Keep only non-empty bins to avoid unused parameters
        self.bridge_bins: List[List[Tuple[int, int]]] = [ed for ed in bins if len(ed) > 0]
        self.Bbr_eff: int = len(self.bridge_bins)

        # Parameter indexing layout
        self._idx_seed_theta: List[int] = []
        self._idx_seed_phi: List[int] = []
        self._idx_layer_theta: List[List[int]] = []
        self._idx_layer_lambda: List[List[int]] = []
        self._idx_layer_gamma: List[List[int]] = []  # per orbital
        self._idx_layer_bridge_theta: List[List[int]] = []  # per bin
        self._idx_layer_bridge_lambda: List[List[int]] = []  # per bin

        idx = 0
        # Seed parameters: for each pair, theta_seed and phi_seed
        for _ in self.seed_pairs:
            self._idx_seed_theta.append(idx)
            idx += 1
            self._idx_seed_phi.append(idx)
            idx += 1

        # Per-layer parameters
        for _ in range(self.L):
            # Exchange thetas for CAS matching
            layer_theta_idx = list(range(idx, idx + len(self.cas_exchange_pairs)))
            idx += len(self.cas_exchange_pairs)
            self._idx_layer_theta.append(layer_theta_idx)

            # Jastrow lambdas for CAS edges
            layer_lambda_idx = list(range(idx, idx + len(self.cas_jastrow_edges)))
            idx += len(self.cas_jastrow_edges)
            self._idx_layer_lambda.append(layer_lambda_idx)

            # Optional per-orbital Z phases
            if self.use_gamma:
                layer_gamma_idx = list(range(idx, idx + len(self.cas_spatial)))
                idx += len(self.cas_spatial)
            else:
                layer_gamma_idx = []
            self._idx_layer_gamma.append(layer_gamma_idx)

            # Bridge shared parameters per bin (Theta_b, Lambda_b)
            b_theta_idx: List[int] = []
            b_lambda_idx: List[int] = []
            for _b in range(self.Bbr_eff):
                b_theta_idx.append(idx)
                idx += 1
                b_lambda_idx.append(idx)
                idx += 1
            self._idx_layer_bridge_theta.append(b_theta_idx)
            self._idx_layer_bridge_lambda.append(b_lambda_idx)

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
        # Implements exp(-i lam n̄_P n̄_Q) exactly via ZZ and linear-Z factors.
        upP, dnP = self._wires_of_spatial(P)
        upQ, dnQ = self._wires_of_spatial(Q)
        # Linear Z terms: +i (lam/2) Z on each involved wire => RZ with phi = -lam
        qml.RZ(phi=-lam, wires=upP)
        qml.RZ(phi=-lam, wires=dnP)
        qml.RZ(phi=-lam, wires=upQ)
        qml.RZ(phi=-lam, wires=dnQ)
        # ZZ terms: coefficient lam/4 each -> IsingZZ with phi = lam/2 (since IsingZZ = e^{-i phi/2 ZZ})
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
        """Define the SA-CAS-UNJ-EchoGem ansatz circuit.

        Args:
            params (qml.numpy.ndarray): flat vector of parameters of length self.n_params.
                Indices are assigned internally; do not reassign or reshape inside the method.
        """
        # Prepare RHF-like reference by occupying the lowest-energy spin orbitals
        n_elec = self.hamiltonian.get_electrons()
        occ = qml.numpy.zeros(self.n_qubits, dtype=int)
        n_fill = min(self.n_qubits, max(0, int(n_elec)))
        if n_fill > 0:
            occ[:n_fill] = 1
        qml.BasisState(state=occ, wires=range(self.n_qubits))

        pidx = 0  # running index to mirror layout (not used for control, just clarity)
        # Geminal seed layers (1 matching pass per seed set)
        for k, (i_occ, a_virt) in enumerate(self.seed_pairs):
            theta_k = params[self._idx_seed_theta[k]]
            phi_k = params[self._idx_seed_phi[k]]
            # Spin-restricted exchange on (i,a)
            self._apply_spin_restricted_exchange(phi=theta_k, P=i_occ, Q=a_virt)
            # Local spin-pair phases on i and a
            up_i, dn_i = self._wires_of_spatial(i_occ)
            up_a, dn_a = self._wires_of_spatial(a_virt)
            qml.IsingZZ(phi=phi_k, wires=[up_i, dn_i])
            qml.IsingZZ(phi=phi_k, wires=[up_a, dn_a])
            pidx += 2

        # CAS layers with echoed exchange and spin-summed Jastrow
        for ell in range(self.L):
            # Half-angle exchange
            for j, (P, Q) in enumerate(self.cas_exchange_pairs):
                theta_pq = params[self._idx_layer_theta[ell][j]]
                self._apply_spin_restricted_exchange(phi=theta_pq / 2.0, P=P, Q=Q)

            # Spin-summed Jastrow on CAS edges
            for t, (P, Q) in enumerate(self.cas_jastrow_edges):
                lam_pq = params[self._idx_layer_lambda[ell][t]]
                self._apply_spin_summed_jastrow(lam=lam_pq, P=P, Q=Q)

            # Echo: negative half-angle exchange
            for j, (P, Q) in enumerate(self.cas_exchange_pairs):
                theta_pq = params[self._idx_layer_theta[ell][j]]
                self._apply_spin_restricted_exchange(phi=-(theta_pq) / 2.0, P=P, Q=Q)

            # Optional per-orbital Z phases (residual/backflow-like)
            if self.use_gamma and len(self._idx_layer_gamma[ell]) == len(self.cas_spatial):
                for s, P in enumerate(self.cas_spatial):
                    gamma_p = params[self._idx_layer_gamma[ell][s]]
                    self._apply_per_orbital_z(phi=gamma_p, P=P)

            # CAS–environment bridges with shared parameters per bin
            for b in range(self.Bbr_eff):
                theta_b = params[self._idx_layer_bridge_theta[ell][b]]
                lambda_b = params[self._idx_layer_bridge_lambda[ell][b]]
                for (P, Q) in self.bridge_bins[b]:
                    # Exchange (shared angle) on both spins
                    self._apply_spin_restricted_exchange(phi=theta_b, P=P, Q=Q)
                    # Jastrow (shared)
                    self._apply_spin_summed_jastrow(lam=lambda_b, P=P, Q=Q)
