from typing import cast, List, Tuple, Dict, Optional

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class ONBSU2H2siteDAHindXYscafAGPv12(BaseVQEAnsatz):
    """ONB‑SU2 Kernel with Independent DAH Echo, Heisenberg Micro‑Units, IV‑XY SU(2)-Enforced Scaffold & Pair‑Logical Transport (v1.2)

    Design:
    - Interleaved spin ordering: wires 2p -> (p, alpha), 2p+1 -> (p, beta)
    - HF reference preparation
    - Per-layer blocks:
        1) XY scaffold on E_xy by bin d with angle vartheta_scaffold[d]
        2) Main XY on E_xy with DAH echo: RZ number-phase (zeta[d]) -> SingleExcitation(theta_eff(e)) -> inverse RZ
           where theta_eff(e) = sum_j phi[j]*w_j(e) + delta_bin[d(e)]
        3) Density-density IsingZZ on spatial-bin nearest-neighbor pairs (lambda[d])
        4) Onsite number-phase RZ with shared eta
        5) Heisenberg micro-units: XY+ZZ on spatial-bin nearest-neighbor pairs (xi[d])
        6) Post XY per-bin (vartheta_post[d])
        7) Pair transport (DoubleExcitation) on spatial-bin nearest-neighbor pairs (kappa[d])

    Hyperparameters are auto-set from the MolecularHamiltonian to be system-size agnostic.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        n_layers: int = 2,
        D_bins: Optional[int] = None,
        r_xy: Optional[int] = None,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # Basic sizes
        self.n_qubits = self.hamiltonian.get_n_qubits()
        n_spin_orb_act = self.hamiltonian.get_active_spin_orbitals()
        if n_spin_orb_act is None or n_spin_orb_act <= 0:
            n_spin_orb_act = self.hamiltonian.get_spin_orbitals()
        self.n_spin_orbitals = int(n_spin_orb_act)
        self.n_spatial = max(0, self.n_spin_orbitals // 2)

        n_el_act = self.hamiltonian.get_active_electrons()
        if n_el_act is None or n_el_act <= 0:
            n_el_act = self.hamiltonian.get_electrons()
        self.n_electrons = int(max(0, n_el_act))

        # Hyperparameters with sensible defaults
        self.n_layers = max(1, int(n_layers))
        # Number of color bins (parallelization/partitioning). Default 3, clipped to [1, n_spatial] if needed
        self.D = int(D_bins) if D_bins is not None else 3
        if self.n_spatial > 0:
            self.D = max(1, min(self.D, self.n_spatial))
        else:
            self.D = 1
        # Low-rank XY features
        if r_xy is None:
            self.r_xy = max(1, min(3, max(1, self.n_spatial // 3) if self.n_spatial > 0 else 1))
        else:
            self.r_xy = max(1, int(r_xy))

        # Derived HF structure
        self.n_occ_spatial = min(self.n_spatial, self.n_electrons // 2)
        self.occ_sites: List[int] = list(range(self.n_occ_spatial))
        self.virt_sites: List[int] = list(range(self.n_occ_spatial, self.n_spatial))

        # Helper lambdas for wire mapping (interleaved spin order)
        self._wa = lambda p: 2 * p  # alpha
        self._wb = lambda p: 2 * p + 1  # beta

        # Build E_xy edges (occupied->virtual pairs) on spatial orbitals
        self.edges_xy: List[Tuple[int, int]] = []
        for i in self.occ_sites:
            for a in self.virt_sites:
                self.edges_xy.append((i, a))
        self.num_edges_xy = len(self.edges_xy)

        # Bin assignment for edges: b(e) = (i + a) % D
        self.edge_bin: List[int] = [((i + a) % self.D) if self.D > 0 else 0 for (i, a) in self.edges_xy]
        self.edges_by_bin: List[List[int]] = [[] for _ in range(self.D)]
        for idx, b in enumerate(self.edge_bin):
            self.edges_by_bin[b].append(idx)

        # Spatial bins: B_d = {p | p % D == d}
        self.spatial_bins: List[List[int]] = [[] for _ in range(self.D)]
        for p in range(self.n_spatial):
            self.spatial_bins[p % self.D].append(p)

        # Nearest-neighbor pairs within each spatial bin (sorted order)
        # Used for density-density, Heisenberg micro-units, and pair transport
        self.nn_pairs_by_bin: List[List[Tuple[int, int]]] = []
        for d in range(self.D):
            sites = sorted(self.spatial_bins[d])
            pairs: List[Tuple[int, int]] = []
            for k in range(len(sites) - 1):
                pairs.append((sites[k], sites[k + 1]))
            self.nn_pairs_by_bin.append(pairs)

        # Precompute XY weights w_j(e) based on |a - i| length scales
        # Deterministic radial basis: w_j(e) = exp(-|a-i| / (j+1))
        self.xy_weights = qml.numpy.zeros((self.num_edges_xy, self.r_xy))
        for idx, (i, a) in enumerate(self.edges_xy):
            dist = abs(a - i)
            for j in range(self.r_xy):
                ls = float(j + 1)
                self.xy_weights[idx, j] = qml.numpy.exp(-dist / ls)
        # Normalize features per-column to unit max for numerical stability
        if self.num_edges_xy > 0:
            col_max = qml.numpy.maximum(qml.numpy.max(qml.numpy.abs(self.xy_weights), axis=0), 1e-12)
            self.xy_weights = self.xy_weights / col_max

        # Parameter counting per layer
        # phi (r_xy) + delta_bin (D) + vartheta_scaffold (D) + zeta (D) + lambda (D) + eta (1)
        # + xi (D) + vartheta_post (D) + kappa (D) = r_xy + 7*D + 1
        self.params_per_layer = self.r_xy + 7 * self.D + 1
        self.n_params = self.n_layers * self.params_per_layer

    def _apply_hf_reference(self) -> None:
        # Prepare Hartree-Fock (fill first n_electrons spin orbitals)
        occ = min(self.n_electrons, self.n_qubits)
        bitstr = qml.numpy.zeros((self.n_qubits,), dtype=int)
        if occ > 0:
            bitstr[:occ] = 1
        qml.BasisState(state=bitstr, wires=range(self.n_qubits))

    def _theta_eff(self, phi_slice: qml.numpy.ndarray, delta_bins: qml.numpy.ndarray, edge_idx: int) -> qml.numpy.ndarray:
        # theta_eff(e) = sum_j phi_j * w_j(e) + delta_{b(e)}
        if self.num_edges_xy == 0:
            return qml.numpy.array(0.0)
        w = self.xy_weights[edge_idx]
        b = self.edge_bin[edge_idx]
        return qml.numpy.dot(phi_slice, w) + delta_bins[b]

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the ONB‑SU2‑H2site‑DAHind‑XYscaf‑AGP v1.2 ansatz.

        Args:
            params (qml.numpy.ndarray): shape (n_params,). Do not reassign this array.
        """
        # 1) Reference state
        self._apply_hf_reference()

        # Early exit for trivial systems
        if self.n_spatial == 0:
            return

        # Layered construction
        offset = 0
        for _ in range(self.n_layers):
            # Slice params for this layer
            phi = params[offset : offset + self.r_xy]
            offset += self.r_xy
            delta_bins = params[offset : offset + self.D]
            offset += self.D
            vartheta_scaf = params[offset : offset + self.D]
            offset += self.D
            zeta_bins = params[offset : offset + self.D]
            offset += self.D
            lambda_bins = params[offset : offset + self.D]
            offset += self.D
            eta = params[offset]
            offset += 1
            xi_bins = params[offset : offset + self.D]
            offset += self.D
            vartheta_post = params[offset : offset + self.D]
            offset += self.D
            kappa_bins = params[offset : offset + self.D]
            offset += self.D

            # 2) XY scaffold by bin (SU(2) tied alpha/beta)
            if self.num_edges_xy > 0:
                for d in range(self.D):
                    theta_s = vartheta_scaf[d]
                    for ei in self.edges_by_bin[d]:
                        i, a = self.edges_xy[ei]
                        qml.SingleExcitation(phi=theta_s, wires=[self._wa(i), self._wa(a)])
                        qml.SingleExcitation(phi=theta_s, wires=[self._wb(i), self._wb(a)])

            # 3) Main XY with DAH echo conjugation per edge
            if self.num_edges_xy > 0:
                for d in range(self.D):
                    zeta = zeta_bins[d]
                    # RZ angle on each spin-orbital for e^{i zeta/2 (n_i + n_a - 1)} -> RZ(-zeta/2) up to global phase
                    rz_angle = -0.5 * zeta
                    for ei in self.edges_by_bin[d]:
                        i, a = self.edges_xy[ei]
                        # Pre number-phase
                        qml.RZ(phi=rz_angle, wires=self._wa(i))
                        qml.RZ(phi=rz_angle, wires=self._wb(i))
                        qml.RZ(phi=rz_angle, wires=self._wa(a))
                        qml.RZ(phi=rz_angle, wires=self._wb(a))
                        # XY exchange with effective angle
                        theta_eff_e = self._theta_eff(phi_slice=phi, delta_bins=delta_bins, edge_idx=ei)
                        qml.SingleExcitation(phi=theta_eff_e, wires=[self._wa(i), self._wa(a)])
                        qml.SingleExcitation(phi=theta_eff_e, wires=[self._wb(i), self._wb(a)])
                        # Echo inverse
                        qml.RZ(phi=-rz_angle, wires=self._wa(i))
                        qml.RZ(phi=-rz_angle, wires=self._wb(i))
                        qml.RZ(phi=-rz_angle, wires=self._wa(a))
                        qml.RZ(phi=-rz_angle, wires=self._wb(a))

            # 4) Density-density within spatial bins (IsingZZ approx of (n_p-1)(n_q-1))
            for d in range(self.D):
                lam = lambda_bins[d]
                if lam == 0.0:
                    continue
                # For exp(i lam (n_p-1)(n_q-1)) ~ exp(i (lam/4) Z_p Z_q) up to 1Q phases
                # IsingZZ uses exp(-i theta/2 Z Z); set theta = -2 * (lam/4) = -lam/2
                theta_zz = -0.5 * lam
                for (p, q) in self.nn_pairs_by_bin[d]:
                    qml.IsingZZ(phi=theta_zz, wires=[self._wa(p), self._wa(q)])
                    qml.IsingZZ(phi=theta_zz, wires=[self._wb(p), self._wb(q)])

            # 5) Onsite number-phase: e^{i eta sum_p (n_p-1)^2} ~ product_p RZ(-eta) (global phase ignored)
            if eta != 0.0:
                for p in range(self.n_spatial):
                    qml.RZ(phi=-eta, wires=self._wa(p))
                    qml.RZ(phi=-eta, wires=self._wb(p))

            # 6) Heisenberg micro-units: XY + ZZ on spatial-bin nearest neighbors (SU(2)-tied alpha/beta)
            for d in range(self.D):
                xi = xi_bins[d]
                if xi == 0.0:
                    continue
                theta_zz_h = -0.5 * xi  # same mapping idea as above
                for (p, q) in self.nn_pairs_by_bin[d]:
                    qml.SingleExcitation(phi=xi, wires=[self._wa(p), self._wa(q)])
                    qml.SingleExcitation(phi=xi, wires=[self._wb(p), self._wb(q)])
                    qml.IsingZZ(phi=theta_zz_h, wires=[self._wa(p), self._wa(q)])
                    qml.IsingZZ(phi=theta_zz_h, wires=[self._wb(p), self._wb(q)])

            # 7) Post XY per bin (additional flexibility)
            if self.num_edges_xy > 0:
                for d in range(self.D):
                    theta_p = vartheta_post[d]
                    for ei in self.edges_by_bin[d]:
                        i, a = self.edges_xy[ei]
                        qml.SingleExcitation(phi=theta_p, wires=[self._wa(i), self._wa(a)])
                        qml.SingleExcitation(phi=theta_p, wires=[self._wb(i), self._wb(a)])

            # 8) Pair-logical transport (AGP-like pair hopping)
            for d in range(self.D):
                kap = kappa_bins[d]
                if kap == 0.0:
                    continue
                for (p, q) in self.nn_pairs_by_bin[d]:
                    # Double excitation between spatial orbitals p and q (alpha,beta coupled)
                    qml.DoubleExcitation(phi=kap, wires=[self._wa(p), self._wb(p), self._wa(q), self._wb(q)])
