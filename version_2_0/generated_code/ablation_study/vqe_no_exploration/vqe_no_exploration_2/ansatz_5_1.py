from typing import cast
from math import ceil

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class OrthoPD2SAGELRJSEAnsatz(BaseVQEAnsatz):
    """Ortho-PD2 SAGE-LRJ-SE ansatz.

    This ansatz implements two pair-doubles (PD) layers, two spin-adapted Givens (single-excitation)
    layers on local/skip orbital edges, per-orbital Z phases, and both long-range and residual
    Jastrow-style ZZ couplings. The construction is qubit-count agnostic and derives all
    connectivity from the number of spatial orbitals inferred from the Hamiltonian.

    Default hyperparameters follow the design for robust accuracy on small/medium active spaces.

    Args:
        device: execution device wrapper
        hamiltonian: MolecularHamiltonian (accessed strictly via allowed get_* methods)
        K (int | None): number of PD edges per PD layer; if None, set to min(8, ceil(N/4)).
        d_loc (int): local coupling range in spatial-orbital index for U_G^{SA,loc}
        d_skip (int): skip distance for U_G^{SA,skip} and for PD2 edge bias
        prepare_hf (bool): prepare HF reference by occupying the lowest active spin-orbitals
        use_skip_layer (bool): include the skip Givens and PD2 layers
        use_lr_jastrow (bool): include the global long-range Jastrow with one scalar parameter
        use_residual_jastrow (bool): include residual density-density Jastrow on local edges
        use_per_orbital_z (bool): include per-orbital shared Z phases (on alpha and beta of each spatial orbital)
        jastrow_lr_max_range (int | None): restrict long-range Jastrow to |p-q|<=this; None means all pairs
        jastrow_distance_weighted (bool): weight long-range Jastrow couplings by 1/|p-q|
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        K: int | None = None,
        d_loc: int = 2,
        d_skip: int = 2,
        prepare_hf: bool = True,
        use_skip_layer: bool = True,
        use_lr_jastrow: bool = True,
        use_residual_jastrow: bool = True,
        use_per_orbital_z: bool = True,
        jastrow_lr_max_range: int | None = None,
        jastrow_distance_weighted: bool = True,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # Core sizes (only via allowed getters)
        self.n_qubits: int = int(self.hamiltonian.get_n_qubits())
        self.n_spin_orbitals: int = self.n_qubits
        self.n_spatial_orbitals: int = max(0, self.n_spin_orbitals // 2)
        self.active_electrons: int = int(self.hamiltonian.get_active_electrons())
        if self.active_electrons <= 0:
            self.active_electrons = int(self.hamiltonian.get_electrons())
        self.n_occ_spatial: int = 0 if self.n_spatial_orbitals == 0 else min(
            self.n_spatial_orbitals, max(0, self.active_electrons // 2)
        )

        # Hyperparameters
        self.d_loc: int = int(max(1, d_loc))
        self.d_skip: int = int(max(1, d_skip))
        self.prepare_hf: bool = bool(prepare_hf)
        self.use_skip_layer: bool = bool(use_skip_layer)
        self.use_lr_jastrow: bool = bool(use_lr_jastrow)
        self.use_residual_jastrow: bool = bool(use_residual_jastrow)
        self.use_per_orbital_z: bool = bool(use_per_orbital_z)
        self.jastrow_lr_max_range = jastrow_lr_max_range if jastrow_lr_max_range is None else int(max(1, jastrow_lr_max_range))
        self.jastrow_distance_weighted: bool = bool(jastrow_distance_weighted)

        # Default K if not provided
        N = self.n_spatial_orbitals
        self.K: int = int(min(8, ceil(N / 4))) if K is None else int(max(0, K))

        # Precompute connectivity and parameter layout
        self._build_connectivity()
        self._build_param_layout()

    # --------------------- Internal helpers ---------------------
    def _alpha(self, p: int) -> int:
        return 2 * p

    def _beta(self, p: int) -> int:
        return 2 * p + 1

    def _valid_spatial(self, p: int) -> bool:
        return 0 <= p < self.n_spatial_orbitals and self._beta(p) < self.n_spin_orbitals

    def _build_pd_edges(self) -> None:
        # Build PD1/PD2 candidate edges using occ->virt pairs, ranked by proximity
        N = self.n_spatial_orbitals
        occ = list(range(self.n_occ_spatial))
        virt = list(range(self.n_occ_spatial, N))
        pairs: list[tuple[int, int]] = []
        for p in occ:
            for q in virt:
                if self._valid_spatial(p) and self._valid_spatial(q) and p < q:
                    pairs.append((p, q))
        # Rank by |p-q|
        pairs.sort(key=lambda pq: abs(pq[0] - pq[1]))
        K1 = min(self.K, len(pairs))
        self.pd1_edges: list[tuple[int, int]] = pairs[:K1]

        # PD2 favors more nonlocal pairs; exclude already used
        remaining = [pq for pq in pairs if pq not in self.pd1_edges]
        # Prefer skip-or-longer
        remaining.sort(key=lambda pq: -abs(pq[0] - pq[1]))
        if self.use_skip_layer:
            self.pd2_edges: list[tuple[int, int]] = remaining[:K1]
        else:
            self.pd2_edges = []

    def _build_givens_edges(self) -> None:
        # Local edges: |p-q| <= d_loc
        N = self.n_spatial_orbitals
        s_loc: list[tuple[int, int]] = []
        for p in range(N):
            for q in range(p + 1, N):
                if abs(p - q) <= self.d_loc and self._valid_spatial(p) and self._valid_spatial(q):
                    s_loc.append((p, q))
        self.s_loc_edges = s_loc

        # Skip edges: |p-q| == d_skip
        s_skip: list[tuple[int, int]] = []
        if self.use_skip_layer:
            for p in range(N):
                q = p + self.d_skip
                if q < N and self._valid_spatial(p) and self._valid_spatial(q):
                    s_skip.append((p, q))
        self.s_skip_edges = s_skip

        # Residual Jastrow edges: reuse local graph
        self.ej_edges = list(self.s_loc_edges)

    def _build_jastrow_pairs(self) -> list[tuple[int, int]]:
        N = self.n_spatial_orbitals
        pairs: list[tuple[int, int]] = []
        for p in range(N):
            for q in range(p + 1, N):
                if not (self._valid_spatial(p) and self._valid_spatial(q)):
                    continue
                if self.jastrow_lr_max_range is not None and abs(p - q) > self.jastrow_lr_max_range:
                    continue
                pairs.append((p, q))
        return pairs

    def _build_connectivity(self) -> None:
        self._build_pd_edges()
        self._build_givens_edges()
        self.jastrow_lr_pairs = self._build_jastrow_pairs()

    def _build_param_layout(self) -> None:
        # Parameter counts per block
        n_pd1 = len(self.pd1_edges)
        n_g_loc = len(self.s_loc_edges)
        n_lambda = self.n_spatial_orbitals if self.use_per_orbital_z else 0
        n_pd2 = len(self.pd2_edges) if self.use_skip_layer else 0
        n_g_skip = len(self.s_skip_edges) if self.use_skip_layer else 0
        n_j_lr = 1 if self.use_lr_jastrow else 0  # one scalar strength
        n_j_res = len(self.ej_edges) if self.use_residual_jastrow else 0

        # Offsets
        off = 0
        self.off_pd1 = off
        off += n_pd1
        self.off_g_loc = off
        off += n_g_loc
        self.off_lambda = off
        off += n_lambda
        self.off_pd2 = off
        off += n_pd2
        self.off_g_skip = off
        off += n_g_skip
        self.off_j_lr = off
        off += n_j_lr
        self.off_j_res = off
        off += n_j_res

        self.n_params = off

    # --------------------- Circuit ---------------------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Apply the Ortho-PD2 SAGE-LRJ-SE ansatz.

        Args:
            params (qml.numpy.ndarray): flat parameter vector of length self.n_params
        """
        n_spin = self.n_spin_orbitals
        N = self.n_spatial_orbitals

        # 0) Prepare HF reference |HF> by occupying the lowest active spin-orbitals (JW assumption)
        if self.prepare_hf and n_spin > 0:
            n_fill = int(min(max(0, self.active_electrons), n_spin))
            for w in range(n_fill):
                qml.PauliX(wires=w)

        # 1) First PD layer: double excitations on selected occ->virt pairs
        for k, (p, q) in enumerate(self.pd1_edges):
            theta = params[self.off_pd1 + k]
            wa = self._alpha(p)
            wb = self._beta(p)
            wc = self._alpha(q)
            wd = self._beta(q)
            if wd < n_spin:
                qml.DoubleExcitation(phi=theta, wires=[wa, wb, wc, wd])

        # 2) Spin-adapted local Givens (SingleExcitation) + per-orbital Z phases
        for k, (p, q) in enumerate(self.s_loc_edges):
            kappa = params[self.off_g_loc + k]
            wa = self._alpha(p)
            wc = self._alpha(q)
            wb = self._beta(p)
            wd = self._beta(q)
            if wc < n_spin:
                qml.SingleExcitation(phi=kappa, wires=[wa, wc])
            if wd < n_spin:
                qml.SingleExcitation(phi=kappa, wires=[wb, wd])

        if self.use_per_orbital_z:
            for p in range(N):
                lam = params[self.off_lambda + p]
                wa = self._alpha(p)
                wb = self._beta(p)
                if wa < n_spin:
                    qml.RZ(phi=lam, wires=wa)
                if wb < n_spin:
                    qml.RZ(phi=lam, wires=wb)

        # 3) Second PD layer (more nonlocal)
        if self.use_skip_layer:
            for k, (p, q) in enumerate(self.pd2_edges):
                theta = params[self.off_pd2 + k]
                wa = self._alpha(p)
                wb = self._beta(p)
                wc = self._alpha(q)
                wd = self._beta(q)
                if wd < n_spin:
                    qml.DoubleExcitation(phi=theta, wires=[wa, wb, wc, wd])

        # 4) Spin-adapted skip Givens
        if self.use_skip_layer:
            for k, (p, q) in enumerate(self.s_skip_edges):
                kappa = params[self.off_g_skip + k]
                wa = self._alpha(p)
                wc = self._alpha(q)
                wb = self._beta(p)
                wd = self._beta(q)
                if wc < n_spin:
                    qml.SingleExcitation(phi=kappa, wires=[wa, wc])
                if wd < n_spin:
                    qml.SingleExcitation(phi=kappa, wires=[wb, wd])

        # 5) Long-range Jastrow (global scalar) on spatial pairs
        if self.use_lr_jastrow and len(self.jastrow_lr_pairs) > 0:
            a = params[self.off_j_lr]
            for (p, q) in self.jastrow_lr_pairs:
                dist = abs(p - q)
                w = (1.0 / dist) if (self.jastrow_distance_weighted and dist > 0) else 1.0
                angle = a * w
                wa = self._alpha(p)
                wb = self._beta(p)
                wc = self._alpha(q)
                wd = self._beta(q)
                # Apply four ZZ couplings to emulate (Z_pα+Z_pβ)(Z_qα+Z_qβ)
                if wc < n_spin:
                    qml.IsingZZ(phi=angle, wires=[wa, wc])
                if wd < n_spin:
                    qml.IsingZZ(phi=angle, wires=[wa, wd])
                if wc < n_spin:
                    qml.IsingZZ(phi=angle, wires=[wb, wc])
                if wd < n_spin:
                    qml.IsingZZ(phi=angle, wires=[wb, wd])

        # 6) Residual local Jastrow with per-edge parameters
        if self.use_residual_jastrow:
            for k, (p, q) in enumerate(self.ej_edges):
                delta = params[self.off_j_res + k]
                wa = self._alpha(p)
                wb = self._beta(p)
                wc = self._alpha(q)
                wd = self._beta(q)
                if wc < n_spin:
                    qml.IsingZZ(phi=delta, wires=[wa, wc])
                if wd < n_spin:
                    qml.IsingZZ(phi=delta, wires=[wa, wd])
                if wc < n_spin:
                    qml.IsingZZ(phi=delta, wires=[wb, wc])
                if wd < n_spin:
                    qml.IsingZZ(phi=delta, wires=[wb, wd])
