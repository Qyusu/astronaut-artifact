from typing import List, Tuple, Optional, cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class SBJS2GeminalEcho(BaseVQEAnsatz):
    """SBJ-S2-GeminalEcho: Pauli-validated SU(2) geminal + explicit Jastrow (echoed)

    Circuit per block b (echoed sandwich):
      [ Gem( +1/2 Θ_b ) · U_OV(+1/2 Φ_b) · U_JZ(+1/2 Γ_b) · Gem( -1 Θ_b ) · U_OV(-Φ_b)
        · U_JZ(+1/2 Γ_b) · Gem( +1/2 Θ_b ) · U_Z(Ξ_b) ] |HF>

    Parameter layout per block (concatenated across blocks):
      - Θ: geminal angles for edges in gem_edges (len = n_gem_edges)
      - Φ: OV mixer angles for edges in ov_edges (len = n_ov_edges)
      - Γ: Jastrow Z-sum angles per chosen distance in jz_distances (len = n_jz_dist)
      - Ξ: on-site Z angles per spatial orbital (len = n_spatial)

    Defaults target high accuracy with modest cost:
      - n_blocks = 2, geminal connectivity = chain, k_ov=2 (closest virtuals per occupied),
        jz_distances = {1,2,(4 if n_spatial>=8)}.

    Args:
        device: target device
        hamiltonian: MolecularHamiltonian (use get_* methods only)
        n_blocks: number of echoed blocks (default 2)
        gem_connectivity: 'chain' or 'all_to_all' for geminal edges (default 'chain')
        k_ov: number of virtual partners per occupied for OV mixer (default 2)
        jz_distances: list of spatial distances used by Jastrow; if None, auto as above
        spin_ordering: 'interleaved' (pα,pβ,...) or 'block' (all α then all β) (default 'interleaved')
        add_final_UZ: include final on-site spin-adapted Z rotations (default True)
        jastrow_synthesis: 'pairwise'|'phase_gadget'|'ancilla' (policy hook; current impl uses 'pairwise')
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        n_blocks: int = 2,
        gem_connectivity: str = "chain",
        k_ov: int = 2,
        jz_distances: Optional[List[int]] = None,
        spin_ordering: str = "interleaved",
        add_final_UZ: bool = True,
        jastrow_synthesis: str = "pairwise",
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)
        self.n_qubits = self.hamiltonian.get_n_qubits()

        # Active space information
        self.n_spin_orbitals = self.hamiltonian.get_active_spin_orbitals()
        self.n_spatial = max(1, self.n_spin_orbitals // 2)
        self.n_electrons = self.hamiltonian.get_active_electrons()

        # Hyperparameters
        self.n_blocks = max(1, int(n_blocks))
        self.gem_connectivity = gem_connectivity.lower() if gem_connectivity in {"chain", "all_to_all"} else "chain"
        self.k_ov = max(0, int(k_ov))
        self.spin_ordering = spin_ordering.lower() if spin_ordering in {"interleaved", "block"} else "interleaved"
        self.add_final_UZ = bool(add_final_UZ)
        self.jastrow_synthesis = jastrow_synthesis.lower()
        if self.jastrow_synthesis not in {"pairwise", "phase_gadget", "ancilla"}:
            self.jastrow_synthesis = "pairwise"

        # Default Jastrow distances tuned for accuracy vs cost
        if jz_distances is None:
            ds: List[int] = [1]
            if self.n_spatial >= 4:
                ds.append(2)
            if self.n_spatial >= 8:
                ds.append(4)
            self.jz_distances = ds
        else:
            self.jz_distances = sorted({int(abs(d)) for d in jz_distances if int(abs(d)) > 0}) or [1]

        # Edges
        self.gem_edges: List[Tuple[int, int]] = self._build_gem_edges()
        self.ov_edges: List[Tuple[int, int]] = self._build_ov_edges(self.k_ov)

        # Parameter counts per block
        self.n_gem = len(self.gem_edges)
        self.n_ov = len(self.ov_edges)
        self.n_jz = len(self.jz_distances)
        self.n_uz = self.n_spatial if self.add_final_UZ else 0

        # Total parameters
        self.n_params = self.n_blocks * (self.n_gem + self.n_ov + self.n_jz + self.n_uz)

    # ------------------------- helpers: wires and edges -------------------------
    def _wires_spatial(self, p: int) -> Tuple[int, int]:
        """Return (alpha, beta) wires for spatial orbital p."""
        if self.spin_ordering == "block":
            a = p
            b = p + self.n_spatial
        else:  # interleaved
            a = 2 * p
            b = 2 * p + 1
        return a, b

    def _build_gem_edges(self) -> List[Tuple[int, int]]:
        edges: List[Tuple[int, int]] = []
        if self.n_spatial <= 1:
            return edges
        if self.gem_connectivity == "all_to_all":
            for p in range(self.n_spatial):
                for q in range(p + 1, self.n_spatial):
                    edges.append((p, q))
        else:  # chain nearest-neighbor
            for p in range(self.n_spatial - 1):
                edges.append((p, p + 1))
        return edges

    def _build_ov_edges(self, k_ov: int) -> List[Tuple[int, int]]:
        edges: List[Tuple[int, int]] = []
        if self.n_spatial <= 1 or k_ov <= 0:
            return edges
        n_occ_sp = max(0, min(self.n_spatial, self.n_electrons // 2))
        n_virt_sp = self.n_spatial - n_occ_sp
        if n_occ_sp == 0 or n_virt_sp == 0:
            return edges
        # connect each occupied p to up to k_ov closest virtual q
        for p in range(n_occ_sp):
            # virtual indices start at n_occ_sp
            candidates = list(range(n_occ_sp, self.n_spatial))
            # sort by distance |p-q|
            candidates.sort(key=lambda q: abs(p - q))
            for q in candidates[:k_ov]:
                edges.append((p, q))
        return edges

    def _pairs_at_distance(self, d: int) -> List[Tuple[int, int]]:
        pairs: List[Tuple[int, int]] = []
        for p in range(self.n_spatial):
            q = p + d
            if q < self.n_spatial:
                pairs.append((p, q))
        return pairs

    # ------------------------- helpers: state prep and unitaries -------------------------
    def _prepare_hf(self) -> None:
        n_e = int(self.n_electrons)
        n_e = max(0, min(n_e, self.n_spin_orbitals))
        for w in range(n_e):
            qml.PauliX(wires=w)

    def _apply_geminal(self, thetas: List[float], scale: float = 1.0) -> None:
        """Spin-adapted SU(2) geminal via OrbitalRotation on geminal edges."""
        if len(self.gem_edges) == 0:
            return
        for i, (p, q) in enumerate(self.gem_edges):
            pa, pb = self._wires_spatial(p)
            qa, qb = self._wires_spatial(q)
            qml.OrbitalRotation(phi=scale * thetas[i], wires=[pa, pb, qa, qb])

    def _apply_ov_mixer(self, phis: List[float], scale: float = 1.0) -> None:
        if len(self.ov_edges) == 0:
            return
        for i, (p, q) in enumerate(self.ov_edges):
            pa, pb = self._wires_spatial(p)
            qa, qb = self._wires_spatial(q)
            qml.OrbitalRotation(phi=scale * phis[i], wires=[pa, pb, qa, qb])

    def _apply_jz_pair(self, p: int, q: int, gamma: float) -> None:
        """Implement exp(-i gamma (Z_{pα}+Z_{pβ})(Z_{qα}+Z_{qβ})) via four ZZ couplings."""
        pa, pb = self._wires_spatial(p)
        qa, qb = self._wires_spatial(q)
        phi = 2.0 * gamma  # IsingZZ(phi) = exp(-i phi/2 Z⊗Z)
        qml.IsingZZ(phi=phi, wires=[pa, qa])
        qml.IsingZZ(phi=phi, wires=[pa, qb])
        qml.IsingZZ(phi=phi, wires=[pb, qa])
        qml.IsingZZ(phi=phi, wires=[pb, qb])

    def _apply_jz(self, gammas_by_distance: List[float], scale: float = 1.0) -> None:
        if len(self.jz_distances) == 0:
            return
        for idx, d in enumerate(self.jz_distances):
            gamma = scale * gammas_by_distance[idx]
            for (p, q) in self._pairs_at_distance(d):
                self._apply_jz_pair(p, q, gamma)

    def _apply_uz(self, xis: List[float]) -> None:
        if not self.add_final_UZ:
            return
        for p in range(self.n_spatial):
            pa, pb = self._wires_spatial(p)
            phi = 2.0 * xis[p]  # RZ(phi) = exp(-i phi/2 Z)
            qml.RZ(phi=phi, wires=pa)
            qml.RZ(phi=phi, wires=pb)

    # ------------------------- main circuit -------------------------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Apply SBJ-S2-GeminalEcho ansatz.

        Params order per block: [Θ_gem ... | Φ_ov ... | Γ_jz_by_distance ... | Ξ_onsite_Z ...]
        """
        # HF reference
        self._prepare_hf()

        if self.n_params == 0:
            return

        n_g, n_o, n_j, n_z = self.n_gem, self.n_ov, self.n_jz, self.n_uz
        blk_size = n_g + n_o + n_j + n_z

        for b in range(self.n_blocks):
            off = b * blk_size
            # slice params for this block
            thetas = [params[off + i] for i in range(n_g)] if n_g > 0 else []
            phis = [params[off + n_g + i] for i in range(n_o)] if n_o > 0 else []
            gammas = [params[off + n_g + n_o + i] for i in range(n_j)] if n_j > 0 else []
            xis = [params[off + n_g + n_o + n_j + i] for i in range(n_z)] if n_z > 0 else []

            # Echoed block
            # Gem(+1/2 Θ)
            if n_g > 0:
                self._apply_geminal(thetas, scale=0.5)
            # U_OV(+1/2 Φ)
            if n_o > 0:
                self._apply_ov_mixer(phis, scale=0.5)
            # U_JZ(+1/2 Γ)
            if n_j > 0:
                self._apply_jz(gammas_by_distance=gammas, scale=0.5)
            # Gem(-Θ)
            if n_g > 0:
                self._apply_geminal(thetas, scale=-1.0)
            # U_OV(-Φ)
            if n_o > 0:
                self._apply_ov_mixer(phis, scale=-1.0)
            # U_JZ(+1/2 Γ)
            if n_j > 0:
                self._apply_jz(gammas_by_distance=gammas, scale=0.5)
            # Gem(+1/2 Θ)
            if n_g > 0:
                self._apply_geminal(thetas, scale=0.5)
            # U_Z(Ξ)
            if n_z > 0:
                self._apply_uz(xis)
