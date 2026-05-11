from typing import List, Tuple, Optional, cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class FSNONBSU2ExEigIBREcho2FSNAGPparV3(BaseVQEAnsatz):
    """FSN-ONB-SU2 with echo, exchange, and AGP pair transport (v3).

    Features per layer (order):
      1) HF init (once)
      2) OO/VV pre-rotations via spin-adapted Givens (qml.OrbitalRotation)
      3) FSN XY pass with DAH echo: RZ phases -> IsingXY on (α,β) -> RZ phases
      4) Diagonal/Jastrow ZZ (nearest neighbors)
      5) Exchange eigenmode block within local spatial clusters (native XY+ZZ)
      6) Seniority-zero pair transport (qml.DoubleExcitation) on selected (i,a)
      7) Second FSN XY pass (no echo)

    Defaults target high accuracy with bounded resources; all sizes adapt to the Hamiltonian.

    Args:
        device (BaseDevice): device wrapper
        hamiltonian (MolecularHamiltonian): molecular Hamiltonian (use get_* methods only)
        depth (int, optional): number of repeating layers. Default 2.
        cluster_size (int, optional): spatial cluster size for exchange blocks. Default 4.
        r_xy (Optional[int], optional): number of occupied-virtual pairs per layer for FSN passes.
            If None, set adaptively to min(2*occ_spatial, occ_spatial*min(virt_spatial, 2)). Default None.
        r_pair (Optional[int], optional): number of pair-transport (DoubleExcitation) terms per layer.
            If None, set to min(r_xy, n_spatial). Default None.
        include_jastrow (bool, optional): include nearest-neighbor ZZ Jastrow. Default True.
        spin_interleaved (bool, optional): assume interleaved spin ordering (α,β) per spatial orbital. Default True.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        depth: int = 2,
        cluster_size: int = 4,
        r_xy: Optional[int] = None,
        r_pair: Optional[int] = None,
        include_jastrow: bool = True,
        spin_interleaved: bool = True,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)
        self.n_qubits = self.hamiltonian.get_n_qubits()

        # Determine active spin orbitals and electrons using allowed methods only
        try:
            n_spin_orb = self.hamiltonian.get_active_spin_orbitals()
            n_spin_orb = int(n_spin_orb) if n_spin_orb is not None else int(self.n_qubits)
        except Exception:
            n_spin_orb = int(self.n_qubits)
        self.n_spin_orb = max(0, n_spin_orb)

        try:
            n_elec = self.hamiltonian.get_active_electrons()
            if n_elec is None:
                n_elec = self.hamiltonian.get_electrons()
        except Exception:
            n_elec = self.hamiltonian.get_electrons()
        self.n_elec = int(min(max(n_elec, 0), self.n_spin_orb))

        self.spin_interleaved = bool(spin_interleaved)
        self.n_spatial = self.n_spin_orb // 2 if self.spin_interleaved else self.n_spin_orb

        # Closed-shell occupancy assumption for defaults; odd electrons safely clipped
        self.occ_spatial = int(min(self.n_spatial, self.n_elec // (2 if self.spin_interleaved else 1)))
        self.virt_spatial = int(max(self.n_spatial - self.occ_spatial, 0))

        # HF reference state (occupation of first n_elec spin orbitals)
        self.hf_state = qml.numpy.zeros(self.n_spin_orb, dtype=int)
        if self.n_elec > 0:
            self.hf_state[: self.n_elec] = 1

        # Hyperparameters
        self.depth = int(max(depth, 1))
        self.cluster_size = int(max(cluster_size, 1))
        self.include_jastrow = bool(include_jastrow)

        # Generate candidate occupied-virtual pairs; cap r_xy adaptively
        self.xy_pairs: List[Tuple[int, int]] = self._generate_cross_pairs(
            self.occ_spatial, self.virt_spatial
        )
        max_xy = len(self.xy_pairs)
        if r_xy is None:
            # default aims: up to 2 excitations per occupied into nearest virtuals
            target = min(2 * self.occ_spatial, self.occ_spatial * min(self.virt_spatial, 2))
            r_xy_val = min(max_xy, target)
        else:
            r_xy_val = max(min(int(r_xy), max_xy), 0)
        self.r_xy = r_xy_val
        self.xy_pairs = self.xy_pairs[: self.r_xy]

        # Schedule pairs into disjoint steps (FSN-style matchings)
        self.fsn_steps: List[List[Tuple[int, int]]] = self._schedule_disjoint_steps(self.xy_pairs)

        # Pair-transport selection subset
        if r_pair is None:
            r_pair_val = min(self.r_xy, self.n_spatial)
        else:
            r_pair_val = max(min(int(r_pair), self.r_xy), 0)
        self.r_pair = r_pair_val
        self.pair_pairs: List[Tuple[int, int]] = self.xy_pairs[: self.r_pair]

        # Exchange clusters over spatial orbitals (non-overlapping windows)
        self.clusters: List[List[int]] = self._build_clusters(self.n_spatial, self.cluster_size)

        # Jastrow edges (nearest-neighbor spatial)
        self.jastrow_edges: List[Tuple[int, int]] = (
            [(p, p + 1) for p in range(max(self.n_spatial - 1, 0))] if self.include_jastrow and self.n_spatial >= 2 else []
        )

        # Parameter counting per layer
        occ_prerots = max(self.occ_spatial - 1, 0) if self.spin_interleaved and self.n_spatial >= 2 else 0
        virt_prerots = max(self.virt_spatial - 1, 0) if self.spin_interleaved and self.n_spatial >= 2 else 0

        xy_count = len(self.xy_pairs)
        fsn1 = 2 * xy_count  # zeta and theta per pair
        jz = len(self.jastrow_edges)  # one lambda per edge (shared on α/β)
        # Exchange: nearest-neighbor inside each cluster -> one xi per (s, s+1)
        ex_pairs = sum(max(len(cl) - 1, 0) for cl in self.clusters) if self.spin_interleaved else 0
        pair_ops = len(self.pair_pairs)
        eta_local = 1  # one eta per layer applied globally
        fsn2 = xy_count  # one vartheta per pair (second pass)

        self.params_per_layer = occ_prerots + virt_prerots + fsn1 + jz + ex_pairs + pair_ops + eta_local + fsn2
        self.n_params = self.depth * self.params_per_layer

    # ------------------------ helpers ------------------------
    def _alpha_wire(self, s: int) -> Optional[int]:
        if self.spin_interleaved:
            w = 2 * s
            return w if 0 <= w < self.n_spin_orb else None
        else:
            return s if 0 <= s < self.n_spin_orb else None

    def _beta_wire(self, s: int) -> Optional[int]:
        if not self.spin_interleaved:
            return None
        w = 2 * s + 1
        return w if 0 <= w < self.n_spin_orb else None

    def _apply_orbital_rotation(self, phi, s_left: int, s_right: int) -> None:
        if not self.spin_interleaved:
            return
        aL = self._alpha_wire(s_left)
        bL = self._beta_wire(s_left)
        aR = self._alpha_wire(s_right)
        bR = self._beta_wire(s_right)
        if None in (aL, bL, aR, bR):
            return
        qml.OrbitalRotation(phi=phi, wires=[aL, bL, aR, bR])

    def _generate_cross_pairs(self, occ: int, virt: int) -> List[Tuple[int, int]]:
        pairs: List[Tuple[int, int]] = []
        if occ <= 0 or virt <= 0:
            return pairs
        v0 = occ
        # round-robin offsets favor near-boundary virtuals first
        for off in range(virt):
            for i in range(occ):
                a = v0 + (i + off) % virt
                pairs.append((i, a))
        # deduplicate (already unique in this enumeration)
        return pairs

    def _schedule_disjoint_steps(self, pairs: List[Tuple[int, int]]) -> List[List[Tuple[int, int]]]:
        steps: List[List[Tuple[int, int]]] = []
        for p in pairs:
            placed = False
            for step in steps:
                used = set()
                for (u, v) in step:
                    used.add(u)
                    used.add(v)
                if p[0] not in used and p[1] not in used:
                    step.append(p)
                    placed = True
                    break
            if not placed:
                steps.append([p])
        return steps

    def _build_clusters(self, n_spatial: int, cluster_size: int) -> List[List[int]]:
        if n_spatial <= 0:
            return []
        cs = max(cluster_size, 1)
        clusters: List[List[int]] = []
        start = 0
        while start < n_spatial:
            end = min(start + cs, n_spatial)
            clusters.append(list(range(start, end)))
            start = end
        return clusters

    # ------------------------ circuit ------------------------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define FSN-ONB-SU2-ExEig-IBR-Echo-2FSN-AGPpar-v3 ansatz.

        Args:
            params (qml.numpy.ndarray): parameters with shape (n_params,).
        """
        # HF initialization
        if self.n_spin_orb > 0:
            qml.BasisState(state=self.hf_state, wires=range(self.n_spin_orb))

        idx = 0
        for _ in range(self.depth):
            # 1) OO pre-rotations
            if self.spin_interleaved and self.occ_spatial >= 2:
                for s in range(self.occ_spatial - 1):
                    phi = params[idx]
                    idx += 1
                    self._apply_orbital_rotation(phi=phi, s_left=s, s_right=s + 1)

            # 2) VV pre-rotations
            if self.spin_interleaved and self.virt_spatial >= 2:
                v_start = self.occ_spatial
                v_end = self.occ_spatial + self.virt_spatial
                for s in range(v_start, v_end - 1):
                    phi = params[idx]
                    idx += 1
                    self._apply_orbital_rotation(phi=phi, s_left=s, s_right=s + 1)

            # 3) FSN XY pass with DAH echo on disjoint steps
            for step in self.fsn_steps:
                for (u, v) in step:
                    # echo phases (RZ on α and β spin orbitals of u and v)
                    zeta = params[idx]
                    idx += 1
                    ua = self._alpha_wire(u)
                    ub = self._beta_wire(u)
                    va = self._alpha_wire(v)
                    vb = self._beta_wire(v)
                    if ua is not None:
                        qml.RZ(phi=zeta, wires=ua)
                    if ub is not None:
                        qml.RZ(phi=zeta, wires=ub)
                    if va is not None:
                        qml.RZ(phi=zeta, wires=va)
                    if vb is not None:
                        qml.RZ(phi=zeta, wires=vb)
                    # XY
                    theta = params[idx]
                    idx += 1
                    if ua is not None and va is not None:
                        qml.IsingXY(phi=theta, wires=[ua, va])
                    if ub is not None and vb is not None:
                        qml.IsingXY(phi=theta, wires=[ub, vb])
                    # echo phases again
                    if ua is not None:
                        qml.RZ(phi=zeta, wires=ua)
                    if ub is not None:
                        qml.RZ(phi=zeta, wires=ub)
                    if va is not None:
                        qml.RZ(phi=zeta, wires=va)
                    if vb is not None:
                        qml.RZ(phi=zeta, wires=vb)

            # 4) Jastrow ZZ on spatial nearest neighbors
            for (p, q) in self.jastrow_edges:
                lam = params[idx]
                idx += 1
                pa = self._alpha_wire(p)
                pb = self._beta_wire(p)
                qa = self._alpha_wire(q)
                qb = self._beta_wire(q)
                if pa is not None and qa is not None:
                    qml.IsingZZ(phi=lam, wires=[pa, qa])
                if pb is not None and qb is not None:
                    qml.IsingZZ(phi=lam, wires=[pb, qb])

            # 5) Exchange eigenmode block per cluster (neighbor pairs in cluster)
            if self.spin_interleaved:
                for cl in self.clusters:
                    if len(cl) < 2:
                        continue
                    for j in range(len(cl) - 1):
                        sL, sR = cl[j], cl[j + 1]
                        xi = params[idx]
                        idx += 1
                        aL = self._alpha_wire(sL)
                        bL = self._beta_wire(sL)
                        aR = self._alpha_wire(sR)
                        bR = self._beta_wire(sR)
                        # XY on α and β
                        if aL is not None and aR is not None:
                            qml.IsingXY(phi=xi, wires=[aL, aR])
                        if bL is not None and bR is not None:
                            qml.IsingXY(phi=xi, wires=[bL, bR])
                        # ZZ components (spin-diagonal)
                        if aL is not None and aR is not None:
                            qml.IsingZZ(phi=xi, wires=[aL, aR])
                        if bL is not None and bR is not None:
                            qml.IsingZZ(phi=xi, wires=[bL, bR])

            # 6) Seniority-zero pair transport (DoubleExcitation) on selected (i,a)
            for (i_s, a_s) in self.pair_pairs:
                kappa = params[idx]
                idx += 1
                ai = self._alpha_wire(i_s)
                bi = self._beta_wire(i_s)
                aa = self._alpha_wire(a_s)
                ba = self._beta_wire(a_s)
                if None not in (ai, bi, aa, ba):
                    qml.DoubleExcitation(phi=kappa, wires=[ai, bi, aa, ba])

            # 7) Local eta phase across all spin orbitals
            eta = params[idx]
            idx += 1
            for w in range(self.n_spin_orb):
                qml.RZ(phi=eta, wires=w)

            # 8) Second FSN XY pass (no echo)
            for step in self.fsn_steps:
                for (u, v) in step:
                    ua = self._alpha_wire(u)
                    ub = self._beta_wire(u)
                    va = self._alpha_wire(v)
                    vb = self._beta_wire(v)
                    vartheta = params[idx]
                    idx += 1
                    if ua is not None and va is not None:
                        qml.IsingXY(phi=vartheta, wires=[ua, va])
                    if ub is not None and vb is not None:
                        qml.IsingXY(phi=vartheta, wires=[ub, vb])
        # No measurements here
