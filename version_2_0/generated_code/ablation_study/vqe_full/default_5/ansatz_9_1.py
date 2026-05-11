from typing import List, Tuple, Optional, cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class ONBSU2ExEigIBR2XYAGPparV3(BaseVQEAnsatz):
    """ONB-SU2 ExEig with shared sparse U_diag merging and robust edge-case rules (v3).

    Hardware-efficient, size-adaptive chemistry ansatz with:
      - HF initialization
      - OO/VV pre-rotations (spin-adapted Givens via OrbitalRotation)
      - Two XY (SU(2)) passes across selected occupied-virtual pairs
      - Shared U_diag block per spatial cluster (forward Givens -> diagonal phases -> uncompute)
      - Seniority-zero (pair-conserving) DoubleExcitations on selected pairs
      - Local ZZ-Jastrow on spatial nearest neighbors

    Args:
        device (BaseDevice): backend device wrapper
        hamiltonian (MolecularHamiltonian): molecular Hamiltonian (methods used via get_* only)
        depth (int, optional): number of repeating layers L. Default 2.
        cluster_size (int, optional): spatial-cluster size used for shared U_diag. Default 4.
        r_xy (Optional[int], optional): number of occupied-virtual pairs used in each XY pass. If None, set adaptively. Default None.
        r_pair (Optional[int], optional): number of pair-conserving DoubleExcitation pairs per layer. If None, set adaptively. Default None.
        include_jastrow (bool, optional): include nearest-neighbor ZZ Jastrow terms. Default True.
        second_xy (bool, optional): include a second XY pass after ExEig/Jastrow. Default True.
        enable_agp_pair (bool, optional): enable seniority-zero pair transport via DoubleExcitation. Default True.
        spin_interleaved (bool, optional): assume interleaved spin-orbital ordering (alpha, beta) per spatial orbital. Default True.

        The remaining values set defaults for the merging heuristics (not explicitly used in this compact implementation
        but exposed for compatibility/tuning):
        eps_supp (float, optional): support threshold for small-amplitude pruning. Default 1e-3.
        tau_cluster (float, optional): cluster overlap threshold. Default 0.25.
        t_sparsity (int, optional): sparsity cap per reflector. Default 4.
        delta_orth (float, optional): allowed QR residual for approximate orthogonalization. Default 1e-3.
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
        second_xy: bool = True,
        enable_agp_pair: bool = True,
        spin_interleaved: bool = True,
        eps_supp: float = 1e-3,
        tau_cluster: float = 0.25,
        t_sparsity: int = 4,
        delta_orth: float = 1e-3,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)
        self.n_qubits = self.hamiltonian.get_n_qubits()

        # System sizes
        try:
            n_spin_orb = self.hamiltonian.get_active_spin_orbitals()
            if n_spin_orb is None or int(n_spin_orb) <= 0:
                n_spin_orb = self.n_qubits
        except Exception:
            n_spin_orb = self.n_qubits
        self.n_spin_orb = int(n_spin_orb)

        try:
            n_elec = self.hamiltonian.get_active_electrons()
            if n_elec is None or int(n_elec) < 0:
                n_elec = self.hamiltonian.get_electrons()
        except Exception:
            n_elec = self.hamiltonian.get_electrons()
        self.n_elec = int(min(max(n_elec, 0), self.n_spin_orb))

        # Spatial orbitals (assume interleaved spin ordering if enabled)
        self.spin_interleaved = bool(spin_interleaved)
        self.n_spatial = self.n_spin_orb // 2 if self.spin_interleaved else self.n_spin_orb

        # Occupied/virtual spatial counts (closed-shell by default; odd electron ignored for pair ops)
        self.occ_spatial = int(min(self.n_spatial, self.n_elec // (2 if self.spin_interleaved else 1)))
        self.virt_spatial = int(max(self.n_spatial - self.occ_spatial, 0))

        # HF reference state bitstring
        self.hf_state = qml.numpy.zeros(self.n_spin_orb, dtype=int)
        if self.n_elec > 0:
            self.hf_state[: self.n_elec] = 1

        # Hyperparameters
        self.depth = int(max(depth, 1))
        self.cluster_size = int(max(cluster_size, 1))
        self.include_jastrow = bool(include_jastrow)
        self.second_xy = bool(second_xy)
        self.enable_agp_pair = bool(enable_agp_pair)
        self.eps_supp = float(eps_supp)
        self.tau_cluster = float(tau_cluster)
        self.t_sparsity = int(max(t_sparsity, 1))
        self.delta_orth = float(delta_orth)

        # XY pairs per layer (adaptive default)
        max_xy_pairs = self.occ_spatial * self.virt_spatial
        if r_xy is None:
            cap_xy = 2 * self.n_spatial
            r_xy_val = min(max_xy_pairs, cap_xy) if max_xy_pairs > 0 else 0
        else:
            r_xy_val = max(min(int(r_xy), max_xy_pairs), 0)
        self.r_xy = r_xy_val

        # Pair-conserving DoubleExcitations per layer (adaptive default)
        if r_pair is None:
            r_pair_val = min(self.r_xy, self.n_spatial) if self.enable_agp_pair else 0
        else:
            r_pair_val = max(min(int(r_pair), self.r_xy), 0) if self.enable_agp_pair else 0
        self.r_pair = r_pair_val

        # Precompute wiring helpers
        self.xy_pairs: List[Tuple[int, int]] = self._generate_xy_pairs(self.occ_spatial, self.virt_spatial, self.r_xy)
        self.pair_pairs: List[Tuple[int, int]] = self.xy_pairs[: self.r_pair]
        self.clusters: List[List[int]] = self._build_clusters(self.n_spatial, self.cluster_size)
        self.jastrow_edges: List[Tuple[int, int]] = (
            [(p, p + 1) for p in range(max(self.n_spatial - 1, 0))] if self.include_jastrow and self.n_spatial >= 2 else []
        )

        # Per-layer parameter counts
        occ_prerots = max(self.occ_spatial - 1, 0) if self.spin_interleaved and self.n_spatial >= 2 else 0
        virt_prerots = max(self.virt_spatial - 1, 0) if self.spin_interleaved and self.n_spatial >= 2 else 0
        xy1 = len(self.xy_pairs)
        ex_diag = 0
        for cl in self.clusters:
            if len(cl) >= 2:
                ex_diag += (len(cl) - 1)  # forward chain
                ex_diag += len(cl)        # diagonal phases
                # uncompute uses same angles (no new params)
            elif len(cl) == 1:
                ex_diag += 1  # only one diagonal phase
        pair_ops = len(self.pair_pairs)
        jz = len(self.jastrow_edges)
        xy2 = len(self.xy_pairs) if self.second_xy else 0

        self.params_per_layer = occ_prerots + virt_prerots + xy1 + ex_diag + pair_ops + jz + xy2
        self.n_params = self.depth * self.params_per_layer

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

    def _generate_xy_pairs(self, occ: int, virt: int, cap: int) -> List[Tuple[int, int]]:
        pairs: List[Tuple[int, int]] = []
        if occ <= 0 or virt <= 0 or cap <= 0:
            return pairs
        v0 = occ
        for off in range(virt):
            if len(pairs) >= cap:
                break
            for i in range(occ):
                a = v0 + (i + off) % virt
                pairs.append((i, a))
                if len(pairs) >= cap:
                    break
        return pairs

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

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the ONB-SU2-ExEig-IBR-2XY-AGPpar-v3 circuit.

        Args:
            params (qml.numpy.ndarray): shape (n_params,). Do not reassign this array.
        """
        # HF initialization
        if self.n_spin_orb > 0:
            qml.BasisState(state=self.hf_state, wires=range(self.n_spin_orb))

        idx = 0
        for _ in range(self.depth):
            # OO pre-rotations (neighbor Givens inside occupied block)
            if self.spin_interleaved and self.occ_spatial >= 2:
                for s in range(self.occ_spatial - 1):
                    phi = params[idx]
                    idx += 1
                    self._apply_orbital_rotation(phi=phi, s_left=s, s_right=s + 1)

            # VV pre-rotations (neighbor Givens inside virtual block)
            if self.spin_interleaved and self.virt_spatial >= 2:
                v_start = self.occ_spatial
                v_end = self.occ_spatial + self.virt_spatial
                for s in range(v_start, v_end - 1):
                    phi = params[idx]
                    idx += 1
                    self._apply_orbital_rotation(phi=phi, s_left=s, s_right=s + 1)

            # First XY pass (spin-adapted singles across selected (i,a) pairs)
            for (i_s, a_s) in self.xy_pairs:
                phi = params[idx]
                idx += 1
                ai = self._alpha_wire(i_s)
                aa = self._alpha_wire(a_s)
                bi = self._beta_wire(i_s)
                ba = self._beta_wire(a_s)
                if ai is not None and aa is not None:
                    qml.SingleExcitation(phi=phi, wires=[ai, aa])
                if bi is not None and ba is not None:
                    qml.SingleExcitation(phi=phi, wires=[bi, ba])

            # Shared U_diag per cluster: forward Givens -> diag RZ per spatial -> uncompute
            for cl in self.clusters:
                if len(cl) == 0:
                    continue
                forward_angles: List = []
                if len(cl) >= 2:
                    for j in range(len(cl) - 1):
                        phi = params[idx]
                        idx += 1
                        forward_angles.append(phi)
                        self._apply_orbital_rotation(phi=phi, s_left=cl[j], s_right=cl[j + 1])
                # diagonal phases in aligned frame
                for s in cl:
                    lam = params[idx]
                    idx += 1
                    a = self._alpha_wire(s)
                    b = self._beta_wire(s)
                    if a is not None:
                        qml.RZ(phi=lam, wires=a)
                    if b is not None:
                        qml.RZ(phi=lam, wires=b)
                # uncompute
                if len(cl) >= 2:
                    for j in reversed(range(len(cl) - 1)):
                        phi = -forward_angles[j]
                        self._apply_orbital_rotation(phi=phi, s_left=cl[j], s_right=cl[j + 1])

            # Seniority-zero pair transport (DoubleExcitation)
            if self.enable_agp_pair and len(self.pair_pairs) > 0:
                for (i_s, a_s) in self.pair_pairs:
                    phi = params[idx]
                    idx += 1
                    ai = self._alpha_wire(i_s)
                    bi = self._beta_wire(i_s)
                    aa = self._alpha_wire(a_s)
                    ba = self._beta_wire(a_s)
                    if None not in (ai, bi, aa, ba):
                        qml.DoubleExcitation(phi=phi, wires=[ai, bi, aa, ba])

            # Jastrow ZZ on spatial nearest neighbors (spin-diagonal)
            for (p, q) in self.jastrow_edges:
                theta = params[idx]
                idx += 1
                ap = self._alpha_wire(p)
                aq = self._alpha_wire(q)
                bp = self._beta_wire(p)
                bq = self._beta_wire(q)
                if ap is not None and aq is not None:
                    qml.PauliRot(theta=theta, pauli_word="ZZ", wires=[ap, aq])
                if bp is not None and bq is not None:
                    qml.PauliRot(theta=theta, pauli_word="ZZ", wires=[bp, bq])

            # Second XY pass
            if self.second_xy:
                for (i_s, a_s) in self.xy_pairs:
                    phi = params[idx]
                    idx += 1
                    ai = self._alpha_wire(i_s)
                    aa = self._alpha_wire(a_s)
                    bi = self._beta_wire(i_s)
                    ba = self._beta_wire(a_s)
                    if ai is not None and aa is not None:
                        qml.SingleExcitation(phi=phi, wires=[ai, aa])
                    if bi is not None and ba is not None:
                        qml.SingleExcitation(phi=phi, wires=[bi, ba])
        # No measurements here