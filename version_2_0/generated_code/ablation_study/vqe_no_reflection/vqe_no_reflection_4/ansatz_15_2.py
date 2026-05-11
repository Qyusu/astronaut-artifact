from typing import cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
from typing import Dict, List, Tuple, Optional
import math


class ES_ADJ_L1U2F_s3_FLR(BaseVQEAnsatz):
    """EchoSync‑ADJ with Layer‑1 Upair2‑First and Optional XY‑Only Shell‑3 (Final‑Layer CAS‑LR, Kref‑4).

    Device-agnostic, number-of-qubits independent ansatz implementing synchronized XY exchanges,
    asymmetric double Jastrow, Upair2 composites, optional shell-3 XY, per-orbital bridges, and a
    final-layer CAS long-range Jastrow tail. RHF reference state is prepared internally.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        layers: int = 3,
        bj_bins: int = 3,
        kbridge: int = 3,
        cas_size: Optional[int] = None,
        sigma: float = 2.0,
        epsilon_lr: float = 1e-2,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)
        self.n_qubits: int = int(self.hamiltonian.get_n_qubits())

        # Basic counts
        self.m_spatial: int = max(0, self.n_qubits // 2)  # spatial orbitals
        self.L: int = max(1, int(layers))
        self.BJ: int = max(1, int(bj_bins))
        self.kbridge: int = max(0, int(kbridge))
        self.sigma: float = float(sigma)
        self.epsilon_lr: float = float(epsilon_lr)

        # Electrons (prefer active electrons if available)
        try:
            self.n_electrons: int = int(self.hamiltonian.get_active_electrons())
        except Exception:
            self.n_electrons = int(self.hamiltonian.get_electrons())
        self.n_electrons = max(0, min(self.n_qubits, self.n_electrons))

        # Choose CAS size within [4, floor(m/2)] when possible (graceful fallback for small systems)
        max_allowed_cas = max(0, self.m_spatial // 2)
        if cas_size is None:
            if self.m_spatial >= 8:
                default_cas = min(12, max(4, self.m_spatial // 2))
                default_cas = min(default_cas, max_allowed_cas)
            else:
                default_cas = max(1, max_allowed_cas)
            self.mCAS: int = int(default_cas)
        else:
            self.mCAS = int(cas_size)
            if self.m_spatial >= 8:
                self.mCAS = max(4, min(self.mCAS, max_allowed_cas))
            else:
                self.mCAS = max(1, min(self.mCAS, max_allowed_cas))

        # Helpers
        def spatial_wires(p: int) -> Tuple[int, int]:
            return 2 * p, 2 * p + 1

        self._spatial_wires = spatial_wires

        def matching_pairs(m: int, start: int) -> List[Tuple[int, int]]:
            s = start % 2
            return [(i, i + 1) for i in range(s, max(0, m - 1), 2)]

        def matching_pairs_gap(m: int, gap: int, offset: int) -> List[Tuple[int, int]]:
            # Disjoint pairs (i, i+gap) with stride (gap+1)
            off = offset % (gap + 1)
            pairs: List[Tuple[int, int]] = []
            i = off
            while i + gap < m:
                pairs.append((i, i + gap))
                i += gap + 1
            return pairs

        # Layer-wise UB/UA pair sets across all spatial orbitals
        self.UB_pairs_layers: List[List[Tuple[int, int]]] = []
        self.UA_pairs_layers: List[List[Tuple[int, int]]] = []
        for ell in range(self.L):
            ub_a = matching_pairs(self.m_spatial, start=ell)
            ub_b = matching_pairs(self.m_spatial, start=ell + 1)
            ua_a = matching_pairs(self.m_spatial, start=ell + 1)
            ua_b = matching_pairs(self.m_spatial, start=ell)
            self.UB_pairs_layers.append(ub_a + ub_b)
            self.UA_pairs_layers.append(ua_a + ua_b)

        # Upair2 CAS shells (s=1,2) per layer inside CAS window
        self.Upair2_pairs_layers: List[Tuple[List[Tuple[int, int]], List[Tuple[int, int]]]] = []
        for ell in range(self.L):
            s1 = matching_pairs(self.mCAS, start=ell)
            s2 = matching_pairs(self.mCAS, start=ell + 1)
            self.Upair2_pairs_layers.append((s1, s2))

        # Optional shell-3 (XY-only) per layer when mCAS >= 8; sparse gap=2 matching
        self.has_shell3: bool = self.mCAS >= 8
        self.S3_pairs_layers: List[List[Tuple[int, int]]] = []
        if self.has_shell3:
            for ell in range(self.L):
                pairs_s3 = matching_pairs_gap(self.mCAS, gap=2, offset=ell)
                self.S3_pairs_layers.append(pairs_s3)
        else:
            self.S3_pairs_layers = [[] for _ in range(self.L)]

        # Build synchronized spatial pair sets P_spatial^(ell)
        self.P_spatial_layers: List[List[Tuple[int, int]]] = []
        for ell in range(self.L):
            s1, s2 = self.Upair2_pairs_layers[ell]
            base_set = set(self.UA_pairs_layers[ell]) | set(self.UB_pairs_layers[ell]) | set(s1) | set(s2)
            if ell >= 1 and self.has_shell3:
                base_set |= set(self.S3_pairs_layers[ell])
            pairs_sorted = sorted({(min(p, q), max(p, q)) for (p, q) in base_set})
            self.P_spatial_layers.append(pairs_sorted)

        # Bridge neighbors (environment outside CAS) with normalized weights per P
        self.bridge_neighbors: Dict[int, List[Tuple[int, float]]] = {}
        for P in range(self.mCAS):
            candidates: List[Tuple[int, int]] = [
                (Q, abs(Q - P)) for Q in range(self.m_spatial) if Q != P and not (0 <= Q < self.mCAS)
            ]
            candidates.sort(key=lambda t: t[1])
            top = candidates[: max(0, self.kbridge)]
            raw: List[Tuple[int, float]] = []
            for Q, d in top:
                w = (1.0 / (d + 1e-3)) + 0.3 * math.exp(-float(d) / self.sigma)
                raw.append((Q, float(w)))
            norm = sum(w for _, w in raw) if raw else 1.0
            self.bridge_neighbors[P] = [(Q, (w / norm) if norm != 0.0 else 0.0) for Q, w in raw]

        # RHF occupation data and geminal seeds
        self.occ_spatial: int = min(self.m_spatial, max(0, self.n_electrons // 2))
        self.occ_in_CAS: int = min(self.occ_spatial, self.mCAS)
        self.virt_in_CAS: int = max(0, self.mCAS - self.occ_in_CAS)
        self.Kref: int = min(4, self.occ_in_CAS, self.virt_in_CAS)
        self.geminal_pairs: List[Tuple[int, int]] = [
            (i, self.occ_in_CAS + i) for i in range(self.Kref)
        ]

        # Parameter indexing and total count
        self.slices: Dict[str, object] = {}
        idx = 0

        # Geminal parameters
        self.slices["gem_gamma"] = slice(idx, idx + self.Kref)
        idx += self.Kref
        self.slices["gem_delta"] = slice(idx, idx + self.Kref)
        idx += self.Kref

        # UB per-layer per-pair angles
        self.UB_slices: List[slice] = []
        for ell in range(self.L):
            n = len(self.UB_pairs_layers[ell])
            self.UB_slices.append(slice(idx, idx + n))
            idx += n
        self.slices["UB_layers"] = self.UB_slices

        # Upair2 scalars per layer (eta1, zeta1, eta2, zeta2)
        self.Upair2_slices: List[Dict[str, int]] = []
        for _ in range(self.L):
            block = {"eta1": idx, "zeta1": idx + 1, "eta2": idx + 2, "zeta2": idx + 3}
            self.Upair2_slices.append(block)
            idx += 4
        self.slices["Upair2_layers"] = self.Upair2_slices

        # Optional shell-3 single XY angle per layer
        self.S3_idx_per_layer: List[Optional[int]] = []
        if self.has_shell3:
            for _ in range(self.L):
                self.S3_idx_per_layer.append(idx)
                idx += 1
        else:
            self.S3_idx_per_layer = [None for _ in range(self.L)]
        self.slices["S3_layers"] = self.S3_idx_per_layer

        # UA per-layer per-pair angles
        self.UA_slices: List[slice] = []
        for ell in range(self.L):
            n = len(self.UA_pairs_layers[ell])
            self.UA_slices.append(slice(idx, idx + n))
            idx += n
        self.slices["UA_layers"] = self.UA_slices

        # Asymmetric double-Jastrow (shared across layers)
        self.slices["lambda_pre"] = slice(idx, idx + self.BJ)
        idx += self.BJ
        self.slices["lambda_post"] = slice(idx, idx + self.BJ)
        idx += self.BJ

        # Bridge parameters per CAS orbital (shared)
        self.slices["Theta_bridge"] = slice(idx, idx + self.mCAS)
        idx += self.mCAS
        self.slices["Lambda_bridge"] = slice(idx, idx + self.mCAS)
        idx += self.mCAS

        # Final layer CAS-LR parameter
        self.slices["mu_cas"] = idx
        idx += 1

        self.n_params: int = idx

    # ---------------------------- Gate helpers ----------------------------
    def _apply_xy_spin_restricted(self, p: int, q: int, angle: float) -> None:
        up_p, dn_p = self._spatial_wires(p)
        up_q, dn_q = self._spatial_wires(q)
        qml.IsingXY(phi=-2.0 * angle, wires=[up_p, up_q])
        qml.IsingXY(phi=-2.0 * angle, wires=[dn_p, dn_q])

    def _exp_i_kappa_nn(self, w1: int, w2: int, kappa: float) -> None:
        qml.RZ(phi=kappa / 2.0, wires=w1)
        qml.RZ(phi=kappa / 2.0, wires=w2)
        qml.IsingZZ(phi=-kappa / 2.0, wires=[w1, w2])

    def _apply_density_onsite(self, p: int, angle: float) -> None:
        up_p, dn_p = self._spatial_wires(p)
        self._exp_i_kappa_nn(up_p, dn_p, angle)

    def _apply_density_between_spatial(self, p: int, q: int, angle: float) -> None:
        up_p, dn_p = self._spatial_wires(p)
        up_q, dn_q = self._spatial_wires(q)
        self._exp_i_kappa_nn(up_p, up_q, angle)
        self._exp_i_kappa_nn(up_p, dn_q, angle)
        self._exp_i_kappa_nn(dn_p, up_q, angle)
        self._exp_i_kappa_nn(dn_p, dn_q, angle)

    def _bin_index(self, dist: int) -> int:
        return max(0, min(self.BJ - 1, int(dist) - 1))

    # ---------------------------- Circuit ----------------------------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the ES-ADJ-L1U2F-s3-FLR ansatz.

        Args:
            params (qml.numpy.ndarray): parameters to be optimized. The shape is (n_params,).
        """
        # RHF reference preparation
        for w in range(self.n_electrons):
            qml.PauliX(wires=w)

        # Broadened geminal seed
        if self.Kref > 0:
            s_gamma = self.slices["gem_gamma"]
            s_delta = self.slices["gem_delta"]
            gamma_vals = params[s_gamma]
            delta_vals = params[s_delta]
            for k, (po, pv) in enumerate(self.geminal_pairs):
                g = gamma_vals[k]
                dlt = delta_vals[k]
                self._apply_xy_spin_restricted(po, pv, g)
                self._apply_density_onsite(po, dlt)
                self._apply_density_onsite(pv, dlt)

        # Shared parameters
        lambda_pre = params[self.slices["lambda_pre"]]
        lambda_post = params[self.slices["lambda_post"]]
        Theta_bridge = params[self.slices["Theta_bridge"]]
        Lambda_bridge = params[self.slices["Lambda_bridge"]]

        # Layers
        for ell in range(self.L):
            # UB
            ub_slice = self.UB_slices[ell]
            ub_angles = params[ub_slice]
            for j, (p, q) in enumerate(self.UB_pairs_layers[ell]):
                self._apply_xy_spin_restricted(p, q, ub_angles[j])

            P_spatial = self.P_spatial_layers[ell]

            if ell == 0:
                # Upair2 s=1,2
                up2 = self.Upair2_slices[ell]
                s1, s2 = self.Upair2_pairs_layers[ell]
                eta1 = params[up2["eta1"]]
                z1 = params[up2["zeta1"]]
                eta2 = params[up2["eta2"]]
                z2 = params[up2["zeta2"]]
                for (p, q) in s1:
                    self._apply_xy_spin_restricted(p, q, eta1)
                    self._apply_density_onsite(p, z1)
                    self._apply_density_onsite(q, z1)
                for (p, q) in s2:
                    self._apply_xy_spin_restricted(p, q, eta2)
                    self._apply_density_onsite(p, z2)
                    self._apply_density_onsite(q, z2)

                # UJpre on P_spatial^(1)
                for (p, q) in P_spatial:
                    d = abs(p - q)
                    if d <= 0:
                        continue
                    b = self._bin_index(d)
                    self._apply_density_between_spatial(p, q, lambda_pre[b])

                # Ubridge
                for P in range(self.mCAS):
                    thetaP = Theta_bridge[P]
                    lambdaP = Lambda_bridge[P]
                    for Q, w in self.bridge_neighbors.get(P, []):
                        if w == 0.0:
                            continue
                        self._apply_xy_spin_restricted(P, Q, thetaP * w)
                        self._apply_density_between_spatial(P, Q, lambdaP * w)

                # UA
                ua_slice = self.UA_slices[ell]
                ua_angles = params[ua_slice]
                for j, (p, q) in enumerate(self.UA_pairs_layers[ell]):
                    self._apply_xy_spin_restricted(p, q, ua_angles[j])

                # UJpost
                for (p, q) in P_spatial:
                    d = abs(p - q)
                    if d <= 0:
                        continue
                    b = self._bin_index(d)
                    self._apply_density_between_spatial(p, q, lambda_post[b])

            else:
                # ell >= 1
                # UJpre
                for (p, q) in P_spatial:
                    d = abs(p - q)
                    if d <= 0:
                        continue
                    b = self._bin_index(d)
                    self._apply_density_between_spatial(p, q, lambda_pre[b])

                # Upair2 s=1,2
                up2 = self.Upair2_slices[ell]
                s1, s2 = self.Upair2_pairs_layers[ell]
                eta1 = params[up2["eta1"]]
                z1 = params[up2["zeta1"]]
                eta2 = params[up2["eta2"]]
                z2 = params[up2["zeta2"]]
                for (p, q) in s1:
                    self._apply_xy_spin_restricted(p, q, eta1)
                    self._apply_density_onsite(p, z1)
                    self._apply_density_onsite(q, z1)
                for (p, q) in s2:
                    self._apply_xy_spin_restricted(p, q, eta2)
                    self._apply_density_onsite(p, z2)
                    self._apply_density_onsite(q, z2)

                # Optional shell-3 XY-only
                if self.has_shell3:
                    idx_s3 = self.S3_idx_per_layer[ell]
                    if idx_s3 is not None:
                        eta3 = params[idx_s3]
                        for (p, q) in self.S3_pairs_layers[ell]:
                            self._apply_xy_spin_restricted(p, q, eta3)

                # Ubridge
                for P in range(self.mCAS):
                    thetaP = Theta_bridge[P]
                    lambdaP = Lambda_bridge[P]
                    for Q, w in self.bridge_neighbors.get(P, []):
                        if w == 0.0:
                            continue
                        self._apply_xy_spin_restricted(P, Q, thetaP * w)
                        self._apply_density_between_spatial(P, Q, lambdaP * w)

                # UA
                ua_slice = self.UA_slices[ell]
                ua_angles = params[ua_slice]
                for j, (p, q) in enumerate(self.UA_pairs_layers[ell]):
                    self._apply_xy_spin_restricted(p, q, ua_angles[j])

                # UJpost
                for (p, q) in P_spatial:
                    d = abs(p - q)
                    if d <= 0:
                        continue
                    b = self._bin_index(d)
                    self._apply_density_between_spatial(p, q, lambda_post[b])

                # Final-layer CAS-LR tail
                if ell == self.L - 1 and self.mCAS > 0:
                    mu = params[self.slices["mu_cas"]]
                    for P in range(self.mCAS):
                        for Q in range(P + 1, self.mCAS):
                            d = abs(P - Q)
                            if d >= 3:
                                k = 1.0 / ((float(d) + self.epsilon_lr) ** 2)
                                self._apply_density_between_spatial(P, Q, mu * k)
        # End of circuit
