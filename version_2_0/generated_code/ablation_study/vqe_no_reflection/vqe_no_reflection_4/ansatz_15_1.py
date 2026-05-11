from typing import Dict, List, Sequence, Tuple, cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math


class ES_ADJ_L1U2F_FLR_K4(BaseVQEAnsatz):
    """EchoSync‑ADJ with Layer‑1 Upair2‑First, Final‑Layer CAS‑LR, and Broadened Geminal (ES‑ADJ‑L1U2F‑FLR‑K4).

    Independent of the number of qubits. Spin-restricted XY exchanges, spin-summed density Jastrow,
    Upair2 composites, environment bridges, and a final long-range CAS Jastrow tail.

    Default hyperparameters are chosen to balance expressivity and stability.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        layers: int = 3,
        bj_bins: int = 3,
        kbridge: int = 3,
        cas_size: int | None = None,
        sigma: float = 2.0,
        epsilon_lr: float = 1e-2,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)
        self.n_qubits: int = self.hamiltonian.get_n_qubits()

        # Basic derived quantities
        self.m_spatial: int = max(0, self.n_qubits // 2)  # number of spatial orbitals
        self.L: int = max(1, int(layers))
        self.BJ: int = max(1, int(bj_bins))
        self.kbridge: int = max(0, int(kbridge))
        self.sigma: float = float(sigma)
        self.epsilon_lr: float = float(epsilon_lr)

        # Active electrons and RHF reference occupation estimation (alpha-beta interleaved)
        # Use active electrons if available; fallback implicitly fine if equals total electrons.
        try:
            self.n_electrons: int = int(self.hamiltonian.get_active_electrons())
        except Exception:
            self.n_electrons = int(self.hamiltonian.get_electrons())
        self.n_electrons = max(0, min(self.n_qubits, self.n_electrons))

        # Determine CAS size automatically if not provided: 4 <= mCAS <= floor(m/2) when possible.
        # For small systems, ensure 1 <= mCAS <= floor(m/2).
        max_allowed_cas = max(0, self.m_spatial // 2)
        if cas_size is None:
            if self.m_spatial >= 8:
                # prefer half-window for robust accuracy
                default_cas = max(4, min(12, self.m_spatial // 2))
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

        # Spatial-to-wire helper (interleaved spin ordering)
        # For spatial index p: wires are (2p, 2p+1)
        def spatial_wires(p: int) -> Tuple[int, int]:
            return 2 * p, 2 * p + 1

        self._spatial_wires = spatial_wires

        # Construct disjoint matchings across spatial orbitals with parity offset
        def matching_pairs(m: int, start: int) -> List[Tuple[int, int]]:
            start = start % 2
            return [(i, i + 1) for i in range(start, max(0, m - 1), 2)]

        # Per-layer A/B exchange matchings (use echo-like alternating parity)
        self.UA_pairs_layers: List[List[Tuple[int, int]]] = []  # per layer list of ordered pairs
        self.UB_pairs_layers: List[List[Tuple[int, int]]] = []
        for ell in range(self.L):
            # UB: two disjoint matchings, parity depends on layer index
            b_even = matching_pairs(self.m_spatial, start=ell)
            b_odd = matching_pairs(self.m_spatial, start=ell + 1)
            # UA: staggered relative to UB for echo-synchronization
            a_even = matching_pairs(self.m_spatial, start=ell + 1)
            a_odd = matching_pairs(self.m_spatial, start=ell)
            self.UB_pairs_layers.append(b_even + b_odd)
            self.UA_pairs_layers.append(a_even + a_odd)

        # Upair2 CAS pairings per layer: two shells with complementary parity inside CAS window
        self.Upair2_pairs_layers: List[Tuple[List[Tuple[int, int]], List[Tuple[int, int]]]] = []
        for ell in range(self.L):
            s1 = matching_pairs(self.mCAS, start=ell)
            s2 = matching_pairs(self.mCAS, start=ell + 1)
            self.Upair2_pairs_layers.append((s1, s2))

        # P_spatial per layer = union of UA, UB, and Upair2 pairs (in spatial indices)
        self.P_spatial_layers: List[List[Tuple[int, int]]] = []
        for ell in range(self.L):
            s1, s2 = self.Upair2_pairs_layers[ell]
            union_set = set(self.UA_pairs_layers[ell]) | set(self.UB_pairs_layers[ell]) | set(s1) | set(s2)
            # ensure consistent ordering
            self.P_spatial_layers.append(sorted(list(union_set)))

        # Bridge neighbors: for each CAS spatial orbital P in [0, mCAS-1], choose kbridge neighbors from environment
        self.bridge_neighbors: Dict[int, List[Tuple[int, float]]] = {}
        env_indices = [q for q in range(self.m_spatial) if q < 0 or q >= self.mCAS]
        for P in range(self.mCAS):
            # distances and raw weights (size-extensive normalization per P)
            candidates: List[Tuple[int, int]] = [(Q, abs(Q - P)) for Q in range(self.m_spatial) if Q != P and Q not in range(self.mCAS)]
            candidates.sort(key=lambda t: t[1])
            top = candidates[: max(0, self.kbridge)]
            raw_w = []
            for Q, d in top:
                # blended heuristic weight: inverse-distance plus short-range exponential
                w = (1.0 / (d + 1e-3)) + 0.3 * math.exp(-float(d) / self.sigma)
                raw_w.append((Q, float(w)))
            s = sum(w for _, w in raw_w) if raw_w else 1.0
            self.bridge_neighbors[P] = [(Q, (w / s) if s != 0.0 else 0.0) for Q, w in raw_w]

        # RHF occupation: number of occupied spatial orbitals
        self.occ_spatial: int = min(self.m_spatial, max(0, self.n_electrons // 2))
        self.occ_in_CAS: int = min(self.occ_spatial, self.mCAS)
        self.virt_in_CAS: int = max(0, self.mCAS - self.occ_in_CAS)

        # Geminal reference pairs inside CAS (occupied -> virtual), up to Kref = min(4, occ_in_CAS, virt_in_CAS)
        self.Kref: int = min(4, self.occ_in_CAS, self.virt_in_CAS)
        self.geminal_pairs: List[Tuple[int, int]] = [
            (i, self.occ_in_CAS + i) for i in range(self.Kref)
        ]

        # Parameter bookkeeping and total count
        self.slices: Dict[str, object] = {}
        idx = 0

        # Geminal parameters: gamma (XY) and delta (on-site density) per ref pair
        self.slices["gem_gamma"] = slice(idx, idx + self.Kref)
        idx += self.Kref
        self.slices["gem_delta"] = slice(idx, idx + self.Kref)
        idx += self.Kref

        # UB exchange angles per layer (spin-restricted, per spatial pair)
        self.UB_slices: List[slice] = []
        for ell in range(self.L):
            n = len(self.UB_pairs_layers[ell])
            self.UB_slices.append(slice(idx, idx + n))
            idx += n
        self.slices["UB_layers"] = self.UB_slices

        # Upair2 angles per layer: eta1, zeta1, eta2, zeta2 (4 real scalars per layer)
        self.Upair2_slices: List[Dict[str, int]] = []
        for _ in range(self.L):
            block = {"eta1": idx, "zeta1": idx + 1, "eta2": idx + 2, "zeta2": idx + 3}
            self.Upair2_slices.append(block)
            idx += 4
        self.slices["Upair2_layers"] = self.Upair2_slices

        # UA exchange angles per layer (spin-restricted, per spatial pair)
        self.UA_slices: List[slice] = []
        for ell in range(self.L):
            n = len(self.UA_pairs_layers[ell])
            self.UA_slices.append(slice(idx, idx + n))
            idx += n
        self.slices["UA_layers"] = self.UA_slices

        # Asymmetric double-Jastrow (bins shared across layers)
        self.slices["lambda_pre"] = slice(idx, idx + self.BJ)
        idx += self.BJ
        self.slices["lambda_post"] = slice(idx, idx + self.BJ)
        idx += self.BJ

        # Bridge parameters per CAS orbital (shared across layers)
        self.slices["Theta_bridge"] = slice(idx, idx + self.mCAS)
        idx += self.mCAS
        self.slices["Lambda_bridge"] = slice(idx, idx + self.mCAS)
        idx += self.mCAS

        # Final layer CAS-LR single parameter
        self.slices["mu_cas"] = idx
        idx += 1

        self.n_params: int = idx

    # ---------------------------- Helpers (gate primitives) ----------------------------
    def _apply_xy_spin_restricted(self, p: int, q: int, angle: float) -> None:
        up_p, dn_p = self._spatial_wires(p)
        up_q, dn_q = self._spatial_wires(q)
        # qml.IsingXY implements exp(i*phi/4*(XX+YY)); target exp(-i*eta/2*(XX+YY)) -> phi = -2*eta
        qml.IsingXY(phi=-2.0 * angle, wires=[up_p, up_q])
        qml.IsingXY(phi=-2.0 * angle, wires=[dn_p, dn_q])

    def _exp_i_kappa_nn(self, w1: int, w2: int, kappa: float) -> None:
        # e^{i kappa n1 n2} = e^{i kappa/4} RZ(kappa/2)_1 RZ(kappa/2)_2 ZZ(-kappa/2) (global phase ignored)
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
        # Distance binning: bin = min(BJ-1, dist-1); maps d=1->0, d=2->1, d>=BJ->BJ-1
        return max(0, min(self.BJ - 1, int(dist) - 1))

    # ---------------------------- Main circuit ----------------------------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the ES-ADJ-L1U2F-FLR-K4 ansatz circuit.

        Args:
            params (qml.numpy.ndarray): parameters to be optimized. The shape is (n_params,).
        """
        # 1) Prepare RHF reference |Phi_RHF>: fill first n_electrons spin-orbitals
        for w in range(self.n_electrons):
            qml.PauliX(wires=w)

        # 2) Apply broadened geminal seed on up to Kref occ-virt pairs inside CAS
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

        # Pre/post Jastrow shared parameters
        lambda_pre = params[self.slices["lambda_pre"]]
        lambda_post = params[self.slices["lambda_post"]]

        # Bridge shared parameters
        Theta_bridge = params[self.slices["Theta_bridge"]]
        Lambda_bridge = params[self.slices["Lambda_bridge"]]

        # 3) Layered structure
        for ell in range(self.L):
            # UB block first in every layer
            ub_slice = self.UB_slices[ell]
            ub_angles = params[ub_slice]
            ub_pairs = self.UB_pairs_layers[ell]
            for j, (p, q) in enumerate(ub_pairs):
                self._apply_xy_spin_restricted(p, q, ub_angles[j])

            # Build synchronized spatial pair set P_spatial^(ell)
            P_spatial = self.P_spatial_layers[ell]

            # Layer 1 ordering: UB -> Upair2 -> UJpre -> Ubridge -> UA -> UJpost
            # Layers 2..L-1:   UB -> UJpre -> Upair2 -> Ubridge -> UA -> UJpost
            # Final layer L:   UB -> UJpre -> Upair2 -> Ubridge -> UA -> UJpost -> CAS-LR

            if ell == 0:
                # Upair2 (shells 1 and 2)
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

                # Ubridge (XY + density) with weights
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
                ua_pairs = self.UA_pairs_layers[ell]
                for j, (p, q) in enumerate(ua_pairs):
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
                # UJpre first
                for (p, q) in P_spatial:
                    d = abs(p - q)
                    if d <= 0:
                        continue
                    b = self._bin_index(d)
                    self._apply_density_between_spatial(p, q, lambda_pre[b])

                # Upair2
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
                ua_pairs = self.UA_pairs_layers[ell]
                for j, (p, q) in enumerate(ua_pairs):
                    self._apply_xy_spin_restricted(p, q, ua_angles[j])

                # UJpost
                for (p, q) in P_spatial:
                    d = abs(p - q)
                    if d <= 0:
                        continue
                    b = self._bin_index(d)
                    self._apply_density_between_spatial(p, q, lambda_post[b])

                # Final layer adds CAS-LR long-range Jastrow on CAS only
                if ell == self.L - 1 and self.mCAS > 0:
                    mu = params[self.slices["mu_cas"]]
                    for P in range(self.mCAS):
                        for Q in range(P + 1, self.mCAS):
                            d = abs(P - Q)
                            if d >= 3:
                                k = 1.0 / ((float(d) + self.epsilon_lr) ** 2)
                                self._apply_density_between_spatial(P, Q, mu * k)

        # End of ansatz
