from typing import cast, Dict, List, Optional, Tuple

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class EPDDBXY2MixPE2TVIC(BaseVQEAnsatz):
    """EPD-DB-XY2-Mix-PE2+TVIC: Twisted EPD Dual‑Backbone with Two‑Color XY Relaxations,
    Per‑Edge Mixer with Phase Echo, and Non‑Echoed Irrep‑Binned VIC.

    This ansatz automatically constructs backbone and mixer edges from the problem size
    and prepares the RHF reference state. It conserves particle number and applies only
    number-conserving two-qubit XY/TXY couplings and ZZ phases.

    Construction uses only Hamiltonian getters (strictly limited to allowed methods).

    Args:
        device: QXMT device wrapper
        hamiltonian: MolecularHamiltonian (must support allowed getters)
        n_layers: number of EPD/mixer/VIC layers (depth L)
        rho_mix: mixer edge density K = round(rho_mix * n_occ)
        n_vic_buckets: number of VIC buckets for (q1, q2) grouping (None -> auto)
        enable_cross_bucket_mixing: if True, place all p into a single VIC bucket
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        n_layers: int = 2,
        rho_mix: float = 2.0,
        n_vic_buckets: Optional[int] = None,
        enable_cross_bucket_mixing: bool = False,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)
        # Use only allowed getters
        self.n_qubits: int = self.hamiltonian.get_n_qubits()
        spin_orb = self.hamiltonian.get_spin_orbitals()
        if spin_orb != self.n_qubits:
            # Be robust if backend reports differently; stick to device-required qubits
            spin_orb = self.n_qubits
        self.n_spatial_orbitals: int = spin_orb // 2

        # Electrons (prefer active if available and nonzero)
        ne_act = self.hamiltonian.get_active_electrons()
        if not isinstance(ne_act, int) or ne_act <= 0 or ne_act > 2 * self.n_spatial_orbitals:
            ne_act = self.hamiltonian.get_electrons()
        self.n_electrons: int = min(ne_act, 2 * self.n_spatial_orbitals)

        # RHF partition
        self.n_occ_spatial: int = min(self.n_electrons // 2, self.n_spatial_orbitals)
        self.n_vir_spatial: int = max(self.n_spatial_orbitals - self.n_occ_spatial, 0)

        # Hyperparameters
        self.n_layers: int = max(1, int(n_layers))
        self.rho_mix: float = float(rho_mix)
        self.enable_cross_bucket_mixing: bool = bool(enable_cross_bucket_mixing)

        # Index helpers
        self.occ_list: List[int] = list(range(self.n_occ_spatial))
        self.vir_list: List[int] = list(range(self.n_occ_spatial, self.n_spatial_orbitals))

        # Build two disjoint maximum-weight backbones M^(1) and M^(2)
        self._build_pairings()

        # Two-color intra-space matchings (brickwork) for XY relaxations
        self.M_occ_1, self.M_occ_2 = self._two_color_pairs(self.occ_list)
        self.M_vir_1, self.M_vir_2 = self._two_color_pairs(self.vir_list)

        # VIC buckets (non-echoed).
        if self.n_vir_spatial <= 0:
            auto_buckets = 1
        else:
            auto_buckets = min(4, self.n_vir_spatial)
        self.n_vic_buckets: int = max(1, int(n_vic_buckets) if n_vic_buckets is not None else auto_buckets)
        self.vic_buckets: List[List[int]] = self._build_vic_buckets()

        # Parameter counting per layer
        # gammas: 4, backbone per-occ: 2*n_occ, shared kappa:1, twists:2,
        # mixer alphas: |Eov|, micro-jastrow zeta:1, phase deltas:2, VIC psi: n_vic_buckets
        self.per_layer_alpha_count: int = len(self.Eov)
        self.per_layer_param_count: int = (
            4 + (2 * self.n_occ_spatial) + 1 + 2 + self.per_layer_alpha_count + 1 + 2 + self.n_vic_buckets
        )
        self.n_params: int = self.n_layers * self.per_layer_param_count

        # Suggested initialization (not used inside circuit; provided for convenience)
        self.suggested_init = self._build_suggested_init()

    # -------------------- Construction helpers --------------------
    def _w_alpha(self, i: int) -> int:
        return 2 * i

    def _w_beta(self, i: int) -> int:
        return 2 * i + 1

    def _edge_weight(self, p: int, q: int) -> float:
        # MP2-inspired heuristic using index gap only (energies/integrals unavailable)
        # larger weight for nearer virtuals; small bias to favor lower virtuals
        gap = abs(q - p)
        w = 1.0 / (1.0 + float(gap))
        return float(w)

    def _build_pairings(self) -> None:
        # Build greedy disjoint backbones and mixer edges set by top-K weights
        self.q1: Dict[int, int] = {}
        self.q2: Dict[int, int] = {}

        # Greedy max-weight matching per backbone
        used_v1 = set()
        used_v2 = set()
        # Precompute sorted candidates for each p
        cand_sorted: Dict[int, List[Tuple[int, float]]] = {}
        for p in self.occ_list:
            cands: List[Tuple[int, float]] = []
            for q in self.vir_list:
                cands.append((q, self._edge_weight(p, q)))
            cands.sort(key=lambda x: x[1], reverse=True)
            cand_sorted[p] = cands

        for p in self.occ_list:
            # q1: best available
            q1 = next((q for (q, _) in cand_sorted[p] if q not in used_v1), None)
            if q1 is None:
                q1 = cand_sorted[p][0][0] if cand_sorted[p] else self.occ_list[-1] if self.occ_list else 0
            self.q1[p] = q1
            used_v1.add(q1)

        for p in self.occ_list:
            # q2: best available excluding q1 and already used in backbone2
            q2 = next((q for (q, _) in cand_sorted[p] if q != self.q1[p] and q not in used_v2), None)
            if q2 is None:
                # fallback to any different q if possible
                q2 = next((q for (q, _) in cand_sorted[p] if q != self.q1[p]), self.q1[p])
            self.q2[p] = q2
            used_v2.add(q2)

        # Mixer edges Eov: top-K by weight with K = rho_mix * n_occ; include backbones
        all_edges: List[Tuple[int, int, float]] = []
        for p in self.occ_list:
            for q in self.vir_list:
                all_edges.append((p, q, self._edge_weight(p, q)))
        all_edges.sort(key=lambda x: x[2], reverse=True)

        K = max(0, int(round(self.rho_mix * self.n_occ_spatial)))
        Eov_set = set((p, self.q1[p]) for p in self.occ_list)
        Eov_set |= set((p, self.q2[p]) for p in self.occ_list)
        for (p, q, _) in all_edges:
            if len(Eov_set) >= K:
                break
            Eov_set.add((p, q))
        # Order Eov by descending weight for determinism
        Eov_list = list(Eov_set)
        Eov_list.sort(key=lambda e: self._edge_weight(e[0], e[1]), reverse=True)
        self.Eov: List[Tuple[int, int]] = Eov_list

        # Endpoints for phase echo
        self.OccEnd: List[int] = sorted({p for (p, _) in self.Eov} | set(self.occ_list))
        self.VirEnd: List[int] = sorted({q for (_, q) in self.Eov} | set(self.q1.values()) | set(self.q2.values()))

    def _two_color_pairs(self, nodes: List[int]) -> Tuple[List[Tuple[int, int]], List[Tuple[int, int]]]:
        # Brickwork: color-1 pairs (0,1),(2,3),...; color-2 pairs (1,2),(3,4),...
        c1: List[Tuple[int, int]] = []
        c2: List[Tuple[int, int]] = []
        for k in range(0, len(nodes) - 1, 2):
            c1.append((nodes[k], nodes[k + 1]))
        for k in range(1, len(nodes) - 1, 2):
            c2.append((nodes[k], nodes[k + 1]))
        return c1, c2

    def _build_vic_buckets(self) -> List[List[int]]:
        if self.enable_cross_bucket_mixing or self.n_vic_buckets == 1:
            return [list(self.occ_list)] + [[] for _ in range(self.n_vic_buckets - 1)]
        buckets: List[List[int]] = [[] for _ in range(self.n_vic_buckets)]
        for p in self.occ_list:
            # Bucket by virtual index (q1) modulo number of buckets (irrep-like binning)
            q1 = self.q1[p]
            b = 0 if self.n_vic_buckets == 0 else ((q1 - self.n_occ_spatial) % self.n_vic_buckets)
            buckets[b].append(p)
        return buckets

    def _build_suggested_init(self):
        # Provide a deterministic suggested initialization within [0, 0.1]
        vals: List[float] = []
        for _ in range(self.n_layers):
            # gammas (XY relaxations)
            vals.extend([0.05, 0.05, 0.05, 0.05])
            # kappa (theta_c = pi/4 + kappa)
            vals.append(0.05)
            # twists phi_even, phi_odd
            vals.extend([0.02, 0.04])
            # chi_p per occupied
            vals.extend([0.05] * self.n_occ_spatial)
            # theta_p per occupied
            vals.extend([0.05] * self.n_occ_spatial)
            # alpha_pq per mixer edge, scaled by heuristic weights
            for (p, q) in self.Eov:
                a = min(0.1, max(0.0, 0.06 * self._edge_weight(p, q)))
                vals.append(a)
            # zeta (micro-Jastrow)
            vals.append(0.05)
            # phase deltas
            vals.extend([0.02, 0.02])
            # VIC psi per bucket
            vals.extend([0.05] * self.n_vic_buckets)
        return qml.numpy.array(vals, requires_grad=False)

    # -------------------- Gate macros --------------------
    def _apply_xy_pair(self, i: int, j: int, theta: qml.numpy.ndarray) -> None:
        # U_XY_pair = exp[-i (theta/2) (XX+YY)] -> IsingXY with phi = -2*theta
        qml.IsingXY(phi=-2.0 * theta, wires=[self._w_alpha(i), self._w_alpha(j)])
        qml.IsingXY(phi=-2.0 * theta, wires=[self._w_beta(i), self._w_beta(j)])

    def _apply_txy_pair(self, i: int, j: int, theta: qml.numpy.ndarray, phi: qml.numpy.ndarray) -> None:
        # U_TXY_pair = exp[-i (theta/2) (cos(phi) XX + sin(phi) YY)]
        c = qml.numpy.cos(phi)
        s = qml.numpy.sin(phi)
        # alpha channel
        qml.IsingXX(phi=theta * c, wires=[self._w_alpha(i), self._w_alpha(j)])
        qml.IsingYY(phi=theta * s, wires=[self._w_alpha(i), self._w_alpha(j)])
        # beta channel
        qml.IsingXX(phi=theta * c, wires=[self._w_beta(i), self._w_beta(j)])
        qml.IsingYY(phi=theta * s, wires=[self._w_beta(i), self._w_beta(j)])

    def _apply_rzz_twist(self, i: int, kappa: qml.numpy.ndarray) -> None:
        # RZZ on (i_alpha, i_beta) with phi=kappa implements exp(-i kappa/2 Z⊗Z)
        qml.IsingZZ(phi=kappa, wires=[self._w_alpha(i), self._w_beta(i)])

    # -------------------- Circuit --------------------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the EPD-DB-XY2-Mix-PE2+TVIC ansatz circuit.

        Args:
            params (qml.numpy.ndarray): flattened parameter vector of shape (n_params,).
        Note: Do not reassign or modify 'params' itself.
        """
        # Prepare RHF reference |HF> by flipping first n_occ spatial orbitals on both spins
        for p in range(self.n_occ_spatial):
            qml.X(wires=self._w_alpha(p))
            qml.X(wires=self._w_beta(p))

        idx = 0
        for _layer in range(self.n_layers):
            # Unpack parameters for this layer in fixed order
            gamma_occ_1 = params[idx]; idx += 1
            gamma_occ_2 = params[idx]; idx += 1
            gamma_vir_1 = params[idx]; idx += 1
            gamma_vir_2 = params[idx]; idx += 1

            kappa = params[idx]; idx += 1
            theta_c = qml.numpy.pi / 4.0 + kappa

            phi_even = params[idx]; idx += 1
            phi_odd = params[idx]; idx += 1

            chi_list = params[idx : idx + self.n_occ_spatial]
            idx += self.n_occ_spatial
            theta_p_list = params[idx : idx + self.n_occ_spatial]
            idx += self.n_occ_spatial

            alpha_vec = params[idx : idx + self.per_layer_alpha_count]
            idx += self.per_layer_alpha_count

            zeta = params[idx]; idx += 1
            delta_occ = params[idx]; idx += 1
            delta_vir = params[idx]; idx += 1

            psi_vec = params[idx : idx + self.n_vic_buckets]
            idx += self.n_vic_buckets

            # 1) Two-color XY intra-space relaxations
            for (i, j) in self.M_occ_1:
                self._apply_xy_pair(i, j, gamma_occ_1)
            for (u, v) in self.M_vir_1:
                self._apply_xy_pair(u, v, gamma_vir_1)
            for (i, j) in self.M_occ_2:
                self._apply_xy_pair(i, j, gamma_occ_2)
            for (u, v) in self.M_vir_2:
                self._apply_xy_pair(u, v, gamma_vir_2)

            # 2) Backbone M^(1): twisted EPD then per-p TXY
            for p_idx, p in enumerate(self.occ_list):
                q = self.q1[p]
                chi = chi_list[p_idx]
                phi_s = phi_even if (p % 2 == 0) else phi_odd
                # Twist pre
                self._apply_rzz_twist(p, chi)
                self._apply_rzz_twist(q, chi)
                # Layer-shared TXY core
                self._apply_txy_pair(p, q, theta_c, phi_s)
                # Twist post (inverse)
                self._apply_rzz_twist(p, -chi)
                self._apply_rzz_twist(q, -chi)
                # Per-p TXY
                self._apply_txy_pair(p, q, theta_p_list[p_idx], phi_s)

            # 3) Echoed mixer with phase echo and micro-Jastrow (pure XY in mixer)
            #   Phase pre-echo
            for k in self.OccEnd:
                qml.RZ(phi=+0.5 * delta_occ, wires=self._w_alpha(k))
                qml.RZ(phi=+0.5 * delta_occ, wires=self._w_beta(k))
            for k in self.VirEnd:
                qml.RZ(phi=+0.5 * delta_vir, wires=self._w_alpha(k))
                qml.RZ(phi=+0.5 * delta_vir, wires=self._w_beta(k))
            #   Micro-Jastrow pre-echo
            for (p, q) in self.Eov:
                qml.IsingZZ(phi=+0.5 * zeta, wires=[self._w_alpha(p), self._w_alpha(q)])
                qml.IsingZZ(phi=+0.5 * zeta, wires=[self._w_beta(p), self._w_beta(q)])
            #   Mixer XY per-edge
            for e_idx, (p, q) in enumerate(self.Eov):
                self._apply_xy_pair(p, q, alpha_vec[e_idx])
            #   Micro-Jastrow post-echo
            for (p, q) in self.Eov:
                qml.IsingZZ(phi=-0.5 * zeta, wires=[self._w_alpha(p), self._w_alpha(q)])
                qml.IsingZZ(phi=-0.5 * zeta, wires=[self._w_beta(p), self._w_beta(q)])
            #   Phase post-echo
            for k in self.OccEnd:
                qml.RZ(phi=-0.5 * delta_occ, wires=self._w_alpha(k))
                qml.RZ(phi=-0.5 * delta_occ, wires=self._w_beta(k))
            for k in self.VirEnd:
                qml.RZ(phi=-0.5 * delta_vir, wires=self._w_alpha(k))
                qml.RZ(phi=-0.5 * delta_vir, wires=self._w_beta(k))

            # 4) VIC (non-echoed): per-bucket XY between (q1(p), q2(p))
            for r in range(self.n_vic_buckets):
                psi = psi_vec[r]
                for p in self.vic_buckets[r]:
                    self._apply_xy_pair(self.q1[p], self.q2[p], psi)

            # 5) Backbone M^(2): repeat twisted EPD + per-p TXY for q2(p)
            for p_idx, p in enumerate(self.occ_list):
                q = self.q2[p]
                chi = chi_list[p_idx]
                phi_s = phi_even if (p % 2 == 0) else phi_odd
                # Twist pre
                self._apply_rzz_twist(p, chi)
                self._apply_rzz_twist(q, chi)
                # Layer-shared TXY core
                self._apply_txy_pair(p, q, theta_c, phi_s)
                # Twist post (inverse)
                self._apply_rzz_twist(p, -chi)
                self._apply_rzz_twist(q, -chi)
                # Per-p TXY
                self._apply_txy_pair(p, q, theta_p_list[p_idx], phi_s)

        # End of circuit
        return None
