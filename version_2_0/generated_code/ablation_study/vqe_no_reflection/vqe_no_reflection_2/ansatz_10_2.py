from typing import cast, Dict, List, Optional, Tuple

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class EPDDBXY2MixPE2TVICSplit(BaseVQEAnsatz):
    """EPD-DB-XY2-Mix-PE2+TVIC-Split

    Twisted EPD Dual-Backbone with Two-Color XY Relaxations, Per-Edge Mixer with Phase Echo,
    and Symmetrically Split Non-Echoed VIC around the Mixer.

    - Number-conserving, spin-symmetric (alpha/beta mirrored) construction.
    - Automatic RHF reference preparation and problem-size-agnostic layout.
    - Uses only MolecularHamiltonian getters allowed by the framework.

    Args:
        device: QXMT device wrapper
        hamiltonian: MolecularHamiltonian
        n_layers: number of layers (default 2)
        rho_mix: mixer edge density K = round(rho_mix * n_occ) (default 2.0)
        n_vic_buckets: number of VIC buckets (None -> auto based on n_vir up to 4)
        enable_cross_bucket_mixing: if True, places all p into a single VIC bucket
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

        # Allowed getters only
        self.n_qubits: int = self.hamiltonian.get_n_qubits()
        spin_orb = self.hamiltonian.get_spin_orbitals()
        if spin_orb != self.n_qubits:
            spin_orb = self.n_qubits
        self.n_spatial_orbitals: int = spin_orb // 2

        ne_act = self.hamiltonian.get_active_electrons()
        if not isinstance(ne_act, int) or ne_act <= 0 or ne_act > 2 * self.n_spatial_orbitals:
            ne_act = self.hamiltonian.get_electrons()
        self.n_electrons: int = min(ne_act, 2 * self.n_spatial_orbitals)

        self.n_occ_spatial: int = min(self.n_electrons // 2, self.n_spatial_orbitals)
        self.n_vir_spatial: int = max(self.n_spatial_orbitals - self.n_occ_spatial, 0)

        # Hyperparameters
        self.n_layers: int = max(1, int(n_layers))
        self.rho_mix: float = float(rho_mix)
        self.enable_cross_bucket_mixing: bool = bool(enable_cross_bucket_mixing)

        # Index lists
        self.occ_list: List[int] = list(range(self.n_occ_spatial))
        self.vir_list: List[int] = list(range(self.n_occ_spatial, self.n_spatial_orbitals))

        # Build backbones and mixer edges
        self._build_pairings_and_mixer()

        # Two-color intra-space brickwork matchings
        self.M_occ_1, self.M_occ_2 = self._two_color_pairs(self.occ_list)
        self.M_vir_1, self.M_vir_2 = self._two_color_pairs(self.vir_list)

        # VIC buckets
        if self.n_vir_spatial <= 0:
            auto_buckets = 1
        else:
            auto_buckets = min(4, self.n_vir_spatial)
        self.n_vic_buckets: int = max(1, int(n_vic_buckets) if n_vic_buckets is not None else auto_buckets)
        self.vic_buckets: List[List[int]] = self._build_vic_buckets()

        # Parameter counting per layer
        # gammas: 4; backbone per-occ: 2*n_occ; shared kappa:1; twists:2; mixer alphas: |Eov|; zeta:1; deltas:2; VIC psi: n_vic_buckets
        self.per_layer_alpha_count: int = len(self.Eov)
        self.per_layer_param_count: int = 4 + (2 * self.n_occ_spatial) + 1 + 2 + self.per_layer_alpha_count + 1 + 2 + self.n_vic_buckets
        self.n_params: int = self.n_layers * self.per_layer_param_count

        # Suggested deterministic initialization within [0, 0.1]
        self.suggested_init = self._build_suggested_init()

    # -------------------- Helpers --------------------
    def _w_alpha(self, i: int) -> int:
        return 2 * i

    def _w_beta(self, i: int) -> int:
        return 2 * i + 1

    def _edge_weight(self, p: int, q: int) -> float:
        # MP2-inspired heuristic using index gap (energies/integrals not available here)
        gap = abs(q - p)
        return 1.0 / (1.0 + float(gap))

    def _two_color_pairs(self, nodes: List[int]) -> Tuple[List[Tuple[int, int]], List[Tuple[int, int]]]:
        c1: List[Tuple[int, int]] = []
        c2: List[Tuple[int, int]] = []
        for k in range(0, len(nodes) - 1, 2):
            c1.append((nodes[k], nodes[k + 1]))
        for k in range(1, len(nodes) - 1, 2):
            c2.append((nodes[k], nodes[k + 1]))
        return c1, c2

    def _build_pairings_and_mixer(self) -> None:
        self.q1: Dict[int, int] = {}
        self.q2: Dict[int, int] = {}
        self.Eov: List[Tuple[int, int]] = []
        self.OccEnd: List[int] = []
        self.VirEnd: List[int] = []

        if self.n_vir_spatial <= 0:
            # No virtuals: disable backbones/mixer
            self.OccEnd = list(self.occ_list)
            self.VirEnd = []
            return

        # Precompute sorted candidates by weight for each occupied p
        cand_sorted: Dict[int, List[Tuple[int, float]]] = {}
        for p in self.occ_list:
            cands: List[Tuple[int, float]] = []
            for q in self.vir_list:
                cands.append((q, self._edge_weight(p, q)))
            cands.sort(key=lambda x: x[1], reverse=True)
            cand_sorted[p] = cands

        used_v1 = set()
        used_v2 = set()

        # Backbone 1
        for p in self.occ_list:
            q1 = next((q for (q, _) in cand_sorted[p] if q not in used_v1), None)
            if q1 is None:
                q1 = cand_sorted[p][0][0]
            self.q1[p] = q1
            used_v1.add(q1)

        # Backbone 2 (try to be disjoint from q1 and already used_v2)
        for p in self.occ_list:
            q2 = next((q for (q, _) in cand_sorted[p] if q != self.q1[p] and q not in used_v2), None)
            if q2 is None:
                # fall back to best available (may equal q1 if only one virtual remains)
                q2 = next((q for (q, _) in cand_sorted[p] if q != self.q1[p]), self.q1[p])
            self.q2[p] = q2
            used_v2.add(q2)

        # Mixer edges: top-K by weight, including both backbones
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

        Eov_list = list(Eov_set)
        Eov_list.sort(key=lambda e: self._edge_weight(e[0], e[1]), reverse=True)
        self.Eov = Eov_list

        # Endpoint sets for phase echo
        self.OccEnd = sorted({p for (p, _) in self.Eov} | set(self.occ_list))
        self.VirEnd = sorted({q for (_, q) in self.Eov} | set(self.q1.values()) | set(self.q2.values()))

    def _build_vic_buckets(self) -> List[List[int]]:
        if self.enable_cross_bucket_mixing or self.n_vic_buckets == 1:
            return [list(self.occ_list)] + [[] for _ in range(self.n_vic_buckets - 1)]
        buckets: List[List[int]] = [[] for _ in range(self.n_vic_buckets)]
        for p in self.occ_list:
            q1 = self.q1.get(p, self.n_occ_spatial)
            b = 0 if self.n_vic_buckets == 0 else ((q1 - self.n_occ_spatial) % self.n_vic_buckets)
            buckets[b].append(p)
        return buckets

    def _build_suggested_init(self):
        vals: List[float] = []
        for _ in range(self.n_layers):
            # XY relaxations
            vals.extend([0.05, 0.05, 0.05, 0.05])
            # theta_c offset (kappa) and twists
            vals.append(0.05)
            vals.extend([0.02, 0.04])  # phi_even, phi_odd
            # chi_p and theta_p per occupied
            vals.extend([0.05] * self.n_occ_spatial)  # chi_p
            vals.extend([0.05] * self.n_occ_spatial)  # theta_p
            # mixer alphas by heuristic weights
            for (p, q) in self.Eov:
                a = min(0.1, max(0.0, 0.06 * self._edge_weight(p, q)))
                vals.append(a)
            # micro-Jastrow and phase deltas
            vals.append(0.05)  # zeta
            vals.extend([0.02, 0.02])  # delta_occ, delta_vir
            # VIC psi per bucket
            vals.extend([0.05] * self.n_vic_buckets)
        return qml.numpy.array(vals, requires_grad=False)

    # -------------------- Gate macros --------------------
    def _apply_xy_pair(self, i: int, j: int, theta: qml.numpy.ndarray) -> None:
        # Skip invalid or degenerate pairs
        if i == j:
            return
        # U_XY = exp[-i (theta/2) (XX+YY)] = IsingXY with phi = -2*theta
        qml.IsingXY(phi=-2.0 * theta, wires=[self._w_alpha(i), self._w_alpha(j)])
        qml.IsingXY(phi=-2.0 * theta, wires=[self._w_beta(i), self._w_beta(j)])

    def _apply_txy_pair(self, i: int, j: int, theta: qml.numpy.ndarray, phi: qml.numpy.ndarray) -> None:
        if i == j:
            return
        c = qml.numpy.cos(phi)
        s = qml.numpy.sin(phi)
        # alpha channel
        qml.IsingXX(phi=theta * c, wires=[self._w_alpha(i), self._w_alpha(j)])
        qml.IsingYY(phi=theta * s, wires=[self._w_alpha(i), self._w_alpha(j)])
        # beta channel
        qml.IsingXX(phi=theta * c, wires=[self._w_beta(i), self._w_beta(j)])
        qml.IsingYY(phi=theta * s, wires=[self._w_beta(i), self._w_beta(j)])

    def _apply_rzz_twist(self, i: int, kappa: qml.numpy.ndarray) -> None:
        qml.IsingZZ(phi=kappa, wires=[self._w_alpha(i), self._w_beta(i)])

    # -------------------- Circuit --------------------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """EPD-DB-XY2-Mix-PE2+TVIC-Split circuit.

        Args:
            params: flat parameter vector of length n_params
        """
        # RHF reference |HF>: fill first n_occ spatial orbitals with alpha/beta electrons
        for p in range(self.n_occ_spatial):
            qml.X(wires=self._w_alpha(p))
            qml.X(wires=self._w_beta(p))

        idx = 0
        for _layer in range(self.n_layers):
            # Unpack parameters for this layer
            gamma_occ_1 = params[idx]; idx += 1
            gamma_occ_2 = params[idx]; idx += 1
            gamma_vir_1 = params[idx]; idx += 1
            gamma_vir_2 = params[idx]; idx += 1

            kappa = params[idx]; idx += 1
            theta_c = qml.numpy.pi / 4.0 + kappa

            phi_even = params[idx]; idx += 1
            phi_odd = params[idx]; idx += 1

            chi_list = params[idx : idx + self.n_occ_spatial]; idx += self.n_occ_spatial
            theta_p_list = params[idx : idx + self.n_occ_spatial]; idx += self.n_occ_spatial

            alpha_vec = params[idx : idx + self.per_layer_alpha_count]; idx += self.per_layer_alpha_count

            zeta = params[idx]; idx += 1
            delta_occ = params[idx]; idx += 1
            delta_vir = params[idx]; idx += 1

            psi_vec = params[idx : idx + self.n_vic_buckets]; idx += self.n_vic_buckets

            # 1) Two-color XY intra-space relaxations
            for (i, j) in self.M_occ_1:
                self._apply_xy_pair(i, j, gamma_occ_1)
            for (u, v) in self.M_vir_1:
                self._apply_xy_pair(u, v, gamma_vir_1)
            for (i, j) in self.M_occ_2:
                self._apply_xy_pair(i, j, gamma_occ_2)
            for (u, v) in self.M_vir_2:
                self._apply_xy_pair(u, v, gamma_vir_2)

            # 2) Backbone M^(2) first (q2)
            if self.n_vir_spatial > 0:
                for p_idx, p in enumerate(self.occ_list):
                    q = self.q2[p]
                    chi = chi_list[p_idx]
                    phi_s = phi_even if (p % 2 == 0) else phi_odd
                    self._apply_rzz_twist(p, chi)
                    self._apply_rzz_twist(q, chi)
                    self._apply_txy_pair(p, q, theta_c, phi_s)
                    self._apply_rzz_twist(p, -chi)
                    self._apply_rzz_twist(q, -chi)
                    self._apply_txy_pair(p, q, theta_p_list[p_idx], phi_s)

            # 3) VIC split pre: apply psi/2 per bucket between (q1(p), q2(p))
            if self.n_vir_spatial > 0:
                for r in range(self.n_vic_buckets):
                    psi_half = 0.5 * psi_vec[r]
                    for p in self.vic_buckets[r]:
                        self._apply_xy_pair(self.q1[p], self.q2[p], psi_half)

            # 4) Echoed mixer (pure XY) with phase and micro-Jastrow echo
            # Phase pre-echo
            for k in self.OccEnd:
                qml.RZ(phi=+0.5 * delta_occ, wires=self._w_alpha(k))
                qml.RZ(phi=+0.5 * delta_occ, wires=self._w_beta(k))
            for k in self.VirEnd:
                qml.RZ(phi=+0.5 * delta_vir, wires=self._w_alpha(k))
                qml.RZ(phi=+0.5 * delta_vir, wires=self._w_beta(k))
            # Micro-Jastrow pre-echo
            for (p, q) in self.Eov:
                qml.IsingZZ(phi=+0.5 * zeta, wires=[self._w_alpha(p), self._w_alpha(q)])
                qml.IsingZZ(phi=+0.5 * zeta, wires=[self._w_beta(p), self._w_beta(q)])
            # Mixer XY per-edge
            for e_idx, (p, q) in enumerate(self.Eov):
                self._apply_xy_pair(p, q, alpha_vec[e_idx])
            # Micro-Jastrow post-echo
            for (p, q) in self.Eov:
                qml.IsingZZ(phi=-0.5 * zeta, wires=[self._w_alpha(p), self._w_alpha(q)])
                qml.IsingZZ(phi=-0.5 * zeta, wires=[self._w_beta(p), self._w_beta(q)])
            # Phase post-echo
            for k in self.OccEnd:
                qml.RZ(phi=-0.5 * delta_occ, wires=self._w_alpha(k))
                qml.RZ(phi=-0.5 * delta_occ, wires=self._w_beta(k))
            for k in self.VirEnd:
                qml.RZ(phi=-0.5 * delta_vir, wires=self._w_alpha(k))
                qml.RZ(phi=-0.5 * delta_vir, wires=self._w_beta(k))

            # 5) VIC split post: apply psi/2 again
            if self.n_vir_spatial > 0:
                for r in range(self.n_vic_buckets):
                    psi_half = 0.5 * psi_vec[r]
                    for p in self.vic_buckets[r]:
                        self._apply_xy_pair(self.q1[p], self.q2[p], psi_half)

            # 6) Backbone M^(1) last (q1)
            if self.n_vir_spatial > 0:
                for p_idx, p in enumerate(self.occ_list):
                    q = self.q1[p]
                    chi = chi_list[p_idx]
                    phi_s = phi_even if (p % 2 == 0) else phi_odd
                    self._apply_rzz_twist(p, chi)
                    self._apply_rzz_twist(q, chi)
                    self._apply_txy_pair(p, q, theta_c, phi_s)
                    self._apply_rzz_twist(p, -chi)
                    self._apply_rzz_twist(q, -chi)
                    self._apply_txy_pair(p, q, theta_p_list[p_idx], phi_s)

        return None
