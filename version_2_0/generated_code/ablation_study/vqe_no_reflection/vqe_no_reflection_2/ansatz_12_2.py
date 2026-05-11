from typing import cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math
from typing import List, Tuple, Dict, Set, Optional


class EPD_DB_XY_Min_BLED_Split(BaseVQEAnsatz):
    """EPD-DB-XY-Min+BLED‑Split ansatz.

    Minimal Twisted EPD Dual‑Backbone with Symmetrically Split Backbone‑Local Echo Density and Pure‑XY Mixer.

    Args:
        device: quantum device wrapper
        hamiltonian: MolecularHamiltonian
        n_layers (int, optional): number of layers. Default: 2
        rho_mix (float, optional): mixer edge density multiplier. Default: 2.0
        seed (Optional[int], optional): tie-breaking seed (not strictly required). Default: None
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        n_layers: int = 2,
        rho_mix: float = 2.0,
        seed: Optional[int] = None,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # Core sizes using allowed API only
        self.n_qubits: int = self.hamiltonian.get_n_qubits()
        n_orb_active = self.hamiltonian.get_active_orbitals()
        if not isinstance(n_orb_active, int) or n_orb_active <= 0:
            n_orb_active = self.hamiltonian.get_molecular_orbitals()
            if not isinstance(n_orb_active, int) or n_orb_active <= 0:
                n_orb_active = max(1, self.n_qubits // 2)
        nelec_active = self.hamiltonian.get_active_electrons()
        if not isinstance(nelec_active, int) or nelec_active < 0:
            nelec_active = self.hamiltonian.get_electrons()
            if not isinstance(nelec_active, int) or nelec_active < 0:
                nelec_active = 0

        self.n_orb: int = int(n_orb_active)
        self.n_elec: int = int(nelec_active)
        # Assume RHF (closed shell)
        self.n_alpha: int = max(0, min(self.n_orb, self.n_elec // 2))
        self.n_beta: int = self.n_alpha

        # Spatial orbital partitions
        self.occ: List[int] = list(range(self.n_alpha))
        self.vir: List[int] = list(range(self.n_alpha, self.n_orb))

        # Hyperparameters
        self.n_layers: int = max(1, int(n_layers))
        self.rho_mix: float = float(max(0.5, rho_mix))
        self.theta_c: float = math.pi / 4.0  # fixed TXY coupler for EPD
        # Staggered twists trained as offsets around pi/4
        self.phi_base_even: float = math.pi / 4.0 - 0.05
        self.phi_base_odd: float = math.pi / 4.0 - 0.05
        self._seed: Optional[int] = seed

        # Disjoint intra-space matchings for relaxations
        self.match_occ: List[Tuple[int, int]] = self._disjoint_pairs(self.occ)
        self.match_vir: List[Tuple[int, int]] = self._disjoint_pairs(self.vir)

        # Heuristic MP2-like weights (frontier proximity and rank alignment)
        self.weights: Dict[Tuple[int, int], float] = self._build_weights()

        # Two disjoint maximum-weight backbones M^(1), M^(2)
        self.backbone1: Dict[int, int] = self._greedy_backbone(exclude_q=set())
        self.backbone2: Dict[int, int] = self._greedy_backbone(exclude_q=set(self.backbone1.values()))

        # Mixer edge set E_ov with guaranteed backbone coverage
        self.mixer_edges: List[Tuple[int, int]] = self._build_mixer_edges()
        self.occ_endpoints: List[int] = sorted({p for (p, _q) in self.mixer_edges})
        self.vir_endpoints: List[int] = sorted({q for (_p, q) in self.mixer_edges})

        # Parameter count per layer: 2|occ| + |E_ov| + 8
        o = len(self.occ)
        m = len(self.mixer_edges)
        self.params_per_layer: int = 2 + 2 + (2 * o) + 1 + m + 1 + 1 + 1
        self.n_params: int = self.n_layers * self.params_per_layer

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Apply the EPD-DB-XY-Min+BLED‑Split ansatz.

        Parameter layout per layer l:
        [ gamma_occ, gamma_vir, phi_even_off, phi_odd_off,
          chi_p (o items in occ order),
          theta_p (o items in occ order),
          eta_back,
          alpha_pq for edges in mixer_edges order (m items),
          zeta, delta_occ, delta_vir ]
        """
        # Prepare RHF reference |HF>: occupy lowest n_elec spin-orbitals
        for w in range(min(self.n_elec, self.n_qubits)):
            qml.PauliX(wires=w)

        idx = 0
        for _layer in range(self.n_layers):
            # Unpack this layer's parameters
            gamma_occ = params[idx]; idx += 1
            gamma_vir = params[idx]; idx += 1
            phi_even = self.phi_base_even + params[idx]; idx += 1
            phi_odd = self.phi_base_odd + params[idx]; idx += 1

            chi_list: List[float] = []
            for _ in range(len(self.occ)):
                chi_list.append(params[idx]); idx += 1
            theta_list: List[float] = []
            for _ in range(len(self.occ)):
                theta_list.append(params[idx]); idx += 1

            eta_back = params[idx]; idx += 1

            alpha_list: List[float] = []
            for _ in range(len(self.mixer_edges)):
                alpha_list.append(params[idx]); idx += 1

            zeta = params[idx]; idx += 1
            delta_occ = params[idx]; idx += 1
            delta_vir = params[idx]; idx += 1

            def twist_for_p(p_spatial: int) -> float:
                return phi_even if (p_spatial % 2 == 0) else phi_odd

            # Step 1) Intra-space relaxations (XY-only)
            for (i, j) in self.match_occ:
                ia, ib = 2 * i, 2 * i + 1
                ja, jb = 2 * j, 2 * j + 1
                self._u_xy_pair(theta=gamma_occ, a=ia, b=ja)
                self._u_xy_pair(theta=gamma_occ, a=ib, b=jb)
            for (u, v) in self.match_vir:
                ua, ub = 2 * u, 2 * u + 1
                va, vb = 2 * v, 2 * v + 1
                self._u_xy_pair(theta=gamma_vir, a=ua, b=va)
                self._u_xy_pair(theta=gamma_vir, a=ub, b=vb)

            # Step 2) Backbone M^(2) with half-angle BLED around singles
            for p_index, p in enumerate(self.occ):
                if p in self.backbone2:
                    q2 = self.backbone2[p]
                    chi_p = chi_list[p_index]
                    theta_p = theta_list[p_index]
                    phi_s = twist_for_p(p)
                    pa, pb = 2 * p, 2 * p + 1
                    qa, qb = 2 * q2, 2 * q2 + 1
                    # EPD with fixed TXY coupler
                    qml.IsingZZ(phi=chi_p, wires=[pa, pb])
                    qml.IsingZZ(phi=chi_p, wires=[qa, qb])
                    self._u_txy_pair(theta=self.theta_c, phi=phi_s, a=pa, b=qa)
                    self._u_txy_pair(theta=self.theta_c, phi=phi_s, a=pb, b=qb)
                    qml.IsingZZ(phi=-chi_p, wires=[pa, pb])
                    qml.IsingZZ(phi=-chi_p, wires=[qa, qb])
                    # Half-angle BLED echo around TXY singles
                    qml.IsingZZ(phi=(eta_back / 2.0), wires=[pa, qa])
                    qml.IsingZZ(phi=(eta_back / 2.0), wires=[pb, qb])
                    self._u_txy_pair(theta=theta_p, phi=phi_s, a=pa, b=qa)
                    self._u_txy_pair(theta=theta_p, phi=phi_s, a=pb, b=qb)
                    qml.IsingZZ(phi=-(eta_back / 2.0), wires=[pa, qa])
                    qml.IsingZZ(phi=-(eta_back / 2.0), wires=[pb, qb])

            # Step 3) Echoed mixer (pure XY) with micro-Jastrow and two-scalar phase echo
            # Phase pre-echo
            for k in self.occ_endpoints:
                ka, kb = 2 * k, 2 * k + 1
                qml.RZ(phi=(delta_occ / 2.0), wires=ka)
                qml.RZ(phi=(delta_occ / 2.0), wires=kb)
            for k in self.vir_endpoints:
                ka, kb = 2 * k, 2 * k + 1
                qml.RZ(phi=(delta_vir / 2.0), wires=ka)
                qml.RZ(phi=(delta_vir / 2.0), wires=kb)
            # Micro-Jastrow pre-echo
            for (p, q) in self.mixer_edges:
                pa, pb = 2 * p, 2 * p + 1
                qa, qb = 2 * q, 2 * q + 1
                qml.IsingZZ(phi=zeta, wires=[pa, qa])
                qml.IsingZZ(phi=zeta, wires=[pb, qb])
            # Mixer
            for edge_idx, (p, q) in enumerate(self.mixer_edges):
                alpha_pq = alpha_list[edge_idx]
                pa, pb = 2 * p, 2 * p + 1
                qa, qb = 2 * q, 2 * q + 1
                self._u_xy_pair(theta=alpha_pq, a=pa, b=qa)
                self._u_xy_pair(theta=alpha_pq, a=pb, b=qb)
            # Micro-Jastrow post-echo
            for (p, q) in self.mixer_edges:
                pa, pb = 2 * p, 2 * p + 1
                qa, qb = 2 * q, 2 * q + 1
                qml.IsingZZ(phi=-zeta, wires=[pa, qa])
                qml.IsingZZ(phi=-zeta, wires=[pb, qb])
            # Phase post-echo
            for k in self.occ_endpoints:
                ka, kb = 2 * k, 2 * k + 1
                qml.RZ(phi=-(delta_occ / 2.0), wires=ka)
                qml.RZ(phi=-(delta_occ / 2.0), wires=kb)
            for k in self.vir_endpoints:
                ka, kb = 2 * k, 2 * k + 1
                qml.RZ(phi=-(delta_vir / 2.0), wires=ka)
                qml.RZ(phi=-(delta_vir / 2.0), wires=kb)

            # Step 4) Backbone M^(1) with half-angle BLED around singles
            for p_index, p in enumerate(self.occ):
                if p in self.backbone1:
                    q1 = self.backbone1[p]
                    chi_p = chi_list[p_index]
                    theta_p = theta_list[p_index]
                    phi_s = twist_for_p(p)
                    pa, pb = 2 * p, 2 * p + 1
                    qa, qb = 2 * q1, 2 * q1 + 1
                    # EPD with fixed TXY coupler
                    qml.IsingZZ(phi=chi_p, wires=[pa, pb])
                    qml.IsingZZ(phi=chi_p, wires=[qa, qb])
                    self._u_txy_pair(theta=self.theta_c, phi=phi_s, a=pa, b=qa)
                    self._u_txy_pair(theta=self.theta_c, phi=phi_s, a=pb, b=qb)
                    qml.IsingZZ(phi=-chi_p, wires=[pa, pb])
                    qml.IsingZZ(phi=-chi_p, wires=[qa, qb])
                    # Half-angle BLED echo around TXY singles
                    qml.IsingZZ(phi=(eta_back / 2.0), wires=[pa, qa])
                    qml.IsingZZ(phi=(eta_back / 2.0), wires=[pb, qb])
                    self._u_txy_pair(theta=theta_p, phi=phi_s, a=pa, b=qa)
                    self._u_txy_pair(theta=theta_p, phi=phi_s, a=pb, b=qb)
                    qml.IsingZZ(phi=-(eta_back / 2.0), wires=[pa, qa])
                    qml.IsingZZ(phi=-(eta_back / 2.0), wires=[pb, qb])

    # -------------------- helpers --------------------
    @staticmethod
    def _disjoint_pairs(items: List[int]) -> List[Tuple[int, int]]:
        pairs: List[Tuple[int, int]] = []
        for i in range(0, len(items) - 1, 2):
            pairs.append((items[i], items[i + 1]))
        return pairs

    def _build_weights(self) -> Dict[Tuple[int, int], float]:
        # Simple MP2-like heuristic based on frontier proximity and rank alignment
        weights: Dict[Tuple[int, int], float] = {}
        if len(self.occ) == 0 or len(self.vir) == 0:
            return weights
        for p in self.occ:
            rp = (self.n_alpha - 1) - p  # 0 at frontier
            for q in self.vir:
                rq = q - self.n_alpha  # 0 at frontier
                denom_align = 1.0 + abs(float(rp) - float(rq))
                denom_range = 1.0 + float(rp + rq)
                w = 1.0 / (denom_align * denom_range)
                weights[(p, q)] = w
        return weights

    def _greedy_backbone(self, exclude_q: Set[int]) -> Dict[int, int]:
        # Maximum-weight greedy matching occ->vir with disjoint vir endpoints
        items = list(self.weights.items())
        items.sort(key=lambda kv: kv[1], reverse=True)
        assigned: Dict[int, int] = {}
        used_q: Set[int] = set(exclude_q)
        for (p, q), _w in items:
            if p in assigned or q in used_q:
                continue
            assigned[p] = q
            used_q.add(q)
            if len(assigned) >= len(self.occ):
                break
        return assigned

    def _build_mixer_edges(self) -> List[Tuple[int, int]]:
        # Start with union of both backbones
        base: List[Tuple[int, int]] = []
        for p, q in sorted(self.backbone1.items()):
            base.append((p, q))
        for p, q in sorted(self.backbone2.items()):
            base.append((p, q))
        # Deduplicate
        seen: Set[Tuple[int, int]] = set()
        edges: List[Tuple[int, int]] = []
        for e in base:
            if e not in seen:
                seen.add(e)
                edges.append(e)
        # Target K edges
        K_target = max(2 * len(self.occ), int(math.ceil(self.rho_mix * len(self.occ))))
        # Fill with top-weight non-backbone edges
        items = list(self.weights.items())
        items.sort(key=lambda kv: kv[1], reverse=True)
        needed = max(0, K_target - len(edges))
        for (p, q), _w in items:
            if needed <= 0:
                break
            e = (p, q)
            if e in seen:
                continue
            edges.append(e)
            seen.add(e)
            needed -= 1
        return edges

    @staticmethod
    def _u_xy_pair(theta: float, a: int, b: int) -> None:
        # exp[-i theta/2 (XX+YY)] via commuting IsingXX/YY
        qml.IsingXX(phi=theta, wires=[a, b])
        qml.IsingYY(phi=theta, wires=[a, b])

    @staticmethod
    def _u_txy_pair(theta: float, phi: float, a: int, b: int) -> None:
        # exp[-i theta/2 (cos(phi) XX + sin(phi) YY)]
        qml.IsingXX(phi=theta * qml.numpy.cos(phi), wires=[a, b])
        qml.IsingYY(phi=theta * qml.numpy.sin(phi), wires=[a, b])
