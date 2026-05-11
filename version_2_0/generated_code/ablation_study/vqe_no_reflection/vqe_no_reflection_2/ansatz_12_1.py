from typing import cast, List, Tuple, Dict, Optional, Set

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math


class EPD_DB_XY_Min_BLED(BaseVQEAnsatz):
    """EPD-DB-XY-Min+BLED ansatz.

    Minimal Twisted EPD Dual‑Backbone with Backbone‑Local Echo Density and Pure‑XY Mixer.

    Hyperparameters:
        n_layers (int): number of layers L of the ansatz (default 2)
        rho_mix (float): mixer edge density multiplier (default 2.0)
        seed (Optional[int]): randomness seed for deterministic tie-breaking in greedy selections (default None)

    Notes:
        - This implementation builds the occ/vir partition from electron and orbital counts available via MolecularHamiltonian methods.
        - Backbone and mixer edge selection uses a heuristic MP2-like weight derived from orbital index proximity to the frontier.
        - Trainable parameters are provided via `params` at execution time by the optimizer; this class only defines structure and counts.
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

        # System sizes
        self.n_qubits: int = self.hamiltonian.get_n_qubits()
        # Prefer active space info when available; fall back gracefully
        n_orb_active = self.hamiltonian.get_active_orbitals()
        if n_orb_active is None or n_orb_active <= 0:
            n_orb_active = self.hamiltonian.get_molecular_orbitals()
            if n_orb_active is None or n_orb_active <= 0:
                # Fallback from qubit count
                n_orb_active = max(1, self.n_qubits // 2)
        nelec_active = self.hamiltonian.get_active_electrons()
        if nelec_active is None or nelec_active <= 0:
            nelec_active = self.hamiltonian.get_electrons()
            if nelec_active is None or nelec_active < 0:
                nelec_active = 0

        self.n_orb: int = int(n_orb_active)
        self.n_elec: int = int(nelec_active)
        self.n_alpha: int = max(0, min(self.n_orb, self.n_elec // 2))
        self.n_beta: int = self.n_alpha  # RHF assumption

        # Spatial orbital partition (indices)
        self.occ: List[int] = list(range(self.n_alpha))
        self.vir: List[int] = list(range(self.n_alpha, self.n_orb))

        # Layering and constants
        self.n_layers: int = int(max(1, n_layers))
        self.rho_mix: float = float(max(0.5, rho_mix))
        self.theta_c: float = math.pi / 4.0  # fixed coupler angle in EPD
        # Twists are trained as offsets from a base point pi/4 - 0.05
        self.phi_base_even: float = math.pi / 4.0 - 0.05
        self.phi_base_odd: float = math.pi / 4.0 - 0.05

        # Build relax matchings inside occ and vir (disjoint pairings)
        self.match_occ: List[Tuple[int, int]] = self._disjoint_pairs(self.occ)
        self.match_vir: List[Tuple[int, int]] = self._disjoint_pairs(self.vir)

        # Build MP2-like weights (heuristic using frontier proximity)
        self.weights: Dict[Tuple[int, int], float] = self._build_weights()

        # Greedy maximum-weight disjoint backbones M^(1), M^(2)
        self.backbone1: Dict[int, int] = self._greedy_backbone(exclude_q=set())
        self.backbone2: Dict[int, int] = self._greedy_backbone(exclude_q=set(self.backbone1.values()))

        # Mixer edge set construction E_ov
        self.mixer_edges: List[Tuple[int, int]] = self._build_mixer_edges()
        self.occ_endpoints: List[int] = sorted({p for (p, _) in self.mixer_edges})
        self.vir_endpoints: List[int] = sorted({q for (_, q) in self.mixer_edges})

        # Parameter accounting per layer
        o = len(self.occ)
        m = len(self.mixer_edges)
        # Per layer: gamma_occ, gamma_vir, phi_even_off, phi_odd_off, chi_p (o), theta_p (o), eta_back, alpha_pq (m), zeta, delta_occ, delta_vir
        self.params_per_layer: int = 2 + 2 + (2 * o) + 1 + m + 1 + 1 + 1
        self.n_params: int = self.n_layers * self.params_per_layer

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the EPD-DB-XY-Min+BLED ansatz circuit.

        Args:
            params (qml.numpy.ndarray): trainable parameters of shape (n_params,).
                Layout per layer l in [0, L-1]:
                [
                    gamma_occ, gamma_vir, phi_even_off, phi_odd_off,
                    chi_p for p in occ (o items),
                    theta_p for p in occ (o items),
                    eta_back,
                    alpha_pq for (p,q) in mixer_edges (m items),
                    zeta, delta_occ, delta_vir
                ]
        """
        # Prepare RHF reference |HF> in computational basis (Jordan–Wigner-like mapping)
        # Occupy the lowest n_elec spin-orbitals
        for w in range(min(self.n_elec, self.n_qubits)):
            qml.PauliX(wires=w)

        idx = 0
        for _layer in range(self.n_layers):
            # Parse parameters for this layer
            gamma_occ = params[idx]; idx += 1
            gamma_vir = params[idx]; idx += 1
            phi_even = self.phi_base_even + params[idx]; idx += 1
            phi_odd = self.phi_base_odd + params[idx]; idx += 1

            # chi_p for each occupied p
            chi_list = []
            for _ in range(len(self.occ)):
                chi_list.append(params[idx]); idx += 1
            # theta_p for each occupied p
            theta_list = []
            for _ in range(len(self.occ)):
                theta_list.append(params[idx]); idx += 1

            eta_back = params[idx]; idx += 1

            # alpha_pq for mixer edges
            alpha_list = []
            for _ in range(len(self.mixer_edges)):
                alpha_list.append(params[idx]); idx += 1

            zeta = params[idx]; idx += 1
            delta_occ = params[idx]; idx += 1
            delta_vir = params[idx]; idx += 1

            # Step 1: Intra-space relaxations (XY-only) on disjoint matchings
            # OCC
            for (i, j) in self.match_occ:
                ia, ib = 2 * i, 2 * i + 1
                ja, jb = 2 * j, 2 * j + 1
                # alpha
                self._u_xy_pair(theta=gamma_occ, a=ia, b=ja)
                # beta
                self._u_xy_pair(theta=gamma_occ, a=ib, b=jb)
            # VIR
            for (u, v) in self.match_vir:
                ua, ub = 2 * u, 2 * u + 1
                va, vb = 2 * v, 2 * v + 1
                # alpha
                self._u_xy_pair(theta=gamma_vir, a=ua, b=va)
                # beta
                self._u_xy_pair(theta=gamma_vir, a=ub, b=vb)

            # Helper to get layer twist by occupied index parity
            def twist_for_p(p_spatial: int) -> float:
                return phi_even if (p_spatial % 2 == 0) else phi_odd

            # Step 2: Backbone M^(1): EPD^twist + BLED per occupied p with q1(p)
            for p_index, p in enumerate(self.occ):
                if p in self.backbone1:
                    q1 = self.backbone1[p]
                    chi_p = chi_list[p_index]
                    theta_p = theta_list[p_index]
                    phi_s = twist_for_p(p)
                    pa, pb = 2 * p, 2 * p + 1
                    qa, qb = 2 * q1, 2 * q1 + 1
                    # EPD^twist with fixed coupler theta_c
                    qml.IsingZZ(phi=chi_p / 2.0, wires=[pa, pb])
                    qml.IsingZZ(phi=chi_p / 2.0, wires=[qa, qb])
                    self._u_txy_pair(theta=self.theta_c, phi=phi_s, a=pa, b=qa)  # alpha
                    self._u_txy_pair(theta=self.theta_c, phi=phi_s, a=pb, b=qb)  # beta
                    qml.IsingZZ(phi=-chi_p / 2.0, wires=[pa, pb])
                    qml.IsingZZ(phi=-chi_p / 2.0, wires=[qa, qb])
                    # BLED echo around TXY singles
                    qml.IsingZZ(phi=eta_back / 2.0, wires=[pa, qa])
                    qml.IsingZZ(phi=eta_back / 2.0, wires=[pb, qb])
                    self._u_txy_pair(theta=theta_p, phi=phi_s, a=pa, b=qa)  # alpha
                    self._u_txy_pair(theta=theta_p, phi=phi_s, a=pb, b=qb)  # beta
                    qml.IsingZZ(phi=-eta_back / 2.0, wires=[pa, qa])
                    qml.IsingZZ(phi=-eta_back / 2.0, wires=[pb, qb])

            # Step 3: Echoed mixer (pure XY) with micro-Jastrow and phase echo
            # Phase pre-echo on endpoints
            for k in self.occ_endpoints:
                ka, kb = 2 * k, 2 * k + 1
                qml.RZ(phi=delta_occ / 2.0, wires=ka)
                qml.RZ(phi=delta_occ / 2.0, wires=kb)
            for k in self.vir_endpoints:
                ka, kb = 2 * k, 2 * k + 1
                qml.RZ(phi=delta_vir / 2.0, wires=ka)
                qml.RZ(phi=delta_vir / 2.0, wires=kb)
            # Micro-Jastrow pre-echo
            for (p, q) in self.mixer_edges:
                pa, pb = 2 * p, 2 * p + 1
                qa, qb = 2 * q, 2 * q + 1
                qml.IsingZZ(phi=zeta / 2.0, wires=[pa, qa])
                qml.IsingZZ(phi=zeta / 2.0, wires=[pb, qb])
            # Mixer XY with independent alphas
            for edge_idx, (p, q) in enumerate(self.mixer_edges):
                alpha_pq = alpha_list[edge_idx]
                pa, pb = 2 * p, 2 * p + 1
                qa, qb = 2 * q, 2 * q + 1
                self._u_xy_pair(theta=alpha_pq, a=pa, b=qa)  # alpha
                self._u_xy_pair(theta=alpha_pq, a=pb, b=qb)  # beta
            # Micro-Jastrow post-echo
            for (p, q) in self.mixer_edges:
                pa, pb = 2 * p, 2 * p + 1
                qa, qb = 2 * q, 2 * q + 1
                qml.IsingZZ(phi=-zeta / 2.0, wires=[pa, qa])
                qml.IsingZZ(phi=-zeta / 2.0, wires=[pb, qb])
            # Phase post-echo
            for k in self.occ_endpoints:
                ka, kb = 2 * k, 2 * k + 1
                qml.RZ(phi=-delta_occ / 2.0, wires=ka)
                qml.RZ(phi=-delta_occ / 2.0, wires=kb)
            for k in self.vir_endpoints:
                ka, kb = 2 * k, 2 * k + 1
                qml.RZ(phi=-delta_vir / 2.0, wires=ka)
                qml.RZ(phi=-delta_vir / 2.0, wires=kb)

            # Step 4: Backbone M^(2): repeat EPD^twist + BLED on q2(p)
            for p_index, p in enumerate(self.occ):
                if p in self.backbone2:
                    q2 = self.backbone2[p]
                    chi_p = chi_list[p_index]
                    theta_p = theta_list[p_index]
                    phi_s = twist_for_p(p)
                    pa, pb = 2 * p, 2 * p + 1
                    qa, qb = 2 * q2, 2 * q2 + 1
                    # EPD^twist with fixed coupler theta_c
                    qml.IsingZZ(phi=chi_p / 2.0, wires=[pa, pb])
                    qml.IsingZZ(phi=chi_p / 2.0, wires=[qa, qb])
                    self._u_txy_pair(theta=self.theta_c, phi=phi_s, a=pa, b=qa)  # alpha
                    self._u_txy_pair(theta=self.theta_c, phi=phi_s, a=pb, b=qb)  # beta
                    qml.IsingZZ(phi=-chi_p / 2.0, wires=[pa, pb])
                    qml.IsingZZ(phi=-chi_p / 2.0, wires=[qa, qb])
                    # BLED echo around TXY singles
                    qml.IsingZZ(phi=eta_back / 2.0, wires=[pa, qa])
                    qml.IsingZZ(phi=eta_back / 2.0, wires=[pb, qb])
                    self._u_txy_pair(theta=theta_p, phi=phi_s, a=pa, b=qa)  # alpha
                    self._u_txy_pair(theta=theta_p, phi=phi_s, a=pb, b=qb)  # beta
                    qml.IsingZZ(phi=-eta_back / 2.0, wires=[pa, qa])
                    qml.IsingZZ(phi=-eta_back / 2.0, wires=[pb, qb])

    # -------------------- Helpers --------------------
    def _disjoint_pairs(self, items: List[int]) -> List[Tuple[int, int]]:
        pairs: List[Tuple[int, int]] = []
        for i in range(0, len(items) - 1, 2):
            pairs.append((items[i], items[i + 1]))
        return pairs

    def _build_weights(self) -> Dict[Tuple[int, int], float]:
        # Heuristic MP2-like weights based on frontier proximity and rank matching
        weights: Dict[Tuple[int, int], float] = {}
        if len(self.occ) == 0 or len(self.vir) == 0:
            return weights
        for p in self.occ:
            rp = (self.n_alpha - 1) - p  # 0 at frontier, larger deeper in occ
            for q in self.vir:
                rq = q - self.n_alpha  # 0 at frontier, larger deeper in vir
                # Favor similar ranks and closeness to frontier
                denom_align = 1.0 + abs(float(rp) - float(rq))
                denom_range = 1.0 + float(rp + rq)
                w = 1.0 / (denom_align * denom_range)
                weights[(p, q)] = w
        return weights

    def _greedy_backbone(self, exclude_q: Set[int]) -> Dict[int, int]:
        # Build a maximum-weight matching from occ to vir with q disjointness
        pairs = list(self.weights.items())
        # Sort by descending weight for greedy selection
        pairs.sort(key=lambda kv: kv[1], reverse=True)
        assigned: Dict[int, int] = {}
        used_q: Set[int] = set(exclude_q)
        for (p, q), _w in pairs:
            if p in assigned:
                continue
            if q in used_q:
                continue
            assigned[p] = q
            used_q.add(q)
            if len(assigned) >= len(self.occ):
                break
        return assigned

    def _build_mixer_edges(self) -> List[Tuple[int, int]]:
        # Always include backbone edges (union of both backbones)
        base_set: List[Tuple[int, int]] = []
        for p, q in sorted(self.backbone1.items()):
            base_set.append((p, q))
        for p, q in sorted(self.backbone2.items()):
            base_set.append((p, q))
        # Deduplicate while preserving order
        seen: Set[Tuple[int, int]] = set()
        base_edges: List[Tuple[int, int]] = []
        for e in base_set:
            if e not in seen:
                seen.add(e)
                base_edges.append(e)
        # Target K edges total
        K_target = max(2 * len(self.occ), int(math.ceil(self.rho_mix * len(self.occ))))
        # All possible edges sorted by weight (desc)
        all_edges = list(self.weights.items())
        all_edges.sort(key=lambda kv: kv[1], reverse=True)
        # Add top non-backbone edges until reaching K_target
        extra_needed = max(0, K_target - len(base_edges))
        for (p, q), _w in all_edges:
            if extra_needed <= 0:
                break
            e = (p, q)
            if e in seen:
                continue
            base_edges.append(e)
            seen.add(e)
            extra_needed -= 1
        return base_edges

    @staticmethod
    def _u_xy_pair(theta: float, a: int, b: int) -> None:
        # U_XY_pair(i,j; theta) = exp[-i theta/2 (XX + YY)] = IsingXX(theta) · IsingYY(theta)
        qml.IsingXX(phi=theta, wires=[a, b])
        qml.IsingYY(phi=theta, wires=[a, b])

    @staticmethod
    def _u_txy_pair(theta: float, phi: float, a: int, b: int) -> None:
        # U_TXY_pair(i,j; theta, phi) = exp[-i theta/2 (cos phi XX + sin phi YY)]
        qml.IsingXX(phi=theta * qml.math.cos(phi), wires=[a, b])
        qml.IsingYY(phi=theta * qml.math.sin(phi), wires=[a, b])
