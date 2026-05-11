from typing import cast, Dict, List, Tuple, Optional

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math


class EPD_DB_XY_Min_BLED_StaticEov_EPDcenter(BaseVQEAnsatz):
    """EPD-DB-XY-Min+BLED-StaticEov-EPDcenter ansatz.

    Layer order: U_relax -> U_bb2(centered) -> U_mix+echo -> U_bb1(centered)

    - RHF reference is prepared by occupying the first n_electrons spin orbitals.
    - Spatial index p maps to wires: alpha=2*p, beta=2*p+1.
    - Backbones and mixer edges are computed once from a heuristic MP2-like weight.
    - Centered BLED: uniform RZZ(±eta_back/2) wraps the entire (EPD + TXY) backbone block.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        n_layers: int = 2,
        rho_mix: float = 2.0,
        theta_c: float = math.pi / 4.0,  # fixed EPD coupler
        use_active_space: bool = True,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # Sizes
        self.n_qubits = self.hamiltonian.get_n_qubits()

        if use_active_space:
            n_spin = self.hamiltonian.get_active_spin_orbitals()
            n_elec = self.hamiltonian.get_active_electrons()
            n_orb = self.hamiltonian.get_active_orbitals()
        else:
            n_spin = self.hamiltonian.get_spin_orbitals()
            n_elec = self.hamiltonian.get_electrons()
            n_orb = self.hamiltonian.get_molecular_orbitals()

        # Fallbacks
        if n_spin is None or n_spin <= 0:
            n_spin = self.hamiltonian.get_spin_orbitals()
        if n_orb is None or n_orb <= 0:
            n_orb = max(1, int(n_spin // 2) if n_spin is not None else 1)
        if n_elec is None or n_elec < 0:
            n_elec = self.hamiltonian.get_electrons()

        self.n_spin = int(n_spin)
        self.n_orb = int(n_orb)
        self.n_elec = int(n_elec)

        # RHF partition
        self.occ_count = min(self.n_orb, self.n_elec // 2)
        self.vir_count = max(0, self.n_orb - self.occ_count)
        self.occ_orbs = list(range(self.occ_count))
        self.vir_orbs = list(range(self.occ_count, self.n_orb))

        # Hyperparameters
        self.n_layers = int(max(1, n_layers))
        self.rho_mix = float(max(0.0, rho_mix))
        self.theta_c = float(theta_c)

        # Build backbone matchings and fixed mixer edges
        self._build_backbones_and_mixer_edges()

        # Parameter count per layer
        # 2 (gamma_occ, gamma_vir) + occ_count (chi) + occ_count (theta)
        # + 2 (phi_even, phi_odd) + 1 (eta_back) + m_edges (alpha)
        # + 1 (zeta) + 2 (delta_occ, delta_vir)
        self.layer_param_count = 2 + self.occ_count + self.occ_count + 2 + 1 + self.m_edges + 1 + 2
        self.n_params = self.n_layers * self.layer_param_count

        # Precompute endpoint sets for mixer phase echoes
        occ_end = set(p for (p, _) in self.mixer_edges)
        vir_end = set(q for (_, q) in self.mixer_edges)
        self._occ_endpoints = sorted(occ_end)
        self._vir_endpoints = sorted(vir_end)

    # ------------------------- helpers: wires and sets -------------------------
    def _wire_alpha(self, p: int) -> int:
        return 2 * p

    def _wire_beta(self, p: int) -> int:
        return 2 * p + 1

    def _matching_pairs(self, indices: List[int]) -> List[Tuple[int, int]]:
        pairs: List[Tuple[int, int]] = []
        for k in range(0, len(indices) - 1, 2):
            pairs.append((indices[k], indices[k + 1]))
        return pairs

    # ------------------------- weights and graph construction -------------------------
    def _build_weights(self) -> List[Tuple[float, int, int]]:
        # Heuristic MP2-like weight using spatial index distance
        cands: List[Tuple[float, int, int]] = []
        if self.occ_count <= 0 or self.vir_count <= 0:
            return cands
        for p in self.occ_orbs:
            for q in self.vir_orbs:
                d = max(1, (q - p))
                w = 1.0 / (1.0 + float(d * d))
                cands.append((w, p, q))
        cands.sort(key=lambda t: (-t[0], (t[2] - t[1]), t[1], t[2]))
        return cands

    def _greedy_matching(self, cands: List[Tuple[float, int, int]], used_p: set, used_q: set) -> Dict[int, int]:
        match: Dict[int, int] = {}
        for _, p, q in cands:
            if p in used_p or q in used_q:
                continue
            match[p] = q
            used_p.add(p)
            used_q.add(q)
            if len(match) >= min(self.occ_count, self.vir_count):
                break
        return match

    def _build_backbones_and_mixer_edges(self) -> None:
        cands = self._build_weights()
        # Backbone 1
        used_p1, used_q1 = set(), set()
        bb1 = self._greedy_matching(cands, used_p1, used_q1)
        # Backbone 2 (disjoint from backbone 1)
        used_p2, used_q2 = set(bb1.keys()), set(bb1.values())
        bb2 = self._greedy_matching(cands, used_p2, used_q2)

        self.backbone1: Dict[int, int] = bb1
        self.backbone2: Dict[int, int] = bb2

        # Mixer edges: include both backbones then add top by weight up to K= rho_mix*|occ|
        edges_set = set((p, q) for p, q in bb1.items()) | set((p, q) for p, q in bb2.items())
        K_target = max(2 * self.occ_count, int(round(self.rho_mix * float(self.occ_count))))
        total_pairs = self.occ_count * self.vir_count
        K_target = min(K_target, total_pairs) if total_pairs > 0 else 0

        for _, p, q in cands:
            if len(edges_set) >= K_target:
                break
            edges_set.add((p, q))

        self.mixer_edges: List[Tuple[int, int]] = sorted(list(edges_set))
        self.m_edges = len(self.mixer_edges)

    # ------------------------- building blocks -------------------------
    def _twisted_xy(self, p: int, q: int, theta: float, phi: float) -> None:
        # Implements exp(-i theta/2 (cos(phi) XX + sin(phi) YY)) on both spins
        ax, bx = self._wire_alpha(p), self._wire_alpha(q)
        ay, by = self._wire_beta(p), self._wire_beta(q)
        c = qml.math.cos(phi)
        s = qml.math.sin(phi)
        qml.IsingXX(phi=theta * c, wires=[ax, bx])
        qml.IsingYY(phi=theta * s, wires=[ax, bx])
        qml.IsingXX(phi=theta * c, wires=[ay, by])
        qml.IsingYY(phi=theta * s, wires=[ay, by])

    def _epd_block(self, p: int, q: int, chi_p: float, phi_twist: float) -> None:
        # EPD with fixed coupler theta_c, echoed by on-site ZZ
        qml.IsingZZ(phi=chi_p, wires=[self._wire_alpha(p), self._wire_beta(p)])
        qml.IsingZZ(phi=chi_p, wires=[self._wire_alpha(q), self._wire_beta(q)])
        self._twisted_xy(p=p, q=q, theta=self.theta_c, phi=phi_twist)
        qml.IsingZZ(phi=-chi_p, wires=[self._wire_alpha(p), self._wire_beta(p)])
        qml.IsingZZ(phi=-chi_p, wires=[self._wire_alpha(q), self._wire_beta(q)])

    def _bb_center_block(self, p: int, q: int, chi_p: float, theta_p: float, phi_twist: float, eta_back: float) -> None:
        # Centered BLED around the entire backbone (EPD + TXY)
        qml.IsingZZ(phi=eta_back, wires=[self._wire_alpha(p), self._wire_alpha(q)])
        qml.IsingZZ(phi=eta_back, wires=[self._wire_beta(p), self._wire_beta(q)])
        self._epd_block(p=p, q=q, chi_p=chi_p, phi_twist=phi_twist)
        self._twisted_xy(p=p, q=q, theta=theta_p, phi=phi_twist)
        qml.IsingZZ(phi=-eta_back, wires=[self._wire_alpha(p), self._wire_alpha(q)])
        qml.IsingZZ(phi=-eta_back, wires=[self._wire_beta(p), self._wire_beta(q)])

    # ------------------------- main circuit -------------------------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the EPD-DB-XY-Min+BLED-StaticEov-EPDcenter ansatz.

        Params per layer:
            [gamma_occ, gamma_vir,
             chi_p... (occ_count), theta_p... (occ_count),
             phi_even, phi_odd, eta_back,
             alpha_(p,q)... for mixer_edges (m_edges),
             zeta, delta_occ, delta_vir]
        """
        # Prepare RHF reference |HF>
        for w in range(min(self.n_elec, self.n_spin)):
            qml.PauliX(wires=w)

        if self.n_orb <= 1:
            return

        occ_pairs = self._matching_pairs(self.occ_orbs)
        vir_pairs = self._matching_pairs(self.vir_orbs)

        idx = 0
        for _layer in range(self.n_layers):
            gamma_occ = params[idx + 0]
            gamma_vir = params[idx + 1]
            pos = idx + 2

            chi_vals = [params[pos + k] for k in range(self.occ_count)]
            pos += self.occ_count
            theta_vals = [params[pos + k] for k in range(self.occ_count)]
            pos += self.occ_count

            phi_even = params[pos + 0]
            phi_odd = params[pos + 1]
            pos += 2

            eta_back = params[pos + 0]
            pos += 1

            alpha_vals = [params[pos + k] for k in range(self.m_edges)]
            pos += self.m_edges
            zeta = params[pos + 0]
            delta_occ = params[pos + 1]
            delta_vir = params[pos + 2]
            pos += 3

            # U_relax: XY-only on disjoint pairs in occ and vir
            for i, j in occ_pairs:
                qml.IsingXY(phi=-2.0 * gamma_occ, wires=[self._wire_alpha(i), self._wire_alpha(j)])
                qml.IsingXY(phi=-2.0 * gamma_occ, wires=[self._wire_beta(i), self._wire_beta(j)])
            for u, v in vir_pairs:
                qml.IsingXY(phi=-2.0 * gamma_vir, wires=[self._wire_alpha(u), self._wire_alpha(v)])
                qml.IsingXY(phi=-2.0 * gamma_vir, wires=[self._wire_beta(u), self._wire_beta(v)])

            # U_bb2-centered
            if self.backbone2:
                for p, q in self.backbone2.items():
                    chi_p = chi_vals[p] if p < len(chi_vals) else 0.0
                    theta_p = theta_vals[p] if p < len(theta_vals) else 0.0
                    phi_twist = phi_even if (p % 2 == 0) else phi_odd
                    self._bb_center_block(p=p, q=q, chi_p=chi_p, theta_p=theta_p, phi_twist=phi_twist, eta_back=eta_back)

            # U_mix+echo on fixed E_ov
            for p in self._occ_endpoints:
                qml.RZ(phi=0.5 * delta_occ, wires=self._wire_alpha(p))
                qml.RZ(phi=0.5 * delta_occ, wires=self._wire_beta(p))
            for q in self._vir_endpoints:
                qml.RZ(phi=0.5 * delta_vir, wires=self._wire_alpha(q))
                qml.RZ(phi=0.5 * delta_vir, wires=self._wire_beta(q))

            for (p, q) in self.mixer_edges:
                qml.IsingZZ(phi=zeta, wires=[self._wire_alpha(p), self._wire_alpha(q)])
                qml.IsingZZ(phi=zeta, wires=[self._wire_beta(p), self._wire_beta(q)])

            for e_idx, (p, q) in enumerate(self.mixer_edges):
                a = alpha_vals[e_idx] if e_idx < len(alpha_vals) else 0.0
                qml.IsingXY(phi=-2.0 * a, wires=[self._wire_alpha(p), self._wire_alpha(q)])
                qml.IsingXY(phi=-2.0 * a, wires=[self._wire_beta(p), self._wire_beta(q)])

            for (p, q) in self.mixer_edges:
                qml.IsingZZ(phi=-zeta, wires=[self._wire_alpha(p), self._wire_alpha(q)])
                qml.IsingZZ(phi=-zeta, wires=[self._wire_beta(p), self._wire_beta(q)])

            for p in self._occ_endpoints:
                qml.RZ(phi=-0.5 * delta_occ, wires=self._wire_alpha(p))
                qml.RZ(phi=-0.5 * delta_occ, wires=self._wire_beta(p))
            for q in self._vir_endpoints:
                qml.RZ(phi=-0.5 * delta_vir, wires=self._wire_alpha(q))
                qml.RZ(phi=-0.5 * delta_vir, wires=self._wire_beta(q))

            # U_bb1-centered
            if self.backbone1:
                for p, q in self.backbone1.items():
                    chi_p = chi_vals[p] if p < len(chi_vals) else 0.0
                    theta_p = theta_vals[p] if p < len(theta_vals) else 0.0
                    phi_twist = phi_even if (p % 2 == 0) else phi_odd
                    self._bb_center_block(p=p, q=q, chi_p=chi_p, theta_p=theta_p, phi_twist=phi_twist, eta_back=eta_back)

            idx += self.layer_param_count

    # ------------------------- optional: parameter initialization suggestion -------------------------
    def suggest_initial_params(self, seed: Optional[int] = None) -> qml.numpy.ndarray:
        """Return a suggested initialization vector in [0, 0.1] with small twists around pi/4.
        The returned array has shape (n_params,).
        Note: This helper does not modify circuit behavior; external optimizers may ignore it.
        """
        rng = None
        if seed is not None:
            import random as _py_rand
            _py_rand.seed(seed)
            rng = _py_rand
        else:
            import random as _py_rand
            rng = _py_rand

        def urand(a: float = 0.0, b: float = 0.1) -> float:
            return rng.uniform(a, b)

        # Build a single layer then tile L times
        per_layer: List[float] = []
               # gamma_occ, gamma_vir
        per_layer += [urand(), urand()]
        # chi_p (occ_count)
        per_layer += [urand() for _ in range(self.occ_count)]
        # theta_p (occ_count)
        per_layer += [urand() for _ in range(self.occ_count)]
        # phi_even ~ pi/4 +/- 0.05, phi_odd ~ pi/4 +/- 0.05
        per_layer += [math.pi / 4.0 + rng.uniform(-0.05, 0.05), math.pi / 4.0 + rng.uniform(-0.05, 0.05)]
        # eta_back
        per_layer += [urand()]
        # alpha edges from weights scaled by 0.06 and clipped to 0.1
        # Recompute weights dict for quick lookup
        wmap: Dict[Tuple[int, int], float] = {}
        for w, p, q in self._build_weights():
            wmap[(p, q)] = w
        for (p, q) in self.mixer_edges:
            w = wmap.get((p, q), 0.0)
            a0 = min(0.1, max(0.0, 0.06 * w))
            per_layer.append(a0)
        # zeta, delta_occ, delta_vir
        per_layer += [urand(), urand(), urand()]

        vec = per_layer * self.n_layers
        return qml.numpy.array(vec)
