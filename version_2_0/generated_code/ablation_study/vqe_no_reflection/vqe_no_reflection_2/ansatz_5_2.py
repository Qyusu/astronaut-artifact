from typing import cast, List, Tuple, Optional, Sequence, Dict

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math


class IREPDEPDDBHTVIC(BaseVQEAnsatz):
    """IR-EPD-DB-HT+VIC ansatz: Twisted EPD Dual-Backbone with Per-Edge Mixer, Micro‑Jastrow, and Irrep‑Binned Virtual Interference.

    Hyperparameters (defaults):
        - L: number of layers (default 2)
        - rho_mix: mixer density factor (default 2.0)
        - enable_psi_mix: include a single cross‑irrep VIC parameter per layer if cross edges exist (default False)
        - orbital_energies: optional list of RHF spatial orbital energies (len = n_orbitals)
        - eri_diag: optional 2D array (n_orbitals x n_orbitals) for (pq||pq) diagonals
        - irrep_labels: optional list of symmetry irrep labels per spatial orbital
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        L: int = 2,
        rho_mix: float = 2.0,
        enable_psi_mix: bool = False,
        orbital_energies: Optional[Sequence[float]] = None,
        eri_diag: Optional[Sequence[Sequence[float]]] = None,
        irrep_labels: Optional[Sequence[object]] = None,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # Sizes
        self.n_qubits: int = int(self.hamiltonian.get_n_qubits())
        self.n_orbitals: int = self.n_qubits // 2
        try:
            nelec = int(self.hamiltonian.get_active_electrons())
        except Exception:
            nelec = int(self.hamiltonian.get_electrons())
        self.n_docc: int = min(self.n_orbitals, max(nelec, 0) // 2)

        # Partitions
        self.occ: List[int] = list(range(self.n_docc))
        self.vir: List[int] = list(range(self.n_docc, self.n_orbitals))

        # Optional chemistry data
        self.orbital_energies: Optional[List[float]] = list(orbital_energies) if orbital_energies is not None else None
        self.eri_diag: Optional[List[List[float]]] = [list(row) for row in eri_diag] if eri_diag is not None else None
        self.irrep_labels: Optional[List[object]] = list(irrep_labels) if irrep_labels is not None else None

        # Hyperparameters
        self.L: int = max(1, int(L))
        self.rho_mix: float = float(rho_mix) if rho_mix is not None else 2.0
        self.enable_psi_mix: bool = bool(enable_psi_mix)

        # Precompute structures
        self._occ_pairs: List[Tuple[int, int]] = self._build_disjoint_pairs(self.occ)
        self._vir_pairs: List[Tuple[int, int]] = self._build_disjoint_pairs(self.vir)
        self._weights: Dict[Tuple[int, int], float] = self._build_weights()
        self._q1_for_p, self._q2_for_p = self._build_dual_backbone_matchings()
        self._Eov_edges: List[Tuple[int, int]] = self._build_mixer_edges()
        self._vic_groups: Dict[object, List[Tuple[int, int]]] = self._build_vic_groups()
        self._vic_irreps: List[object] = list(self._vic_groups.keys())
        self._vic_cross_edges: List[Tuple[int, int]] = self._build_vic_cross_edges()
        self._has_cross_vic: bool = len(self._vic_cross_edges) > 0

        # Parameter count per layer: [6 scalars] + |occ| chi + |Eov| alphas + |irrep_VIC| psi (+1 if psi_mix enabled & exists)
        self._n_occ: int = len(self.occ)
        self._n_Eov: int = len(self._Eov_edges)
        self._n_vic_irreps: int = len(self._vic_irreps)
        self._has_psi_mix_param: bool = self.enable_psi_mix and self._has_cross_vic
        self._per_layer_params: int = 6 + self._n_occ + self._n_Eov + self._n_vic_irreps + (1 if self._has_psi_mix_param else 0)
        self.n_params: int = self.L * self._per_layer_params

    # -------- wire helpers --------
    def _alpha_wire(self, p: int) -> int:
        return p

    def _beta_wire(self, p: int) -> int:
        return p + self.n_orbitals

    # -------- construction helpers --------
    def _same_irrep(self, p: int, q: int) -> bool:
        if self.irrep_labels is None:
            return True
        if p < 0 or q < 0 or p >= self.n_orbitals or q >= self.n_orbitals:
            return True
        return self.irrep_labels[p] == self.irrep_labels[q]

    def _build_disjoint_pairs(self, indices: List[int]) -> List[Tuple[int, int]]:
        pairs: List[Tuple[int, int]] = []
        for i in range(0, len(indices) - 1, 2):
            pairs.append((indices[i], indices[i + 1]))
        return pairs

    def _build_weights(self) -> Dict[Tuple[int, int], float]:
        eps = 1e-3
        weights: Dict[Tuple[int, int], float] = {}
        for p in self.occ:
            for q in self.vir:
                num = 1.0
                den = 1.0
                if self.eri_diag is not None:
                    try:
                        num = abs(float(self.eri_diag[p][q]))
                    except Exception:
                        num = 1.0
                if self.orbital_energies is not None:
                    try:
                        den = max(abs(float(self.orbital_energies[q]) - float(self.orbital_energies[p])), eps)
                    except Exception:
                        den = 1.0
                w = num / den
                weights[(p, q)] = float(w) if math.isfinite(w) else 1.0
        return weights

    def _greedy_matching(self, available_q: List[int]) -> Tuple[Dict[int, int], List[int]]:
        used_q: set = set()
        match: Dict[int, int] = {}
        for p in self.occ:
            candidates_same = [q for q in available_q if self._same_irrep(p, q) and (p, q) in self._weights and q not in used_q]
            q_choice: Optional[int] = None
            if len(candidates_same) > 0:
                q_choice = max(candidates_same, key=lambda qx: self._weights.get((p, qx), 0.0))
            else:
                candidates_all = [q for q in available_q if (p, q) in self._weights and q not in used_q]
                if len(candidates_all) > 0:
                    q_choice = max(candidates_all, key=lambda qx: self._weights.get((p, qx), 0.0))
            if q_choice is not None:
                match[p] = int(q_choice)
                used_q.add(int(q_choice))
        return match, list(used_q)

    def _build_dual_backbone_matchings(self) -> Tuple[List[Optional[int]], List[Optional[int]]]:
        m1, used_q1 = self._greedy_matching(list(self.vir))
        remaining_q = [q for q in self.vir if q not in set(used_q1)]
        m2, _used_q2 = self._greedy_matching(remaining_q)

        q1_for_p: List[Optional[int]] = [m1.get(p, None) for p in self.occ]
        q2_for_p: List[Optional[int]] = [m2.get(p, None) for p in self.occ]

        # Fallback reuse for unmatched p in second matching
        if len(self.vir) > 0:
            for i, p in enumerate(self.occ):
                if q2_for_p[i] is None:
                    same_irrep_qs = [q for q in self.vir if self._same_irrep(p, q)]
                    if len(same_irrep_qs) > 0:
                        q_best = max(same_irrep_qs, key=lambda qx: self._weights.get((p, qx), 0.0))
                    else:
                        q_best = max(self.vir, key=lambda qx: self._weights.get((p, qx), 0.0))
                    q2_for_p[i] = int(q_best)
        return q1_for_p, q2_for_p

    def _build_mixer_edges(self) -> List[Tuple[int, int]]:
        edges_all: List[Tuple[int, int, float]] = []
        for p in self.occ:
            for q in self.vir:
                if self._same_irrep(p, q):
                    edges_all.append((p, q, self._weights.get((p, q), 0.0)))
        edges_all.sort(key=lambda x: x[2], reverse=True)
        K = max(1, int(round(self.rho_mix * max(1, len(self.occ)))))
        K = min(K, len(edges_all)) if len(edges_all) > 0 else 0
        return [(p, q) for (p, q, _w) in edges_all[:K]]

    def _build_vic_groups(self) -> Dict[object, List[Tuple[int, int]]]:
        groups: Dict[object, List[Tuple[int, int]]] = {}
        if self.irrep_labels is None:
            return groups
        for idx_p, p in enumerate(self.occ):
            q1 = self._q1_for_p[idx_p]
            q2 = self._q2_for_p[idx_p]
            if q1 is None or q2 is None:
                continue
            r1 = self.irrep_labels[q1]
            r2 = self.irrep_labels[q2]
            if r1 == r2:
                if r1 not in groups:
                    groups[r1] = []
                groups[r1].append((q1, q2))
        return groups

    def _build_vic_cross_edges(self) -> List[Tuple[int, int]]:
        edges: List[Tuple[int, int]] = []
        if self.irrep_labels is None:
            return edges
        for idx_p, _p in enumerate(self.occ):
            q1 = self._q1_for_p[idx_p]
            q2 = self._q2_for_p[idx_p]
            if q1 is None or q2 is None:
                continue
            if self.irrep_labels[q1] != self.irrep_labels[q2]:
                edges.append((q1, q2))
        return edges

    # -------- gate macros --------
    def _U_XY_pair(self, w1: int, w2: int, theta) -> None:
        if qml.math.allclose(theta, 0.0):
            return
        qml.IsingXX(phi=theta, wires=(w1, w2))
        qml.IsingYY(phi=theta, wires=(w1, w2))

    def _U_TXY_pair(self, w1: int, w2: int, theta, phi) -> None:
        c = qml.math.cos(phi)
        s = qml.math.sin(phi)
        if not qml.math.allclose(theta * c, 0.0):
            qml.IsingXX(phi=theta * c, wires=(w1, w2))
        if not qml.math.allclose(theta * s, 0.0):
            qml.IsingYY(phi=theta * s, wires=(w1, w2))

    def _RZZ(self, w1: int, w2: int, kappa) -> None:
        if qml.math.allclose(kappa, 0.0):
            return
        qml.IsingZZ(phi=kappa, wires=(w1, w2))

    # -------- main circuit --------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the ansatz. Per-layer parameter layout:
        [gamma_occ, gamma_vir, theta_c_offset, phi_even_offset, phi_odd_offset, zeta,
         chi_0..chi_{|occ|-1}, alpha_0..alpha_{|Eov|-1}, psi_r over VIC irreps (|R|), (psi_mix opt)]
        """
        qnp = qml.numpy

        # Prepare RHF reference |HF>
        for p in self.occ:
            qml.PauliX(wires=self._alpha_wire(p))
            qml.PauliX(wires=self._beta_wire(p))

        if self.n_orbitals == 0 or len(self.occ) == 0:
            return

        for l in range(self.L):
            base = l * self._per_layer_params
            gamma_occ = params[base + 0]
            gamma_vir = params[base + 1]
            theta_c = qnp.pi / 4.0 + params[base + 2]
            phi_even = qnp.pi / 4.0 + params[base + 3]
            phi_odd = qnp.pi / 4.0 + params[base + 4]
            zeta = params[base + 5]

            chi_start = base + 6
            alpha_start = chi_start + self._n_occ
            vic_start = alpha_start + self._n_Eov
            psi_mix_idx = vic_start + self._n_vic_irreps if self._has_psi_mix_param else None

            # 1) Intra-space relaxations
            if not qml.math.allclose(gamma_occ, 0.0):
                for (i, j) in self._occ_pairs:
                    self._U_XY_pair(self._alpha_wire(i), self._alpha_wire(j), gamma_occ)
                    self._U_XY_pair(self._beta_wire(i), self._beta_wire(j), gamma_occ)
            if not qml.math.allclose(gamma_vir, 0.0):
                for (u, v) in self._vir_pairs:
                    self._U_XY_pair(self._alpha_wire(u), self._alpha_wire(v), gamma_vir)
                    self._U_XY_pair(self._beta_wire(u), self._beta_wire(v), gamma_vir)

            # 2) Backbone M^(1) with twisted EPD
            for idx_p, p in enumerate(self.occ):
                q1 = self._q1_for_p[idx_p]
                if q1 is None:
                    continue
                chi_p = params[chi_start + idx_p]
                phi = phi_even if (p % 2 == 0) else phi_odd
                self._RZZ(self._alpha_wire(p), self._beta_wire(p), chi_p)
                self._RZZ(self._alpha_wire(q1), self._beta_wire(q1), chi_p)
                self._U_TXY_pair(self._alpha_wire(p), self._alpha_wire(q1), theta_c, phi)
                self._U_TXY_pair(self._beta_wire(p), self._beta_wire(q1), theta_c, phi)
                self._RZZ(self._alpha_wire(p), self._beta_wire(p), -chi_p)
                self._RZZ(self._alpha_wire(q1), self._beta_wire(q1), -chi_p)

            # 3) Micro‑Jastrow echo + per-edge heterogeneous mixer
            if len(self._Eov_edges) > 0:
                if not qml.math.allclose(zeta, 0.0):
                    for (p, q) in self._Eov_edges:
                        self._RZZ(self._alpha_wire(p), self._alpha_wire(q), zeta)
                        self._RZZ(self._beta_wire(p), self._beta_wire(q), zeta)
                for k, (p, q) in enumerate(self._Eov_edges):
                    alpha_pq = params[alpha_start + k]
                    self._U_XY_pair(self._alpha_wire(p), self._alpha_wire(q), alpha_pq)
                    self._U_XY_pair(self._beta_wire(p), self._beta_wire(q), alpha_pq)
                if not qml.math.allclose(zeta, 0.0):
                    for (p, q) in self._Eov_edges:
                        self._RZZ(self._alpha_wire(p), self._alpha_wire(q), -zeta)
                        self._RZZ(self._beta_wire(p), self._beta_wire(q), -zeta)

            # 4) Virtual-Interference Couplers (irrep-binned)
            if self._n_vic_irreps > 0:
                for r_idx, r in enumerate(self._vic_irreps):
                    psi_r = params[vic_start + r_idx]
                    if qml.math.allclose(psi_r, 0.0):
                        continue
                    for (q1, q2) in self._vic_groups[r]:
                        self._U_XY_pair(self._alpha_wire(q1), self._alpha_wire(q2), psi_r)
                        self._U_XY_pair(self._beta_wire(q1), self._beta_wire(q2), psi_r)
            if self._has_psi_mix_param and psi_mix_idx is not None:
                psi_mix = params[psi_mix_idx]
                if not qml.math.allclose(psi_mix, 0.0):
                    for (q1, q2) in self._vic_cross_edges:
                        self._U_XY_pair(self._alpha_wire(q1), self._alpha_wire(q2), psi_mix)
                        self._U_XY_pair(self._beta_wire(q1), self._beta_wire(q2), psi_mix)

            # 5) Backbone M^(2) with twisted EPD
            for idx_p, p in enumerate(self.occ):
                q2 = self._q2_for_p[idx_p]
                if q2 is None:
                    continue
                chi_p = params[chi_start + idx_p]
                phi = phi_even if (p % 2 == 0) else phi_odd
                self._RZZ(self._alpha_wire(p), self._beta_wire(p), chi_p)
                self._RZZ(self._alpha_wire(q2), self._beta_wire(q2), chi_p)
                self._U_TXY_pair(self._alpha_wire(p), self._alpha_wire(q2), theta_c, phi)
                self._U_TXY_pair(self._beta_wire(p), self._beta_wire(q2), theta_c, phi)
                self._RZZ(self._alpha_wire(p), self._beta_wire(p), -chi_p)
                self._RZZ(self._alpha_wire(q2), self._beta_wire(q2), -chi_p)
