from typing import Dict, List, Optional, Tuple, cast

import math

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class EPDDBXY2MixPE4SplitMix(BaseVQEAnsatz):
    """EPD-DB-XY2-Mix-PE4-SplitMix Ansatz

    Same core as EPD-DB-XY2-Mix-PE4 with color-split phase echo and two-pass
    mixer scheduling via edge coloring (E_A, E_B). Particle number and spin are
    preserved using alpha/beta-symmetric operations and ZZ phases.

    Hyperparameters have conservative high-accuracy defaults and the ansatz
    adapts automatically to the problem size derived from the Hamiltonian.

    Args:
        device (BaseDevice): target device wrapper
        hamiltonian (MolecularHamiltonian): molecular Hamiltonian
        n_layers (int, optional): number of layers L. Defaults to 2.
        rho_mix (float, optional): mixer edge density multiplier; K≈rho_mix*|occ|. Defaults to 2.0.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        n_layers: int = 2,
        rho_mix: float = 2.0,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # --- Infer device wire labels and count (robust to wrapper differences) ---
        def _get_device_wires(dev: BaseDevice) -> Optional[List]:
            # Try common attributes on wrappers and underlying PL devices
            for attr in ("wires",):
                if hasattr(dev, attr):
                    try:
                        w = getattr(dev, attr)
                        return list(w)
                    except Exception:
                        pass
            for attr in ("pl_device", "device"):
                if hasattr(dev, attr):
                    inner = getattr(dev, attr)
                    if hasattr(inner, "wires"):
                        try:
                            return list(inner.wires)
                        except Exception:
                            pass
            # Fallback unknown
            return None

        device_wires = _get_device_wires(self.device)
        device_n_wires = len(device_wires) if device_wires is not None else None

        # Sizes from Hamiltonian (allowed getters only)
        self.n_qubits: int = self.hamiltonian.get_n_qubits()
        n_spin_orb = self.hamiltonian.get_spin_orbitals()
        if n_spin_orb is None or n_spin_orb <= 0:
            n_spin_orb = self.n_qubits

        # Ensure we never address wires not present on the device
        if device_n_wires is not None and device_n_wires < self.n_qubits:
            self.n_qubits = device_n_wires
            n_spin_orb = self.n_qubits
        self.n_spatial: int = max(0, n_spin_orb // 2)

        # Build a mapping from logical indices [0..n_qubits-1] to actual device wire labels
        if device_wires is not None:
            self._wires: List = list(device_wires)[: self.n_qubits]
        else:
            self._wires = list(range(self.n_qubits))

        # Helper to validate spatial indices against available wires
        def _valid_spatial_index(s: int) -> bool:
            return (s is not None) and (s >= 0) and ((2 * s + 1) < self.n_qubits)

        nelec = self.hamiltonian.get_electrons()
        n_occ = max(0, min(self.n_spatial, nelec // 2))
        n_vir = max(0, self.n_spatial - n_occ)

        # Store hyperparameters
        self.n_layers: int = max(1, int(n_layers))
        self.rho_mix: float = float(rho_mix)

        # Index lists over spatial orbitals
        self.occ_list: List[int] = list(range(n_occ))
        self.vir_list: List[int] = list(range(n_occ, n_occ + n_vir))
        self.n_occ: int = n_occ
        self.n_vir: int = n_vir

        # Heuristic MP2-like weights using index gap proxy; normalized to [0,1]
        weights: Dict[Tuple[int, int], float] = {}
        if self.n_occ > 0 and self.n_vir > 0:
            vals: List[float] = []
            for p in self.occ_list:
                for q in self.vir_list:
                    gap = max(1, q - p)
                    w = 1.0 / ((1.0 + float(gap)) ** 1.5)
                    weights[(p, q)] = w
                    vals.append(w)
            w_max = max(vals) if vals else 1.0
            if w_max <= 0:
                w_max = 1.0
            for k in list(weights.keys()):
                weights[k] = weights[k] / w_max

        # Build two disjoint greedy backbones M^(1) and M^(2)
        self.backbone1: Dict[int, int] = {}
        self.backbone2: Dict[int, int] = {}
        if weights:
            # sort candidates for each p by weight
            pref: Dict[int, List[int]] = {}
            for p in self.occ_list:
                ranked = sorted(((q, weights[(p, q)]) for q in self.vir_list), key=lambda x: x[1], reverse=True)
                pref[p] = [q for q, _ in ranked]
            used_q1: set = set()
            for p in self.occ_list:
                for q in pref[p]:
                    if q not in used_q1:
                        self.backbone1[p] = q
                        used_q1.add(q)
                        break
            used_q2: set = set(used_q1)
            for p in self.occ_list:
                for q in pref[p]:
                    if q not in used_q2:
                        self.backbone2[p] = q
                        used_q2.add(q)
                        break

        # Filter any backbone entries that would map beyond available wires
        self.backbone1 = {p: q for p, q in self.backbone1.items() if _valid_spatial_index(p) and _valid_spatial_index(q)}
        self.backbone2 = {p: q for p, q in self.backbone2.items() if _valid_spatial_index(p) and _valid_spatial_index(q)}

        # Select top-K mixer edges by weight
        ranked_edges: List[Tuple[int, int, float]] = []
        for p in self.occ_list:
            for q in self.vir_list:
                if (p, q) in weights:
                    ranked_edges.append((p, q, weights[(p, q)]))
        ranked_edges.sort(key=lambda x: x[2], reverse=True)
        K_target = int(math.ceil(self.rho_mix * float(self.n_occ))) if (self.n_occ > 0 and self.n_vir > 0) else 0
        K_target = max(0, min(K_target, len(ranked_edges)))
        top_edges: List[Tuple[int, int]] = [(p, q) for (p, q, _) in ranked_edges[:K_target]]

        # Endpoints participating
        occ_end_set = set(self.backbone1.keys()) | set(self.backbone2.keys()) | {p for p, _ in top_edges}
        vir_end_set = set(self.backbone1.values()) | set(self.backbone2.values()) | {q for _, q in top_edges}
        self.occ_end: List[int] = sorted([s for s in list(occ_end_set) if _valid_spatial_index(s)])
        self.vir_end: List[int] = sorted([s for s in list(vir_end_set) if _valid_spatial_index(s)])

        # Two disjoint intra-space matchings (color-1 and color-2) for occ_end and vir_end
        def two_matchings(vertices: List[int]) -> Tuple[List[Tuple[int, int]], List[Tuple[int, int]]]:
            v = sorted(vertices)
            m1: List[Tuple[int, int]] = []
            m2: List[Tuple[int, int]] = []
            for i in range(0, len(v) - 1, 2):
                m1.append((v[i], v[i + 1]))
            for i in range(1, len(v) - 1, 2):
                m2.append((v[i], v[i + 1]))
            return m1, m2

        self.m_occ_1, self.m_occ_2 = two_matchings(self.occ_end)
        self.m_vir_1, self.m_vir_2 = two_matchings(self.vir_end)

        # Assign colors (1 or 2) to endpoints; unmatched get nearest neighbor's color or 1
        def assign_colors(vertices: List[int], m1: List[Tuple[int, int]], m2: List[Tuple[int, int]]) -> Dict[int, int]:
            color: Dict[int, int] = {}
            for a, b in m1:
                color[a] = 1
                color[b] = 1
            for a, b in m2:
                color.setdefault(a, 2)
                color.setdefault(b, 2)
            v_sorted = sorted(vertices)
            for u in v_sorted:
                if u not in color:
                    nearest = None
                    best = 10**9
                    for w in color.keys():
                        d = abs(w - u)
                        if d < best:
                            best = d
                            nearest = w
                    color[u] = color.get(nearest, 1)
            return color

        self.color_occ: Dict[int, int] = assign_colors(self.occ_end, self.m_occ_1, self.m_occ_2)
        self.color_vir: Dict[int, int] = assign_colors(self.vir_end, self.m_vir_1, self.m_vir_2)
        self.occ_end_color1: List[int] = [k for k in self.occ_end if self.color_occ.get(k, 1) == 1]
        self.occ_end_color2: List[int] = [k for k in self.occ_end if self.color_occ.get(k, 1) == 2]
        self.vir_end_color1: List[int] = [k for k in self.vir_end if self.color_vir.get(k, 1) == 1]
        self.vir_end_color2: List[int] = [k for k in self.vir_end if self.color_vir.get(k, 1) == 2]

        # Edge-color Eov into two disjoint matchings E_A, E_B
        def greedy_matching(edges: List[Tuple[int, int]]) -> List[Tuple[int, int]]:
            used_o: set = set()
            used_v: set = set()
            M: List[Tuple[int, int]] = []
            for (p, q) in edges:
                if (p not in used_o) and (q not in used_v):
                    M.append((p, q))
                    used_o.add(p)
                    used_v.add(q)
            return M

        # Filter top edges to those safely representable on available wires
        def _filter_edges(edges: List[Tuple[int, int]]) -> List[Tuple[int, int]]:
            return [(p, q) for (p, q) in edges if _valid_spatial_index(p) and _valid_spatial_index(q)]

        E_A = greedy_matching(_filter_edges(top_edges))
        remaining = [e for e in _filter_edges(top_edges) if e not in E_A]
        E_B = greedy_matching(remaining)

        # Keep used edges in fixed order: E_A then E_B
        self.eov_edges_A: List[Tuple[int, int]] = E_A
        self.eov_edges_B: List[Tuple[int, int]] = E_B
        self.eov_edges_used: List[Tuple[int, int]] = list(self.eov_edges_A) + list(self.eov_edges_B)
        self.K_mix: int = len(self.eov_edges_used)

        # Map each used edge to its alpha index
        self.edge_to_alpha_idx: Dict[Tuple[int, int], int] = {}
        for idx, e in enumerate(self.eov_edges_used):
            self.edge_to_alpha_idx[e] = idx

        # Parameter count per layer:
        # 4 (gammas) + 2*n_occ (chi/theta) + 2 (twists) + K_mix (alpha per used edge) + 1 (zeta) + 4 (phase deltas)
        self.params_per_layer: int = 4 + (2 * self.n_occ) + 2 + self.K_mix + 1 + 4
        total_params = self.n_layers * self.params_per_layer
        self.n_params: int = max(1, int(total_params))

    # --------------------- Wire mapping helpers (alpha/beta) ---------------------
    def _map_wire(self, i: int):
        return self._wires[i]

    def _alpha(self, s: int) -> int:
        return self._map_wire(2 * s)

    def _beta(self, s: int) -> int:
        return self._map_wire(2 * s + 1)

    # ----------------------------- Gate macros ----------------------------------
    def _apply_xy_pair(self, s1: int, s2: int, theta) -> None:
        # U_XY_pair(i,j; theta) = exp[-i (theta/2) (XX + YY)]
        # Guard against out-of-range indices (can occur if device has fewer wires than Hamiltonian)
        if (2 * s1 + 1) >= self.n_qubits or (2 * s2 + 1) >= self.n_qubits:
            return
        a1, b1 = self._alpha(s1), self._beta(s1)
        a2, b2 = self._alpha(s2), self._beta(s2)
        qml.IsingXX(phi=theta, wires=(a1, a2))
        qml.IsingYY(phi=theta, wires=(a1, a2))
        qml.IsingXX(phi=theta, wires=(b1, b2))
        qml.IsingYY(phi=theta, wires=(b1, b2))

    def _apply_txy_pair(self, s1: int, s2: int, theta, phi) -> None:
        # U_TXY_pair(i,j; theta, phi) = exp[-i (theta/2) (cos phi XX + sin phi YY)]
        if (2 * s1 + 1) >= self.n_qubits or (2 * s2 + 1) >= self.n_qubits:
            return
        a1, b1 = self._alpha(s1), self._beta(s1)
        a2, b2 = self._alpha(s2), self._beta(s2)
        c = qml.numpy.cos(phi)
        s = qml.numpy.sin(phi)
        qml.IsingXX(phi=theta * c, wires=(a1, a2))
        qml.IsingYY(phi=theta * s, wires=(a1, a2))
        qml.IsingXX(phi=theta * c, wires=(b1, b2))
        qml.IsingYY(phi=theta * s, wires=(b1, b2))

    def _apply_rzz_same_spatial(self, s: int, kappa) -> None:
        if (2 * s + 1) >= self.n_qubits:
            return
        qml.IsingZZ(phi=kappa, wires=(self._alpha(s), self._beta(s)))

    # ----------------------------- Param slicing --------------------------------
    def _slice_layer_params(self, params: qml.numpy.ndarray, layer: int):
        base = layer * self.params_per_layer
        i = base
        gamma_occ_1 = params[i]; i += 1
        gamma_occ_2 = params[i]; i += 1
        gamma_vir_1 = params[i]; i += 1
        gamma_vir_2 = params[i]; i += 1

        chi_list: List = []
        theta_list: List = []
        for _ in range(self.n_occ):
            chi_list.append(params[i]); i += 1
            theta_list.append(params[i]); i += 1

        dphi_even = params[i]; i += 1
        dphi_odd = params[i]; i += 1

        alpha_list: List = []
        for _ in range(self.K_mix):
            alpha_list.append(params[i]); i += 1

        zeta = params[i]; i += 1

        delta_occ_1 = params[i]; i += 1
        delta_occ_2 = params[i]; i += 1
        delta_vir_1 = params[i]; i += 1
        delta_vir_2 = params[i]; i += 1

        return (
            gamma_occ_1,
            gamma_occ_2,
            gamma_vir_1,
            gamma_vir_2,
            chi_list,
            theta_list,
            dphi_even,
            dphi_odd,
            alpha_list,
            zeta,
            delta_occ_1,
            delta_occ_2,
            delta_vir_1,
            delta_vir_2,
        )

    # ------------------------------- Circuit ------------------------------------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """EPD-DB-XY2-Mix-PE4-SplitMix layer stack on |HF>.

        Per-layer parameter order:
        [gamma_occ_1, gamma_occ_2, gamma_vir_1, gamma_vir_2,
         chi_p (p=0..n_occ-1), theta_p (p=0..n_occ-1), dphi_even, dphi_odd,
         alpha_{edge in E_A then E_B}, zeta,
         delta_occ_1, delta_occ_2, delta_vir_1, delta_vir_2]
        """
        # RHF |HF> occupation: first n_occ spatial orbitals filled (alpha & beta)
        bitstring = qml.numpy.zeros((self.n_qubits,), dtype=int)
        for s in range(self.n_occ):
            # Map in bitstring index space (0..n_qubits-1)
            idx_a = 2 * s
            idx_b = 2 * s + 1
            if idx_a < self.n_qubits:
                bitstring[idx_a] = 1
            if idx_b < self.n_qubits:
                bitstring[idx_b] = 1
        qml.BasisState(state=bitstring, wires=self._wires)

        for l in range(self.n_layers):
            (
                gamma_occ_1,
                gamma_occ_2,
                gamma_vir_1,
                gamma_vir_2,
                chi_list,
                theta_list,
                dphi_even,
                dphi_odd,
                alpha_list,
                zeta,
                delta_occ_1,
                delta_occ_2,
                delta_vir_1,
                delta_vir_2,
            ) = self._slice_layer_params(params=params, layer=l)

            # 1) Two-color intra-space XY relaxations
            for (i, j) in self.m_occ_1:
                self._apply_xy_pair(i, j, gamma_occ_1)
            for (i, j) in self.m_occ_2:
                self._apply_xy_pair(i, j, gamma_occ_2)
            for (u, v) in self.m_vir_1:
                self._apply_xy_pair(u, v, gamma_vir_1)
            for (u, v) in self.m_vir_2:
                self._apply_xy_pair(u, v, gamma_vir_2)

            # Staggered twists
            phi_even = qml.numpy.pi / 4.0 + dphi_even
            phi_odd = qml.numpy.pi / 4.0 + dphi_odd

            # 2) Backbone M^(2): EPD^twist then TXY with shared chi_p, theta_p
            for p in self.occ_list:
                q2 = self.backbone2.get(p, None)
                if q2 is None:
                    continue
                chi_p = chi_list[p]
                theta_p = theta_list[p]
                phi_twist = phi_even if (p % 2 == 0) else phi_odd
                # EPD with fixed coupler theta_c = pi/4
                self._apply_rzz_same_spatial(p, chi_p / 2.0)
                self._apply_rzz_same_spatial(q2, chi_p / 2.0)
                self._apply_txy_pair(p, q2, qml.numpy.pi / 4.0, phi_twist)
                self._apply_rzz_same_spatial(p, -chi_p / 2.0)
                self._apply_rzz_same_spatial(q2, -chi_p / 2.0)
                # Follow with TXY(theta_p)
                self._apply_txy_pair(p, q2, theta_p, phi_twist)

            # Helper to fetch alpha index for an edge
            def alpha_for_edge(edge: Tuple[int, int]):
                idx = self.edge_to_alpha_idx.get(edge, None)
                if idx is None:
                    return None
                return alpha_list[idx]

            # 3) Mixer pass A (color-1 phase echo)
            for k in self.occ_end_color1:
                if (2 * k + 1) < self.n_qubits:
                    qml.RZ(phi=delta_occ_1 / 2.0, wires=self._alpha(k))
                    qml.RZ(phi=delta_occ_1 / 2.0, wires=self._beta(k))
            for k in self.vir_end_color1:
                if (2 * k + 1) < self.n_qubits:
                    qml.RZ(phi=delta_vir_1 / 2.0, wires=self._alpha(k))
                    qml.RZ(phi=delta_vir_1 / 2.0, wires=self._beta(k))
            for (p, q) in self.eov_edges_A:
                if (2 * p + 1) < self.n_qubits and (2 * q + 1) < self.n_qubits:
                    qml.IsingZZ(phi=zeta / 2.0, wires=(self._alpha(p), self._alpha(q)))
                    qml.IsingZZ(phi=zeta / 2.0, wires=(self._beta(p), self._beta(q)))
            for (p, q) in self.eov_edges_A:
                a = alpha_for_edge((p, q))
                if a is not None:
                    self._apply_xy_pair(p, q, a)
            for (p, q) in self.eov_edges_A:
                if (2 * p + 1) < self.n_qubits and (2 * q + 1) < self.n_qubits:
                    qml.IsingZZ(phi=-zeta / 2.0, wires=(self._alpha(p), self._alpha(q)))
                    qml.IsingZZ(phi=-zeta / 2.0, wires=(self._beta(p), self._beta(q)))
            for k in self.occ_end_color1:
                if (2 * k + 1) < self.n_qubits:
                    qml.RZ(phi=-delta_occ_1 / 2.0, wires=self._alpha(k))
                    qml.RZ(phi=-delta_occ_1 / 2.0, wires=self._beta(k))
            for k in self.vir_end_color1:
                if (2 * k + 1) < self.n_qubits:
                    qml.RZ(phi=-delta_vir_1 / 2.0, wires=self._alpha(k))
                    qml.RZ(phi=-delta_vir_1 / 2.0, wires=self._beta(k))

            # 4) Mixer pass B (color-2 phase echo)
            for k in self.occ_end_color2:
                if (2 * k + 1) < self.n_qubits:
                    qml.RZ(phi=delta_occ_2 / 2.0, wires=self._alpha(k))
                    qml.RZ(phi=delta_occ_2 / 2.0, wires=self._beta(k))
            for k in self.vir_end_color2:
                if (2 * k + 1) < self.n_qubits:
                    qml.RZ(phi=delta_vir_2 / 2.0, wires=self._alpha(k))
                    qml.RZ(phi=delta_vir_2 / 2.0, wires=self._beta(k))
            for (p, q) in self.eov_edges_B:
                if (2 * p + 1) < self.n_qubits and (2 * q + 1) < self.n_qubits:
                    qml.IsingZZ(phi=zeta / 2.0, wires=(self._alpha(p), self._alpha(q)))
                    qml.IsingZZ(phi=zeta / 2.0, wires=(self._beta(p), self._beta(q)))
            for (p, q) in self.eov_edges_B:
                a = alpha_for_edge((p, q))
                if a is not None:
                    self._apply_xy_pair(p, q, a)
            for (p, q) in self.eov_edges_B:
                if (2 * p + 1) < self.n_qubits and (2 * q + 1) < self.n_qubits:
                    qml.IsingZZ(phi=-zeta / 2.0, wires=(self._alpha(p), self._alpha(q)))
                    qml.IsingZZ(phi=-zeta / 2.0, wires=(self._beta(p), self._beta(q)))
            for k in self.occ_end_color2:
                if (2 * k + 1) < self.n_qubits:
                    qml.RZ(phi=-delta_occ_2 / 2.0, wires=self._alpha(k))
                    qml.RZ(phi=-delta_occ_2 / 2.0, wires=self._beta(k))
            for k in self.vir_end_color2:
                if (2 * k + 1) < self.n_qubits:
                    qml.RZ(phi=-delta_vir_2 / 2.0, wires=self._alpha(k))
                    qml.RZ(phi=-delta_vir_2 / 2.0, wires=self._beta(k))

            # 5) Backbone M^(1): EPD^twist then TXY
            for p in self.occ_list:
                q1 = self.backbone1.get(p, None)
                if q1 is None:
                    continue
                chi_p = chi_list[p]
                theta_p = theta_list[p]
                phi_twist = phi_even if (p % 2 == 0) else phi_odd
                self._apply_rzz_same_spatial(p, chi_p / 2.0)
                self._apply_rzz_same_spatial(q1, chi_p / 2.0)
                self._apply_txy_pair(p, q1, qml.numpy.pi / 4.0, phi_twist)
                self._apply_rzz_same_spatial(p, -chi_p / 2.0)
                self._apply_rzz_same_spatial(q1, -chi_p / 2.0)
                self._apply_txy_pair(p, q1, theta_p, phi_twist)
