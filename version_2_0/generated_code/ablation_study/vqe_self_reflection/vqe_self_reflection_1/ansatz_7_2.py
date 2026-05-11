from typing import cast, List, Tuple, Dict, Optional

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math


class PCNCSchmidtXEBFPlusAnsatz(BaseVQEAnsatz):
    """PC-NC-Schmidt XEBF+ ansatz (parameter-compressed, MI-guided structure with FEB-style blocks).

    Design summary:
    - Number-conserving mixers via XY (IsingXY) on spin-aligned pairs.
    - FEB-style exchanges realized with FermionicSingleExcitation/DoubleExcitation (FSE/FDE).
    - Palindromic cross-echo using FEBized SPB ring and shared exchanges.
    - Geminal–Jastrow micro-echo and pair-Z diagonal phases.
    - Optional one-shot NOization pre-rotation (neighbor OrbitalRotation with small angle).
    - Parameter sharing per layer; free-parameter budgets scale O(N).

    Hyperparameters default to conservative values; all derived structures are device/topology agnostic.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        L: Optional[int] = None,
        S: Optional[int] = None,
        w_sch: Optional[int] = None,
        D: Optional[int] = None,
        c_exch: float = 1.0,
        c_gem: float = 0.5,
        apply_noization: bool = True,
        no_phi: float = 0.1,
        use_mrep: bool = False,
        mrep_phase: float = 0.05,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)
        self.n_qubits = self.hamiltonian.get_n_qubits()

        # Derived counts
        self.n_spin_orbitals = self.n_qubits
        self.n_spatial = max(1, self.n_spin_orbitals // 2)

        # Hyperparameters with defaults and guards
        self.L = 2 if L is None else max(1, int(L))
        self.S = 2 if S is None else max(0, int(S))
        if w_sch is None:
            self.w_sch = 2 if self.n_spatial > 12 else 1
        else:
            self.w_sch = max(0, int(w_sch))
        if D is None:
            d_auto = max(1, math.ceil(math.log2(max(2, self.n_spatial))))
            self.D = max(2, min(3, d_auto))
        else:
            self.D = max(1, int(D))
        self.c_exch = max(0.0, float(c_exch))
        self.c_gem = max(0.0, float(c_gem))
        self.apply_noization = bool(apply_noization)
        self.no_phi = float(no_phi)
        self.use_mrep = bool(use_mrep)
        self.mrep_phase = float(mrep_phase)

        # Build logical topology
        self._build_topology()

        # Determine compressed-parameter budgets and selections
        self._build_budgets_and_selections()

        # Build parameter layout and count
        self._build_param_layout()

    # -------------------------- Topology utilities --------------------------
    def _alpha(self, p: int) -> Optional[int]:
        w = 2 * p
        return w if w < self.n_qubits else None

    def _beta(self, p: int) -> Optional[int]:
        w = 2 * p + 1
        return w if w < self.n_qubits else None

    def _edges_distance(self, d: int) -> List[Tuple[int, int]]:
        if d <= 0 or self.n_spatial <= 1:
            return []
        return [(p, p + d) for p in range(0, self.n_spatial - d)]

    def _matching_even(self) -> List[Tuple[int, int]]:
        return [(p, p + 1) for p in range(0, self.n_spatial - 1, 2)]

    def _matching_odd(self) -> List[Tuple[int, int]]:
        return [(p, p + 1) for p in range(1, self.n_spatial - 1, 2)]

    def _expander_edges(self) -> List[Tuple[int, int]]:
        if self.n_spatial < 2:
            return []
        stride = self.n_spatial // 2
        if stride == 0:
            return []
        if self.n_spatial % 2 == 0:
            return [(p, p + stride) for p in range(stride)]
        return [(p, p + stride) for p in range(self.n_spatial - stride)]

    def _butterfly_stages(self) -> List[List[Tuple[int, int]]]:
        stages: List[List[Tuple[int, int]]] = []
        for s in range(1, self.S + 1):
            size = 2 ** s
            half = 2 ** (s - 1)
            pairs: List[Tuple[int, int]] = []
            for base in range(0, self.n_spatial, size):
                for i in range(half):
                    a = base + i
                    b = base + i + half
                    if a < self.n_spatial and b < min(base + size, self.n_spatial):
                        pairs.append((a, b))
            stages.append(pairs)
        return stages

    def _ring_edges(self) -> List[Tuple[int, int]]:
        if self.n_spatial <= 1:
            return []
        return [(p, (p + 1) % self.n_spatial) for p in range(self.n_spatial)]

    def _shells(self) -> List[List[Tuple[int, int]]]:
        # Evenly partition distances 1..(N-1) into D shells
        shells: List[List[Tuple[int, int]]] = []
        max_d = max(1, self.n_spatial - 1)
        # Assign ranges as near-uniform blocks
        bounds: List[Tuple[int, int]] = []
        last = 1
        for s in range(self.D):
            if s < self.D - 1:
                end = 1 + (s + 1) * (max_d // self.D)
            else:
                end = max_d + 1
            bounds.append((last, end))
            last = end
        for (d0, d1) in bounds:
            shell_pairs: List[Tuple[int, int]] = []
            for d in range(d0, min(d1, max_d + 1)):
                shell_pairs.extend(self._edges_distance(d))
            shells.append(shell_pairs)
        return shells

    def _build_topology(self) -> None:
        self.match_even = self._matching_even()
        self.match_odd = self._matching_odd()
        self.sch_A: List[List[Tuple[int, int]]] = []
        self.sch_B: List[List[Tuple[int, int]]] = []
        for r in range(1, self.w_sch + 1):
            edges = self._edges_distance(r)
            A = [(p, q) for (p, q) in edges if (p % 2) == 0]
            B = [(p, q) for (p, q) in edges if (p % 2) == 1]
            self.sch_A.append(A)
            self.sch_B.append(B)
        self.cross_AB = self.match_odd[:] if self.w_sch > 0 else []
        self.shells = self._shells()
        self.expander_E = self._expander_edges()
        self.butterfly = self._butterfly_stages()
        self.ring_spb = self._ring_edges()
        self.ex_shared = self._edges_distance(1)
        self.free_edges_all = self.match_odd[:]
        self.gem_pairs_all = self.match_even[:]

    # -------------------- Budgets and selections (compressed) --------------------
    def _build_budgets_and_selections(self) -> None:
        # Linear budgets
        k_exch = int(math.ceil(self.c_exch * self.n_spatial))
        k_gem = int(math.ceil(self.c_gem * self.n_spatial))
        self.free_edges_sel = self.free_edges_all[: k_exch if k_exch > 0 else 0]
        self.gem_pairs_sel = self.gem_pairs_all[: k_gem if k_gem > 0 else 0]

    # -------------------------- Parameter layout ---------------------------
    def _build_param_layout(self) -> None:
        # Seed parameters: [phi_seed, s1, s2]
        seed_count = 3

        # Per-layer counts (compressed sharing)
        n_loc = self.n_qubits  # U_loc RZ per spin-orbital
        n_sch = self.w_sch + 1  # alpha_intra[r] shared across A/B, plus beta
        n_bg = self.D  # gamma_d per shell
        n_exp = 1  # phi_exp shared
        n_bf = self.S  # psi_s per butterfly stage
        n_xe = 2  # Theta_shared, lambda_ring
        n_mgj = len(self.gem_pairs_sel) + self.D  # vartheta per selected geminal + chi_d per shell
        n_pairz = 1  # global xi
        n_free = len(self.free_edges_sel)  # theta_free per selected free edge

        self.per_layer_counts = {
            "loc": n_loc,
            "sch": n_sch,
            "bg": n_bg,
            "exp": n_exp,
            "bf": n_bf,
            "xe": n_xe,
            "mgj": n_mgj,
            "pairz": n_pairz,
            "free": n_free,
        }

        per_layer_total = sum(self.per_layer_counts.values())
        self.n_params = seed_count + self.L * per_layer_total

        # Global seed slice
        self.seed_slice = (0, seed_count)

        # Relative offsets inside a layer
        rel_offsets: Dict[str, Tuple[int, int]] = {}
        off = 0
        for key in ["loc", "sch", "bg", "exp", "bf", "xe", "mgj", "pairz", "free"]:
            size = self.per_layer_counts[key]
            rel_offsets[key] = (off, off + size)
            off += size

        # Absolute layer slices
        self.layer_slices: List[Dict[str, Tuple[int, int]]] = []
        base = seed_count
        for _ in range(self.L):
            layer_map: Dict[str, Tuple[int, int]] = {}
            for key, (r0, r1) in rel_offsets.items():
                layer_map[key] = (base + r0, base + r1)
            self.layer_slices.append(layer_map)
            base += per_layer_total

    # ---------------------------- Gate helpers -----------------------------
    def _apply_xy_pair(self, angle: float, p: int, q: int) -> None:
        # Apply XY mixer on both spins; optional MREP phase as additional ZZ
        for spin in (0, 1):
            wa = 2 * p + spin
            wb = 2 * q + spin
            if wa < self.n_qubits and wb < self.n_qubits:
                qml.IsingXY(phi=-2.0 * angle, wires=[wa, wb])
                if self.use_mrep and self.mrep_phase != 0.0:
                    qml.IsingZZ(phi=2.0 * self.mrep_phase, wires=[wa, wb])

    def _apply_xy_on_edges(self, angle: float, edges: List[Tuple[int, int]]) -> None:
        for (p, q) in edges:
            self._apply_xy_pair(angle=angle, p=p, q=q)

    def _apply_fse_pair(self, angle: float, p: int, q: int, spin: int) -> None:
        # Fermionic single excitation between spin orbitals (p, q) with given spin
        i = 2 * p + spin
        j = 2 * q + spin
        if i >= self.n_qubits or j >= self.n_qubits:
            return
        w0, w1 = (i, j) if i <= j else (j, i)
        wires = list(range(w0, w1 + 1))
        if len(wires) >= 2:
            qml.FermionicSingleExcitation(weight=angle, wires=wires)

    def _apply_fse_edges_bispin(self, angle: float, edges: List[Tuple[int, int]]) -> None:
        for (p, q) in edges:
            self._apply_fse_pair(angle=angle, p=p, q=q, spin=0)
            self._apply_fse_pair(angle=angle, p=p, q=q, spin=1)

    def _apply_fde_geminal(self, angle: float, p: int, q: int) -> None:
        wa, wb = self._alpha(p), self._beta(p)
        wc, wd = self._alpha(q), self._beta(q)
        if None in (wa, wb, wc, wd):
            return
        wires1 = [wa, wb]
        wires2 = [wc, wd]
        qml.FermionicDoubleExcitation(weight=angle, wires1=wires1, wires2=wires2)

    def _apply_zz_shell(self, phi: float, shell_edges: List[Tuple[int, int]]) -> None:
        # Apply sum ZZ over all spin combinations in shell
        for (p, q) in shell_edges:
            a = self._alpha(p)
            b = self._alpha(q)
            if a is not None and b is not None:
                qml.IsingZZ(phi=phi, wires=[a, b])
            a = self._alpha(p)
            b = self._beta(q)
            if a is not None and b is not None:
                qml.IsingZZ(phi=phi, wires=[a, b])
            a = self._beta(p)
            b = self._alpha(q)
            if a is not None and b is not None:
                qml.IsingZZ(phi=phi, wires=[a, b])
            a = self._beta(p)
            b = self._beta(q)
            if a is not None and b is not None:
                qml.IsingZZ(phi=phi, wires=[a, b])

    def _apply_pairZ(self, xi: float) -> None:
        for p in range(self.n_spatial):
            a = self._alpha(p)
            b = self._beta(p)
            if a is not None and b is not None:
                qml.IsingZZ(phi=2.0 * xi, wires=[a, b])

    # ------------------------------ Circuit --------------------------------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """PC-NC-Schmidt XEBF+ circuit.

        Args:
            params (qml.numpy.ndarray): shape (n_params,). Do not reassign; index as needed.
        """
        # Prepare Hartree-Fock reference
        try:
            n_elec = int(self.hamiltonian.get_electrons())
        except Exception:
            n_elec = 0
        for w in range(min(n_elec, self.n_qubits)):
            qml.X(wires=w)

        # Optional one-shot NOization pre-rotation (neighbor orbital rotations)
        if self.apply_noization and self.n_spatial >= 2:
            for p in range(self.n_spatial - 1):
                wa = self._alpha(p)
                wb = self._beta(p)
                wc = self._alpha(p + 1)
                wd = self._beta(p + 1)
                if None not in (wa, wb, wc, wd):
                    qml.OrbitalRotation(phi=self.no_phi, wires=[wa, wb, wc, wd])

        # Unpack seed
        s0, s1 = self.seed_slice
        phi_seed = params[s0 + 0]
        seed_s1 = params[s0 + 1]
        seed_s2 = params[s0 + 2]

        # U_seed: global small RZ and two nearest-neighbor XY matchings
        for w in range(self.n_qubits):
            qml.RZ(phi=phi_seed, wires=w)
        if self.match_odd:
            self._apply_xy_on_edges(angle=seed_s1, edges=self.match_odd)
        if self.match_even:
            self._apply_xy_on_edges(angle=seed_s2, edges=self.match_even)

        # Layers
        for ell in range(self.L):
            ls = self.layer_slices[ell]

            # U_loc: per-qubit phases
            a, b = ls["loc"]
            for w, angle in enumerate(params[a:b]):
                if w < self.n_qubits:
                    qml.RZ(phi=angle, wires=w)

            # U_Sch^{NC}: intra distance-r shared alphas + single beta on cross_AB
            a, b = ls["sch"]
            idx = a
            for r in range(self.w_sch):
                if idx >= b:
                    break
                angle_r = params[idx]
                # apply to both A and B partitions
                edges_r = []
                if r < len(self.sch_A):
                    edges_r += self.sch_A[r]
                if r < len(self.sch_B):
                    edges_r += self.sch_B[r]
                self._apply_xy_on_edges(angle=angle_r, edges=edges_r)
                idx += 1
            if idx < b and self.cross_AB:
                beta_shared = params[idx]
                self._apply_xy_on_edges(angle=beta_shared, edges=self.cross_AB)

            # U_BG: Jastrow ZZ per shell gamma_d (IsingZZ(phi=2*gamma_d))
            a, b = ls["bg"]
            for j, gamma_d in enumerate(params[a:b]):
                phi = 2.0 * gamma_d
                shell_edges = self.shells[j] if j < len(self.shells) else []
                self._apply_zz_shell(phi=phi, shell_edges=shell_edges)

            # U_EXP: expander with shared angle
            a, b = ls["exp"]
            if a < b and self.expander_E:
                self._apply_xy_on_edges(angle=params[a], edges=self.expander_E)

            # U_BF: butterfly stages
            a, b = ls["bf"]
            for j, psi_s in enumerate(params[a:b]):
                if j < len(self.butterfly):
                    self._apply_xy_on_edges(angle=psi_s, edges=self.butterfly[j])

            # U_XE (FEB-ized palindromic cross-echo): SPB ring and shared exchanges via FSE
            a, b = ls["xe"]
            Theta_shared = params[a] if (a < b) else 0.0
            lambda_ring = params[a + 1] if (a + 1 < b) else 0.0
            if self.ring_spb or self.ex_shared:
                if self.ring_spb:
                    self._apply_fse_edges_bispin(angle=+0.5 * lambda_ring, edges=self.ring_spb)
                if self.ex_shared:
                    self._apply_fse_edges_bispin(angle=+0.5 * Theta_shared, edges=self.ex_shared)
                if self.ring_spb:
                    self._apply_fse_edges_bispin(angle=-1.0 * lambda_ring, edges=self.ring_spb)
                if self.ex_shared:
                    self._apply_fse_edges_bispin(angle=+0.5 * Theta_shared, edges=self.ex_shared)
                if self.ring_spb:
                    self._apply_fse_edges_bispin(angle=+0.5 * lambda_ring, edges=self.ring_spb)

            # U_MGJ micro-echo: geminal (FDE) and Jastrow ZZ per shell
            a, b = ls["mgj"]
            n_g = len(self.gem_pairs_sel)
            varthetas = [params[a + i] for i in range(min(n_g, max(0, b - a)))]
            chis = [params[a + n_g + j] for j in range(max(0, b - a - n_g))]
            # gem(+θ/2)
            for i, (p, q) in enumerate(self.gem_pairs_sel):
                if i < len(varthetas):
                    self._apply_fde_geminal(angle=+0.5 * varthetas[i], p=p, q=q)
            # J(+chi/2) -> IsingZZ(phi = chi)
            for j, shell_edges in enumerate(self.shells[: len(chis)]):
                self._apply_zz_shell(phi=chis[j], shell_edges=shell_edges)
            # gem(-θ)
            for i, (p, q) in enumerate(self.gem_pairs_sel):
                if i < len(varthetas):
                    self._apply_fde_geminal(angle=-1.0 * varthetas[i], p=p, q=q)
            # J(+chi/2)
            for j, shell_edges in enumerate(self.shells[: len(chis)]):
                self._apply_zz_shell(phi=chis[j], shell_edges=shell_edges)
            # gem(+θ/2)
            for i, (p, q) in enumerate(self.gem_pairs_sel):
                if i < len(varthetas):
                    self._apply_fde_geminal(angle=+0.5 * varthetas[i], p=p, q=q)

            # U_pairZ: global xi
            a, b = ls["pairz"]
            if a < b:
                self._apply_pairZ(xi=params[a])

            # U_EX^{free}: FEB single-excitation edges outside echo
            a, b = ls["free"]
            for i, theta_f in enumerate(params[a:b]):
                if i < len(self.free_edges_sel):
                    p, q = self.free_edges_sel[i]
                    self._apply_fse_edges_bispin(angle=theta_f, edges=[(p, q)])
