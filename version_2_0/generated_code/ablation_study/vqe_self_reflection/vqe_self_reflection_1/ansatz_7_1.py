from typing import cast, List, Tuple, Dict, Optional

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math
from pennylane import math as qml_math


class NCSchmidtXEBFRefinedAnsatz(BaseVQEAnsatz):
    """NC-Schmidt XEBF (refined) ansatz.

    Topology- and device-agnostic number-conserving ansatz using XY-family primitives
    with palindromic cross-echo, Schmidt-style bandwidth-limited matchings,
    expander+butterfly layers, geminal–Jastrow micro-echo, and pair-Z.

    Hyperparameters use conservative defaults and are computed from the number of qubits
    to keep O(N)–O(N^2) scaling bounded.

    Args:
        device: execution device
        hamiltonian: MolecularHamiltonian (only get_* methods are used)
        L: number of macro layers (default: 2)
        S: number of butterfly stages (default: 2)
        w_sch: Schmidt width (matchings by distance up to w_sch, default: 1)
        D: number of distance shells for diagonal ZZ couplings (default computed: 2 for N<=12 else 3)
        use_beta: whether to enable XY(β,θ) via RZ sandwiches (default: False)

    Notes:
        - Parameters (params) are trainable angles and provided by the optimizer.
        - Initial HF state is prepared based on the number of electrons.
        - The circuit is independent of device connectivity; all pairings are logical.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        L: Optional[int] = None,
        S: Optional[int] = None,
        w_sch: Optional[int] = None,
        D: Optional[int] = None,
        use_beta: bool = False,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)
        self.n_qubits = self.hamiltonian.get_n_qubits()
        self.use_beta = use_beta

        # Derive counts
        self.n_spin_orbitals = self.n_qubits
        # Spatial-orbital assumption: interleaved spin ordering [p_alpha, p_beta] per spatial orbital p.
        self.n_spatial = max(1, self.n_spin_orbitals // 2)

        # Hyperparameters with robust defaults
        self.L = 2 if L is None else max(1, int(L))
        self.S = 2 if S is None else max(0, int(S))
        self.w_sch = 1 if w_sch is None else max(0, int(w_sch))
        if D is None:
            # clamp(ceil(log2 N), 2, 3)
            d_auto = max(1, math.ceil(math.log2(max(2, self.n_spatial))))
            self.D = max(2, min(3, d_auto))
        else:
            self.D = max(1, int(D))

        # Precompute logical pairings/topology
        self._build_topology()

        # Parameter bookkeeping: build a deterministic slicing layout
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
        # disjoint pairs (0,1), (2,3), ... (no wrap)
        return [(p, p + 1) for p in range(0, self.n_spatial - 1, 2)]

    def _matching_odd(self) -> List[Tuple[int, int]]:
        # disjoint pairs (1,2), (3,4), ... (no wrap)
        return [(p, p + 1) for p in range(1, self.n_spatial - 1, 2)]

    def _expander_edges(self) -> List[Tuple[int, int]]:
        if self.n_spatial < 2:
            return []
        # Pair across halves (Clements-like expander); if odd, drop the last unpaired
        stride = self.n_spatial // 2
        if stride == 0:
            return []
        if self.n_spatial % 2 == 0:
            return [(p, p + stride) for p in range(stride)]
        # odd n: pair first floor(n/2)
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
        # Distance shells grouped by powers of two: [1], [2..3], [4..7], ...
        shells: List[List[Tuple[int, int]]] = []
        start_d = 1
        max_d = max(1, self.n_spatial - 1)
        for s in range(self.D):
            if s < self.D - 1:
                end_d = min(max_d, 2 ** (s + 1) - 1)
            else:
                end_d = max_d
            shell_pairs: List[Tuple[int, int]] = []
            for d in range(start_d, end_d + 1):
                shell_pairs.extend(self._edges_distance(d))
            shells.append(shell_pairs)
            start_d = end_d + 1
            if start_d > max_d:
                # remaining shells empty if any
                for _ in range(s + 1, self.D):
                    shells.append([])
                break
        return shells

    def _build_topology(self) -> None:
        # Seed matchings
        self.match_even = self._matching_even()
        self.match_odd = self._matching_odd()

        # Schmidt distance matchings up to w_sch (partition A even, B odd starts)
        self.sch_A: List[List[Tuple[int, int]]] = []
        self.sch_B: List[List[Tuple[int, int]]] = []
        for r in range(1, self.w_sch + 1):
            edges = self._edges_distance(r)
            A = [(p, q) for (p, q) in edges if (p % 2) == 0]
            B = [(p, q) for (p, q) in edges if (p % 2) == 1]
            self.sch_A.append(A)
            self.sch_B.append(B)

        # Cross-partition auxiliary matching for beta (use odd distance-1 matching)
        self.cross_AB = self.match_odd[:] if self.w_sch > 0 else []

        # Diagonal ZZ shells (for BG and micro-echo Jastrow)
        self.shells = self._shells()

        # Expander and butterfly
        self.expander_E = self._expander_edges()
        self.butterfly = self._butterfly_stages()

        # Cross-echo structures
        self.ring_spb = self._ring_edges()
        # Shared exchange set (band-1 neighbors, no wrap)
        self.ex_shared = self._edges_distance(1)

        # Free exchanges outside echo: use odd disjoint neighbors
        self.free_edges = self.match_odd[:]

        # Geminal pairs (disjoint): use even matching of neighbors
        self.gem_pairs = self.match_even[:]

    # -------------------------- Parameter layout ---------------------------
    def _build_param_layout(self) -> None:
        # Global seed parameters (2)
        seed_count = 2

        # Per-layer counts
        n_loc = self.n_qubits  # U_loc RZ per spin-orbital
        n_sch = 2 * self.w_sch + 1  # alpha_A[r], alpha_B[r], and one beta
        n_bg = self.D  # gamma_d
        n_exp = 1  # phi_exp
        n_bf = self.S  # psi_s per stage
        n_xe = 2  # Theta_shared, lambda_shared
        n_mgj = len(self.gem_pairs) + self.D  # vartheta per gem pair + chi_d per shell
        n_pairz = 1  # xi
        n_free = len(self.free_edges)  # theta_free per free edge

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

        # Build offsets per layer for deterministic slicing
        self.layer_slices: List[Dict[str, Tuple[int, int]]] = []
        per_layer_total = sum(self.per_layer_counts.values())
        self.n_params = seed_count + self.L * per_layer_total

        # Precompute index windows
        # Seed slice
        self.seed_slice = (0, seed_count)

        # Layer slices relative to start of the layer
        rel_offsets: Dict[str, Tuple[int, int]] = {}
        off = 0
        for key in ["loc", "sch", "bg", "exp", "bf", "xe", "mgj", "pairz", "free"]:
            size = self.per_layer_counts[key]
            rel_offsets[key] = (off, off + size)
            off += size

        # Absolute slices per layer
        base = seed_count
        for _ in range(self.L):
            layer_map: Dict[str, Tuple[int, int]] = {}
            for key, (r0, r1) in rel_offsets.items():
                layer_map[key] = (base + r0, base + r1)
            self.layer_slices.append(layer_map)
            base += per_layer_total

    # ---------------------------- Gate helpers -----------------------------
    def _apply_xy_pair(self, angle: float, p: int, q: int, beta_phase: float = 0.0) -> None:
        # Map to spins and apply XY on alpha and beta wires if present
        for spin in (0, 1):
            wa = 2 * p + spin
            wb = 2 * q + spin
            if wa < self.n_qubits and wb < self.n_qubits:
                if self.use_beta and qml_math.fabs(beta_phase) > 0.0:
                    qml.RZ(phi=beta_phase / 2.0, wires=wa)
                    qml.RZ(phi=-beta_phase / 2.0, wires=wb)
                # XY(0, angle) equivalent via IsingXY with phi = -2*angle
                qml.IsingXY(phi=-2.0 * angle, wires=[wa, wb])
                if self.use_beta and qml_math.fabs(beta_phase) > 0.0:
                    qml.RZ(phi=-beta_phase / 2.0, wires=wa)
                    qml.RZ(phi=beta_phase / 2.0, wires=wb)

    def _apply_xy_on_edges(self, angle: float, edges: List[Tuple[int, int]], beta_phase: float = 0.0) -> None:
        for (p, q) in edges:
            self._apply_xy_pair(angle=angle, p=p, q=q, beta_phase=beta_phase)

    def _apply_zz_shell(self, phi: float, shell_edges: List[Tuple[int, int]]) -> None:
        # Apply (Z_pα+Z_pβ)(Z_qα+Z_qβ) = sum over four ZZ terms
        for (p, q) in shell_edges:
            wa = self._alpha(p)
            wb = self._alpha(q)
            if wa is not None and wb is not None:
                qml.IsingZZ(phi=phi, wires=[wa, wb])
            wa = self._alpha(p)
            wb = self._beta(q)
            if wa is not None and wb is not None:
                qml.IsingZZ(phi=phi, wires=[wa, wb])
            wa = self._beta(p)
            wb = self._alpha(q)
            if wa is not None and wb is not None:
                qml.IsingZZ(phi=phi, wires=[wa, wb])
            wa = self._beta(p)
            wb = self._beta(q)
            if wa is not None and wb is not None:
                qml.IsingZZ(phi=phi, wires=[wa, wb])

    def _apply_pairZ(self, xi: float) -> None:
        # exp(-i xi Z⊗Z) => IsingZZ(phi=2*xi)
        for p in range(self.n_spatial):
            wa = self._alpha(p)
            wb = self._beta(p)
            if wa is not None and wb is not None:
                qml.IsingZZ(phi=2.0 * xi, wires=[wa, wb])

    def _apply_geminal(self, theta: float, pairs: List[Tuple[int, int]]) -> None:
        # Use DoubleExcitation on wires [pα, pβ, qα, qβ]
        for (p, q) in pairs:
            wires = []
            wa = self._alpha(p)
            wb = self._beta(p)
            wc = self._alpha(q)
            wd = self._beta(q)
            if None not in (wa, wb, wc, wd):
                wires = [wa, wb, wc, wd]
                qml.DoubleExcitation(phi=theta, wires=wires)

    # ------------------------------ Circuit --------------------------------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the NC-Schmidt XEBF (refined) ansatz circuit.

        Args:
            params (qml.numpy.ndarray): Trainable parameters of shape (n_params,).
                Do not reassign or modify 'params'; index into it as needed.
        """
        # Prepare HF reference |HF> by filling the first N_e electrons
        try:
            n_elec = int(self.hamiltonian.get_electrons())
        except Exception:
            n_elec = 0
        for w in range(min(n_elec, self.n_qubits)):
            qml.X(wires=w)

        # Unpack seed params
        k0, k1 = self.seed_slice
        seed_s1 = params[k0 + 0]
        seed_s2 = params[k0 + 1]

        # U_seed: two alternating nearest-neighbor matchings per spin
        if self.match_odd or self.match_even:
            self._apply_xy_on_edges(angle=seed_s1, edges=self.match_odd, beta_phase=0.0)
            self._apply_xy_on_edges(angle=seed_s2, edges=self.match_even, beta_phase=0.0)

        # Layered structure
        for ell in range(self.L):
            ls = self.layer_slices[ell]

            # U_loc: single-qubit Z phases
            a, b = ls["loc"]
            for w, angle in enumerate(params[a:b]):
                if w < self.n_qubits:
                    qml.RZ(phi=angle, wires=w)

            # U_Schmidt^{NC}: distance-r disjoint matchings (A even, B odd) + cross_AB with shared beta
            a, b = ls["sch"]
            idx = a
            # alpha_A[r]
            for r, A_r in enumerate(self.sch_A):
                if idx >= b:
                    break
                self._apply_xy_on_edges(angle=params[idx], edges=A_r, beta_phase=0.0)
                idx += 1
            # alpha_B[r]
            for r, B_r in enumerate(self.sch_B):
                if idx >= b:
                    break
                self._apply_xy_on_edges(angle=params[idx], edges=B_r, beta_phase=0.0)
                idx += 1
            # beta shared across cross_AB (only if available)
            if idx < b and self.cross_AB:
                beta_shared = params[idx]
                self._apply_xy_on_edges(angle=beta_shared, edges=self.cross_AB, beta_phase=0.0)
            # ensure idx increments to b

            # U_BG: diagonal ZZ by shells with gamma_d (phi per ZZ term = gamma_d/2)
            a, b = ls["bg"]
            for j, gamma_d in enumerate(params[a:b]):
                # Implement exp(-i chi/4 * (Zsum_p)(Zsum_q)) => IsingZZ(phi = chi/2)
                phi_each = gamma_d / 2.0
                shell_edges = self.shells[j] if j < len(self.shells) else []
                self._apply_zz_shell(phi=phi_each, shell_edges=shell_edges)

            # U_EXP: expander perfect-matching XY with shared angle
            a, b = ls["exp"]
            if a < b and self.expander_E:
                self._apply_xy_on_edges(angle=params[a], edges=self.expander_E, beta_phase=0.0)

            # U_BF: butterfly stages with stage angles psi_s
            a, b = ls["bf"]
            for j, psi_s in enumerate(params[a:b]):
                if j < len(self.butterfly):
                    self._apply_xy_on_edges(angle=psi_s, edges=self.butterfly[j], beta_phase=0.0)

            # U_XE refined palindromic cross-echo
            a, b = ls["xe"]
            Theta_shared = params[a] if (a < b) else 0.0
            lambda_shared = params[a + 1] if (a + 1 < b) else 0.0
            if self.ring_spb or self.ex_shared:
                # SPB ring(+λ/2)
                if self.ring_spb:
                    self._apply_xy_on_edges(angle=+0.5 * lambda_shared, edges=self.ring_spb, beta_phase=0.0)
                # EX_shared(+Θ/2)
                if self.ex_shared:
                    self._apply_xy_on_edges(angle=+0.5 * Theta_shared, edges=self.ex_shared, beta_phase=0.0)
                # SPB ring(-λ)
                if self.ring_spb:
                    self._apply_xy_on_edges(angle=-1.0 * lambda_shared, edges=self.ring_spb, beta_phase=0.0)
                # EX_shared(+Θ/2)
                if self.ex_shared:
                    self._apply_xy_on_edges(angle=+0.5 * Theta_shared, edges=self.ex_shared, beta_phase=0.0)
                # SPB ring(+λ/2)
                if self.ring_spb:
                    self._apply_xy_on_edges(angle=+0.5 * lambda_shared, edges=self.ring_spb, beta_phase=0.0)

            # U_MGJ micro-echo: geminal and Jastrow palindromic
            a, b = ls["mgj"]
            # Partition: first |gem_pairs| entries are vartheta_{pq}, then D entries are chi_d
            n_g = len(self.gem_pairs)
            varthetas = [params[a + i] for i in range(min(n_g, max(0, b - a)))]
            chis = [params[a + n_g + j] for j in range(max(0, b - a - n_g))]

            # U_gem(+vartheta/2)
            for i, pair in enumerate(self.gem_pairs):
                if i < len(varthetas):
                    self._apply_geminal(theta=+0.5 * varthetas[i], pairs=[pair])
            # U_J(+chi/2)
            for j, shell_edges in enumerate(self.shells[: len(chis)]):
                self._apply_zz_shell(phi=chis[j] / 2.0, shell_edges=shell_edges)
            # U_gem(-vartheta)
            for i, pair in enumerate(self.gem_pairs):
                if i < len(varthetas):
                    self._apply_geminal(theta=-1.0 * varthetas[i], pairs=[pair])
            # U_J(+chi/2)
            for j, shell_edges in enumerate(self.shells[: len(chis)]):
                self._apply_zz_shell(phi=chis[j] / 2.0, shell_edges=shell_edges)
            # U_gem(+vartheta/2)
            for i, pair in enumerate(self.gem_pairs):
                if i < len(varthetas):
                    self._apply_geminal(theta=+0.5 * varthetas[i], pairs=[pair])

            # U_pairZ(xi)
            a, b = ls["pairz"]
            if a < b:
                self._apply_pairZ(xi=params[a])

            # U_EX^{free}: sparse disjoint exchanges outside the echo
            a, b = ls["free"]
            if self.free_edges:
                for i, theta_f in enumerate(params[a:b]):
                    if i < len(self.free_edges):
                        p, q = self.free_edges[i]
                        self._apply_xy_pair(angle=theta_f, p=p, q=q, beta_phase=0.0)
