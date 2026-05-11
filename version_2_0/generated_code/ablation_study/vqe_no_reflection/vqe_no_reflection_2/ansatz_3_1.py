from typing import cast, List, Tuple, Dict, Optional

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math
import warnings

# Suppress NumPy 2.0 __array_wrap__ deprecation warnings from external libs
warnings.filterwarnings(
    "ignore",
    message=r"__array_wrap__ must accept context and return_scalar arguments",
    category=DeprecationWarning,
)


class STEPDVPCPP(BaseVQEAnsatz):
    """STEPD-VPC++: Staggered-Twist EPD with Virtual-Partner Couplings and Per-Edge Orbital Relaxations

    This ansatz automatically builds linear-depth, O(N)-parameter layers using:
      - Two disjoint occ->vir backbones with echoed pair-doubles (EPD) and staggered-twist TXY steps
      - Per-edge intra-space relaxations on disjoint matchings within occ and within vir spaces
      - MP2-like sparse per-edge mixer (here, weights are index-distance heuristics when integrals are unavailable)
      - Virtual-partner couplings between the two virtual partners of each occupied orbital
      - Orbital-phase echo around the mixer

    The circuit preserves particle number (in the spin-orbital occupation representation) and is spin-scalar by
    applying identical two-qubit interactions on alpha and beta spin wires (singlet-scalar design).

    Hyperparameters are device- and system-size agnostic; pairing and edge-sets are constructed from electron counts
    and orbital index heuristics (since Hamiltonian integrals/energies are not accessible here).

    Args:
        device: backend device wrapper (unused for topology; required by BaseVQEAnsatz)
        hamiltonian: MolecularHamiltonian (only get_* methods are used)
        layers (int, optional): number of layers L. Default 2.
        rho_mix (float, optional): mixer density multiplier for top-K edges, K = min(rho_mix*|occ|, |occ×vir|).
            Default 2.0.
        pairing_mode (str, optional): 'ring' or 'greedy'. Only 'ring' is implemented here; default 'ring'.

    Notes:
        - Spin-orbital wire layout assumed: [0..n_orb-1]=alpha, [n_orb..2*n_orb-1]=beta.
        - Hartree-Fock state preparation fills alpha then beta according to electron counts.
        - Initialization of trainable parameters `params` is handled by the optimizer outside this class.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        layers: int = 2,
        rho_mix: float = 2.0,
        pairing_mode: str = "ring",
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # System sizes from allowed API only
        self.n_qubits: int = self.hamiltonian.get_n_qubits()
        self.n_spin: int = self.n_qubits
        self.n_orb: int = max(1, self.n_spin // 2)

        # Electrons: prefer active electrons if provided, else total
        ne_act: int = self.hamiltonian.get_active_electrons()
        if ne_act is None or ne_act <= 0:
            ne_act = self.hamiltonian.get_electrons()
        self.n_electrons: int = max(0, int(ne_act))

        # Closed-shell fallback if odd: fill alpha then beta
        self.n_alpha: int = (self.n_electrons + 1) // 2
        self.n_beta: int = self.n_electrons // 2
        self.n_occ_spatial: int = min(self.n_alpha, self.n_beta, self.n_orb)
        self.n_vir_spatial: int = max(0, self.n_orb - self.n_occ_spatial)

        # Hyperparameters
        self.L: int = max(1, int(layers))
        self.rho_mix: float = float(rho_mix)
        self.pairing_mode: str = pairing_mode if pairing_mode in {"ring"} else "ring"

        # Constants for this design
        self.s0: float = 0.06  # fixed mixer bias
        self.twist_base: float = math.pi / 4.0  # base twist for TXY
        self.thetac_base: float = math.pi / 4.0  # base for EPD coupler

        # Build orbital index groups (spatial)
        self.occ_spatial: List[int] = list(range(self.n_occ_spatial))
        self.vir_spatial: List[int] = list(range(self.n_occ_spatial, self.n_orb))

        # Build intraspace disjoint matchings (two per space)
        self.Mocc1, self.Mocc2 = self._build_two_disjoint_matchings(self.occ_spatial)
        self.Mvir1, self.Mvir2 = self._build_two_disjoint_matchings(self.vir_spatial)
        self.occ_relax_edges: List[Tuple[int, int]] = list(self.Mocc1) + list(self.Mocc2)
        self.vir_relax_edges: List[Tuple[int, int]] = list(self.Mvir1) + list(self.Mvir2)

        # Build two occ->vir backbones (q1, q2) with disjoint partner choices when possible
        self.q1_of_p, self.q2_of_p = self._build_backbone_matchings(self.occ_spatial, self.vir_spatial)

        # Build sparse mixer edge-set Eov with heuristic weights (index-distance proxy)
        self.Eov_edges, self.Eov_weights = self._build_sparse_mixer_edges(
            self.occ_spatial, self.vir_spatial, self.rho_mix
        )

        # Parameter layout: compute indices for each layer and store lookup tables
        self.layer_params: List[Dict[str, object]] = []
        self.n_params: int = 0
        self._build_param_layout()

    # ------------------------- helper topology builders -------------------------
    def _build_two_disjoint_matchings(self, indices: List[int]) -> Tuple[List[Tuple[int, int]], List[Tuple[int, int]]]:
        m = len(indices)
        if m < 2:
            return [], []
        M1: List[Tuple[int, int]] = []
        M2: List[Tuple[int, int]] = []
        # First matching: (0,1),(2,3),...
        for i in range(0, m - 1, 2):
            M1.append((indices[i], indices[i + 1]))
        # Second matching: (1,2),(3,4),..., and optionally wrap (m-1,0) for m>=4
        if m >= 3:
            for i in range(1, m - 1, 2):
                M2.append((indices[i], indices[i + 1]))
            if m % 2 == 0 and m > 2:
                e = (indices[-1], indices[0])
                if (e not in M1) and ((e[1], e[0]) not in M1):
                    M2.append(e)
        return M1, M2

    def _build_backbone_matchings(
        self, occ: List[int], vir: List[int]
    ) -> Tuple[List[Optional[int]], List[Optional[int]]]:
        q1: List[Optional[int]] = []
        q2: List[Optional[int]] = []
        n_occ = len(occ)
        n_vir = len(vir)
        if n_occ == 0 or n_vir == 0:
            return [None] * n_occ, [None] * n_occ
        offset = max(1, n_vir // 2)
        for p_idx in range(n_occ):
            q1_idx = vir[p_idx % n_vir]
            q2_idx = vir[(p_idx + offset) % n_vir]
            # try to avoid identical partners if possible
            if n_vir > 1 and q2_idx == q1_idx:
                q2_idx = vir[(p_idx + 1) % n_vir]
            q1.append(q1_idx)
            q2.append(q2_idx)
        return q1, q2

    def _build_sparse_mixer_edges(
        self, occ: List[int], vir: List[int], rho_mix: float
    ) -> Tuple[List[Tuple[int, int]], List[float]]:
        pairs: List[Tuple[int, int, float]] = []
        for p in occ:
            for q in vir:
                # heuristic proxy for MP2 weight: closer index difference => stronger
                w = 1.0 / (1.0 + abs(q - p))
                pairs.append((p, q, w))
        # sort by weight descending
        pairs.sort(key=lambda x: x[2], reverse=True)
        total = len(pairs)
        K_target = int(max(0, math.floor(rho_mix * len(occ))))
        K = min(total, K_target) if total > 0 else 0
        selected = pairs[:K]
        edges = [(p, q) for (p, q, _w) in selected]
        weights = [w for (_p, _q, w) in selected]
        return edges, weights

    def _build_param_layout(self) -> None:
        idx = 0
        n_occ = len(self.occ_spatial)
        n_orb = self.n_orb
        n_relax_occ = len(self.occ_relax_edges)
        n_relax_vir = len(self.vir_relax_edges)
        n_mix = len(self.Eov_edges)

        for _ in range(self.L):
            spec: Dict[str, object] = {}
            # Scalars per layer
            spec["kappa_idx"] = idx  # θc offset; θc = π/4 + κ
            idx += 1
            spec["delta_s_idx"] = idx  # global mixer gain offset Δs
            idx += 1
            spec["phi_even_idx"] = idx  # Δϕ_even; ϕ_even = π/4 + Δϕ_even
            idx += 1
            spec["phi_odd_idx"] = idx   # Δϕ_odd;  ϕ_odd  = π/4 + Δϕ_odd
            idx += 1

            # Per-occupied-orbital parameters
            theta_idx: List[int] = []  # θ_p
            chi_idx: List[int] = []    # χ_p
            psi_idx: List[int] = []    # ψ_p (VPC)
            for _p in range(n_occ):
                theta_idx.append(idx); idx += 1
                chi_idx.append(idx); idx += 1
                psi_idx.append(idx); idx += 1
            spec["theta_idx"] = theta_idx
            spec["chi_idx"] = chi_idx
            spec["psi_idx"] = psi_idx

            # Intra-space relaxations (per-edge)
            eta_occ_idx: List[int] = []
            for _ in range(n_relax_occ):
                eta_occ_idx.append(idx); idx += 1
            spec["eta_occ_idx"] = eta_occ_idx

            eta_vir_idx: List[int] = []
            for _ in range(n_relax_vir):
                eta_vir_idx.append(idx); idx += 1
            spec["eta_vir_idx"] = eta_vir_idx

            # Mixer: per-edge corrections β_pq
            beta_idx: List[int] = []
            for _ in range(n_mix):
                beta_idx.append(idx); idx += 1
            spec["beta_idx"] = beta_idx

            # Orbital-phase echo δ_k per spatial orbital
            delta_k_idx: List[int] = []
            for _ in range(n_orb):
                delta_k_idx.append(idx); idx += 1
            spec["delta_k_idx"] = delta_k_idx

            self.layer_params.append(spec)
        self.n_params = idx

    # ------------------------- wire helpers -------------------------
    def _alpha(self, spatial: int) -> int:
        return spatial

    def _beta(self, spatial: int) -> int:
        return spatial + self.n_orb

    # ------------------------- gate helpers -------------------------
    def _xy_pair_singlet(self, theta: float, i_spatial: int, j_spatial: int) -> None:
        # U_XY_pair(i,j; theta) applied on alpha and beta with identical angle
        if i_spatial is None or j_spatial is None:
            return
        ia, ib = self._alpha(i_spatial), self._beta(i_spatial)
        ja, jb = self._alpha(j_spatial), self._beta(j_spatial)
        # qml.IsingXY(phi) = exp(i*phi/4*(XX+YY)) => set phi = -2*theta
        qml.IsingXY(phi=-2.0 * theta, wires=[ia, ja])
        qml.IsingXY(phi=-2.0 * theta, wires=[ib, jb])

    def _txy_pair_singlet(self, theta: float, phi_twist: float, i_spatial: int, j_spatial: int) -> None:
        if i_spatial is None or j_spatial is None:
            return
        ia, ib = self._alpha(i_spatial), self._beta(i_spatial)
        ja, jb = self._alpha(j_spatial), self._beta(j_spatial)
        # Endpoint Z-phase shims to realize cos(phi)XX + sin(phi)YY from (XX+YY)
        for w in (ia, ib):
            qml.RZ(phi=phi_twist, wires=w)
        for w in (ja, jb):
            qml.RZ(phi=-phi_twist, wires=w)
        qml.IsingXY(phi=-2.0 * theta, wires=[ia, ja])
        qml.IsingXY(phi=-2.0 * theta, wires=[ib, jb])
        for w in (ia, ib):
            qml.RZ(phi=-phi_twist, wires=w)
        for w in (ja, jb):
            qml.RZ(phi=phi_twist, wires=w)

    def _rzz_same_orbital(self, kappa: float, spatial: int) -> None:
        # exp(-i kappa/2 Z_a Z_b) on (alpha,beta) of same spatial orbital
        a, b = self._alpha(spatial), self._beta(spatial)
        qml.IsingZZ(phi=kappa, wires=[a, b])

    # ------------------------- Hartree-Fock prep -------------------------
    def _prepare_hf(self) -> None:
        # Fill alpha then beta according to electron counts
        for i in range(min(self.n_alpha, self.n_orb)):
            qml.X(wires=self._alpha(i))
        for i in range(min(self.n_beta, self.n_orb)):
            qml.X(wires=self._beta(i))

    # ------------------------- circuit -------------------------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the STEPD-VPC++ ansatz circuit.

        Args:
            params (qml.numpy.ndarray): flat vector of length self.n_params.
        """
        # Reference state |HF>
        self._prepare_hf()

        # Early exits when no virtual space
        n_occ = len(self.occ_spatial)
        n_orb = self.n_orb
        has_vir = self.n_vir_spatial > 0

        for ell in range(self.L):
            lp = self.layer_params[ell]

            kappa_idx = lp["kappa_idx"]  # type: ignore[index]
            delta_s_idx = lp["delta_s_idx"]  # type: ignore[index]
            phi_even_idx = lp["phi_even_idx"]  # type: ignore[index]
            phi_odd_idx = lp["phi_odd_idx"]  # type: ignore[index]
            theta_idx = lp["theta_idx"]  # type: ignore[assignment]
            chi_idx = lp["chi_idx"]  # type: ignore[assignment]
            psi_idx = lp["psi_idx"]  # type: ignore[assignment]
            eta_occ_idx = lp["eta_occ_idx"]  # type: ignore[assignment]
            eta_vir_idx = lp["eta_vir_idx"]  # type: ignore[assignment]
            beta_idx = lp["beta_idx"]  # type: ignore[assignment]
            delta_k_idx = lp["delta_k_idx"]  # type: ignore[assignment]

            # Scalars and twists for this layer
            kappa = params[kappa_idx]  # θc offset
            theta_c = self.thetac_base + kappa
            delta_s = params[delta_s_idx]
            phi_even = self.twist_base + params[phi_even_idx]
            phi_odd = self.twist_base + params[phi_odd_idx]

            # 1) Intra-space relaxations (parallelizable disjoint edges)
            #   - occupied edges
            for e_i, (i, j) in enumerate(self.occ_relax_edges):
                eta = params[eta_occ_idx[e_i]]
                self._xy_pair_singlet(theta=eta, i_spatial=i, j_spatial=j)
            #   - virtual edges
            for e_i, (u, v) in enumerate(self.vir_relax_edges):
                eta = params[eta_vir_idx[e_i]]
                self._xy_pair_singlet(theta=eta, i_spatial=u, j_spatial=v)

            # 2) Backbone M^(2): EPD + staggered-twist TXY on q2 partners
            if has_vir:
                for p_idx, p in enumerate(self.occ_spatial):
                    q2 = self.q2_of_p[p_idx]
                    if q2 is None:
                        continue
                    chi_p = params[chi_idx[p_idx]]
                    # Echoed pair-double around XY(p,q2; theta_c)
                    self._rzz_same_orbital(kappa=+0.5 * chi_p, spatial=p)
                    self._rzz_same_orbital(kappa=+0.5 * chi_p, spatial=q2)
                    self._xy_pair_singlet(theta=theta_c, i_spatial=p, j_spatial=q2)
                    self._rzz_same_orbital(kappa=-0.5 * chi_p, spatial=p)
                    self._rzz_same_orbital(kappa=-0.5 * chi_p, spatial=q2)
                    # Staggered twist TXY
                    phi = phi_even if (p_idx % 2 == 0) else phi_odd
                    theta_p = params[theta_idx[p_idx]]
                    self._txy_pair_singlet(theta=theta_p, phi_twist=phi, i_spatial=p, j_spatial=q2)

            # 4) Virtual-partner coupling (VPC) between q1(p) and q2(p)
            if has_vir:
                for p_idx, p in enumerate(self.occ_spatial):
                    q1 = self.q1_of_p[p_idx]
                    q2 = self.q2_of_p[p_idx]
                    if q1 is None or q2 is None:
                        continue
                    psi_p = params[psi_idx[p_idx]]
                    self._xy_pair_singlet(theta=psi_p, i_spatial=q1, j_spatial=q2)

            # 3) Echoed orbital-phase dressing + sparse mixer (with global gain Δs)
            # Pre-phase
            for k in range(n_orb):
                dk = params[delta_k_idx[k]]
                qml.RZ(phi=+0.5 * dk, wires=self._alpha(k))
                qml.RZ(phi=+0.5 * dk, wires=self._beta(k))
            # Mixer over selected edges Eov
            for e_i, (p, q) in enumerate(self.Eov_edges):
                alpha_pq = (self.s0 + delta_s) * self.Eov_weights[e_i] + params[beta_idx[e_i]]
                self._xy_pair_singlet(theta=alpha_pq, i_spatial=p, j_spatial=q)
            # Post-phase (inverse)
            for k in range(n_orb):
                dk = params[delta_k_idx[k]]
                qml.RZ(phi=-0.5 * dk, wires=self._alpha(k))
                qml.RZ(phi=-0.5 * dk, wires=self._beta(k))

            # 5) Backbone M^(1): EPD + staggered-twist TXY on q1 partners
            if has_vir:
                for p_idx, p in enumerate(self.occ_spatial):
                    q1 = self.q1_of_p[p_idx]
                    if q1 is None:
                        continue
                    chi_p = params[chi_idx[p_idx]]
                    # Echoed pair-double around XY(p,q1; theta_c)
                    self._rzz_same_orbital(kappa=+0.5 * chi_p, spatial=p)
                    self._rzz_same_orbital(kappa=+0.5 * chi_p, spatial=q1)
                    self._xy_pair_singlet(theta=theta_c, i_spatial=p, j_spatial=q1)
                    self._rzz_same_orbital(kappa=-0.5 * chi_p, spatial=p)
                    self._rzz_same_orbital(kappa=-0.5 * chi_p, spatial=q1)
                    # Staggered twist TXY
                    phi = phi_even if (p_idx % 2 == 0) else phi_odd
                    theta_p = params[theta_idx[p_idx]]
                    self._txy_pair_singlet(theta=theta_p, phi_twist=phi, i_spatial=p, j_spatial=q1)
        return
