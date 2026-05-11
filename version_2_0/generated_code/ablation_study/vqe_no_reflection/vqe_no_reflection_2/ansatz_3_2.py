from typing import cast, List, Tuple, Dict, Optional

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math


class TEDEPDVIN(BaseVQEAnsatz):
    """TED-EPD-VIN: Twisted EPD Dual-Backbone with Virtual-Interference Network and Edge-Relax

    Features per layer (O(N) parameters):
      - Two disjoint occ->vir backbones with echoed pair-doubles (EPD)
      - Per-occupied pair-twisted TXY with a twist phi_p per occupied orbital
      - Per-edge intra-space relaxations (disjoint matchings within occ and within vir)
      - Virtual-interference network (VIN): q1(p) <-> q2(p) coupling per occupied p
      - Sparse MP2-like mixer over top-K occ-vir edges with optional reparameterization

    Construction is automatic from electron counts and the spin-orbital layout. When detailed integrals are
    unavailable, mixer weights use an index-distance heuristic. The circuit preserves particle number and spin
    (singlet-scalar entanglers applied identically on alpha and beta).

    Args:
        device: backend device wrapper
        hamiltonian: MolecularHamiltonian (only get_* methods are used)
        layers (int, optional): number of layers L. Default 2.
        rho_mix (float, optional): mixer edge density; Eov size K = min(rho_mix*|occ|, |occ|*|vir|). Default 2.0.
        pairing_mode (str, optional): 'ring' intra-space matching. Default 'ring'.
        reparam_mixer (bool, optional): if True, use alpha_pq = (s0 + Δs) * w_pq + β_pq. If False, free α_pq. Default True.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        layers: int = 2,
        rho_mix: float = 2.0,
        pairing_mode: str = "ring",
        reparam_mixer: bool = True,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # Sizes from allowed API only
        self.n_qubits: int = int(self.hamiltonian.get_n_qubits())
        self.n_spin: int = self.n_qubits
        self.n_orb: int = max(1, self.n_spin // 2)

        # Electron numbers: prefer active electrons, else total
        ne_act: int = int(self.hamiltonian.get_active_electrons())
        if ne_act <= 0:
            ne_act = int(self.hamiltonian.get_electrons())
        self.n_electrons: int = max(0, ne_act)

        # Closed-shell-like fill (alpha then beta)
        self.n_alpha: int = (self.n_electrons + 1) // 2
        self.n_beta: int = self.n_electrons // 2
        self.n_occ_spatial: int = min(self.n_alpha, self.n_beta, self.n_orb)
        self.n_vir_spatial: int = max(0, self.n_orb - self.n_occ_spatial)

        # Hyperparameters
        self.L: int = max(1, int(layers))
        self.rho_mix: float = float(rho_mix)
        self.pairing_mode: str = pairing_mode if pairing_mode in {"ring"} else "ring"
        self.reparam_mixer: bool = bool(reparam_mixer)

        # Design constants / biases
        self.s0: float = 0.06                # fixed mixer bias
        self.thetac_base: float = math.pi / 4.0  # base EPD XY strength

        # Spatial orbital index sets
        self.occ_spatial: List[int] = list(range(self.n_occ_spatial))
        self.vir_spatial: List[int] = list(range(self.n_occ_spatial, self.n_orb))

        # Intra-space matchings (two disjoint per space)
        self.Mocc1, self.Mocc2 = self._build_two_disjoint_matchings(self.occ_spatial)
        self.Mvir1, self.Mvir2 = self._build_two_disjoint_matchings(self.vir_spatial)
        self.occ_relax_edges: List[Tuple[int, int]] = list(self.Mocc1) + list(self.Mocc2)
        self.vir_relax_edges: List[Tuple[int, int]] = list(self.Mvir1) + list(self.Mvir2)

        # Two occ->vir backbones (q1, q2) with disjoint partners where possible
        self.q1_of_p, self.q2_of_p = self._build_backbone_matchings(self.occ_spatial, self.vir_spatial)

        # Sparse mixer edge-set Eov with heuristic weights
        self.Eov_edges, self.Eov_weights = self._build_sparse_mixer_edges(
            self.occ_spatial, self.vir_spatial, self.rho_mix
        )

        # Parameter layout across layers
        self.layer_params: List[Dict[str, object]] = []
        self.n_params: int = 0
        self._build_param_layout()

    # ------------------------- topology helpers -------------------------
    def _build_two_disjoint_matchings(self, indices: List[int]) -> Tuple[List[Tuple[int, int]], List[Tuple[int, int]]]:
        m = len(indices)
        if m < 2:
            return [], []
        M1: List[Tuple[int, int]] = []
        M2: List[Tuple[int, int]] = []
        # First: (0,1),(2,3),...
        for i in range(0, m - 1, 2):
            M1.append((indices[i], indices[i + 1]))
        # Second: (1,2),(3,4),..., plus wrap (m-1,0) if even length and non-overlapping
        if m >= 3:
            for i in range(1, m - 1, 2):
                M2.append((indices[i], indices[i + 1]))
            if m % 2 == 0 and m > 2:
                e = (indices[-1], indices[0])
                if e not in M1 and (e[1], e[0]) not in M1:
                    M2.append(e)
        return M1, M2

    def _build_backbone_matchings(
        self, occ: List[int], vir: List[int]
    ) -> Tuple[List[Optional[int]], List[Optional[int]]]:
        n_occ = len(occ)
        n_vir = len(vir)
        if n_occ == 0 or n_vir == 0:
            return [None] * n_occ, [None] * n_occ
        q1: List[Optional[int]] = []
        q2: List[Optional[int]] = []
        offset = max(1, n_vir // 2)
        for p_idx in range(n_occ):
            v1 = vir[p_idx % n_vir]
            v2 = vir[(p_idx + offset) % n_vir]
            if n_vir > 1 and v2 == v1:
                v2 = vir[(p_idx + 1) % n_vir]
            q1.append(v1)
            q2.append(v2)
        return q1, q2

    def _build_sparse_mixer_edges(
        self, occ: List[int], vir: List[int], rho_mix: float
    ) -> Tuple[List[Tuple[int, int]], List[float]]:
        pairs: List[Tuple[int, int, float]] = []
        for p in occ:
            for q in vir:
                # Heuristic MP2-like weight (index proximity)
                w = 1.0 / (1.0 + abs(q - p))
                pairs.append((p, q, w))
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
        n_relax_occ = len(self.occ_relax_edges)
        n_relax_vir = len(self.vir_relax_edges)
        n_mix = len(self.Eov_edges)

        for _ in range(self.L):
            spec: Dict[str, object] = {}
            # Layer-global scalars
            spec["kappa_idx"] = idx  # θc offset; θc = π/4 + κ
            idx += 1
            if self.reparam_mixer:
                spec["delta_s_idx"] = idx  # global mixer gain Δs
                idx += 1
            else:
                spec["delta_s_idx"] = None

            # Per-occupied parameters: θ_p, χ_p, ϕ_p, ψ_p
            theta_idx: List[int] = []
            chi_idx: List[int] = []
            phi_idx: List[int] = []
            psi_idx: List[int] = []
            for _p in range(n_occ):
                theta_idx.append(idx); idx += 1
                chi_idx.append(idx); idx += 1
                phi_idx.append(idx); idx += 1
                psi_idx.append(idx); idx += 1
            spec["theta_idx"] = theta_idx
            spec["chi_idx"] = chi_idx
            spec["phi_idx"] = phi_idx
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

            # Mixer params
            if self.reparam_mixer:
                beta_idx: List[int] = []
                for _ in range(n_mix):
                    beta_idx.append(idx); idx += 1
                spec["beta_idx"] = beta_idx
                spec["alpha_idx"] = None
            else:
                alpha_idx: List[int] = []
                for _ in range(n_mix):
                    alpha_idx.append(idx); idx += 1
                spec["alpha_idx"] = alpha_idx
                spec["beta_idx"] = None

            self.layer_params.append(spec)
        self.n_params = idx

    # ------------------------- wire helpers -------------------------
    def _alpha(self, spatial: int) -> int:
        return spatial

    def _beta(self, spatial: int) -> int:
        return spatial + self.n_orb

    # ------------------------- gate helpers -------------------------
    def _xy_pair_singlet(self, theta: float, i_spatial: Optional[int], j_spatial: Optional[int]) -> None:
        if i_spatial is None or j_spatial is None:
            return
        ia, ib = self._alpha(i_spatial), self._beta(i_spatial)
        ja, jb = self._alpha(j_spatial), self._beta(j_spatial)
        # qml.IsingXY(phi) = exp(i * phi/4 * (XX + YY)) => set phi = -2*theta
        qml.IsingXY(phi=-2.0 * theta, wires=[ia, ja])
        qml.IsingXY(phi=-2.0 * theta, wires=[ib, jb])

    def _txy_pair_singlet(self, theta: float, phi_twist: float, i_spatial: Optional[int], j_spatial: Optional[int]) -> None:
        if i_spatial is None or j_spatial is None:
            return
        ia, ib = self._alpha(i_spatial), self._beta(i_spatial)
        ja, jb = self._alpha(j_spatial), self._beta(j_spatial)
        # Endpoint Z-phase shims (tilted XY)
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

    def _rzz_same_orbital(self, chi: float, spatial: int) -> None:
        # exp(-i chi/2 Z_a Z_b) on (alpha,beta)
        a, b = self._alpha(spatial), self._beta(spatial)
        qml.IsingZZ(phi=chi, wires=[a, b])

    # ------------------------- state preparation -------------------------
    def _prepare_hf(self) -> None:
        # Build |HF> bitstring: fill alpha then beta
        state = [0] * self.n_qubits
        for i in range(min(self.n_alpha, self.n_orb)):
            state[self._alpha(i)] = 1
        for i in range(min(self.n_beta, self.n_orb)):
            state[self._beta(i)] = 1
        qml.BasisState(state=state, wires=list(range(self.n_qubits)))

    # ------------------------- circuit -------------------------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the TED-EPD-VIN ansatz circuit.

        Args:
            params (qml.numpy.ndarray): parameters to be optimized, shape (n_params,).
        """
        self._prepare_hf()

        n_occ = len(self.occ_spatial)
        has_vir = self.n_vir_spatial > 0

        for ell in range(self.L):
            lp = self.layer_params[ell]

            kappa_idx = lp["kappa_idx"]  # type: ignore[index]
            delta_s_idx = lp["delta_s_idx"]  # type: ignore[index]
            theta_idx = lp["theta_idx"]  # type: ignore[assignment]
            chi_idx = lp["chi_idx"]  # type: ignore[assignment]
            phi_idx = lp["phi_idx"]  # type: ignore[assignment]
            psi_idx = lp["psi_idx"]  # type: ignore[assignment]
            eta_occ_idx = lp["eta_occ_idx"]  # type: ignore[assignment]
            eta_vir_idx = lp["eta_vir_idx"]  # type: ignore[assignment]
            beta_idx = lp["beta_idx"]  # type: ignore[assignment]
            alpha_idx = lp["alpha_idx"]  # type: ignore[assignment]

            # Layer globals
            kappa = qml.numpy.asarray(params[kappa_idx])
            theta_c = self.thetac_base + kappa
            delta_s = qml.numpy.asarray(params[delta_s_idx]) if (self.reparam_mixer and (delta_s_idx is not None)) else 0.0

            # 1) Intra-space relaxations
            for e_i, (i, j) in enumerate(self.occ_relax_edges):
                eta = qml.numpy.asarray(params[eta_occ_idx[e_i]])
                self._xy_pair_singlet(theta=eta, i_spatial=i, j_spatial=j)
            for e_i, (u, v) in enumerate(self.vir_relax_edges):
                eta = qml.numpy.asarray(params[eta_vir_idx[e_i]])
                self._xy_pair_singlet(theta=eta, i_spatial=u, j_spatial=v)

            # 2) Backbone M^(2): q2 partners (EPD + per-p TXY)
            if has_vir:
                for p_idx, p in enumerate(self.occ_spatial):
                    q2 = self.q2_of_p[p_idx]
                    if q2 is None:
                        continue
                    chi_p = qml.numpy.asarray(params[chi_idx[p_idx]])
                    # EPD echo around XY(p,q2; theta_c)
                    self._rzz_same_orbital(chi=chi_p / 2.0, spatial=p)
                    self._rzz_same_orbital(chi=chi_p / 2.0, spatial=q2)
                    self._xy_pair_singlet(theta=theta_c, i_spatial=p, j_spatial=q2)
                    self._rzz_same_orbital(chi=-chi_p / 2.0, spatial=p)
                    self._rzz_same_orbital(chi=-chi_p / 2.0, spatial=q2)
                    # Per-p twisted TXY
                    theta_p = qml.numpy.asarray(params[theta_idx[p_idx]])
                    phi_p = qml.numpy.asarray(params[phi_idx[p_idx]])
                    self._txy_pair_singlet(theta=theta_p, phi_twist=phi_p, i_spatial=p, j_spatial=q2)

            # 3) VIN: couple q1(p) <-> q2(p)
            if has_vir:
                for p_idx, _p in enumerate(self.occ_spatial):
                    q1 = self.q1_of_p[p_idx]
                    q2 = self.q2_of_p[p_idx]
                    if q1 is None or q2 is None:
                        continue
                    psi_p = qml.numpy.asarray(params[psi_idx[p_idx]])
                    self._xy_pair_singlet(theta=psi_p, i_spatial=q1, j_spatial=q2)

            # 4) Mixer over Eov
            if self.reparam_mixer:
                for e_i, (p, q) in enumerate(self.Eov_edges):
                    alpha_pq = (self.s0 + delta_s) * self.Eov_weights[e_i] + qml.numpy.asarray(params[beta_idx[e_i]])
                    self._xy_pair_singlet(theta=alpha_pq, i_spatial=p, j_spatial=q)
            else:
                for e_i, (p, q) in enumerate(self.Eov_edges):
                    alpha_pq = qml.numpy.asarray(params[alpha_idx[e_i]])
                    self._xy_pair_singlet(theta=alpha_pq, i_spatial=p, j_spatial=q)

            # 5) Backbone M^(1): q1 partners (EPD + per-p TXY)
            if has_vir:
                for p_idx, p in enumerate(self.occ_spatial):
                    q1 = self.q1_of_p[p_idx]
                    if q1 is None:
                        continue
                    chi_p = qml.numpy.asarray(params[chi_idx[p_idx]])
                    self._rzz_same_orbital(chi=chi_p / 2.0, spatial=p)
                    self._rzz_same_orbital(chi=chi_p / 2.0, spatial=q1)
                    self._xy_pair_singlet(theta=theta_c, i_spatial=p, j_spatial=q1)
                    self._rzz_same_orbital(chi=-chi_p / 2.0, spatial=p)
                    self._rzz_same_orbital(chi=-chi_p / 2.0, spatial=q1)
                    theta_p = qml.numpy.asarray(params[theta_idx[p_idx]])
                    phi_p = qml.numpy.asarray(params[phi_idx[p_idx]])
                    self._txy_pair_singlet(theta=theta_p, phi_twist=phi_p, i_spatial=p, j_spatial=q1)
        return
