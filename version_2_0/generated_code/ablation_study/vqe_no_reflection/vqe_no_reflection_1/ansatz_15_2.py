from typing import cast, List, Tuple

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import warnings

# Suppress deprecated NumPy 2.0 __array_wrap__ warnings originating from upstream libs
warnings.filterwarnings(
    "ignore",
    message=r"__array_wrap__ must accept context and return_scalar arguments",
    category=DeprecationWarning,
)


class OVBrickPairAsymCoreRingSplit(BaseVQEAnsatz):
    """OV‑BrickPair‑AsymCore‑RingSplit ansatz.

    Asymmetric OV brickwork with split auxiliary ring (start/end),
    pair-double micro-echo first, and pair-geminal brick backbone.
    Number-conserving and spin-conserving by construction.

    Args:
        device (BaseDevice): target device
        hamiltonian (MolecularHamiltonian): molecular Hamiltonian
        L (int, optional): number of asymmetric blocks. Defaults to 3.
        echo_brick (bool, optional): enable micro-echo around brick layer. Defaults to True.
        s_frac_p2 (float, optional): fixed micro-echo fraction for pair-doubles (clipped to [0.15, 0.30]). Defaults to 0.22.
        s_frac_r (float, optional): fixed micro-echo fraction for brick (clipped to [0.15, 0.30]). Defaults to 0.22.
        s_frac_s (float, optional): fixed micro-echo fraction for star (clipped to [0.15, 0.30]). Defaults to 0.22.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        L: int = 3,
        echo_brick: bool = True,
        s_frac_p2: float = 0.22,
        s_frac_r: float = 0.22,
        s_frac_s: float = 0.22,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # use only allowed API methods
        self.n_qubits: int = self.hamiltonian.get_n_qubits()
        try:
            M_active = int(self.hamiltonian.get_active_orbitals())
        except Exception:
            M_active = 0
        self.M: int = M_active if M_active > 0 else int(self.hamiltonian.get_molecular_orbitals())

        try:
            nelec_active = int(self.hamiltonian.get_active_electrons())
        except Exception:
            nelec_active = 0
        self.nelec: int = nelec_active if nelec_active > 0 else int(self.hamiltonian.get_electrons())

        self.L: int = max(1, int(L))
        self.echo_brick: bool = bool(echo_brick)

        def _clip(x: float) -> float:
            return float(max(0.15, min(0.30, x)))

        self.s_frac_p2: float = _clip(float(s_frac_p2))
        self.s_frac_r: float = _clip(float(s_frac_r))
        self.s_frac_s: float = _clip(float(s_frac_s))

        # build frozen graph sets once
        self._build_sets()
        # build parameter layout and count
        self._build_param_layout()

    # --------------------- index helpers ---------------------
    def _alpha(self, p: int) -> int:
        return 2 * p

    def _beta(self, p: int) -> int:
        return 2 * p + 1

    # --------------------- sets construction ---------------------
    def _build_sets(self) -> None:
        M = self.M
        nelec = self.nelec

        n_occ = max(0, min(M, nelec // 2))
        O = list(range(n_occ))
        V = list(range(n_occ, M))
        self.O: List[int] = O
        self.V: List[int] = V

        # hubs
        self.h_O = O[-1] if len(O) > 0 else 0
        self.h_V = V[0] if len(V) > 0 else (0 if M == 0 else min(M - 1, n_occ))

        def uniq_edges(edges: List[Tuple[int, int]]) -> List[Tuple[int, int]]:
            seen = set()
            out = []
            for p, q in edges:
                if p == q:
                    continue
                key = (min(p, q), max(p, q))
                if key in seen:
                    continue
                seen.add(key)
                out.append((p, q))
            return out

        K = min(len(O), len(V))

        # ring path and split into matchings
        ring_base = [(O[i], V[i % len(V)]) for i in range(K)] if K > 0 else []
        self.P_e = [e for i, e in enumerate(ring_base) if i % 2 == 0]
        self.P_o = [e for i, e in enumerate(ring_base) if i % 2 == 1]

        # two OV matchings (brick backbone)
        M_A = [(O[i], V[i % len(V)]) for i in range(K)] if K > 0 else []
        M_B_cand = [(O[i], V[(i + 1) % len(V)]) for i in range(K)] if K > 0 else []
        M_A_u = uniq_edges(M_A)
        M_B_u = [e for e in uniq_edges(M_B_cand) if e not in M_A_u]
        self.M_A = M_A_u
        self.M_B = M_B_u
        self.E_near = uniq_edges(self.M_A + self.M_B)

        # star hubs
        self.star_O_to_V = [(self.h_O, v) for v in V]
        self.star_V_to_O = [(o, self.h_V) for o in O]

        # optional long-range sets (enable thresholds)
        self.enable_skip = M >= 6
        self.enable_cross = M >= 6
        self.enable_long = M >= 6
        self.enable_far = M >= 8

        skip_e = []
        skip_o = []
        if K > 0:
            skip_base = [(O[i], V[(i + 2) % len(V)]) for i in range(K)] if len(V) > 0 else []
            skip_e = [e for i, e in enumerate(skip_base) if i % 2 == 0]
            skip_o = [e for i, e in enumerate(skip_base) if i % 2 == 1]
        self.S_skip_e = uniq_edges(skip_e)
        self.S_skip_o = uniq_edges(skip_o)

        far = []
        if K > 0 and self.enable_far:
            far = [(O[i], V[(i + 3) % len(V)]) for i in range(K)] if len(V) > 0 else []
        self.F_set = uniq_edges(far)

        cross = []
        if K > 0 and self.enable_cross:
            cross = [(O[i], V[-(i + 1)]) for i in range(K)] if len(V) > 0 else []
        self.S_cross = uniq_edges(cross)

        pair_long = []
        if K > 0 and self.enable_long:
            pair_long = [(O[i], V[-(i + 1)]) for i in range(K)] if len(V) > 0 else []
        self.S_pair_long = uniq_edges(pair_long)

        # J graphs
        self.J_near_edges = list(self.E_near)
        self.J_cross_edges = uniq_edges(self.S_skip_e + self.S_skip_o + self.F_set + self.P_e + self.P_o + self.S_cross)

    # --------------------- parameters layout ---------------------
    def _build_param_layout(self) -> None:
        M = self.M
        len_enear = len(self.E_near)

        count_phi = M
        count_beta = 2  # beta_e, beta_o
        count_theta = 1  # pair2 near shared
        count_gamma = len_enear  # brick per-edge
        count_star = 2  # alpha_O, alpha_V
        count_skip = 2 if self.enable_skip else 0
        count_far = 1 if self.enable_far else 0
        count_cross = 1 if self.enable_cross else 0
        count_pair_long = 1 if self.enable_long else 0
        count_kappas = 2  # kappa_near, kappa_cross
        count_lambdas = 2  # lambda_near, lambda_cross

        self._per_block_counts = {
            "phi": count_phi,
            "beta": count_beta,
            "theta": count_theta,
            "gamma": count_gamma,
            "star": count_star,
            "skip": count_skip,
            "far": count_far,
            "cross": count_cross,
            "pair_long": count_pair_long,
            "kappa": count_kappas,
            "lambda": count_lambdas,
        }
        self._per_block_size = sum(self._per_block_counts.values())

        # add one global tail parameter chi
        self.n_params = self.L * self._per_block_size + 1

    def _get_block_params(self, params: qml.numpy.ndarray, b: int):
        base = b * self._per_block_size
        idx = base
        c = self._per_block_counts
        sl = {}
        sl["phi"] = params[idx : idx + c["phi"]]
        idx += c["phi"]
        sl["beta_e"] = params[idx]
        sl["beta_o"] = params[idx + 1]
        idx += c["beta"]
        sl["theta_near"] = params[idx]
        idx += c["theta"]
        if c["gamma"] > 0:
            sl["gamma_list"] = params[idx : idx + c["gamma"]]
        else:
            sl["gamma_list"] = params[idx : idx]
        idx += c["gamma"]
        sl["alpha_O"] = params[idx]
        sl["alpha_V"] = params[idx + 1]
        idx += c["star"]
        if c["skip"]:
            sl["gamma2_e"] = params[idx]
            sl["gamma2_o"] = params[idx + 1]
        else:
            sl["gamma2_e"] = 0.0
            sl["gamma2_o"] = 0.0
        idx += c["skip"]
        sl["gammaF"] = params[idx] if c["far"] else 0.0
        idx += c["far"]
        sl["delta_cross"] = params[idx] if c["cross"] else 0.0
        idx += c["cross"]
        sl["theta_long"] = params[idx] if c["pair_long"] else 0.0
        idx += c["pair_long"]
        sl["kappa_near"] = params[idx]
        sl["kappa_cross"] = params[idx + 1]
        idx += c["kappa"]
        sl["lambda_near"] = params[idx]
        sl["lambda_cross"] = params[idx + 1]
        idx += c["lambda"]
        return sl

    # --------------------- gate primitives ---------------------
    def _xy_exchange(self, angle: float, p: int, q: int) -> None:
        a_p, b_p = self._alpha(p), self._beta(p)
        a_q, b_q = self._alpha(q), self._beta(q)
        qml.IsingXX(phi=angle, wires=[a_p, a_q])
        qml.IsingYY(phi=angle, wires=[a_p, a_q])
        qml.IsingXX(phi=angle, wires=[b_p, b_q])
        qml.IsingYY(phi=angle, wires=[b_p, b_q])

    def _apply_xy_edges(self, angle: float, edges: List[Tuple[int, int]]) -> None:
        if angle == 0.0:
            return
        for (p, q) in edges:
            self._xy_exchange(angle=angle, p=p, q=q)

    def _pair_double(self, angle: float, p: int, q: int) -> None:
        wires = [self._alpha(p), self._beta(p), self._alpha(q), self._beta(q)]
        qml.DoubleExcitation(phi=angle, wires=wires)

    def _apply_pair_double_edges(self, angle: float, edges: List[Tuple[int, int]]) -> None:
        if angle == 0.0:
            return
        for (p, q) in edges:
            self._pair_double(angle=angle, p=p, q=q)

    def _J_near(self, lam: float) -> None:
        for (p, q) in self.J_near_edges:
            for sp in (self._alpha(p), self._beta(p)):
                for sq in (self._alpha(q), self._beta(q)):
                    qml.IsingZZ(phi=lam / 2.0, wires=[sp, sq])

    def _J_cross(self, lam: float) -> None:
        for (p, q) in self.J_cross_edges:
            for sp in (self._alpha(p), self._beta(p)):
                for sq in (self._alpha(q), self._beta(q)):
                    qml.IsingZZ(phi=lam / 2.0, wires=[sp, sq])

    def _U_star_ME(self, alpha_O: float, alpha_V: float, lam_s: float) -> None:
        if len(self.star_O_to_V) > 0:
            self._apply_xy_edges(angle=alpha_O / 2.0, edges=self.star_O_to_V)
            self._J_cross(lam=lam_s / 2.0)
            self._apply_xy_edges(angle=-alpha_O, edges=self.star_O_to_V)
            self._J_cross(lam=lam_s / 2.0)
            self._apply_xy_edges(angle=alpha_O / 2.0, edges=self.star_O_to_V)
        if len(self.star_V_to_O) > 0:
            self._apply_xy_edges(angle=alpha_V / 2.0, edges=self.star_V_to_O)
            self._J_cross(lam=lam_s / 2.0)
            self._apply_xy_edges(angle=-alpha_V, edges=self.star_V_to_O)
            self._J_cross(lam=lam_s / 2.0)
            self._apply_xy_edges(angle=alpha_V / 2.0, edges=self.star_V_to_O)

    def _U_pair2_near_ME(self, theta: float, lam_p2: float) -> None:
        if len(self.E_near) == 0:
            return
        self._apply_pair_double_edges(angle=theta / 2.0, edges=self.E_near)
        self._J_near(lam=lam_p2 / 2.0)
        self._apply_pair_double_edges(angle=-theta, edges=self.E_near)
        self._J_near(lam=lam_p2 / 2.0)
        self._apply_pair_double_edges(angle=theta / 2.0, edges=self.E_near)

    def _U_brick_pairhop(self, gammas: List[float], lam_r: float) -> None:
        if len(self.E_near) == 0:
            return
        if self.echo_brick:
            for g, (p, q) in zip(gammas, self.E_near):
                self._pair_double(angle=g / 2.0, p=p, q=q)
            self._J_near(lam=lam_r / 2.0)
            for g, (p, q) in zip(gammas, self.E_near):
                self._pair_double(angle=-g, p=p, q=q)
            self._J_near(lam=lam_r / 2.0)
            for g, (p, q) in zip(gammas, self.E_near):
                self._pair_double(angle=g / 2.0, p=p, q=q)
        else:
            for g, (p, q) in zip(gammas, self.E_near):
                self._pair_double(angle=g, p=p, q=q)

    def _J_pair_global(self, chi: float) -> None:
        for (p, q) in self.E_near:
            wires = [self._alpha(p), self._beta(p), self._alpha(q), self._beta(q)]
            qml.MultiRZ(theta=chi / 2.0, wires=wires)

    # ------------------------------- circuit -------------------------------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        M = self.M
        n_occ = max(0, min(M, self.nelec // 2))

        # RHF reference state
        for p in range(n_occ):
            qml.PauliX(wires=self._alpha(p))
            qml.PauliX(wires=self._beta(p))

        for b in range(self.L):
            blk = self._get_block_params(params=params, b=b)

            # local phases D_z(φ)
            for p in range(M):
                phi_p = blk["phi"][p] if len(blk["phi"]) > p else 0.0
                qml.RZ(phi=phi_p, wires=self._alpha(p))
                qml.RZ(phi=phi_p, wires=self._beta(p))

            # ring-split: early P_e
            if len(self.P_e) > 0:
                self._apply_xy_edges(angle=blk["beta_e"], edges=self.P_e)

            # pair2 near micro-echo
            lam_p2 = self.s_frac_p2 * blk["lambda_near"]
            self._U_pair2_near_ME(theta=blk["theta_near"], lam_p2=lam_p2)

            # brick backbone
            lam_r = self.s_frac_r * blk["lambda_near"]
            gammas = list(blk["gamma_list"])  # keep autograd-compatible scalars; avoid float() casting
            zero_like = qml.math.cast_like(0.0, gammas[0]) if len(gammas) > 0 else 0.0
            while len(gammas) < len(self.E_near):
                gammas.append(zero_like)
            self._U_brick_pairhop(gammas=gammas, lam_r=lam_r)

            # J_cross half-pulse mid-block
            self._J_cross(lam=blk["lambda_cross"] / 2.0)

            # star micro-echo
            lam_s = self.s_frac_s * blk["lambda_cross"]
            self._U_star_ME(alpha_O=blk["alpha_O"], alpha_V=blk["alpha_V"], lam_s=lam_s)

            # optional LR modules
            if self.enable_skip:
                if len(self.S_skip_e) > 0:
                    self._apply_xy_edges(angle=blk["gamma2_e"], edges=self.S_skip_e)
                if len(self.S_skip_o) > 0:
                    self._apply_xy_edges(angle=blk["gamma2_o"], edges=self.S_skip_o)
            if self.enable_far and len(self.F_set) > 0:
                self._apply_xy_edges(angle=blk["gammaF"], edges=self.F_set)
            if self.enable_cross and len(self.S_cross) > 0:
                self._apply_xy_edges(angle=blk["delta_cross"], edges=self.S_cross)
                # correlated hopping on cross edges
                self._apply_xy_edges(angle=blk["kappa_cross"], edges=self.S_cross)
            if self.enable_long and len(self.S_pair_long) > 0:
                self._apply_pair_double_edges(angle=blk["theta_long"], edges=self.S_pair_long)

            # ring-split: late P_o
            if len(self.P_o) > 0:
                self._apply_xy_edges(angle=blk["beta_o"], edges=self.P_o)

            # correlated hopping on near edges
            if len(self.E_near) > 0:
                self._apply_xy_edges(angle=blk["kappa_near"], edges=self.E_near)

            # J_near half-pulse end of block
            self._J_near(lam=blk["lambda_near"] / 2.0)

        # global tail J_pair(chi)
        chi = params[self.L * self._per_block_size]
        self._J_pair_global(chi=chi)
