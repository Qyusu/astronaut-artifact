from typing import cast, List, Tuple, Dict, Optional

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math
import numpy as np


class XYLockedSEBFEXPGJRing(BaseVQEAnsatz):
    """XY-Locked SE-BFEXP-GJ-Ring (β-aware seed option, trainability-hardened)

    This implementation follows the provided design, with automatic, size-aware hyperparameter
    defaults and number-conserving XY-based layers. The ansatz adapts to the Hamiltonian size
    and prepares the HF reference state.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        L: Optional[int] = None,
        w: Optional[int] = None,
        D: Optional[int] = None,
        K_seed_untied_per_orb: Optional[int] = None,
        deg_ex: Optional[int] = None,
        k_gem: Optional[int] = None,
        lambda_budget: Optional[int] = None,
        seed_beta_enable: bool = False,
        trainable_seed_beta: bool = False,
        share_phi_across_blocks: bool = True,
        share_gem_across_blocks: bool = True,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # Hamiltonian-derived sizes (using allowed methods only)
        self.n_qubits = self.hamiltonian.get_n_qubits()
        n_spin_orb_act = self.hamiltonian.get_active_spin_orbitals()
        if not n_spin_orb_act:
            n_spin_orb_act = self.hamiltonian.get_spin_orbitals()
        if not n_spin_orb_act:
            n_spin_orb_act = self.n_qubits
        self.N_q = int(n_spin_orb_act)
        self.N_orb = max(1, self.N_q // 2)

        n_elec_act = self.hamiltonian.get_active_electrons()
        if not n_elec_act:
            n_elec_act = self.hamiltonian.get_electrons()
        self.n_elec = int(n_elec_act) if n_elec_act else 0
        self.n_occ_spatial = max(0, min(self.N_orb, self.n_elec // 2))
        self.n_virt_spatial = max(0, self.N_orb - self.n_occ_spatial)

        # Auto hyperparameters (Sec. C) with safe defaults
        if L is None:
            # Simple MR heuristic: more blocks for larger active electrons
            L = 3 if self.n_elec >= 8 else 2
        if w is None:
            w = 2
        if D is None:
            D = min(3, max(1, w + 1))
        if K_seed_untied_per_orb is None:
            K_seed_untied_per_orb = 1 if self.N_orb <= 24 else max(1, math.ceil(0.03 * self.N_orb))
        if deg_ex is None:
            deg_ex = 2 if self.N_orb <= 24 else max(1, int(math.floor(0.02 * self.N_orb)))
            deg_ex = min(deg_ex, int(math.ceil(math.sqrt(self.N_orb))))
        if k_gem is None:
            k_gem = 1 if self.n_elec < 8 else 2
        if lambda_budget is None:
            lambda_budget = max(0, min(self.n_occ_spatial, int(math.ceil(0.5 * self.N_orb))))

        self.L = int(max(1, L))
        self.w = int(max(1, w))
        self.D = int(max(1, D))
        self.K_seed_untied_per_orb = int(max(0, K_seed_untied_per_orb))
        self.deg_ex = int(max(1, deg_ex))
        self.k_gem = int(max(0, k_gem))
        self.lambda_budget = int(max(0, lambda_budget))
        self.seed_beta_enable = bool(seed_beta_enable)
        self.trainable_seed_beta = bool(trainable_seed_beta and seed_beta_enable)
        self.share_phi_across_blocks = bool(share_phi_across_blocks)
        self.share_gem_across_blocks = bool(share_gem_across_blocks)

        # Precompute schedules on spatial-orbital indices
        self.M_odd, self.M_even = self._build_ring_matchings()
        self.band_matchings: List[List[Tuple[int, int]]] = self._build_banded_matchings(self.w)
        self.expander_matching: List[Tuple[int, int]] = self._build_one_regular_expander()
        self.bf_B1, self.bf_B2 = self._build_butterfly_matchings()
        self.ex_groups: Dict[str, List[List[Tuple[int, int]]]] = self._build_EX_shared_groups(self.D)
        self.geminal_pairs: List[Tuple[int, int]] = self._build_geminal_pairs(self.k_gem)
        self.lambda_edges: List[Tuple[int, int]] = self._build_lambda_edges(self.lambda_budget)
        self.seed_top_edges: List[Tuple[int, int]] = self._build_seed_top_edges()

        # Seed β budget
        self.K_beta = int(math.ceil(0.05 * self.N_orb))
        self.n_trainable_seed_beta = 0
        if self.trainable_seed_beta:
            self.n_trainable_seed_beta = min(self.K_beta, len(self.seed_top_edges))

        # Fixed β values for seed (virtual Zs) when enabled but not trainable
        self.seed_betas_fixed: List[float] = []
        if self.seed_beta_enable:
            # Deterministic small phases to break symmetry
            count = len(self.seed_top_edges)
            if count > 0:
                # Spread betas in [0.0, 0.4]
                self.seed_betas_fixed = [0.4 * i / max(1, count - 1) for i in range(count)]
            else:
                self.seed_betas_fixed = []

        # Parameter indexing
        self.param_index: Dict[str, any] = {}
        idx = 0

        # φ_p local phases (shared across blocks)
        self.param_index["phi_loc_start"] = idx
        self.n_phi_loc = self.N_orb
        idx += self.n_phi_loc

        # Seed s1, s2
        self.param_index["seed_s_start"] = idx
        self.n_seed_s = 2 if self.N_orb > 1 else 1
        idx += self.n_seed_s

        # Seed untied θ per top edge
        self.param_index["seed_theta_start"] = idx
        self.n_seed_theta = len(self.seed_top_edges)
        idx += self.n_seed_theta

        # Optional trainable seed β on first n_trainable_seed_beta edges
        self.param_index["seed_beta_start"] = idx
        self.n_seed_beta = self.n_trainable_seed_beta
        idx += self.n_seed_beta

        # Geminal ϑ parameters (shared across blocks by default)
        self.param_index["geminal_start"] = idx
        self.n_geminal = len(self.geminal_pairs) if self.share_gem_across_blocks else len(self.geminal_pairs) * self.L
        idx += self.n_geminal

        # Per-block parameters
        self.param_index["blocks"] = []
        self.n_per_block = self.w + 1 + 2 + (3 * self.D) + self.D + 1 + len(self.lambda_edges)
        for _ in range(self.L):
            block_info = {
                "gamma_start": idx,           # w
                "phi_exp_start": idx + self.w,  # 1
                "psi_start": idx + self.w + 1,  # 2
                "theta_cd_start": idx + self.w + 1 + 2,  # 3*D
                "chi_start": idx + self.w + 1 + 2 + (3 * self.D),  # D
                "xi_start": idx + self.w + 1 + 2 + (3 * self.D) + self.D,  # 1
                "lambda_start": idx + self.w + 1 + 2 + (3 * self.D) + self.D + 1,  # len(lambda_edges)
            }
            self.param_index["blocks"].append(block_info)
            idx += self.n_per_block

        self.n_params = idx

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the XY-Locked SE-BFEXP-GJ-Ring ansatz.

        Args:
            params (qml.numpy.ndarray): parameters to be optimized. The shape is (n_params,).
        """
        # Prepare HF reference |HF>
        self._prepare_HF_state()

        # Fetch parameter segments
        idx_phi = self.param_index["phi_loc_start"]
        phi_loc = [params[idx_phi + i] for i in range(self.n_phi_loc)]  # length N_orb

        idx_seed_s = self.param_index["seed_s_start"]
        seed_s = [params[idx_seed_s + i] for i in range(self.n_seed_s)]  # s1, s2
        s1 = seed_s[0] if self.n_seed_s >= 1 else 0.0
        s2 = seed_s[1] if self.n_seed_s >= 2 else 0.0

        idx_seed_theta = self.param_index["seed_theta_start"]
        seed_thetas = [params[idx_seed_theta + i] for i in range(self.n_seed_theta)]

        idx_seed_beta = self.param_index["seed_beta_start"]
        trainable_betas = [params[idx_seed_beta + i] for i in range(self.n_seed_beta)]

        idx_gem = self.param_index["geminal_start"]
        if self.share_gem_across_blocks:
            geminal_thetas = [params[idx_gem + i] for i in range(len(self.geminal_pairs))]
        else:
            geminal_thetas = [params[idx_gem + i] for i in range(len(self.geminal_pairs) * self.L)]

        # U_seed: ring XY(s1/s2) and E_top with optional β
        if self.N_orb > 1:
            self._apply_XY_on_pairs(s1, self.M_odd)
            self._apply_XY_on_pairs(s2, self.M_even)

        if self.n_seed_theta > 0:
            for k, (p, q) in enumerate(self.seed_top_edges):
                theta = seed_thetas[k]
                beta = 0.0
                if self.seed_beta_enable:
                    if self.trainable_seed_beta and k < self.n_seed_beta:
                        beta = trainable_betas[k]
                    elif k < len(self.seed_betas_fixed):
                        beta = self.seed_betas_fixed[k]
                    else:
                        beta = 0.0
                self._apply_seed_XY_with_beta(theta=theta, beta=beta, p=p, q=q)

        # Palindromic echoed blocks
        for b in range(self.L):
            block = self.param_index["blocks"][b]
            # Extract per-block params
            gammas = [params[block["gamma_start"] + i] for i in range(self.w)]
            phi_exp = params[block["phi_exp_start"]]
            psi1 = params[block["psi_start"]]
            psi2 = params[block["psi_start"] + 1]
            thetas_cd = [params[block["theta_cd_start"] + i] for i in range(3 * self.D)]
            chis = [params[block["chi_start"] + i] for i in range(self.D)]
            xi = params[block["xi_start"]]
            lambdas = [params[block["lambda_start"] + i] for i in range(len(self.lambda_edges))]

            # Geminal params for this block
            if self.share_gem_across_blocks:
                gem_block = geminal_thetas
            else:
                start = b * len(self.geminal_pairs)
                gem_block = geminal_thetas[start : start + len(self.geminal_pairs)]

            # H(+Θ/2)
            self._apply_block(
                scale=0.5,
                phi_loc=phi_loc,
                gammas=gammas,
                phi_exp=phi_exp,
                psi1=psi1,
                psi2=psi2,
                thetas_cd=thetas_cd,
                geminal_thetas=gem_block,
                chis=chis,
                xi=xi,
                lambdas=lambdas,
            )
            # F(+Θ)
            self._apply_block(
                scale=1.0,
                phi_loc=phi_loc,
                gammas=gammas,
                phi_exp=phi_exp,
                psi1=psi1,
                psi2=psi2,
                thetas_cd=thetas_cd,
                geminal_thetas=gem_block,
                chis=chis,
                xi=xi,
                lambdas=lambdas,
            )
            # H(-Θ/2)
            self._apply_block(
                scale=-0.5,
                phi_loc=phi_loc,
                gammas=gammas,
                phi_exp=phi_exp,
                psi1=psi1,
                psi2=psi2,
                thetas_cd=thetas_cd,
                geminal_thetas=gem_block,
                chis=chis,
                xi=xi,
                lambdas=lambdas,
            )

    # ---------------------------- Internal utilities ----------------------------

    def _alpha(self, p: int) -> int:
        return 2 * p

    def _beta(self, p: int) -> int:
        return 2 * p + 1

    def _prepare_HF_state(self) -> None:
        # Closed-shell HF: fill first n_occ_spatial spatial orbitals (both spins)
        for p in range(self.n_occ_spatial):
            a = self._alpha(p)
            b = self._beta(p)
            if a < self.N_q:
                qml.PauliX(wires=a)
            if b < self.N_q:
                qml.PauliX(wires=b)

    def _build_ring_matchings(self) -> Tuple[List[Tuple[int, int]], List[Tuple[int, int]]]:
        if self.N_orb <= 1:
            return [], []
        odd: List[Tuple[int, int]] = []
        even: List[Tuple[int, int]] = []
        # M_odd: (0,1),(2,3),...
        for p in range(0, self.N_orb - 1, 2):
            odd.append((p, p + 1))
        # M_even: (1,2),(3,4),..., wrap (N_orb-1,0) if even N
        for p in range(1, self.N_orb - 1, 2):
            even.append((p, p + 1))
        if self.N_orb % 2 == 0:
            even.append((self.N_orb - 1, 0))
        return odd, even

    def _build_banded_matchings(self, w: int) -> List[List[Tuple[int, int]]]:
        bands: List[List[Tuple[int, int]]] = []
        if self.N_orb <= 1:
            return bands
        for d in range(1, w + 1):
            pairs: List[Tuple[int, int]] = []
            # two-color to avoid collisions
            for parity in [0, 1]:
                for p in range(parity, self.N_orb, 2):
                    q = (p + d) % self.N_orb
                    if p != q:
                        pairs.append((p, q))
            bands.append(pairs)
        return bands

    def _build_one_regular_expander(self) -> List[Tuple[int, int]]:
        pairs: List[Tuple[int, int]] = []
        if self.N_orb <= 1:
            return pairs
        stride = 3 if self.N_orb > 3 else 1
        seen = set()
        for p in range(self.N_orb):
            if p in seen:
                continue
            q = (p + stride) % self.N_orb
            if q in seen or q == p:
                continue
            pairs.append((p, q))
            seen.add(p)
            seen.add(q)
        return pairs

    def _build_butterfly_matchings(self) -> Tuple[List[Tuple[int, int]], List[Tuple[int, int]]]:
        if self.N_orb <= 1:
            return [], []
        B1: List[Tuple[int, int]] = []  # p <-> p+1
        B2: List[Tuple[int, int]] = []  # p <-> p+2
        # color to avoid collisions
        for parity in [0, 1]:
            for p in range(parity, self.N_orb - 1, 2):
                B1.append((p, (p + 1) % self.N_orb))
        for parity in [0, 1]:
            for p in range(parity, self.N_orb, 2):
                B2.append((p, (p + 2) % self.N_orb))
        return B1, B2

    def _build_EX_shared_groups(self, D: int) -> Dict[str, List[List[Tuple[int, int]]]]:
        groups: Dict[str, List[List[Tuple[int, int]]]] = {"OO": [], "OV": [], "VV": []}
        n_occ = self.n_occ_spatial
        n_virt = self.n_virt_spatial
        # OO shells
        for d in range(1, D + 1):
            pairs: List[Tuple[int, int]] = []
            for p in range(0, max(0, n_occ - d)):
                q = p + d
                pairs.append((p, q))
            groups["OO"].append(pairs)
        # OV shells
        for d in range(1, D + 1):
            pairs = []
            if n_virt > 0:
                for p in range(0, n_occ):
                    q = n_occ + ((p + (d - 1)) % n_virt)
                    pairs.append((p, q))
            groups["OV"].append(pairs)
        # VV shells
        for d in range(1, D + 1):
            pairs = []
            start = n_occ
            end = self.N_orb - d
            for p in range(start, max(start, end)):
                q = p + d
                if q < self.N_orb:
                    pairs.append((p, q))
            groups["VV"].append(pairs)
        return groups

    def _build_geminal_pairs(self, k_gem: int) -> List[Tuple[int, int]]:
        pairs: List[Tuple[int, int]] = []
        if k_gem <= 0 or self.N_orb <= 1:
            return pairs
        for p in range(self.N_orb):
            for off in range(1, k_gem + 1):
                q = p + off
                if q < self.N_orb:
                    pairs.append((p, q))
        # make unique with p<q implicit
        return pairs

    def _build_lambda_edges(self, budget: int) -> List[Tuple[int, int]]:
        pairs: List[Tuple[int, int]] = []
        if budget <= 0 or self.n_occ_spatial == 0 or self.n_virt_spatial == 0:
            return pairs
        n_occ = self.n_occ_spatial
        n_virt = self.n_virt_spatial
        for k in range(min(budget, min(n_occ, n_virt))):
            p = k % n_occ
            q = n_occ + (k % n_virt)
            pairs.append((p, q))
        return pairs

    def _build_seed_top_edges(self) -> List[Tuple[int, int]]:
        # Select up to K per orbital from distance-2 band, then distance-3, then 1 if needed
        target = min(self.K_seed_untied_per_orb * self.N_orb, max(0, self.N_orb))
        selected: List[Tuple[int, int]] = []
        seen = set()
        distances = [2, 3, 1]
        for d in distances:
            for p in range(self.N_orb):
                q = (p + d) % self.N_orb
                a, b = (p, q) if p < q else (q, p)
                if a == b:
                    continue
                if (a, b) in seen:
                    continue
                selected.append((a, b))
                seen.add((a, b))
                if len(selected) >= target:
                    return selected
        return selected

    def _apply_XY_on_pairs(self, angle: float, pairs: List[Tuple[int, int]]) -> None:
        if angle == 0.0:
            # Still emit gates with 0 if desired; here skip for efficiency
            pass
        for (p, q) in pairs:
            # alpha
            qml.IsingXY(phi=-2.0 * angle, wires=[self._alpha(p), self._alpha(q)])
            # beta
            qml.IsingXY(phi=-2.0 * angle, wires=[self._beta(p), self._beta(q)])

    def _apply_seed_XY_with_beta(self, theta: float, beta: float, p: int, q: int) -> None:
        # If beta==0, this reduces to standard XY(0, theta)
        if abs(beta) < 1e-12:
            qml.IsingXY(phi=-2.0 * theta, wires=[self._alpha(p), self._alpha(q)])
            qml.IsingXY(phi=-2.0 * theta, wires=[self._beta(p), self._beta(q)])
            return
        # Implement XY(β, θ) via virtual-Z frame updates around XY(0, θ)
        # For alpha spin
        qml.RZ(phi=+beta, wires=self._alpha(p))
        qml.RZ(phi=-beta, wires=self._alpha(q))
        qml.IsingXY(phi=-2.0 * theta, wires=[self._alpha(p), self._alpha(q)])
        qml.RZ(phi=-beta, wires=self._alpha(p))
        qml.RZ(phi=+beta, wires=self._alpha(q))
        # For beta spin
        qml.RZ(phi=+beta, wires=self._beta(p))
        qml.RZ(phi=-beta, wires=self._beta(q))
        qml.IsingXY(phi=-2.0 * theta, wires=[self._beta(p), self._beta(q)])
        qml.RZ(phi=-beta, wires=self._beta(p))
        qml.RZ(phi=+beta, wires=self._beta(q))

    def _apply_block(
        self,
        scale: float,
        phi_loc: List[float],
        gammas: List[float],
        phi_exp: float,
        psi1: float,
        psi2: float,
        thetas_cd: List[float],
        geminal_thetas: List[float],
        chis: List[float],
        xi: float,
        lambdas: List[float],
    ) -> None:
        # U_loc(φ): shared φ_p across spins
        for p in range(self.N_orb):
            phi_p = scale * (phi_loc[p] / 2.0)
            qml.RZ(phi=phi_p, wires=self._alpha(p))
            qml.RZ(phi=phi_p, wires=self._beta(p))

        # U_BG: banded XY with shared γ_d per band
        for d_idx, pairs in enumerate(self.band_matchings):
            if d_idx >= len(gammas):
                break
            gamma = scale * gammas[d_idx]
            for (p, q) in pairs:
                qml.IsingXY(phi=-2.0 * gamma, wires=[self._alpha(p), self._alpha(q)])
                qml.IsingXY(phi=-2.0 * gamma, wires=[self._beta(p), self._beta(q)])

        # U_EXP: one 1-regular expander matching with shared φ_exp
        if len(self.expander_matching) > 0:
            ang = scale * phi_exp
            for (p, q) in self.expander_matching:
                qml.IsingXY(phi=-2.0 * ang, wires=[self._alpha(p), self._alpha(q)])
                qml.IsingXY(phi=-2.0 * ang, wires=[self._beta(p), self._beta(q)])

        # U_BF: two-stage butterfly with shared ψ1, ψ2
        if len(self.bf_B1) > 0:
            a1 = scale * psi1
            for (p, q) in self.bf_B1:
                qml.IsingXY(phi=-2.0 * a1, wires=[self._alpha(p), self._alpha(q)])
                qml.IsingXY(phi=-2.0 * a1, wires=[self._beta(p), self._beta(q)])
        if len(self.bf_B2) > 0:
            a2 = scale * psi2
            for (p, q) in self.bf_B2:
                qml.IsingXY(phi=-2.0 * a2, wires=[self._alpha(p), self._alpha(q)])
                qml.IsingXY(phi=-2.0 * a2, wires=[self._beta(p), self._beta(q)])

        # U_EX^{shared}: classes c∈{OO,OV,VV} and shells d=1..D
        # Parameter order: [OO shells..., OV shells..., VV shells...]
        # Each shell contributes one shared angle
        # Read back thetas per class
        offset = 0
        for c_key in ["OO", "OV", "VV"]:
            for d in range(self.D):
                if d < len(self.ex_groups[c_key]):
                    theta_cd = scale * thetas_cd[offset]
                    offset += 1
                    for (p, q) in self.ex_groups[c_key][d]:
                        qml.IsingXY(phi=-2.0 * theta_cd, wires=[self._alpha(p), self._alpha(q)])
                        qml.IsingXY(phi=-2.0 * theta_cd, wires=[self._beta(p), self._beta(q)])
                else:
                    # No pairs in this shell
                    offset += 1 if offset < len(thetas_cd) else 0

        # U_MGJ: palindromic geminal-Jastrow-geminal
        # First half geminal
        if len(self.geminal_pairs) > 0 and len(geminal_thetas) >= len(self.geminal_pairs):
            for k, (p, q) in enumerate(self.geminal_pairs):
                ang = scale * (geminal_thetas[k] / 2.0)
                qml.IsingXY(phi=-2.0 * ang, wires=[self._alpha(p), self._alpha(q)])
                qml.IsingXY(phi=-2.0 * ang, wires=[self._beta(p), self._beta(q)])
        # First Jastrow half
        self._apply_UJ(scale=scale * 0.5, chis=chis)
        # Middle geminal with -ϑ
        if len(self.geminal_pairs) > 0 and len(geminal_thetas) >= len(self.geminal_pairs):
            for k, (p, q) in enumerate(self.geminal_pairs):
                ang = scale * (-geminal_thetas[k])
                qml.IsingXY(phi=-2.0 * ang, wires=[self._alpha(p), self._alpha(q)])
                qml.IsingXY(phi=-2.0 * ang, wires=[self._beta(p), self._beta(q)])
        # Second Jastrow half
        self._apply_UJ(scale=scale * 0.5, chis=chis)
        # Last half geminal
        if len(self.geminal_pairs) > 0 and len(geminal_thetas) >= len(self.geminal_pairs):
            for k, (p, q) in enumerate(self.geminal_pairs):
                ang = scale * (geminal_thetas[k] / 2.0)
                qml.IsingXY(phi=-2.0 * ang, wires=[self._alpha(p), self._alpha(q)])
                qml.IsingXY(phi=-2.0 * ang, wires=[self._beta(p), self._beta(q)])

        # U_pairZ(ξ): pairwise ZZ per spatial orbital
        xi_eff = scale * (2.0 * xi)
        for p in range(self.N_orb):
            qml.PauliRot(theta=xi_eff, pauli_word="ZZ", wires=[self._alpha(p), self._beta(p)])

        # U_SPB^{ring}: OV edges with shared λ per edge (ring-limited)
        if len(self.lambda_edges) > 0 and len(lambdas) >= len(self.lambda_edges):
            for k, (p, q) in enumerate(self.lambda_edges):
                lam = scale * lambdas[k]
                qml.IsingXY(phi=-2.0 * lam, wires=[self._alpha(p), self._alpha(q)])
                qml.IsingXY(phi=-2.0 * lam, wires=[self._beta(p), self._beta(q)])

    def _apply_UJ(self, scale: float, chis: List[float]) -> None:
        # U_J(χ): distance shells d=1..D over spatial orbitals
        for d in range(1, self.D + 1):
            if d - 1 >= len(chis):
                break
            chi_d = chis[d - 1]
            theta_pair = scale * (chi_d / 2.0)  # PauliRot returns exp(-i theta/2 ZZ)
            end = self.N_orb - d
            for p in range(0, max(0, end)):
                q = p + d
                # four ZZ pairs to implement (Z_{pα}+Z_{pβ})(Z_{qα}+Z_{qβ})
                qml.PauliRot(theta=theta_pair, pauli_word="ZZ", wires=[self._alpha(p), self._alpha(q)])
                qml.PauliRot(theta=theta_pair, pauli_word="ZZ", wires=[self._alpha(p), self._beta(q)])
                qml.PauliRot(theta=theta_pair, pauli_word="ZZ", wires=[self._beta(p), self._alpha(q)])
                qml.PauliRot(theta=theta_pair, pauli_word="ZZ", wires=[self._beta(p), self._beta(q)])
