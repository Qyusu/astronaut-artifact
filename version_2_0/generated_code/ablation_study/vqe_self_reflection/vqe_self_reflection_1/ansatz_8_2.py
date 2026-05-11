from typing import cast, List, Tuple, Dict, Optional

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math


class PCXYLockedSEBFEXPGJRing(BaseVQEAnsatz):
    """PC-XY-Locked SE-BFEXP-GJ-Ring: Parameter-Compressed Variant with Global Sharing and MI-Guided Unties

    Number-conserving, S_z-preserving XY-based ansatz with palindromic echoed blocks.
    Includes ring seed exchanges, banded background, expander + butterfly mixers,
    shared exchange groups (OO/OV/VV by distance shells), micro geminal-Jastrow, pair-Z, and
    a small ring of OV exchanges approximating SPB. Parameters are globally shared across
    blocks by default (compression) with MI-guided unties approximated deterministically via
    distance shells when classical proxies are unavailable.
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
        ring_width: Optional[int] = None,
        lambda_budget: Optional[int] = None,
        global_sharing: bool = True,
        two_electron_safeguard: bool = True,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # Hamiltonian-derived sizes (use only allowed methods)
        self.n_qubits = self.hamiltonian.get_n_qubits()
        n_spin_act = self.hamiltonian.get_active_spin_orbitals()
        if not n_spin_act:
            n_spin_act = self.hamiltonian.get_spin_orbitals()
        if not n_spin_act:
            n_spin_act = self.n_qubits
        self.N_q = int(n_spin_act)
        self.N_orb = max(1, self.N_q // 2)

        n_elec_act = self.hamiltonian.get_active_electrons()
        if not n_elec_act:
            n_elec_act = self.hamiltonian.get_electrons()
        self.n_elec = int(n_elec_act) if n_elec_act else 0
        self.n_occ_spatial = max(0, min(self.N_orb, self.n_elec // 2))
        self.n_virt_spatial = max(0, self.N_orb - self.n_occ_spatial)

        # Auto hyperparameters with defaults favoring accuracy yet compressed
        if L is None:
            L = 3 if self.n_elec >= 8 else 2
        if w is None:
            w = 2
        if D is None:
            D = min(3, max(2, w))
        if K_seed_untied_per_orb is None:
            K_seed_untied_per_orb = 1
        if deg_ex is None:
            deg_ex = 2 if w <= 2 else 1
        if k_gem is None:
            k_gem = 1 if self.n_elec < 8 else 2
        if ring_width is None:
            ring_width = 2
        if lambda_budget is None:
            lambda_budget = max(0, min(self.n_occ_spatial, ring_width))

        self.L = int(max(1, L))
        self.w = int(max(1, w))
        self.D = int(max(1, D))
        self.K_seed_untied_per_orb = int(max(0, K_seed_untied_per_orb))
        self.deg_ex = int(max(1, deg_ex))
        self.k_gem = int(max(0, k_gem))
        self.ring_width = int(max(0, ring_width))
        self.lambda_budget = int(max(0, lambda_budget))
        self.global_sharing = bool(global_sharing)
        self.two_electron_safeguard = bool(two_electron_safeguard)

        # 2-electron safeguard: widen local mixing, drop SPB
        if self.two_electron_safeguard and self.n_elec == 2:
            self.w = max(self.w, max(1, self.N_orb - 1))
            self.k_gem = max(self.k_gem, 2 if self.N_orb > 2 else 1)
            self.lambda_budget = 0

        # Precomputed schedules on spatial-orbital graph (0..N_orb-1)
        self.M_odd, self.M_even = self._build_ring_matchings()
        self.band_matchings: List[List[Tuple[int, int]]] = self._build_banded_matchings(self.w)
        self.expander_matching: List[Tuple[int, int]] = self._build_one_regular_expander()
        self.bf_B1, self.bf_B2 = self._build_butterfly_matchings()
        self.ex_groups: Dict[str, List[List[Tuple[int, int]]]] = self._build_EX_shared_groups(self.D)
        self.geminal_shell_pairs: List[List[Tuple[int, int]]] = self._build_geminal_shells(self.D, self.k_gem)
        self.lambda_edges: List[Tuple[int, int]] = self._build_lambda_edges(self.lambda_budget)
        self.seed_top_edges: List[Tuple[int, int]] = self._build_seed_top_edges()

        # Parameter indexing layout
        self.param_index: Dict[str, any] = {}
        idx = 0

        # U_loc: φ_p per spatial orbital (shared across blocks)
        self.param_index["phi_loc_start"] = idx
        self.n_phi_loc = self.N_orb
        idx += self.n_phi_loc

        # U_seed: s1, s2
        self.param_index["seed_s_start"] = idx
        self.n_seed_s = 2 if self.N_orb > 1 else 1
        idx += self.n_seed_s

        # U_seed: θ^{free} on E_top (untied per edge)
        self.param_index["seed_theta_start"] = idx
        self.n_seed_theta = len(self.seed_top_edges)
        idx += self.n_seed_theta

        # Shared or per-block parameters
        def add_block_params(cur_idx: int) -> Tuple[Dict[str, int], int]:
            start = cur_idx
            block = {
                "gamma_start": start,  # w parameters
                "phi_exp_idx": start + self.w,  # 1
                "psi_start": start + self.w + 1,  # 2
                "theta_cd_start": start + self.w + 1 + 2,  # 3*D
                "geminal_shell_start": start + self.w + 1 + 2 + (3 * self.D),  # D
                "chi_start": start + self.w + 1 + 2 + (3 * self.D) + self.D,  # D
                "xi_idx": start + self.w + 1 + 2 + (3 * self.D) + self.D + self.D,  # 1
                "lambda_start": start + self.w + 1 + 2 + (3 * self.D) + self.D + self.D + 1,  # len(lambda_edges)
            }
            size = self.w + 1 + 2 + (3 * self.D) + self.D + self.D + 1 + len(self.lambda_edges)
            return block, cur_idx + size

        self.param_index["blocks"] = []
        if self.global_sharing:
            block_info, idx = add_block_params(idx)
            self.param_index["blocks"].append(block_info)  # single shared set used for all blocks
        else:
            for _ in range(self.L):
                block_info, idx = add_block_params(idx)
                self.param_index["blocks"].append(block_info)

        self.n_params = idx

    def circuit(self, params: qml.numpy.ndarray) -> None:
        # Prepare closed-shell HF reference |HF>
        self._prepare_HF_state()

        # Fetch shared segments
        idx_phi = self.param_index["phi_loc_start"]
        phi_loc = [params[idx_phi + i] for i in range(self.n_phi_loc)]

        idx_seed_s = self.param_index["seed_s_start"]
        s1 = params[idx_seed_s + 0] if self.n_seed_s >= 1 else 0.0
        s2 = params[idx_seed_s + 1] if self.n_seed_s >= 2 else 0.0

        idx_seed_theta = self.param_index["seed_theta_start"]
        seed_thetas = [params[idx_seed_theta + i] for i in range(self.n_seed_theta)]

        # U_seed: ring XY(s1/s2) and MI-guided untied edges
        if self.N_orb > 1:
            self._apply_XY_on_pairs(angle=s1, pairs=self.M_odd)
            self._apply_XY_on_pairs(angle=s2, pairs=self.M_even)
        for k, (p, q) in enumerate(self.seed_top_edges):
            theta = seed_thetas[k]
            self._apply_XY_same_spin(theta=theta, p=p, q=q)

        # Blocks (palindromic echoed): use shared parameter set when global_sharing
        for b in range(self.L):
            block = self.param_index["blocks"][0 if self.global_sharing else b]

            gammas = [params[block["gamma_start"] + i] for i in range(self.w)]
            phi_exp = params[block["phi_exp_idx"]]
            psi1 = params[block["psi_start"]]
            psi2 = params[block["psi_start"] + 1]
            thetas_cd = [params[block["theta_cd_start"] + i] for i in range(3 * self.D)]
            gem_shell = [params[block["geminal_shell_start"] + i] for i in range(self.D)]
            chis = [params[block["chi_start"] + i] for i in range(self.D)]
            xi = params[block["xi_idx"]]
            lambdas = [params[block["lambda_start"] + i] for i in range(len(self.lambda_edges))]

            # H(+Θ/2)
            self._apply_block(
                scale=0.5,
                phi_loc=phi_loc,
                gammas=gammas,
                phi_exp=phi_exp,
                psi1=psi1,
                psi2=psi2,
                thetas_cd=thetas_cd,
                geminal_shell=gem_shell,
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
                geminal_shell=gem_shell,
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
                geminal_shell=gem_shell,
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
        # Closed-shell HF: occupy lowest n_occ spatial orbitals (both spins)
        for p in range(self.n_occ_spatial):
            a = self._alpha(p)
            b = self._beta(p)
            if a < self.N_q:
                qml.RX(phi=math.pi, wires=a)
            if b < self.N_q:
                qml.RX(phi=math.pi, wires=b)

    def _build_ring_matchings(self) -> Tuple[List[Tuple[int, int]], List[Tuple[int, int]]]:
        if self.N_orb <= 1:
            return [], []
        odd: List[Tuple[int, int]] = []
        even: List[Tuple[int, int]] = []
        for p in range(0, self.N_orb - 1, 2):
            odd.append((p, p + 1))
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
            used = set()
            for start in [0, 1]:
                for p in range(start, self.N_orb, 2):
                    q = (p + d) % self.N_orb
                    a, b = (p, q) if p < q else (q, p)
                    if a == b or (a, b) in used:
                        continue
                    pairs.append((a, b))
                    used.add((a, b))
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
            a, b = (p, q) if p < q else (q, p)
            pairs.append((a, b))
            seen.add(a)
            seen.add(b)
        return pairs

    def _build_butterfly_matchings(self) -> Tuple[List[Tuple[int, int]], List[Tuple[int, int]]]:
        if self.N_orb <= 1:
            return [], []
        B1: List[Tuple[int, int]] = []  # p <-> p+1
        B2: List[Tuple[int, int]] = []  # p <-> p+2
        used = set()
        for start in [0, 1]:
            for p in range(start, self.N_orb, 2):
                q = (p + 1) % self.N_orb
                a, b = (p, q) if p < q else (q, p)
                if a != b and (a, b) not in used:
                    B1.append((a, b))
                    used.add((a, b))
        used2 = set()
        for start in [0, 1]:
            for p in range(start, self.N_orb, 2):
                q = (p + 2) % self.N_orb
                a, b = (p, q) if p < q else (q, p)
                if a != b and (a, b) not in used2:
                    B2.append((a, b))
                    used2.add((a, b))
        return B1, B2

    def _build_EX_shared_groups(self, D: int) -> Dict[str, List[List[Tuple[int, int]]]]:
        groups: Dict[str, List[List[Tuple[int, int]]]] = {"OO": [], "OV": [], "VV": []}
        n_occ = self.n_occ_spatial
        n_virt = self.n_virt_spatial
        # OO shells
        for d in range(1, D + 1):
            pairs: List[Tuple[int, int]] = []
            deg_count = [0] * self.N_orb
            for p in range(0, max(0, n_occ - d)):
                q = p + d
                if q < n_occ and deg_count[p] < self.deg_ex and deg_count[q] < self.deg_ex:
                    pairs.append((p, q))
                    deg_count[p] += 1
                    deg_count[q] += 1
            groups["OO"].append(pairs)
        # OV shells
        for d in range(1, D + 1):
            pairs = []
            if n_virt > 0:
                deg_count = [0] * self.N_orb
                for p in range(0, n_occ):
                    q = self.n_occ_spatial + ((p + (d - 1)) % n_virt)
                    if deg_count[p] < self.deg_ex and deg_count[q] < self.deg_ex:
                        pairs.append((p, q))
                        deg_count[p] += 1
                        deg_count[q] += 1
            groups["OV"].append(pairs)
        # VV shells
        for d in range(1, D + 1):
            pairs = []
            deg_count = [0] * self.N_orb
            base = self.n_occ_spatial
            for p in range(base, max(base, self.N_orb - d)):
                q = p + d
                if q < self.N_orb and deg_count[p] < self.deg_ex and deg_count[q] < self.deg_ex:
                    pairs.append((p, q))
                    deg_count[p] += 1
                    deg_count[q] += 1
            groups["VV"].append(pairs)
        return groups

    def _build_geminal_shells(self, D: int, k_gem: int) -> List[List[Tuple[int, int]]]:
        shells: List[List[Tuple[int, int]]] = []
        if self.N_orb <= 1:
            return [[] for _ in range(D)]
        for d in range(1, D + 1):
            pairs: List[Tuple[int, int]] = []
            # choose up to k_gem neighbors per orbital at shell d
            count_per_orb = [0] * self.N_orb
            for p in range(self.N_orb - d):
                q = p + d
                if count_per_orb[p] < max(1, k_gem) and count_per_orb[q] < max(1, k_gem):
                    pairs.append((p, q))
                    count_per_orb[p] += 1
                    count_per_orb[q] += 1
            shells.append(pairs)
        return shells

    def _build_lambda_edges(self, budget: int) -> List[Tuple[int, int]]:
        pairs: List[Tuple[int, int]] = []
        if budget <= 0 or self.n_occ_spatial == 0 or self.n_virt_spatial == 0:
            return pairs
        n_occ = self.n_occ_spatial
        n_virt = self.n_virt_spatial
        for k in range(budget):
            i = k % n_occ
            a = self.n_occ_spatial + (k % n_virt)
            pairs.append((i, a))
        return pairs

    def _build_seed_top_edges(self) -> List[Tuple[int, int]]:
        if self.N_orb <= 1 or self.K_seed_untied_per_orb == 0:
            return []
        selected: List[Tuple[int, int]] = []
        seen = set()
        # distance priority approximating MI ranking: prefer d=1 then d=2
        priorities = [1, 2, 3]
        per_orb_count = [0] * self.N_orb
        for d in priorities:
            for p in range(self.N_orb):
                if per_orb_count[p] >= self.K_seed_untied_per_orb:
                    continue
                q = (p + d) % self.N_orb
                a, b = (p, q) if p < q else (q, p)
                if a == b or (a, b) in seen:
                    continue
                if per_orb_count[a] < self.K_seed_untied_per_orb and per_orb_count[b] < self.K_seed_untied_per_orb:
                    selected.append((a, b))
                    seen.add((a, b))
                    per_orb_count[a] += 1
                    per_orb_count[b] += 1
        return selected

    def _apply_XY_on_pairs(self, angle: float, pairs: List[Tuple[int, int]]) -> None:
        for (p, q) in pairs:
            qml.IsingXY(phi=-2.0 * angle, wires=[self._alpha(p), self._alpha(q)])
            qml.IsingXY(phi=-2.0 * angle, wires=[self._beta(p), self._beta(q)])

    def _apply_XY_same_spin(self, theta: float, p: int, q: int) -> None:
        qml.IsingXY(phi=-2.0 * theta, wires=[self._alpha(p), self._alpha(q)])
        qml.IsingXY(phi=-2.0 * theta, wires=[self._beta(p), self._beta(q)])

    def _apply_block(
        self,
        scale: float,
        phi_loc: List[float],
        gammas: List[float],
        phi_exp: float,
        psi1: float,
        psi2: float,
        thetas_cd: List[float],
        geminal_shell: List[float],
        chis: List[float],
        xi: float,
        lambdas: List[float],
    ) -> None:
        # U_loc: per-orbital shared phases on both spins
        for p in range(self.N_orb):
            phi_p = scale * (phi_loc[p] / 2.0)
            qml.RZ(phi=phi_p, wires=self._alpha(p))
            qml.RZ(phi=phi_p, wires=self._beta(p))

        # U_BG: banded XY with shared gamma per band
        for d_idx, pairs in enumerate(self.band_matchings):
            if d_idx >= len(gammas):
                break
            gamma = scale * gammas[d_idx]
            for (p, q) in pairs:
                qml.IsingXY(phi=-2.0 * gamma, wires=[self._alpha(p), self._alpha(q)])
                qml.IsingXY(phi=-2.0 * gamma, wires=[self._beta(p), self._beta(q)])

        # U_EXP: expander matching, single shared angle
        ang_exp = scale * phi_exp
        for (p, q) in self.expander_matching:
            qml.IsingXY(phi=-2.0 * ang_exp, wires=[self._alpha(p), self._alpha(q)])
            qml.IsingXY(phi=-2.0 * ang_exp, wires=[self._beta(p), self._beta(q)])

        # U_BF: two-stage butterfly, two shared angles
        a1 = scale * psi1
        for (p, q) in self.bf_B1:
            qml.IsingXY(phi=-2.0 * a1, wires=[self._alpha(p), self._alpha(q)])
            qml.IsingXY(phi=-2.0 * a1, wires=[self._beta(p), self._beta(q)])
        a2 = scale * psi2
        for (p, q) in self.bf_B2:
            qml.IsingXY(phi=-2.0 * a2, wires=[self._alpha(p), self._alpha(q)])
            qml.IsingXY(phi=-2.0 * a2, wires=[self._beta(p), self._beta(q)])

        # U_EX^{shared}: classes c in {OO, OV, VV}, shells d = 1..D
        # Parameter order: [OO shells..., OV shells..., VV shells...]
        off = 0
        for c_key in ["OO", "OV", "VV"]:
            for d in range(self.D):
                theta_cd = scale * thetas_cd[off]
                off += 1
                if d < len(self.ex_groups[c_key]):
                    for (p, q) in self.ex_groups[c_key][d]:
                        qml.IsingXY(phi=-2.0 * theta_cd, wires=[self._alpha(p), self._alpha(q)])
                        qml.IsingXY(phi=-2.0 * theta_cd, wires=[self._beta(p), self._beta(q)])

        # U_MGJ: geminal shells and Jastrow ZZ shells in palindromic micro-echo
        # First geminal half
        for d in range(self.D):
            if d < len(self.geminal_shell_pairs):
                ang = scale * (geminal_shell[d] / 2.0)
                for (p, q) in self.geminal_shell_pairs[d]:
                    qml.IsingXY(phi=-2.0 * ang, wires=[self._alpha(p), self._alpha(q)])
                    qml.IsingXY(phi=-2.0 * ang, wires=[self._beta(p), self._beta(q)])
        # First Jastrow half
        self._apply_UJ(scale=scale * 0.5, chis=chis)
        # Middle geminal with sign flip
        for d in range(self.D):
            if d < len(self.geminal_shell_pairs):
                ang = scale * (-geminal_shell[d])
                for (p, q) in self.geminal_shell_pairs[d]:
                    qml.IsingXY(phi=-2.0 * ang, wires=[self._alpha(p), self._alpha(q)])
                    qml.IsingXY(phi=-2.0 * ang, wires=[self._beta(p), self._beta(q)])
        # Second Jastrow half
        self._apply_UJ(scale=scale * 0.5, chis=chis)
        # Last geminal half
        for d in range(self.D):
            if d < len(self.geminal_shell_pairs):
                ang = scale * (geminal_shell[d] / 2.0)
                for (p, q) in self.geminal_shell_pairs[d]:
                    qml.IsingXY(phi=-2.0 * ang, wires=[self._alpha(p), self._alpha(q)])
                    qml.IsingXY(phi=-2.0 * ang, wires=[self._beta(p), self._beta(q)])

        # U_pairZ(ξ): on-site ZZ per spatial orbital
        xi_eff = scale * (2.0 * xi)
        for p in range(self.N_orb):
            # PauliRot(theta, 'ZZ') implements exp(-i theta/2 ZZ)
            qml.PauliRot(theta=xi_eff, pauli_word="ZZ", wires=[self._alpha(p), self._beta(p)])

        # U_SPB^{ring} approximation: OV ring edges with shared λ per edge (XY per spin)
        for k, (i, a) in enumerate(self.lambda_edges):
            lam = scale * lambdas[k]
            qml.IsingXY(phi=-2.0 * lam, wires=[self._alpha(i), self._alpha(a)])
            qml.IsingXY(phi=-2.0 * lam, wires=[self._beta(i), self._beta(a)])

    def _apply_UJ(self, scale: float, chis: List[float]) -> None:
        # U_J(χ): (Z_{pα}+Z_{pβ})(Z_{qα}+Z_{qβ}) grouped by distance shells
        for d in range(1, self.D + 1):
            if d - 1 >= len(chis):
                break
            chi_d = chis[d - 1]
            theta_pair = scale * (chi_d / 2.0)  # PauliRot uses exp(-i theta/2 ZZ)
            end = self.N_orb - d
            for p in range(0, max(0, end)):
                q = p + d
                qml.PauliRot(theta=theta_pair, pauli_word="ZZ", wires=[self._alpha(p), self._alpha(q)])
                qml.PauliRot(theta=theta_pair, pauli_word="ZZ", wires=[self._alpha(p), self._beta(q)])
                qml.PauliRot(theta=theta_pair, pauli_word="ZZ", wires=[self._beta(p), self._alpha(q)])
                qml.PauliRot(theta=theta_pair, pauli_word="ZZ", wires=[self._beta(p), self._beta(q)])
