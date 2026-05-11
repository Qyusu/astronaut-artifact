from typing import List, Tuple, Optional, Dict, cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.

import numpy as np


class PCXYLockOVSeed_SPBSeedGlobal_2RExpander_PalindromicHF_CrossEcho_MGJ_SplitPairZ_Round2(BaseVQEAnsatz):
    """PC–XYLock–OVSeed + SPB‑Seed (Global‑Shared) + 2‑R‑Expander | Palindromic H/F with Cross‑Echo, MGJ, and Split Pair‑Z (Round‑2 Refined)

    Hardware‑efficient ansatz with:
    - Untied OV‑seed IsingXY movers
    - Pre‑geminal half sweep
    - Global SPB seed (shared lambda)
    - 2‑regular expander (two perfect matchings, shared angle)
    - Palindromic H/F blocks with EX↔SPB cross‑echo (per occupied‑pair lambdas reused across layers)
    - Geminal–Jastrow micro‑echo and split Pair‑Z (near/far)

    All hyperparameters have defaults and the construction is agnostic to qubit count.
    Only MolecularHamiltonian getters are used for metadata.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        layers: Optional[int] = None,
        bandwidth: Optional[int] = None,
        deg_ex_max: int = 1,
        k_gem: Optional[int] = None,
        K_OV: Optional[int] = None,
        enable_expander: bool = True,
        enable_spb: bool = True,
        enable_mgj: bool = True,
        two_electron_safeguard: bool = False,
        auto_taper: bool = False,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # metadata via allowed getters only
        self.n_qubits: int = int(self.hamiltonian.get_n_qubits())
        self.n_elec: int = int(self.hamiltonian.get_electrons())
        self.n_spin_orb: int = int(self.hamiltonian.get_spin_orbitals())

        n = self.n_qubits
        ne = max(0, min(self.n_elec, n))
        nv = max(0, n - ne)

        # Hyperparameter defaults/heuristics
        if layers is None:
            layers = 2 if n <= 12 else 3
        if bandwidth is None:
            bandwidth = 2 if n >= 3 else max(1, n - 1)
        if k_gem is None:
            k_gem = max(1, min(n // 6, 6))
        if K_OV is None:
            K_OV = 1 if nv > 0 else 0

        self.layers = int(max(1, layers))
        self.bandwidth = int(max(1, min(bandwidth, max(1, n - 1))))
        self.deg_ex_max = int(max(1, deg_ex_max))
        self.k_gem = int(max(0, k_gem))
        self.K_OV = int(max(0, K_OV))
        self.enable_expander = bool(enable_expander)
        self.enable_spb = bool(enable_spb and nv >= 2 and not two_electron_safeguard)
        self.enable_mgj = bool(enable_mgj)
        self.two_electron_safeguard = bool(two_electron_safeguard)
        self.auto_taper = bool(auto_taper)

        if self.two_electron_safeguard:
            self.enable_spb = False
            self.k_gem = max(self.k_gem, max(1, n // 4))

        # Regions and lists
        self.occ_wires: List[int] = list(range(ne))
        self.vir_wires: List[int] = list(range(ne, n))

        # OV seed edges: per occupied connect to K_OV virtuals (round‑robin)
        self.ov_edges: List[Tuple[int, int]] = []
        if self.K_OV > 0 and nv > 0:
            for i in self.occ_wires:
                for k in range(min(self.K_OV, nv)):
                    a = ne + ((i + k) % nv)
                    self.ov_edges.append((i, a))

        # Geminal pairs (prefer aligned occ‑virt), cap to k_gem
        self.geminal_pairs: List[Tuple[int, int]] = []
        aligned = min(ne, nv)
        for i in range(aligned):
            self.geminal_pairs.append((i, ne + i))
        if len(self.geminal_pairs) < self.k_gem:
            m1 = self._perfect_matching_even_odd(n)
            for e in m1:
                if e not in self.geminal_pairs:
                    self.geminal_pairs.append(e)
                if len(self.geminal_pairs) >= self.k_gem:
                    break
        self.geminal_pairs = self.geminal_pairs[: self.k_gem]

        # SPB virtual ring (disjoint pairs)
        self.spb_pairs: List[Tuple[int, int]] = []
        if self.enable_spb and nv >= 2:
            for t in range(nv // 2):
                p = ne + 2 * t
                q = ne + 2 * t + 1
                self.spb_pairs.append((p, q))

        # Occupied pairs for cross‑echo (disjoint)
        self.occ_pairs: List[Tuple[int, int]] = self._perfect_matching_even_odd(ne)
        self.occ_in_pairs: set = set([i for pair in self.occ_pairs for i in pair])
        self.occ_leftover: List[int] = [i for i in self.occ_wires if i not in self.occ_in_pairs]

        # Map OV edges to their occupied index for fast selection
        self._ov_edges_by_occ: Dict[int, List[Tuple[int, int]]] = {i: [] for i in self.occ_wires}
        for p, q in self.ov_edges:
            if p in self._ov_edges_by_occ:
                self._ov_edges_by_occ[p].append((p, q))

        # Partition SPB pairs among occupied pairs (round‑robin groups)
        self._spb_groups_for_occ_pair: List[List[Tuple[int, int]]] = []
        if len(self.occ_pairs) > 0 and len(self.spb_pairs) > 0:
            groups = [[] for _ in range(len(self.occ_pairs))]
            for idx, pair in enumerate(self.spb_pairs):
                groups[idx % len(groups)].append(pair)
            self._spb_groups_for_occ_pair = groups
        else:
            self._spb_groups_for_occ_pair = []

        # 2‑regular expander matchings
        self.matching1: List[Tuple[int, int]] = self._perfect_matching_even_odd(n)
        self.matching2: List[Tuple[int, int]] = self._perfect_matching_odd_even(n)

        # Banded-XY offsets
        self.banded_offsets: List[int] = list(range(1, self.bandwidth + 1))

        # Split Pair‑Z near/far shells
        self.pairz_near_pairs: List[Tuple[int, int]] = self.matching1
        self.pairz_far_pairs: List[Tuple[int, int]] = self.matching2

        # Parameter layout and counting
        self._param_index: Dict[str, object] = {}
        idx = 0

        # OV seed angles (untied)
        self._param_index["ov_seed_slice"] = slice(idx, idx + len(self.ov_edges))
        idx += len(self.ov_edges)

        # Pre‑geminal angles (one per geminal pair)
        self._param_index["gem_pre_slice"] = slice(idx, idx + len(self.geminal_pairs))
        idx += len(self.geminal_pairs)

        # SPB seed lambda (global)
        if self.enable_spb and len(self.spb_pairs) > 0:
            self._param_index["lambda_spb_seed"] = idx
            idx += 1
        else:
            self._param_index["lambda_spb_seed"] = None

        # 2R expander shared phi (global)
        if self.enable_expander:
            self._param_index["phi_expander"] = idx
            idx += 1
        else:
            self._param_index["phi_expander"] = None

        # Cross‑echo lambdas per occupied pair (reused across layers)
        if self.enable_spb and len(self._spb_groups_for_occ_pair) > 0:
            L = len(self._spb_groups_for_occ_pair)
            self._param_index["lambda_ce_occ_slice"] = slice(idx, idx + L)
            idx += L
        else:
            self._param_index["lambda_ce_occ_slice"] = None

        # Per‑layer parameters
        self._param_index["layers"] = []
        for _ in range(self.layers):
            layer_entry: Dict[str, object] = {}
            # banded XY gammas
            layer_entry["gamma_slice"] = slice(idx, idx + len(self.banded_offsets))
            idx += len(self.banded_offsets)
            # Split Pair‑Z near/far
            layer_entry["xi_near"] = idx
            idx += 1
            layer_entry["xi_far"] = idx
            idx += 1
            # shared OV exchange theta
            layer_entry["theta_ex"] = idx
            idx += 1
            # MGJ echo (optional)
            if self.enable_mgj and len(self.geminal_pairs) > 0:
                layer_entry["mgj_theta"] = idx
                idx += 1
                layer_entry["jastrow_chi"] = idx
                idx += 1
            else:
                layer_entry["mgj_theta"] = None
                layer_entry["jastrow_chi"] = None

            self._param_index["layers"].append(layer_entry)

        # Total parameter count
        self.n_params = idx

        # Recommended default initialization (not used in circuit; convenience only)
        init = []
        # OV seed ~0.04
        init += [0.04] * len(self.ov_edges)
        # geminal pre ~0.03
        init += [0.03] * len(self.geminal_pairs)
        # spb seed ~0.02
        if self._param_index["lambda_spb_seed"] is not None:
            init += [0.02]
        # expander ~0.03
        if self._param_index["phi_expander"] is not None:
            init += [0.03]
        # cross‑echo per occ pair ~0.02
        lam_ce_slice = self._param_index["lambda_ce_occ_slice"]
        if isinstance(lam_ce_slice, slice):
            init += [0.02] * (lam_ce_slice.stop - lam_ce_slice.start)
        # per layer
        for _ in range(self.layers):
            init += [0.02] * len(self.banded_offsets)  # gamma
            init += [0.01, 0.005]  # xi_near, xi_far
            init += [0.02]  # theta_ex
            if self.enable_mgj and len(self.geminal_pairs) > 0:
                init += [0.02, 0.015]  # mgj_theta, jastrow_chi
        self.init_params = np.array(init[: self.n_params], dtype=float)

    def _perfect_matching_even_odd(self, n: int) -> List[Tuple[int, int]]:
        pairs: List[Tuple[int, int]] = []
        for i in range(0, n - 1, 2):
            pairs.append((i, i + 1))
        return pairs

    def _perfect_matching_odd_even(self, n: int) -> List[Tuple[int, int]]:
        pairs: List[Tuple[int, int]] = []
        for i in range(1, n - 1, 2):
            pairs.append((i, i + 1))
        if n % 2 == 0 and n >= 2:
            pairs.append((n - 1, 0))
        return pairs

    def _banded_edges(self, n: int, d: int) -> List[Tuple[int, int]]:
        return [(i, i + d) for i in range(0, n - d)]

    def _apply_xy_pairs(self, phi: float, pairs: List[Tuple[int, int]]) -> None:
        for p, q in pairs:
            qml.IsingXY(phi=phi, wires=[p, q])

    def _apply_zz_pairs(self, phi: float, pairs: List[Tuple[int, int]]) -> None:
        for p, q in pairs:
            qml.IsingZZ(phi=phi, wires=[p, q])

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the ansatz.

        Args:
            params (qml.numpy.ndarray): parameters to be optimized. Shape (n_params,).
        """
        n = self.n_qubits
        ne = min(self.n_elec, n)

        # Prepare HF |1..1 0..0>
        hf = np.zeros(n, dtype=np.int8)
        if ne > 0:
            hf[:ne] = 1
        qml.BasisState(state=hf, wires=list(range(n)))

        # OV‑seed XY movers (untied)
        ov_slice = self._param_index["ov_seed_slice"]
        if isinstance(ov_slice, slice) and len(self.ov_edges) > 0:
            ov_angles = params[ov_slice]
            for (p, q), ang in zip(self.ov_edges, ov_angles):
                qml.IsingXY(phi=ang, wires=[p, q])

        # Pre‑geminal half sweep
        gem_slice = self._param_index["gem_pre_slice"]
        if isinstance(gem_slice, slice) and len(self.geminal_pairs) > 0:
            gem_angles = params[gem_slice]
            for (p, q), ang in zip(self.geminal_pairs, gem_angles):
                qml.IsingXY(phi=0.5 * ang, wires=[p, q])

        # SPB seed (global λ on virtual ring)
        lambda_seed_idx = self._param_index["lambda_spb_seed"]
        if lambda_seed_idx is not None and len(self.spb_pairs) > 0:
            lam = params[lambda_seed_idx]
            self._apply_zz_pairs(phi=lam, pairs=self.spb_pairs)

        # Global shared angles
        phi_exp_idx = self._param_index["phi_expander"]
        phi_exp_val = params[phi_exp_idx] if phi_exp_idx is not None else 0.0
        lam_ce_slice = self._param_index["lambda_ce_occ_slice"]
        lam_ce_vals = params[lam_ce_slice] if isinstance(lam_ce_slice, slice) else None

        # Per‑layer palindromic H/F with 2R expander and EX↔SPB cross‑echo
        for li in range(self.layers):
            layer_entry = self._param_index["layers"][li]

            # 2‑regular expander
            if self.enable_expander and phi_exp_idx is not None:
                self._apply_xy_pairs(phi=phi_exp_val, pairs=self.matching1)
                self._apply_xy_pairs(phi=phi_exp_val, pairs=self.matching2)

            # H (+half): banded XY half + split Pair‑Z half
            gslice = layer_entry["gamma_slice"]
            if isinstance(gslice, slice):
                gammas = params[gslice]
                for off, g in zip(self.banded_offsets, gammas):
                    edges = self._banded_edges(n=n, d=off)
                    self._apply_xy_pairs(phi=0.5 * g, pairs=edges)
            xi_near = params[layer_entry["xi_near"]]
            xi_far = params[layer_entry["xi_far"]]
            if len(self.pairz_near_pairs) > 0:
                self._apply_zz_pairs(phi=0.5 * xi_near, pairs=self.pairz_near_pairs)
            if len(self.pairz_far_pairs) > 0:
                self._apply_zz_pairs(phi=0.5 * xi_far, pairs=self.pairz_far_pairs)

            # F (+full): EX↔SPB cross‑echo with per‑occupied‑pair lambdas if available
            theta_ex = params[layer_entry["theta_ex"]]
            if (
                lam_ce_vals is not None
                and len(self._spb_groups_for_occ_pair) == len(self.occ_pairs)
                and len(self.spb_pairs) > 0
            ):
                for k, (oi, oj) in enumerate(self.occ_pairs):
                    grp_pairs = self._spb_groups_for_occ_pair[k]
                    if len(grp_pairs) == 0:
                        continue
                    lam = lam_ce_vals[k]
                    # +λ
                    self._apply_zz_pairs(phi=lam, pairs=grp_pairs)
                    # EX(θ/2) for OV edges tied to this occupied pair
                    edges_k: List[Tuple[int, int]] = []
                    edges_k += self._ov_edges_by_occ.get(oi, [])
                    edges_k += self._ov_edges_by_occ.get(oj, [])
                    for p, q in edges_k:
                        qml.IsingXY(phi=0.5 * theta_ex, wires=[p, q])
                    # -λ
                    self._apply_zz_pairs(phi=-lam, pairs=grp_pairs)
                    # EX(θ/2)
                    for p, q in edges_k:
                        qml.IsingXY(phi=0.5 * theta_ex, wires=[p, q])
                    # +λ
                    self._apply_zz_pairs(phi=lam, pairs=grp_pairs)
                # leftover occupieds (if any): apply EX once (no echo)
                for oi in self.occ_leftover:
                    for p, q in self._ov_edges_by_occ.get(oi, []):
                        qml.IsingXY(phi=theta_ex, wires=[p, q])
            else:
                # Fallback: one shared EX across all OV edges
                for p, q in self.ov_edges:
                    qml.IsingXY(phi=theta_ex, wires=[p, q])

            # H (-half): reverse signs
            if isinstance(gslice, slice):
                gammas = params[gslice]
                for off, g in zip(self.banded_offsets, gammas):
                    edges = self._banded_edges(n=n, d=off)
                    self._apply_xy_pairs(phi=-0.5 * g, pairs=edges)
            if len(self.pairz_near_pairs) > 0:
                self._apply_zz_pairs(phi=-0.5 * xi_near, pairs=self.pairz_near_pairs)
            if len(self.pairz_far_pairs) > 0:
                self._apply_zz_pairs(phi=-0.5 * xi_far, pairs=self.pairz_far_pairs)

            # MGJ micro‑echo (optional)
            if self.enable_mgj and len(self.geminal_pairs) > 0:
                mgj_theta_idx = layer_entry["mgj_theta"]
                jastrow_chi_idx = layer_entry["jastrow_chi"]
                if mgj_theta_idx is not None and jastrow_chi_idx is not None:
                    th = params[mgj_theta_idx]
                    chi = params[jastrow_chi_idx]
                    j_pairs = self.spb_pairs if len(self.spb_pairs) > 0 else self.matching1
                    # +χ/2
                    self._apply_zz_pairs(phi=0.5 * chi, pairs=j_pairs)
                    # geminal XY
                    for p, q in self.geminal_pairs:
                        qml.IsingXY(phi=th, wires=[p, q])
                    # -χ
                    self._apply_zz_pairs(phi=-chi, pairs=j_pairs)
                    # geminal XY
                    for p, q in self.geminal_pairs:
                        qml.IsingXY(phi=th, wires=[p, q])
                    # +χ/2
                    self._apply_zz_pairs(phi=0.5 * chi, pairs=j_pairs)

        # End of circuit (no measurements here)
