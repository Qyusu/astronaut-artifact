from typing import List, Tuple, Optional, Dict, cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.

import numpy as np


class XYLockOVSeedSPBSeed2RExpanderPalindromicHF_EXSPBCrossEcho_MGJSplitPairZ(BaseVQEAnsatz):
    """XYLock–OVSeed + SPB-Seed + 2R-Expander | Palindromic H/F with EX↔SPB Cross-Echo, MGJ, and Split Pair‑Z

    A hardware-efficient, number-of-qubits–independent ansatz using IsingXY entanglers, a 2-regular
    expander (two perfect matchings), OV seeding, SPB seeding, palindromic H/F blocks with EX↔SPB
    cross-echo, and a geminal–Jastrow micro-echo with split Pair-Z near/far shells.

    Notes:
    - Only Hamiltonian metadata is used via allowed getters.
    - Optional tapering/transcorrelated flags are provided but gracefully no-op when unavailable.
    - Parameters ("params") are provided externally by the optimizer; this class only defines their
      total count and where they are consumed in the circuit.

    Hyperparameters (all have defaults):
    - layers: number of palindromic H/F layers (auto heuristic if None)
    - bandwidth: banded-XY maximum offset w per layer (auto heuristic if None)
    - deg_ex_max: cap on OV exchange degree per occupied orbital (topology, default 1)
    - k_gem: number of geminal pairs included in pre-geminal seed and MGJ (auto heuristic if None)
    - K_OV: number of OV seed connections per occupied orbital (auto heuristic if None)
    - enable_expander: toggle 2-regular expander block
    - enable_spb: toggle SPB (seed and cross-echo path); if no virtuals, SPB is disabled
    - enable_mgj: toggle geminal–Jastrow micro-echo within each layer
    - two_electron_safeguard: if True, SPB is disabled and k_gem is increased conservatively
    - auto_taper: placeholder flag (no-op here); tapering requires explicit operator access

    Args:
        device: quantum device wrapper
        hamiltonian: MolecularHamiltonian (metadata accessed only via allowed getters)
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

        # Basic sanity: fall back to n_qubits for state prep length
        n = self.n_qubits
        ne = max(0, min(self.n_elec, n))
        nv = max(0, n - ne)

        # Hyperparameter defaults/heuristics
        if layers is None:
            # heuristic: modest depth scales with problem size
            layers = 2 if n <= 12 else 3
        if bandwidth is None:
            bandwidth = 2 if n >= 3 else max(1, n - 1)
        if k_gem is None:
            k_gem = max(1, min(n // 6, 6))
        if K_OV is None:
            # at least one OV link if virtuals exist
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

        # If safeguard is on, disable SPB and increase k_gem (conservative recovery policy)
        if self.two_electron_safeguard:
            self.enable_spb = False
            self.k_gem = max(self.k_gem, max(1, n // 4))

        # Precompute pairing structures (N-independent constructions)
        self.occ_wires: List[int] = list(range(ne))
        self.vir_wires: List[int] = list(range(ne, n))

        # OV seed edges: per occupied, connect to K_OV virtuals round-robin
        self.ov_edges: List[Tuple[int, int]] = []
        if self.K_OV > 0 and nv > 0:
            for i in self.occ_wires:
                for k in range(min(self.K_OV, nv)):
                    a = ne + ((i + k) % nv)
                    self.ov_edges.append((i, a))

        # Geminal pairs: pair i (occ) with its aligned virtual i when possible; fallback to M1 pairs
        self.geminal_pairs: List[Tuple[int, int]] = []
        aligned = min(ne, nv)
        for i in range(aligned):
            self.geminal_pairs.append((i, ne + i))
        if len(self.geminal_pairs) < self.k_gem:
            # fallback: take from a global perfect matching M1
            m1 = self._perfect_matching_even_odd(n)
            for e in m1:
                if e not in self.geminal_pairs:
                    self.geminal_pairs.append(e)
                if len(self.geminal_pairs) >= self.k_gem:
                    break
        # cap geminal pairs to k_gem
        self.geminal_pairs = self.geminal_pairs[: self.k_gem]

        # SPB ring pairs over virtual region (disjoint pairs)
        self.spb_pairs: List[Tuple[int, int]] = []
        if self.enable_spb and nv >= 2:
            for t in range(nv // 2):
                p = ne + 2 * t
                q = ne + 2 * t + 1
                self.spb_pairs.append((p, q))

        # 2-regular expander matchings
        self.matching1: List[Tuple[int, int]] = self._perfect_matching_even_odd(n)
        self.matching2: List[Tuple[int, int]] = self._perfect_matching_odd_even(n)

        # Banded-XY offsets 1..w edges (computed on-the-fly per offset)
        self.banded_offsets: List[int] = list(range(1, self.bandwidth + 1))

        # Split Pair-Z near/far shells: use the two perfect matchings as shells
        self.pairz_near_pairs: List[Tuple[int, int]] = self.matching1
        self.pairz_far_pairs: List[Tuple[int, int]] = self.matching2

        # Parameter layout and counting
        self._param_index: Dict[str, object] = {}
        idx = 0

        # OV seed angles (free per edge)
        self._param_index["ov_seed_slice"] = slice(idx, idx + len(self.ov_edges))
        idx += len(self.ov_edges)

        # Pre-geminal angles (one per geminal pair)
        self._param_index["gem_pre_slice"] = slice(idx, idx + len(self.geminal_pairs))
        idx += len(self.geminal_pairs)

        # SPB seed lambda (single global) if applicable
        if self.enable_spb and len(self.spb_pairs) > 0:
            self._param_index["lambda_spb_seed"] = idx
            idx += 1
        else:
            self._param_index["lambda_spb_seed"] = None

        # 2R expander shared phi (global across layers) if enabled
        if self.enable_expander:
            self._param_index["phi_expander"] = idx
            idx += 1
        else:
            self._param_index["phi_expander"] = None

        # SPB cross-echo lambda used inside H/F blocks (global)
        if self.enable_spb and len(self.spb_pairs) > 0:
            self._param_index["lambda_ce"] = idx
            idx += 1
        else:
            self._param_index["lambda_ce"] = None

        # Per-layer blocks
        self._param_index["layers"] = []
        for _ in range(self.layers):
            layer_entry: Dict[str, object] = {}
            # banded XY gammas for offsets 1..w
            layer_entry["gamma_slice"] = slice(idx, idx + len(self.banded_offsets))
            idx += len(self.banded_offsets)
            # Split Pair-Z near/far
            layer_entry["xi_near"] = idx
            idx += 1
            layer_entry["xi_far"] = idx
            idx += 1
            # EX shared theta across OV exchange graph
            layer_entry["theta_ex"] = idx
            idx += 1
            # MGJ micro-echo: geminal theta and Jastrow chi
            if self.enable_mgj and len(self.geminal_pairs) > 0:
                layer_entry["mgj_theta"] = idx
                idx += 1
                layer_entry["jastrow_chi"] = idx
                idx += 1
            else:
                layer_entry["mgj_theta"] = None
                layer_entry["jastrow_chi"] = None

            self._param_index["layers"].append(layer_entry)

        # Expose total parameter count
        self.n_params = idx

    def _perfect_matching_even_odd(self, n: int) -> List[Tuple[int, int]]:
        # Pairs: (0,1),(2,3),...
        pairs: List[Tuple[int, int]] = []
        for i in range(0, n - 1, 2):
            pairs.append((i, i + 1))
        return pairs

    def _perfect_matching_odd_even(self, n: int) -> List[Tuple[int, int]]:
        # Pairs: (1,2),(3,4),... and optionally (n-1,0) if even length to maximize coverage
        pairs: List[Tuple[int, int]] = []
        for i in range(1, n - 1, 2):
            pairs.append((i, i + 1))
        if n % 2 == 0 and n >= 2:
            pairs.append((n - 1, 0))
        return pairs

    def _banded_edges(self, n: int, d: int) -> List[Tuple[int, int]]:
        # All pairs (i, i+d) within range
        return [(i, i + d) for i in range(0, n - d)]

    def _apply_xy_pairs(self, phi: float, pairs: List[Tuple[int, int]]) -> None:
        for p, q in pairs:
            qml.IsingXY(phi=phi, wires=[p, q])

    def _apply_zz_pairs(self, phi: float, pairs: List[Tuple[int, int]]) -> None:
        for p, q in pairs:
            qml.IsingZZ(phi=phi, wires=[p, q])

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the ansatz circuit.

        Args:
            params (qml.numpy.ndarray): parameters to be optimized. Shape is (n_params,).
                Do not reassign or modify "params" itself.
        """
        n = self.n_qubits
        ne = min(self.n_elec, n)

        # Prepare HF reference |1..1 0..0>
        hf = np.zeros(n, dtype=np.int8)
        if ne > 0:
            hf[:ne] = 1
        qml.BasisState(state=hf, wires=list(range(n)))

        # OV seed: IsingXY on occupied-virtual edges with free angles
        ov_slice = self._param_index["ov_seed_slice"]
        if isinstance(ov_slice, slice) and len(self.ov_edges) > 0:
            ov_angles = params[ov_slice]
            for (p, q), ang in zip(self.ov_edges, ov_angles):
                qml.IsingXY(phi=ang, wires=[p, q])

        # Pre-geminal seed (half-angle as per design; the exact scaling is absorbed by optimizer)
        gem_slice = self._param_index["gem_pre_slice"]
        if isinstance(gem_slice, slice) and len(self.geminal_pairs) > 0:
            gem_angles = params[gem_slice]
            for (p, q), ang in zip(self.geminal_pairs, gem_angles):
                qml.IsingXY(phi=0.5 * ang, wires=[p, q])

        # SPB seed: ZZ over virtual ring pairs with shared lambda
        lambda_seed_idx = self._param_index["lambda_spb_seed"]
        if lambda_seed_idx is not None and len(self.spb_pairs) > 0:
            lam = params[lambda_seed_idx]
            self._apply_zz_pairs(phi=lam, pairs=self.spb_pairs)

        # Global params used across layers
        phi_exp_idx = self._param_index["phi_expander"]
        lam_ce_idx = self._param_index["lambda_ce"]
        phi_exp_val = params[phi_exp_idx] if phi_exp_idx is not None else 0.0
        lam_ce_val = params[lam_ce_idx] if lam_ce_idx is not None else 0.0

        # Per-layer palindromic H/F with expander and cross-echo
        for li in range(self.layers):
            layer_entry = self._param_index["layers"][li]

            # 2-regular expander (shared angle across both matchings)
            if self.enable_expander and phi_exp_idx is not None:
                self._apply_xy_pairs(phi=phi_exp_val, pairs=self.matching1)
                self._apply_xy_pairs(phi=phi_exp_val, pairs=self.matching2)

            # H-block (+half): banded XY half-angle + split Pair-Z half-angle
            gslice = layer_entry["gamma_slice"]
            if isinstance(gslice, slice):
                gammas = params[gslice]
                for off, g in zip(self.banded_offsets, gammas):
                    edges = self._banded_edges(n=n, d=off)
                    self._apply_xy_pairs(phi=0.5 * g, pairs=edges)
            xi_near_idx = layer_entry["xi_near"]
            xi_far_idx = layer_entry["xi_far"]
            xi_near = params[xi_near_idx]
            xi_far = params[xi_far_idx]
            if len(self.pairz_near_pairs) > 0:
                self._apply_zz_pairs(phi=0.5 * xi_near, pairs=self.pairz_near_pairs)
            if len(self.pairz_far_pairs) > 0:
                self._apply_zz_pairs(phi=0.5 * xi_far, pairs=self.pairz_far_pairs)

            # F-block (+full): SPB cross-echo around shared OV-exchange
            theta_ex_idx = layer_entry["theta_ex"]
            theta_ex = params[theta_ex_idx]
            if lam_ce_idx is not None and len(self.spb_pairs) > 0:
                # +λ/ EX(θ/2) / -λ / EX(θ/2) / +λ
                self._apply_zz_pairs(phi=lam_ce_val, pairs=self.spb_pairs)
                for p, q in self.ov_edges:
                    qml.IsingXY(phi=0.5 * theta_ex, wires=[p, q])
                self._apply_zz_pairs(phi=-lam_ce_val, pairs=self.spb_pairs)
                for p, q in self.ov_edges:
                    qml.IsingXY(phi=0.5 * theta_ex, wires=[p, q])
                self._apply_zz_pairs(phi=lam_ce_val, pairs=self.spb_pairs)
            else:
                # No SPB available: just shared OV exchange once (still keeps palindromic structure)
                for p, q in self.ov_edges:
                    qml.IsingXY(phi=theta_ex, wires=[p, q])

            # H-block (-half): reverse-sign banded XY and Pair-Z
            if isinstance(gslice, slice):
                gammas = params[gslice]
                for off, g in zip(self.banded_offsets, gammas):
                    edges = self._banded_edges(n=n, d=off)
                    self._apply_xy_pairs(phi=-0.5 * g, pairs=edges)
            if len(self.pairz_near_pairs) > 0:
                self._apply_zz_pairs(phi=-0.5 * xi_near, pairs=self.pairz_near_pairs)
            if len(self.pairz_far_pairs) > 0:
                self._apply_zz_pairs(phi=-0.5 * xi_far, pairs=self.pairz_far_pairs)

            # MGJ micro-echo (geminal–Jastrow), palindromic
            if self.enable_mgj and len(self.geminal_pairs) > 0:
                mgj_theta_idx = layer_entry["mgj_theta"]
                jastrow_chi_idx = layer_entry["jastrow_chi"]
                if mgj_theta_idx is not None and jastrow_chi_idx is not None:
                    th = params[mgj_theta_idx]
                    chi = params[jastrow_chi_idx]
                    # choose Jastrow pairs from SPB ring if available, else matching1
                    j_pairs = self.spb_pairs if len(self.spb_pairs) > 0 else self.matching1
                    # +χ/2
                    self._apply_zz_pairs(phi=0.5 * chi, pairs=j_pairs)
                    # geminal XY block
                    for p, q in self.geminal_pairs:
                        qml.IsingXY(phi=th, wires=[p, q])
                    # -χ
                    self._apply_zz_pairs(phi=-chi, pairs=j_pairs)
                    # geminal XY block
                    for p, q in self.geminal_pairs:
                        qml.IsingXY(phi=th, wires=[p, q])
                    # +χ/2
                    self._apply_zz_pairs(phi=0.5 * chi, pairs=j_pairs)

        # End of circuit (no measurements here)
