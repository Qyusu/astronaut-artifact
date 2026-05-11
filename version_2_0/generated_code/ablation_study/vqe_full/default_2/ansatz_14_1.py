from typing import Dict, List, Optional, Tuple, cast

import math
import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane.numpy as np


class ASMSSU2TrimkTgtPostFM(BaseVQEAnsatz):
    """ASMS-SU2-Trim-κTgt-PostFM (Refined v2)

    A number-conserving ansatz combining:
      - Asymmetric XY mini-sandwich per distance d (pre-XY, Jastrow ZZ, post-XY with Fourier modulation)
      - SU(2) nearest-neighbor mixing (SingleExcitation chains)
      - Dimerized pair hopping at d=1 (DoubleExcitation on even/odd dimers)
      - Targeted sparse pair hopping at d=2, and κ-tied reuse for d=3
      - Occupied–virtual (OV) mixer via grouped SingleExcitations (optional phase)

    The ansatz adapts layer content based on problem size and a simple MR heuristic.
    Default hyperparameters are set conservatively to retain accuracy across regimes.

    Args:
        device (BaseDevice): execution device wrapper
        hamiltonian (MolecularHamiltonian): molecular Hamiltonian wrapper
        blocks (int, optional): number of repeating blocks B. Default: 2
        nt_su2 (int, optional): number of SU(2) chain stacks per block n_t. Default: 1
        K_ov_groups (int, optional): number of OV mixer groups K. Default: 1
        ov_phase (bool, optional): include OV relative phase parameter φ. Default: True
        d_set (Optional[List[int]], optional): distances to include from {1,2,3}. If None, auto. Default: None
        use_d3 (bool, optional): allow distance-3 edges if available. Default: True
        mr_auto (bool, optional): enable simple MR-aware conservative defaults. Default: True
        coverage_PF (float, optional): fraction of distance-d edges to keep (pre-trim). Default: 0.90
        coverage_Pt (float, optional): fraction of OV edges to keep. Default: 0.95
        k_edge_max (int, optional): soft cap on edges per orbital for long-range targets. Default: 8
        num_alpha2_classes (Optional[int], optional): tying classes for d=2/3 pair hops. If None, auto. Default: None
        jastrow_scale (float, optional): scale for ZZ Jastrow strength. Default: 1.0
        seed (Optional[int], optional): random seed (reserved for future stochastic planning). Default: None

    Notes:
        - Only get_* methods on the hamiltonian are used to query system size/electrons.
        - Hartree–Fock reference state is prepared assuming interleaved spin ordering [iα,iβ,...].
        - Parameter vector layout is fixed in __init__ via self.block_param_map.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        blocks: int = 2,
        nt_su2: int = 1,
        K_ov_groups: int = 1,
        ov_phase: bool = True,
        d_set: Optional[List[int]] = None,
        use_d3: bool = True,
        mr_auto: bool = True,
        coverage_PF: float = 0.90,
        coverage_Pt: float = 0.95,
        k_edge_max: int = 8,
        num_alpha2_classes: Optional[int] = None,
        jastrow_scale: float = 1.0,
        seed: Optional[int] = None,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # System sizes (use ONLY allowed methods)
        self.n_qubits: int = self.hamiltonian.get_n_qubits()
        try:
            n_spin_orbs = self.hamiltonian.get_spin_orbitals()
        except Exception:
            n_spin_orbs = self.n_qubits
        if n_spin_orbs is None:
            n_spin_orbs = self.n_qubits
        # Clamp to device wires to avoid using wires that do not exist on the device
        try:
            n_spin_orbs = int(n_spin_orbs)
        except Exception:
            n_spin_orbs = self.n_qubits
        n_spin_orbs = max(0, min(n_spin_orbs, self.n_qubits))
        self.n_spin_orbitals: int = n_spin_orbs
        # Ensure spatial orbitals do not exceed device capacity
        self.n_spatial_orbitals: int = max(1, min(self.n_spin_orbitals // 2, self.n_qubits // 2))
        try:
            self.n_electrons: int = int(self.hamiltonian.get_electrons())
        except Exception:
            self.n_electrons = min(self.n_spin_orbitals, self.n_qubits // 2 * 2)

        # Hyperparameters
        self.blocks: int = int(max(1, blocks))
        self.nt_su2: int = int(max(0, nt_su2))
        self.K_ov_groups: int = int(max(1, K_ov_groups))
        self.ov_phase: bool = bool(ov_phase)
        self.use_d3: bool = bool(use_d3)
        self.mr_auto: bool = bool(mr_auto)
        self.coverage_PF: float = float(max(0.0, min(1.0, coverage_PF)))
        self.coverage_Pt: float = float(max(0.0, min(1.0, coverage_Pt)))
        self.k_edge_max: int = int(max(1, k_edge_max))
        self.jastrow_scale: float = float(max(0.0, jastrow_scale))
        self.seed: Optional[int] = seed

        # Simple MR heuristic (no integrals required): near half-filling => potential MR
        occ_frac = 0.0
        if self.n_spin_orbitals > 0:
            occ_frac = self.n_electrons / float(self.n_spin_orbitals)
        is_mr = self.mr_auto and (abs(occ_frac - 0.5) <= 0.05 or self.n_spatial_orbitals <= 3)

        # Conservative fallbacks for MR
        if is_mr:
            self.coverage_PF = max(self.coverage_PF, 0.98)
            self.coverage_Pt = max(self.coverage_Pt, 0.99)
            self.k_edge_max = min(self.k_edge_max * 2, 12)

        # Distances D
        candidate_D = [1, 2]
        if self.use_d3 and self.n_spatial_orbitals >= 4:
            candidate_D.append(3)
        if d_set is not None:
            D = [d for d in d_set if d in {1, 2, 3} and d <= self.n_spatial_orbitals - 1]
            if not D:
                D = [d for d in candidate_D if d <= self.n_spatial_orbitals - 1]
        else:
            D = [d for d in candidate_D if d <= self.n_spatial_orbitals - 1]
        self.D: List[int] = D if D else [1]

        # Alpha2 tying classes
        if num_alpha2_classes is None:
            self.num_alpha2_classes: int = 3 if is_mr else 2
        else:
            self.num_alpha2_classes = int(max(1, num_alpha2_classes))

        # Build interaction sets
        self.pairs_by_d: Dict[int, List[Tuple[int, int]]] = {}
        for d in self.D:
            pairs = [(i, i + d) for i in range(0, max(0, self.n_spatial_orbitals - d))]
            # Trim by coverage_PF
            keep = int(math.ceil(self.coverage_PF * len(pairs)))
            self.pairs_by_d[d] = pairs[:keep]

        # Dimerized classes for d=1
        self.pairs_dimer: Dict[int, List[Tuple[int, int]]] = {0: [], 1: []}
        if 1 in self.D:
            for (i, j) in self.pairs_by_d[1]:
                self.pairs_dimer[i % 2].append((i, j))

        # OV pairs (occupied spatial orbitals -> virtual spatial orbitals), prioritize short distance
        n_occ_spatial = max(0, min(self.n_spatial_orbitals, self.n_electrons // 2))
        occs = list(range(0, n_occ_spatial))
        virts = list(range(n_occ_spatial, self.n_spatial_orbitals))
        ov_all: List[Tuple[int, int]] = []
        for o in occs:
            # nearest-virtual first
            local = sorted(virts, key=lambda v: abs(v - o))
            for v in local:
                ov_all.append((o, v))
        keep_ov = int(math.ceil(self.coverage_Pt * len(ov_all)))
        ov_all = ov_all[:keep_ov]
        # Group OV pairs into K groups by modulo for simple scheduling
        self.ov_groups: List[List[Tuple[int, int]]] = [[] for _ in range(self.K_ov_groups)]
        for idx, pair in enumerate(ov_all):
            self.ov_groups[idx % self.K_ov_groups].append(pair)

        # Simple planner note (placeholder for transparency)
        self.plan_choice: str = "spectral-ordering-basic"

        # Parameter indexing per block
        # Layout per block b:
        #   for each d in D: pre_theta[d] (1), gamma_d (1), post_theta_base[d] (1) + a_d (1) + b_d (1) => 5*|D|
        #   su2: nt_su2 params
        #   alpha1 dimer classes c in {0,1}: 2
        #   alpha2 classes: num_alpha2_classes
        #   kappa: 1 if d=3 in D else 0
        #   ov groups: for each group, theta_ov (+ phi_ov if ov_phase)
        self.block_param_map: List[Dict] = []
        curr = 0
        for _b in range(self.blocks):
            bmap = {
                "pre": {},        # d -> idx
                "gamma": {},      # d -> idx
                "post": {},       # d -> (base,a,b)
                "su2": [],        # list of idx
                "alpha1": {},     # c -> idx
                "alpha2": {},     # class_id -> idx
                "kappa": None,    # idx or None
                "ov": [],         # list of {theta, phi}
            }
            for d in self.D:
                bmap["pre"][d] = curr; curr += 1
                bmap["gamma"][d] = curr; curr += 1
                bmap["post"][d] = (curr, curr + 1, curr + 2); curr += 3
            for _ in range(self.nt_su2):
                bmap["su2"].append(curr); curr += 1
            for c in range(2):
                bmap["alpha1"][c] = curr; curr += 1
            for cls in range(self.num_alpha2_classes):
                bmap["alpha2"][cls] = curr; curr += 1
            if 3 in self.D:
                bmap["kappa"] = curr; curr += 1
            for _m in range(self.K_ov_groups):
                if self.ov_phase:
                    bmap["ov"].append({"theta": curr, "phi": curr + 1}); curr += 2
                else:
                    bmap["ov"].append({"theta": curr, "phi": None}); curr += 1
            self.block_param_map.append(bmap)

        self.n_params: int = curr

    def _spw(self, i: int) -> Tuple[int, int]:
        """Return (alpha, beta) qubit indices for spatial orbital i (interleaved spin ordering)."""
        return 2 * i, 2 * i + 1

    def _hf_prep(self) -> None:
        """Prepare Hartree–Fock state assuming interleaved spin ordering and filling lowest spin orbitals."""
        # Fill the first n_electrons spin orbitals
        bits = [0] * self.n_qubits
        ne = int(min(self.n_electrons, self.n_qubits))
        for k in range(ne):
            if k < self.n_qubits:
                bits[k] = 1
        qml.BasisState(bits, wires=list(range(self.n_qubits)))

    def circuit(self, params: np.ndarray) -> None:
        """Define the ASMS-SU2-Trim-κTgt-PostFM ansatz circuit.

        Args:
            params (qml.numpy.ndarray): shape (n_params,). Parameters are consumed in the order
                defined in __init__ via self.block_param_map. Do not reassign or modify params.
        """
        # Reference state
        self._hf_prep()

        Nsp = self.n_spatial_orbitals
        two_pi_over_N = 2.0 * np.pi / max(1, Nsp)

        # Blocks
        for b in range(self.blocks):
            bmap = self.block_param_map[b]

            # Distance-resolved mini-sandwich: pre-XY, Jastrow ZZ, post-XY with Fourier modulation
            for d in self.D:
                pre_theta = params[bmap["pre"][d]]
                gamma_d = params[bmap["gamma"][d]]
                base_idx, a_idx, b_idx = bmap["post"][d]
                post_base = params[base_idx]
                a_d = params[a_idx]
                b_d = params[b_idx]

                for (i, j) in self.pairs_by_d[d]:
                    ia, ib = self._spw(i)
                    ja, jb = self._spw(j)

                    # Pre XY: e^{-i (pre_theta/2) XX} e^{-i (pre_theta/2) YY}
                    qml.IsingXX(phi=pre_theta, wires=[ia, ja])
                    qml.IsingYY(phi=pre_theta, wires=[ia, ja])
                    qml.IsingXX(phi=pre_theta, wires=[ib, jb])
                    qml.IsingYY(phi=pre_theta, wires=[ib, jb])

                    # Jastrow ZZ (approx total n_i n_j via same and cross-spin ZZ couplings)
                    zz_phi = self.jastrow_scale * (gamma_d / 2.0)
                    qml.IsingZZ(phi=zz_phi, wires=[ia, ja])
                    qml.IsingZZ(phi=zz_phi, wires=[ia, jb])
                    qml.IsingZZ(phi=zz_phi, wires=[ib, ja])
                    qml.IsingZZ(phi=zz_phi, wires=[ib, jb])

                    # Post XY with short-range modulation: θ_post_i = base + a cos(2π i/N) + b sin(2π i/N)
                    theta_post_i = post_base + a_d * np.cos(two_pi_over_N * i) + b_d * np.sin(two_pi_over_N * i)
                    qml.IsingXX(phi=theta_post_i, wires=[ia, ja])
                    qml.IsingYY(phi=theta_post_i, wires=[ia, ja])
                    qml.IsingXX(phi=theta_post_i, wires=[ib, jb])
                    qml.IsingYY(phi=theta_post_i, wires=[ib, jb])

            # SU(2) nearest-neighbor mixers (SingleExcitation chains), repeated nt_su2
            for idx in bmap["su2"]:
                beta = params[idx]
                for i in range(0, max(0, Nsp - 1)):
                    ia, ib = self._spw(i)
                    ja, jb = self._spw(i + 1)
                    qml.SingleExcitation(phi=beta, wires=[ia, ja])
                    qml.SingleExcitation(phi=beta, wires=[ib, jb])

            # Dimerized pair hopping at d=1 (even/odd classes)
            if 1 in self.D:
                for c in (0, 1):
                    alpha1 = params[bmap["alpha1"][c]]
                    for (i, j) in self.pairs_dimer[c]:
                        ia, ib = self._spw(i)
                        ja, jb = self._spw(j)
                        qml.DoubleExcitation(phi=alpha1, wires=[ia, ja, ib, jb])

            # Targeted pair hopping at d=2
            if 2 in self.D:
                for (i, j) in self.pairs_by_d[2]:
                    cls = i % self.num_alpha2_classes
                    alpha2 = params[bmap["alpha2"][cls]]
                    ia, ib = self._spw(i)
                    ja, jb = self._spw(j)
                    qml.DoubleExcitation(phi=alpha2, wires=[ia, ja, ib, jb])

            # κ-tied reuse of α2 for d=3
            if 3 in self.D and bmap["kappa"] is not None:
                kappa = params[bmap["kappa"]]
                for (i, j) in self.pairs_by_d[3]:
                    cls = i % self.num_alpha2_classes
                    alpha2 = params[bmap["alpha2"][cls]]
                    theta = kappa * alpha2
                    ia, ib = self._spw(i)
                    ja, jb = self._spw(j)
                    qml.DoubleExcitation(phi=theta, wires=[ia, ja, ib, jb])

            # OV mixer groups
            for m, group in enumerate(self.ov_groups):
                if not group:
                    continue
                th_idx = bmap["ov"][m]["theta"]
                ph_idx = bmap["ov"][m]["phi"]
                theta_ov = params[th_idx]
                phi_ov = params[ph_idx] if ph_idx is not None else 0.0
                for (o, v) in group:
                    oa, ob = self._spw(o)
                    va, vb = self._spw(v)
                    if ph_idx is not None:
                        # Relative phases around the Givens rotation
                        qml.RZ(phi=phi_ov / 2.0, wires=va)
                        qml.RZ(phi=-phi_ov / 2.0, wires=oa)
                    qml.SingleExcitation(phi=theta_ov, wires=[oa, va])
                    if ph_idx is not None:
                        qml.RZ(phi=phi_ov / 2.0, wires=vb)
                        qml.RZ(phi=-phi_ov / 2.0, wires=ob)
                    qml.SingleExcitation(phi=theta_ov, wires=[ob, vb])
