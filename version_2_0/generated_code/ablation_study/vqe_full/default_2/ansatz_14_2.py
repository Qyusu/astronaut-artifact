from typing import Dict, List, Optional, Tuple, cast

import math
import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane.numpy as np


class ASMSSU2PostFMkTgtMin(BaseVQEAnsatz):
    """ASMS-SU2-PostFM-κTgt-Min (compiled & measurement-aware refinement)

    Number-conserving ansatz implementing per-distance asymmetric XY sandwich with
    Jastrow modulation, SU(2) nearest-neighbor mixing, dimerized pair-hopping (d=1),
    targeted pair-hopping (d=2) and κ-tied reuse for d=3, plus OV mixers.

    Defaults are conservative for accuracy while remaining size-robust and hardware-aware.

    Args:
        device: wrapped device
        hamiltonian: molecular Hamiltonian wrapper (use only allowed getters)
        blocks: number of repeating blocks B (default: 2)
        nt_su2: number of SU(2) nearest-neighbor mixer stacks per block (default: 2)
        K_ov_groups: number of OV mixer groups (default: 1)
        ov_phase: include phase parameter around OV Givens (default: True)
        include_d3: include distance-3 targeted pair hops when available (default: True)
        coverage_edges: fraction of edges to keep per distance after trimming (default: 0.95)
        coverage_ov: fraction of OV edges to keep (default: 0.95)
        k_edge_max: soft cap on number of selected long-range edges per orbital (default: 8)
        delta_half_shift: use half-site Fourier shift (δ=1/2) on alternating blocks (default: True)
        jastrow_scale: scale for ZZ Jastrow strength (default: 1.0)
        seed: optional RNG seed (reserved for future planners)
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        blocks: int = 2,
        nt_su2: int = 2,
        K_ov_groups: int = 1,
        ov_phase: bool = True,
        include_d3: bool = True,
        coverage_edges: float = 0.95,
        coverage_ov: float = 0.95,
        k_edge_max: int = 8,
        delta_half_shift: bool = True,
        jastrow_scale: float = 1.0,
        seed: Optional[int] = None,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # System info via allowed getters only
        self.n_qubits: int = int(self.hamiltonian.get_n_qubits())
        # Clamp to available device wires to avoid out-of-range wire usage
        try:
            dev = getattr(self.device, "device", self.device)
            dev_wires = None
            if hasattr(dev, "num_wires"):
                dev_wires = int(getattr(dev, "num_wires"))
            elif hasattr(dev, "wires"):
                try:
                    dev_wires = len(getattr(dev, "wires"))
                except Exception:
                    dev_wires = None
            if dev_wires is not None and dev_wires > 0:
                self.n_qubits = min(self.n_qubits, int(dev_wires))
        except Exception:
            pass

        try:
            n_spin_orbs = int(self.hamiltonian.get_spin_orbitals())
        except Exception:
            n_spin_orbs = self.n_qubits
        if n_spin_orbs <= 0:
            n_spin_orbs = self.n_qubits
        # Ensure spin-orbital count does not exceed clamped qubit count
        n_spin_orbs = min(n_spin_orbs, self.n_qubits)
        self.n_spin_orbitals: int = n_spin_orbs
        self.n_spatial_orbitals: int = max(1, self.n_spin_orbitals // 2)
        try:
            n_elec = int(self.hamiltonian.get_electrons())
        except Exception:
            n_elec = min(self.n_spin_orbitals, (self.n_qubits // 2) * 2)
        self.n_electrons: int = max(0, n_elec)

        # Hyperparameters
        self.blocks: int = int(max(1, blocks))
        self.nt_su2: int = int(max(0, nt_su2))
        self.K_ov_groups: int = int(max(1, K_ov_groups))
        self.ov_phase: bool = bool(ov_phase)
        self.include_d3: bool = bool(include_d3)
        self.coverage_edges: float = float(max(0.0, min(1.0, coverage_edges)))
        self.coverage_ov: float = float(max(0.0, min(1.0, coverage_ov)))
        self.k_edge_max: int = int(max(1, k_edge_max))
        self.delta_half_shift: bool = bool(delta_half_shift)
        self.jastrow_scale: float = float(max(0.0, jastrow_scale))
        self.seed: Optional[int] = seed

        # Distances set D
        D: List[int] = [1]
        if self.n_spatial_orbitals >= 3:
            D.append(2)
        if self.include_d3 and self.n_spatial_orbitals >= 4:
            D.append(3)
        self.D: List[int] = D

        # Build interaction pairs per distance with trimming and per-orbital cap
        self.pairs_by_d: Dict[int, List[Tuple[int, int]]] = {}
        for d in self.D:
            all_pairs = [(i, i + d) for i in range(0, max(0, self.n_spatial_orbitals - d))]
            keep_target = int(math.ceil(self.coverage_edges * len(all_pairs))) if all_pairs else 0
            if keep_target <= 0:
                self.pairs_by_d[d] = []
            else:
                counts = [0] * self.n_spatial_orbitals
                selected: List[Tuple[int, int]] = []
                for (i, j) in all_pairs:
                    if counts[i] < self.k_edge_max and counts[j] < self.k_edge_max:
                        selected.append((i, j))
                        counts[i] += 1
                        counts[j] += 1
                    if len(selected) >= keep_target:
                        break
                self.pairs_by_d[d] = selected

        # Dimerized classes for d=1
        self.pairs_dimer: Dict[str, List[Tuple[int, int]]] = {"even": [], "odd": []}
        if 1 in self.D:
            for (i, j) in self.pairs_by_d[1]:
                (self.pairs_dimer["even"] if (i % 2 == 0) else self.pairs_dimer["odd"]).append((i, j))

        # OV pairs: occupied -> virtual
        n_occ_spatial = max(0, min(self.n_spatial_orbitals, self.n_electrons // 2))
        occs = list(range(0, n_occ_spatial))
        virts = list(range(n_occ_spatial, self.n_spatial_orbitals))
        ov_all: List[Tuple[int, int]] = []
        for o in occs:
            local = sorted(virts, key=lambda v: abs(v - o))
            for v in local:
                ov_all.append((o, v))
        keep_ov = int(math.ceil(self.coverage_ov * len(ov_all))) if ov_all else 0
        ov_all = ov_all[:keep_ov]
        # per-occupied cap for robustness
        cap_counts = {o: 0 for o in occs}
        ov_capped: List[Tuple[int, int]] = []
        for (o, v) in ov_all:
            if cap_counts.get(o, 0) < self.k_edge_max:
                ov_capped.append((o, v))
                cap_counts[o] = cap_counts.get(o, 0) + 1
        ov_all = ov_capped
        # group into K groups round-robin
        self.ov_groups: List[List[Tuple[int, int]]] = [[] for _ in range(self.K_ov_groups)]
        for idx, pr in enumerate(ov_all):
            self.ov_groups[idx % self.K_ov_groups].append(pr)

        # Parameter indexing per block
        # Per block layout:
        #   for each d in D: pre(d), gamma(d), post_base(d), a_d, b_d -> 5*|D|
        #   su2: nt_su2 betas -> nt_su2
        #   alpha1_even, alpha1_odd -> 2
        #   alpha2 (for d=2 targets) -> 1 if d=2 in D
        #   kappa (ties d=3 to alpha2) -> 1 if d=3 in D
        #   ov groups: theta (+phi if ov_phase) per group -> K or 2K
        self.block_param_map: List[Dict] = []
        curr = 0
        for _b in range(self.blocks):
            bmap: Dict = {
                "pre": {},          # d -> idx
                "gamma": {},        # d -> idx
                "post": {},         # d -> (base,a,b)
                "su2": [],          # list of idx
                "alpha1_e": None,   # idx
                "alpha1_o": None,   # idx
                "alpha2": None,     # idx or None
                "kappa": None,      # idx or None
                "ov": [],           # list of {theta, phi}
            }
            for d in self.D:
                bmap["pre"][d] = curr; curr += 1
                bmap["gamma"][d] = curr; curr += 1
                bmap["post"][d] = (curr, curr + 1, curr + 2); curr += 3
            for _ in range(self.nt_su2):
                bmap["su2"].append(curr); curr += 1
            bmap["alpha1_e"] = curr; curr += 1
            bmap["alpha1_o"] = curr; curr += 1
            if 2 in self.D:
                bmap["alpha2"] = curr; curr += 1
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
        """Return (alpha, beta) wire indices for spatial orbital i under interleaved spin ordering."""
        return 2 * i, 2 * i + 1

    def _hf_prep(self) -> None:
        """Prepare Hartree–Fock reference state in interleaved spin ordering."""
        bits = np.zeros(self.n_qubits, dtype=int)
        ne = int(min(self.n_electrons, self.n_qubits))
        for k in range(ne):
            bits[k] = 1
        # Use a plain list to avoid potential array-wrapping warnings
        qml.BasisState(state=list(bits), wires=list(range(self.n_qubits)))

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the ASMS-SU2-PostFM-κTgt-Min ansatz circuit.

        Args:
            params (qml.numpy.ndarray): parameters to be optimized, shape (n_params,).
        """
        self._hf_prep()

        Nsp = self.n_spatial_orbitals
        two_pi_over_N = 2.0 * np.pi / max(1, Nsp)

        for b in range(self.blocks):
            bmap = self.block_param_map[b]
            # per-distance asymmetric XY sandwich with ZZ Jastrow and post-Fourier modulation
            for d in self.D:
                pre_theta = params[bmap["pre"][d]]
                gamma_d = params[bmap["gamma"][d]]
                base_idx, a_idx, b_idx = bmap["post"][d]
                post_base = params[base_idx]
                a_d = params[a_idx]
                b_d = params[b_idx]
                delta = 0.5 if (self.delta_half_shift and (b % 2 == 1)) else 0.0

                for (i, j) in self.pairs_by_d[d]:
                    ia, ib = self._spw(i)
                    ja, jb = self._spw(j)

                    # Pre XY exchange (alpha and beta channels)
                    qml.IsingXX(phi=pre_theta, wires=[ia, ja])
                    qml.IsingYY(phi=pre_theta, wires=[ia, ja])
                    qml.IsingXX(phi=pre_theta, wires=[ib, jb])
                    qml.IsingYY(phi=pre_theta, wires=[ib, jb])

                    # Jastrow ZZ (approx total-density coupling)
                    zz_phi = self.jastrow_scale * (gamma_d / 2.0)
                    qml.IsingZZ(phi=zz_phi, wires=[ia, ja])
                    qml.IsingZZ(phi=zz_phi, wires=[ia, jb])
                    qml.IsingZZ(phi=zz_phi, wires=[ib, ja])
                    qml.IsingZZ(phi=zz_phi, wires=[ib, jb])

                    # Post XY with short-range Fourier modulation
                    theta_post_i = post_base + a_d * np.cos(two_pi_over_N * (i + delta)) + b_d * np.sin(
                        two_pi_over_N * (i + delta)
                    )
                    qml.IsingXX(phi=theta_post_i, wires=[ia, ja])
                    qml.IsingYY(phi=theta_post_i, wires=[ia, ja])
                    qml.IsingXX(phi=theta_post_i, wires=[ib, jb])
                    qml.IsingYY(phi=theta_post_i, wires=[ib, jb])

            # SU(2) nearest-neighbor mixers (SingleExcitation chains)
            for idx in bmap["su2"]:
                beta = params[idx]
                for i in range(0, max(0, Nsp - 1)):
                    ia, ib = self._spw(i)
                    ja, jb = self._spw(i + 1)
                    qml.SingleExcitation(phi=beta, wires=[ia, ja])
                    qml.SingleExcitation(phi=beta, wires=[ib, jb])

            # Dimerized pair hopping at d=1: even and odd classes
            if 1 in self.D:
                alpha1_e = params[bmap["alpha1_e"]]
                alpha1_o = params[bmap["alpha1_o"]]
                for (i, j) in self.pairs_dimer["even"]:
                    ia, ib = self._spw(i)
                    ja, jb = self._spw(j)
                    qml.DoubleExcitation(phi=alpha1_e, wires=[ia, ja, ib, jb])
                for (i, j) in self.pairs_dimer["odd"]:
                    ia, ib = self._spw(i)
                    ja, jb = self._spw(j)
                    qml.DoubleExcitation(phi=alpha1_o, wires=[ia, ja, ib, jb])

            # Targeted pair hopping at d=2 with a single tied alpha2 per block
            if 2 in self.D and bmap["alpha2"] is not None:
                alpha2 = params[bmap["alpha2"]]
                for (i, j) in self.pairs_by_d[2]:
                    ia, ib = self._spw(i)
                    ja, jb = self._spw(j)
                    qml.DoubleExcitation(phi=alpha2, wires=[ia, ja, ib, jb])

            # κ-tied reuse for d=3
            if 3 in self.D and bmap["kappa"] is not None and bmap["alpha2"] is not None:
                kappa = params[bmap["kappa"]]
                alpha2 = params[bmap["alpha2"]]
                for (i, j) in self.pairs_by_d[3]:
                    ia, ib = self._spw(i)
                    ja, jb = self._spw(j)
                    qml.DoubleExcitation(phi=kappa * alpha2, wires=[ia, ja, ib, jb])

            # OV mixer groups (occupied-virtual Givens per spin, optional phase dressing)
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
                        qml.RZ(phi=phi_ov / 2.0, wires=va)
                        qml.RZ(phi=-phi_ov / 2.0, wires=oa)
                    qml.SingleExcitation(phi=theta_ov, wires=[oa, va])
                    if ph_idx is not None:
                        qml.RZ(phi=phi_ov / 2.0, wires=vb)
                        qml.RZ(phi=-phi_ov / 2.0, wires=ob)
                    qml.SingleExcitation(phi=theta_ov, wires=[ob, vb])
