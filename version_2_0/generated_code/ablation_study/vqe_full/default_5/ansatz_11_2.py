from typing import Dict, List, Sequence, Tuple, cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.

import numpy as np


class FSNScheduledONBSU2(BaseVQEAnsatz):
    """FSN-Scheduled ONB–SU2 with Parity-Split Exchange Eigenmodes, Dual XY Scaffolds,
    Independent DAH Echo, OO/VV Pre-Rotations, Two FSN-XY Passes, and Parity-Split Pair Transport.

    Number-conserving, Sz-preserving layered ansatz designed to scale across qubit counts.

    Defaults are chosen to provide high accuracy for small/medium active spaces while keeping
    parameter counts and depth moderate. The circuit adapts automatically to the number of
    qubits based on the provided MolecularHamiltonian.

    Args:
        device: quantum device
        hamiltonian: MolecularHamiltonian
        n_layers: number of repeated layers
        bin_size: spatial-orbital bin size for parity split and ancilla-mediated exchange
        r_xy: number of selected SingleExcitation pairs (ONB-XY) per XY pass
        r_ex: number of exchange eigenmodes per parity subset per bin
        oo_vv_k: number of neighbor Givens (OrbitalRotation) pairs per bin for OO and VV
        include_scaffolds: include XY scaffolds (bin-wise)
        selection_seed: deterministic seed for excitation selection tie-breaks
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        n_layers: int = 2,
        bin_size: int = 4,
        r_xy: int = 8,
        r_ex: int = 2,
        oo_vv_k: int = 2,
        include_scaffolds: bool = True,
        selection_seed: int | None = 7,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # System sizes (only via allowed getters)
        self.n_qubits: int = int(self.hamiltonian.get_n_qubits())
        try:
            nelec = int(self.hamiltonian.get_active_electrons())
        except Exception:
            nelec = int(self.hamiltonian.get_electrons())
        self.n_electrons: int = max(0, min(nelec, self.n_qubits))

        # Spin-orbital structure (alpha-first convention assumed after mapping)
        self.n_spin_orbitals: int = self.n_qubits
        self.n_spatial_orbitals: int = self.n_spin_orbitals // 2
        self.alpha_size: int = self.n_spatial_orbitals
        self.beta_size: int = self.n_spin_orbitals - self.alpha_size
        self.alpha_wires: List[int] = list(range(self.alpha_size))
        self.beta_wires: List[int] = list(range(self.alpha_size, self.alpha_size + self.beta_size))

        # HF reference state |HF>
        self.hf_state: np.ndarray = np.zeros(self.n_qubits, dtype=int)
        self.hf_state[: self.n_electrons] = 1

        # Hyperparameters
        self.n_layers: int = max(1, int(n_layers))
        self.bin_size: int = max(2, int(bin_size))
        self.r_xy_target: int = max(0, int(r_xy))
        self.r_ex_target: int = max(0, int(r_ex))
        self.oo_vv_k: int = max(0, int(oo_vv_k))
        self.include_scaffolds: bool = bool(include_scaffolds)

        # Binning over spatial orbitals
        S = self.n_spatial_orbitals
        self.bin_ranges: List[range] = []
        b = self.bin_size
        for start in range(0, S, b):
            self.bin_ranges.append(range(start, min(start + b, S)))
        self.n_bins: int = len(self.bin_ranges)

        # Occupied/virtual spatial ranges (closed-shell heuristic)
        n_occ_spatial = min(S, self.n_electrons // 2)
        occ_spatial = list(range(n_occ_spatial))
        virt_spatial = list(range(n_occ_spatial, S))

        # OO/VV pre-rotations: neighbor pairs per bin (OrbitalRotation acts on 4 wires)
        self.oo_pairs: List[Tuple[int, int, int, int]] = []
        self.vv_pairs: List[Tuple[int, int, int, int]] = []
        if self.oo_vv_k > 0 and S >= 2:
            for br in self.bin_ranges:
                # OO neighbors within bin intersection
                oo_in_bin = [s for s in br if s in occ_spatial]
                vv_in_bin = [s for s in br if s in virt_spatial]
                # pick neighbor pairs
                oo_pairs_bin: List[Tuple[int, int]] = [(oo_in_bin[i], oo_in_bin[i + 1]) for i in range(max(0, len(oo_in_bin) - 1))]
                vv_pairs_bin: List[Tuple[int, int]] = [(vv_in_bin[i], vv_in_bin[i + 1]) for i in range(max(0, len(vv_in_bin) - 1))]
                # truncate to k pairs
                oo_pairs_bin = oo_pairs_bin[: self.oo_vv_k]
                vv_pairs_bin = vv_pairs_bin[: self.oo_vv_k]
                for (s1, s2) in oo_pairs_bin:
                    self.oo_pairs.append((s1, s2, s1 + S, s2 + S))
                for (s1, s2) in vv_pairs_bin:
                    self.vv_pairs.append((s1, s2, s1 + S, s2 + S))

        # Scaffold pairs (occupied->virtual in same bin) for XY scaffolds
        self.scaffold_pairs_per_bin: List[List[Tuple[int, int]]] = []
        self.active_bins_scaffold: List[int] = []
        for bi, br in enumerate(self.bin_ranges):
            pairs_bin: List[Tuple[int, int]] = []
            occ_in_bin = [s for s in br if s in occ_spatial]
            virt_in_bin = [s for s in br if s in virt_spatial]
            # nearest occupied-virtual pairs (same spin sectors, alpha & beta separately)
            for s in occ_in_bin:
                if len(virt_in_bin) == 0:
                    continue
                a = virt_in_bin[0]
                # alpha
                pairs_bin.append((s, a))
                # beta (map to spin-orbital indices)
                pairs_bin.append((s + S, a + S))
            self.scaffold_pairs_per_bin.append(pairs_bin)
            if len(pairs_bin) > 0:
                self.active_bins_scaffold.append(bi)

        # Select Singles and Doubles using PennyLane utilities when possible
        singles_all: List[Sequence[int]] = []
        doubles_all: List[Sequence[int]] = []
        try:
            from pennylane.qchem import excitations as pl_excitations  # type: ignore
            singles_all, doubles_all = pl_excitations(self.n_electrons, self.n_spin_orbitals)
        except Exception:
            # Fallback: spin-conserving singles/doubles under alpha-first layout
            occ = list(range(self.n_electrons))
            virt = list(range(self.n_electrons, self.n_spin_orbitals))
            for i in occ:
                for a in virt:
                    if (i < S and a < S) or (i >= S and a >= S):
                        singles_all.append([i, a])
            for i in occ:
                for j in occ:
                    if j <= i:
                        continue
                    for a in virt:
                        for b in virt:
                            if b <= a:
                                continue
                            spin_ok = ((i < S) == (a < S)) and ((j < S) == (b < S))
                            if spin_ok:
                                doubles_all.append([i, j, a, b])

        # ONB-XY compiled selection: prefer small index distance
        rng = np.random.default_rng(selection_seed)

        def _skey(ex: Sequence[int]) -> tuple:
            i, a = int(ex[0]), int(ex[1])
            return (abs(a - i), i % 2, a % 2, rng.random())

        singles_sorted = sorted(singles_all, key=_skey)
        self.r_xy_eff: int = int(min(self.r_xy_target, len(singles_sorted)))
        self.singles_sel: List[Tuple[int, int]] = [(int(x[0]), int(x[1])) for x in singles_sorted[: self.r_xy_eff]]

        # Parity-split exchange eigenmodes per bin
        # Build parity subsets over spatial orbitals in each bin: even/odd spatial indices
        self.ex_parities: List[Tuple[int, str, List[int], int]] = []
        # entries: (bin_index, parity_label, control_alpha_wires, ancilla_alpha_wire)
        for bi, br in enumerate(self.bin_ranges):
            for parity_label in ("even", "odd"):
                spatial_subset = [s for s in br if (s % 2 == 0) == (parity_label == "even")]
                if len(spatial_subset) < 2:
                    continue
                # choose ancilla as last spatial index's alpha wire
                s_anc = spatial_subset[-1]
                anc_wire = s_anc  # alpha sector
                controls = [s for s in spatial_subset if s != s_anc]
                if len(controls) == 0:
                    continue
                control_alpha_wires = controls
                self.ex_parities.append((bi, parity_label, control_alpha_wires, anc_wire))
        # effective eigenmodes per parity
        self.r_ex_eff_per_parity: int = max(0, self.r_ex_target)

        # Pair transport (AGP-like): adjacent spatial pairs within each parity subset
        self.pair_transport_per_parity: Dict[Tuple[int, str], List[Tuple[int, int, int, int]]] = {}
        for bi, br in enumerate(self.bin_ranges):
            for parity_label in ("even", "odd"):
                spatial_subset = [s for s in br if (s % 2 == 0) == (parity_label == "even")]
                spatial_subset = sorted(spatial_subset)
                if len(spatial_subset) < 2:
                    continue
                pairs: List[Tuple[int, int, int, int]] = []
                for k in range(len(spatial_subset) - 1):
                    p = spatial_subset[k]
                    q = spatial_subset[k + 1]
                    # DoubleExcitation over (alpha_p, beta_p) -> (alpha_q, beta_q)
                    pairs.append((p, p + S, q, q + S))
                if len(pairs) > 0:
                    self.pair_transport_per_parity[(bi, parity_label)] = pairs

        # On-site and diagonal Jastrow pairs per spatial orbital
        self.onsite_pairs: List[Tuple[int, int]] = []  # (alpha, beta)
        for s in range(S):
            a = s
            b = s + S
            if a < self.n_qubits and b < self.n_qubits:
                self.onsite_pairs.append((a, b))

        # Parameter accounting per layer
        p_oo = len(self.oo_pairs)
        p_vv = len(self.vv_pairs)
        p_xy1 = len(self.singles_sel)
        p_zeta = self.n_bins  # DAH echo per bin
        p_scaf1 = len(self.active_bins_scaffold) if self.include_scaffolds else 0
        p_diag = len(self.onsite_pairs)  # IsingZZ per spatial orbital
        p_onsite = len(self.onsite_pairs)  # on-site RZ per spatial orbital (applied equally to alpha/beta)
        p_ex = len(self.ex_parities) * self.r_ex_eff_per_parity
        p_pair = len(self.pair_transport_per_parity)
        p_xy2 = len(self.singles_sel)
        p_scaf2 = len(self.active_bins_scaffold) if self.include_scaffolds else 0

        self.params_per_layer: int = (
            p_oo + p_vv + p_xy1 + p_zeta + p_scaf1 + p_diag + p_onsite + p_ex + p_pair + p_xy2 + p_scaf2
        )
        self.n_params: int = self.n_layers * self.params_per_layer

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the FSN-ONB-SU2 ansatz circuit.

        Args:
            params (qml.numpy.ndarray): parameters to be optimized, shape (n_params,)
        """
        n = self.n_qubits
        if n == 0:
            return

        # Prepare HF state
        qml.BasisState(state=self.hf_state, wires=range(n))

        S = self.n_spatial_orbitals
        idx = 0

        def _compute_eigenmode_uniform(controls_alpha: List[int], anc: int) -> None:
            # Encode sum_i u S_i^z as phases on ancilla (uniform weights)
            Lc = len(controls_alpha)
            if Lc == 0:
                return
            u = 1.0 / np.sqrt(float(Lc))
            for i in controls_alpha:
                qml.CNOT(wires=[i, anc])
                qml.RZ(phi=2.0 * u, wires=anc)
                qml.CNOT(wires=[i, anc])

        for _ in range(self.n_layers):
            # OO/VV pre-rotations (Givens via OrbitalRotation)
            for (w0, w1, w2, w3) in self.oo_pairs:
                qml.OrbitalRotation(phi=params[idx], wires=[w0, w1, w2, w3])
                idx += 1
            for (w0, w1, w2, w3) in self.vv_pairs:
                qml.OrbitalRotation(phi=params[idx], wires=[w0, w1, w2, w3])
                idx += 1

            # FSN-XY pass 1 with DAH echo per bin
            # Precompute zeta per bin
            zeta_per_bin: List[float] = []
            for _b in range(self.n_bins):
                zeta_per_bin.append(params[idx])
                idx += 1
            # Apply selected Singles with per-bin DAH echo
            for (i, a) in self.singles_sel:
                # determine bin index by spatial index of the lower wire (map spin-orbital to spatial)
                sp_i = i if i < S else (i - S)
                sp_a = a if a < S else (a - S)
                # prefer shared bin if both in same, else use bin of sp_i
                bi_i = min(sp_i // self.bin_size, self.n_bins - 1)
                bi_a = min(sp_a // self.bin_size, self.n_bins - 1)
                bi = bi_i if bi_i == bi_a else bi_i
                zeta = zeta_per_bin[bi]
                # DAH echo around XY (SingleExcitation)
                qml.RZ(phi=0.5 * zeta, wires=i)
                qml.RZ(phi=0.5 * zeta, wires=a)
                qml.SingleExcitation(phi=params[idx], wires=[i, a])
                idx += 1
                qml.RZ(phi=0.5 * zeta, wires=i)
                qml.RZ(phi=0.5 * zeta, wires=a)

            # Scaffold #1 (one parameter per active bin)
            if self.include_scaffolds:
                for bi in self.active_bins_scaffold:
                    theta = params[idx]
                    idx += 1
                    for (p, q) in self.scaffold_pairs_per_bin[bi]:
                        qml.SingleExcitation(phi=theta, wires=[p, q])

            # Diagonal Jastrow (IsingZZ) and On-site phases (RZ equally on alpha/beta)
            for (wa, wb) in self.onsite_pairs:
                qml.IsingZZ(phi=params[idx], wires=[wa, wb])
                idx += 1
            for (wa, wb) in self.onsite_pairs:
                # same eta applied to both alpha/beta on a given spatial orbital
                eta = params[idx]
                idx += 1
                qml.RZ(phi=eta, wires=wa)
                qml.RZ(phi=eta, wires=wb)

            # Exchange eigenmodes (ancilla-mediated, parity-split, uniform u)
            for (bi, parity_label, controls_alpha, anc) in self.ex_parities:
                for _m in range(self.r_ex_eff_per_parity):
                    # compute
                    _compute_eigenmode_uniform(controls_alpha, anc)
                    # single-parameter ancilla rotation (parameter-shift friendly)
                    qml.RZ(phi=params[idx], wires=anc)
                    idx += 1
                    # uncompute
                    qml.adjoint(_compute_eigenmode_uniform)(controls_alpha, anc)

            # Pair transport (one parameter per (bin, parity))
            for key, pairs in self.pair_transport_per_parity.items():
                kappa = params[idx]
                idx += 1
                for (i_a, i_b, a_a, a_b) in pairs:
                    qml.DoubleExcitation(phi=kappa, wires=[i_a, i_b, a_a, a_b])

            # FSN-XY pass 2 (no echo) and Scaffold #2
            for (i, a) in self.singles_sel:
                qml.SingleExcitation(phi=params[idx], wires=[i, a])
                idx += 1

            if self.include_scaffolds:
                for bi in self.active_bins_scaffold:
                    theta = params[idx]
                    idx += 1
                    for (p, q) in self.scaffold_pairs_per_bin[bi]:
                        qml.SingleExcitation(phi=theta, wires=[p, q])

        return
