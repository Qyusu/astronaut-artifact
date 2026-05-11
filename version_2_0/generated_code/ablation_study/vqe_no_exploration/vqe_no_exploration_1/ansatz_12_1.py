from typing import List, Tuple, Dict, Optional, cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class LR_MES_Singles_EXJXdb_S2J(BaseVQEAnsatz):
    """LR-MES+Singles-EXJXdb-S2J (final): Empirically-grounded, spin-preserving, hardware-realistic ansatz.

    Key properties
    - Number- and S_z-conserving building blocks (Singles, Geminals, ZZ Jastrow).
    - Echoed EX-Jastrow (two-bin) layer and optional fermionic Fourier-like mixing.
    - Works for arbitrary number of qubits and electrons provided by the Hamiltonian.

    Hyperparameters (with safe defaults)
    - mapping_type: 'interleaved' (alpha at even wires, beta at odd) or 'block' (alpha first half).
    - singles_window: limit of occupied→virtual distance (by spatial index) for singles pairs.
    - flr2_window: window for the SA-FLR2 single-excitation layers (order-2 by default).
    - ff_depth: brickwork depth for fermionic Fourier-like mixing per spin chain.
    - pair_loc_range: range for final pair-localization (pruned) singles (default nearest neighbors).
    - share_spin_params: use symmetric topology for alpha/beta (parameters are independent but patterns match).

    Note
    - Initialization of trainable parameters (params array) is done by the optimizer; this class only
      defines topology and counts. Fixed initial state preparation (HF) and structural gates are included.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        mapping_type: str = "interleaved",
        singles_window: int = 1,
        flr2_window: int = 2,
        ff_depth: int = 2,
        pair_loc_range: int = 1,
        share_spin_params: bool = True,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # Problem sizes from allowed API only
        self.n_qubits: int = self.hamiltonian.get_n_qubits()
        self.n_electrons: int = self.hamiltonian.get_electrons()

        # Hyperparameters (validated softly)
        self.mapping_type: str = mapping_type if mapping_type in {"interleaved", "block"} else "interleaved"
        self.singles_window: int = max(0, int(singles_window))
        self.flr2_window: int = max(0, int(flr2_window))
        self.ff_depth: int = max(0, int(ff_depth))
        self.pair_loc_range: int = max(0, int(pair_loc_range))
        self.share_spin_params: bool = bool(share_spin_params)

        # Spin counts (closed-shell heuristic by default)
        self.n_alpha: int = self.n_electrons // 2
        self.n_beta: int = self.n_electrons - self.n_alpha

        # Build spin wire partitions and spatial indices
        self.wires: List[int] = list(range(self.n_qubits))
        self.alpha_wires, self.beta_wires = self._split_spin_wires()
        self.alpha_pos: Dict[int, int] = {w: i for i, w in enumerate(self.alpha_wires)}
        self.beta_pos: Dict[int, int] = {w: i for i, w in enumerate(self.beta_wires)}

        # Occupied/virtual partitions per spin (by spatial order)
        self.alpha_occ = self.alpha_wires[: min(self.n_alpha, len(self.alpha_wires))]
        self.alpha_virt = self.alpha_wires[min(self.n_alpha, len(self.alpha_wires)) :]
        self.beta_occ = self.beta_wires[: min(self.n_beta, len(self.beta_wires))]
        self.beta_virt = self.beta_wires[min(self.n_beta, len(self.beta_wires)) :]

        # Precompute topology: pairs/quartets per block
        self.pairs_singles_early = self._build_singles_pairs(window=self.singles_window)
        self.pairs_flr1 = self._build_singles_pairs(window=self.flr2_window)
        self.ex_bins = self._build_ex_bins(window=self.flr2_window)  # two bins for echoed EXJXdb
        self.gem_quartets = self._build_geminal_quartets(window=self.flr2_window)
        self.ff_in_layers = self._build_ff_layers(depth=self.ff_depth)
        self.ff_out_layers = self._build_ff_layers(depth=self.ff_depth)  # structure mirrors fin
        self.pairs_ploc = self._build_pair_loc_pairs(range_k=self.pair_loc_range)

        # Parameter accounting and slices
        idx = 0
        self.slices: Dict[str, Tuple[int, int]] = {}

        # U_orb: per-wire Z phase (number-conserving)
        self.slices["orb_phases"] = (idx, self.n_qubits)
        idx += self.n_qubits

        # XJX early (global ZZ Jastrow parameter)
        self.slices["xjx_early_gamma"] = (idx, 1)
        idx += 1

        # Singles (early)
        self.slices["singles_early"] = (idx, len(self.pairs_singles_early))
        idx += len(self.pairs_singles_early)

        # MES (global Jastrow parameter)
        self.slices["mes_lambda"] = (idx, 1)
        idx += 1

        # F_in (fermionic Fourier-like, trainable angles)
        n_ff_in = sum(len(layer) for layer in self.ff_in_layers)
        self.slices["ff_in"] = (idx, n_ff_in)
        idx += n_ff_in

        # SA-FLR2^(1)
        self.slices["flr1"] = (idx, len(self.pairs_flr1))
        idx += len(self.pairs_flr1)

        # EXJXdb (echoed EX with two-bin Jastrow): gammas (2) + singles per pair (all bins)
        n_ex_pairs = len(self.ex_bins[0]) + len(self.ex_bins[1])
        self.slices["exjxdb_gammas"] = (idx, 2)
        idx += 2
        self.slices["exjxdb_singles"] = (idx, n_ex_pairs)
        idx += n_ex_pairs

        # Geminal G1
        self.slices["gem1"] = (idx, len(self.gem_quartets))
        idx += len(self.gem_quartets)

        # F_out (will be applied with adjoint)
        n_ff_out = sum(len(layer) for layer in self.ff_out_layers)
        self.slices["ff_out"] = (idx, n_ff_out)
        idx += n_ff_out

        # SA-FLR2^(2)
        self.slices["flr2"] = (idx, len(self.pairs_flr1))
        idx += len(self.pairs_flr1)

        # Geminal G2
        self.slices["gem2"] = (idx, len(self.gem_quartets))
        idx += len(self.gem_quartets)

        # XJX late (global Jastrow parameter)
        self.slices["xjx_late_gamma"] = (idx, 1)
        idx += 1

        # Pair localization (pruned)
        self.slices["pair_loc"] = (idx, len(self.pairs_ploc))
        idx += len(self.pairs_ploc)

        self.n_params = idx

    # ------------------------------ helper builders ------------------------------
    def _split_spin_wires(self) -> Tuple[List[int], List[int]]:
        if self.mapping_type == "interleaved":
            alpha = [w for w in self.wires if w % 2 == 0]
            beta = [w for w in self.wires if w % 2 == 1]
        else:  # block
            half = self.n_qubits // 2
            alpha = list(range(0, half))
            beta = list(range(half, self.n_qubits))
        return alpha, beta

    def _build_singles_pairs(self, window: int) -> List[Tuple[int, int]]:
        pairs: List[Tuple[int, int]] = []
        if window <= 0:
            return pairs
        # alpha channel
        a_occ = self.alpha_occ
        a_virt = self.alpha_virt
        for i_pos, wi in enumerate(a_occ):
            for a_idx, wa in enumerate(a_virt):
                a_pos = len(a_occ) + a_idx
                delta = a_pos - i_pos
                if 1 <= delta <= window:
                    pairs.append((wi, wa))
        # beta channel
        b_occ = self.beta_occ
        b_virt = self.beta_virt
        for i_pos, wi in enumerate(b_occ):
            for a_idx, wa in enumerate(b_virt):
                a_pos = len(b_occ) + a_idx
                delta = a_pos - i_pos
                if 1 <= delta <= window:
                    pairs.append((wi, wa))
        return pairs

    def _build_ex_bins(self, window: int) -> Tuple[List[Tuple[int, int]], List[Tuple[int, int]]]:
        bin0: List[Tuple[int, int]] = []
        bin1: List[Tuple[int, int]] = []
        if window <= 0:
            return bin0, bin1
        # alpha channel bins by parity of distance
        a_occ, a_virt = self.alpha_occ, self.alpha_virt
        for i_pos, wi in enumerate(a_occ):
            for a_idx, wa in enumerate(a_virt):
                a_pos = len(a_occ) + a_idx
                delta = a_pos - i_pos
                if 1 <= delta <= window:
                    (bin0 if (delta % 2 == 0) else bin1).append((wi, wa))
        # beta channel
        b_occ, b_virt = self.beta_occ, self.beta_virt
        for i_pos, wi in enumerate(b_occ):
            for a_idx, wa in enumerate(b_virt):
                a_pos = len(b_occ) + a_idx
                delta = a_pos - i_pos
                if 1 <= delta <= window:
                    (bin0 if (delta % 2 == 0) else bin1).append((wi, wa))
        return bin0, bin1

    def _build_geminal_quartets(self, window: int) -> List[Tuple[int, int, int, int]]:
        quartets: List[Tuple[int, int, int, int]] = []
        if window <= 0:
            return quartets
        n_occ_pair = min(len(self.alpha_occ), len(self.beta_occ))
        # alpha/beta arrays must be aligned by spatial index
        for i_pos in range(n_occ_pair):
            ai = self.alpha_wires[i_pos]
            bi = self.beta_wires[i_pos]
            for a_pos in range(n_occ_pair, min(len(self.alpha_wires), len(self.beta_wires))):
                delta = a_pos - i_pos
                if 1 <= delta <= window:
                    aa = self.alpha_wires[a_pos]
                    ba = self.beta_wires[a_pos]
                    quartets.append((ai, bi, aa, ba))
        return quartets

    def _build_ff_layers(self, depth: int) -> List[List[Tuple[int, int]]]:
        layers: List[List[Tuple[int, int]]] = []
        if depth <= 0:
            return layers
        def brick_pairs(chain: List[int], start: int) -> List[Tuple[int, int]]:
            return [(chain[j], chain[j + 1]) for j in range(start, len(chain) - 1, 2)]
        for d in range(depth):
            # alternate parity per layer for each spin chain
            layer_pairs: List[Tuple[int, int]] = []
            layer_pairs += brick_pairs(self.alpha_wires, start=d % 2)
            layer_pairs += brick_pairs(self.beta_wires, start=d % 2)
            if layer_pairs:
                layers.append(layer_pairs)
        return layers

    def _build_pair_loc_pairs(self, range_k: int) -> List[Tuple[int, int]]:
        pairs: List[Tuple[int, int]] = []
        if range_k <= 0:
            return pairs
        def add_chain(chain: List[int]) -> None:
            for k in range(1, range_k + 1):
                for i in range(len(chain) - k):
                    pairs.append((chain[i], chain[i + k]))
        add_chain(self.alpha_wires)
        add_chain(self.beta_wires)
        return pairs

    # ------------------------------ gate primitives ------------------------------
    def _apply_hf_state(self) -> None:
        # Prepare HF reference by filling lowest spin orbitals
        for w in self.alpha_wires[: self.n_alpha]:
            qml.PauliX(wires=w)
        for w in self.beta_wires[: self.n_beta]:
            qml.PauliX(wires=w)

    def _apply_orbital_phases(self, phases: qml.numpy.ndarray) -> None:
        # Number-conserving per-orbital phases (RZ)
        for w in self.wires:
            qml.RZ(phi=phases[w], wires=w)

    def _apply_jastrow_chain(self, gamma: qml.numpy.ndarray) -> None:
        # exp(-i gamma sum Z_i Z_{i+1}) along linear chain
        g = gamma
        for i in range(self.n_qubits - 1):
            qml.CNOT(wires=[i, i + 1])
            qml.RZ(phi=2.0 * g, wires=i + 1)
            qml.CNOT(wires=[i, i + 1])

    def _apply_singles_block(self, angles: qml.numpy.ndarray, pairs: List[Tuple[int, int]]) -> None:
        for k, (i, a) in enumerate(pairs):
            qml.SingleExcitation(phi=angles[k], wires=[i, a])

    def _apply_geminal_block(self, angles: qml.numpy.ndarray, quartets: List[Tuple[int, int, int, int]]) -> None:
        for k, (ai, bi, aa, ba) in enumerate(quartets):
            qml.FermionicDoubleExcitation(weight=angles[k], wires1=[bi, ai], wires2=[ba, aa])

    def _apply_ff(self, angles: qml.numpy.ndarray, layers: List[List[Tuple[int, int]]]) -> None:
        idx = 0
        for layer_pairs in layers:
            for (p, q) in layer_pairs:
                qml.SingleExcitation(phi=angles[idx], wires=[p, q])
                idx += 1

    # ------------------------------ circuit ------------------------------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the LR-MES+Singles-EXJXdb-S2J ansatz.

        Args:
            params (qml.numpy.ndarray): 1D vector with length n_params (see self.slices).
        """
        # 0) Hartree-Fock reference
        self._apply_hf_state()

        # Extract parameter views
        def view(key: str) -> qml.numpy.ndarray:
            s, l = self.slices[key]
            return params[s : s + l]

        # 1) U_orb (per-wire Z phases)
        self._apply_orbital_phases(phases=view("orb_phases"))

        # 2) XJX early (global ZZ)
        self._apply_jastrow_chain(gamma=view("xjx_early_gamma")[0])

        # 3) Singles (early)
        if self.pairs_singles_early:
            self._apply_singles_block(angles=view("singles_early"), pairs=self.pairs_singles_early)

        # 4) MES (global ZZ)
        self._apply_jastrow_chain(gamma=view("mes_lambda")[0])

        # 5) F_in (fermionic Fourier-like mixing)
        if self.ff_in_layers:
            self._apply_ff(angles=view("ff_in"), layers=self.ff_in_layers)

        # 6) SA-FLR2^(1)
        if self.pairs_flr1:
            self._apply_singles_block(angles=view("flr1"), pairs=self.pairs_flr1)

        # 7) EXJXdb (echoed EX with two-bin Jastrow)
        ex_gammas = view("exjxdb_gammas")  # [gamma_bin0, gamma_bin1]
        ex_thetas = view("exjxdb_singles")
        # apply per bin: J(gamma_b) -> EX singles on bin b -> J(-gamma_b)
        idx = 0
        for b in (0, 1):
            gamma_b = ex_gammas[b]
            # Jastrow pre
            self._apply_jastrow_chain(gamma=gamma_b)
            # Singles of this bin
            bin_pairs = self.ex_bins[b]
            if bin_pairs:
                thetas_b = ex_thetas[idx : idx + len(bin_pairs)]
                self._apply_singles_block(angles=thetas_b, pairs=bin_pairs)
                idx += len(bin_pairs)
            # Jastrow echo (negative)
            self._apply_jastrow_chain(gamma=-gamma_b)

        # 8) Geminal G1
        if self.gem_quartets:
            self._apply_geminal_block(angles=view("gem1"), quartets=self.gem_quartets)

        # 9) F_out^dagger
        if self.ff_out_layers:
            angles_out = view("ff_out")
            qml.adjoint(lambda: self._apply_ff(angles=angles_out, layers=self.ff_out_layers))()

        # 10) SA-FLR2^(2)
        if self.pairs_flr1:
            self._apply_singles_block(angles=view("flr2"), pairs=self.pairs_flr1)

        # 11) Geminal G2
        if self.gem_quartets:
            self._apply_geminal_block(angles=view("gem2"), quartets=self.gem_quartets)

        # 12) XJX late
        self._apply_jastrow_chain(gamma=view("xjx_late_gamma")[0])

        # 13) Pair localization (pruned)
        if self.pairs_ploc:
            self._apply_singles_block(angles=view("pair_loc"), pairs=self.pairs_ploc)
