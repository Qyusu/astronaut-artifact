from typing import List, Tuple, Dict, Optional, cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class FLR2_Compact_MESshared_Singles_EXJXlite_S2J(BaseVQEAnsatz):
    """FLR2-Compact-MESshared+Singles-EXJXlite-S2J

    Compact, number- and S_z-conserving ansatz with shared Jastrow (MES),
    two FLR2 (single-excitation neighbor) layers, and a lightweight echoed EX+Jastrow block.

    Defaults are chosen to provide high accuracy across small/medium active spaces while
    keeping parameters modest and hardware-friendly.

    Args:
        device: execution device wrapper
        hamiltonian: MolecularHamiltonian (use get_* accessors only)
        mapping_type: 'interleaved' (even=alpha, odd=beta) or 'block' (alpha first half)
        singles_window: max occupied→virtual spatial distance included in early singles
        flr2_window: neighbor range (by spin-chain index) for FLR2 layers
        ex_window: max occupied→virtual distance in EXJXlite singles
        use_shared_mes: if True, one shared MES gamma is used both early and late
        gating_mes: scalar multiplier for MES (angle gating; 0 disables)
        gating_singles: scalar multiplier for early singles
        gating_flr1: scalar multiplier for FLR2 layer 1
        gating_ex: scalar multiplier for EXJXlite block (both gamma and singles)
        gating_flr2: scalar multiplier for FLR2 layer 2
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        mapping_type: str = "interleaved",
        singles_window: int = 2,
        flr2_window: int = 2,
        ex_window: int = 1,
        use_shared_mes: bool = True,
        gating_mes: float = 1.0,
        gating_singles: float = 1.0,
        gating_flr1: float = 1.0,
        gating_ex: float = 1.0,
        gating_flr2: float = 1.0,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # Problem sizes from allowed API
        self.n_qubits: int = self.hamiltonian.get_n_qubits()
        self.n_electrons: int = self.hamiltonian.get_electrons()

        # Hyperparameters
        self.mapping_type: str = mapping_type if mapping_type in {"interleaved", "block"} else "interleaved"
        self.singles_window: int = max(0, int(singles_window))
        self.flr2_window: int = max(0, int(flr2_window))
        self.ex_window: int = max(0, int(ex_window))
        self.use_shared_mes: bool = bool(use_shared_mes)
        self.gating_mes: float = float(gating_mes)
        self.gating_singles: float = float(gating_singles)
        self.gating_flr1: float = float(gating_flr1)
        self.gating_ex: float = float(gating_ex)
        self.gating_flr2: float = float(gating_flr2)

        # Wire layout and spin partition
        self.wires: List[int] = list(range(self.n_qubits))
        self.alpha_wires, self.beta_wires = self._split_spin_wires()

        # Electron counts per spin (closed-/open-shell tolerated)
        n_alpha_target = self.n_electrons // 2
        n_beta_target = self.n_electrons - n_alpha_target
        self.alpha_occ = self.alpha_wires[: min(n_alpha_target, len(self.alpha_wires))]
        self.alpha_virt = self.alpha_wires[min(n_alpha_target, len(self.alpha_wires)) :]
        self.beta_occ = self.beta_wires[: min(n_beta_target, len(self.beta_wires))]
        self.beta_virt = self.beta_wires[min(n_beta_target, len(self.beta_wires)) :]

        # Precompile topology
        self.pairs_singles_early = self._build_occ_to_virt_pairs(window=self.singles_window)
        self.pairs_flr = self._build_spin_neighbor_pairs(range_k=self.flr2_window)
        self.pairs_ex = self._build_occ_to_virt_pairs(window=self.ex_window)

        # Parameter slicing
        idx = 0
        self.slices: Dict[str, Tuple[int, int]] = {}

        # MES gamma (shared early+late if enabled)
        self.slices["mes_gamma"] = (idx, 1)
        idx += 1

        # Early singles
        self.slices["singles_early"] = (idx, len(self.pairs_singles_early))
        idx += len(self.pairs_singles_early)

        # FLR2 layer 1
        self.slices["flr1"] = (idx, len(self.pairs_flr))
        idx += len(self.pairs_flr)

        # EXJXlite: echo J(g_ex) -> singles_ex -> J(-g_ex)
        self.slices["ex_gamma"] = (idx, 1)
        idx += 1
        self.slices["ex_singles"] = (idx, len(self.pairs_ex))
        idx += len(self.pairs_ex)

        # FLR2 layer 2
        self.slices["flr2"] = (idx, len(self.pairs_flr))
        idx += len(self.pairs_flr)

        # If not using shared MES, add a late MES gamma (kept compact by default)
        if not self.use_shared_mes:
            self.slices["mes_gamma_late"] = (idx, 1)
            idx += 1

        self.n_params = idx

    # ---------------- helper builders ----------------
    def _split_spin_wires(self) -> Tuple[List[int], List[int]]:
        if self.mapping_type == "interleaved":
            alpha = [w for w in self.wires if w % 2 == 0]
            beta = [w for w in self.wires if w % 2 == 1]
        else:  # block
            half = self.n_qubits // 2
            alpha = list(range(0, half))
            beta = list(range(half, self.n_qubits))
        return alpha, beta

    def _build_occ_to_virt_pairs(self, window: int) -> List[Tuple[int, int]]:
        if window <= 0:
            return []
        pairs: List[Tuple[int, int]] = []
        # alpha
        occ_a, virt_a = self.alpha_occ, self.alpha_virt
        for i_pos, wi in enumerate(occ_a):
            for a_idx, wa in enumerate(virt_a):
                a_pos = len(occ_a) + a_idx
                if 1 <= (a_pos - i_pos) <= window:
                    pairs.append((wi, wa))
        # beta
        occ_b, virt_b = self.beta_occ, self.beta_virt
        for i_pos, wi in enumerate(occ_b):
            for a_idx, wa in enumerate(virt_b):
                a_pos = len(occ_b) + a_idx
                if 1 <= (a_pos - i_pos) <= window:
                    pairs.append((wi, wa))
        return pairs

    def _build_spin_neighbor_pairs(self, range_k: int) -> List[Tuple[int, int]]:
        if range_k <= 0:
            return []
        pairs: List[Tuple[int, int]] = []
        def add_chain(chain: List[int]) -> None:
            for k in range(1, range_k + 1):
                for i in range(len(chain) - k):
                    pairs.append((chain[i], chain[i + k]))
        add_chain(self.alpha_wires)
        add_chain(self.beta_wires)
        return pairs

    # ---------------- primitives ----------------
    def _apply_hf_state(self) -> None:
        for w in self.alpha_occ:
            qml.PauliX(wires=w)
        for w in self.beta_occ:
            qml.PauliX(wires=w)

    def _apply_jastrow_chain(self, gamma: float) -> None:
        # Implements exp(-i gamma sum Z_i Z_{i+1}) along linear chain
        if self.n_qubits < 2:
            return
        for i in range(self.n_qubits - 1):
            qml.CNOT(wires=[i, i + 1])
            qml.RZ(phi=2.0 * gamma, wires=i + 1)
            qml.CNOT(wires=[i, i + 1])

    def _apply_singles(self, angles: qml.numpy.ndarray, pairs: List[Tuple[int, int]]) -> None:
        for k, (p, q) in enumerate(pairs):
            qml.SingleExcitation(phi=angles[k], wires=[p, q])

    # ---------------- circuit ----------------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the FLR2-Compact-MESshared+Singles-EXJXlite-S2J ansatz.

        Args:
            params (qml.numpy.ndarray): flat vector of length n_params.
        """
        # 0) HF reference
        self._apply_hf_state()

        # helper to slice
        def view(key: str) -> qml.numpy.ndarray:
            s, l = self.slices[key]
            return params[s : s + l]

        # 1) MES (early) using shared gamma
        mes_gamma = view("mes_gamma")[0]
        self._apply_jastrow_chain(gamma=self.gating_mes * mes_gamma)

        # 2) Early singles (occ→virt)
        if self.pairs_singles_early:
            angles = self.gating_singles * view("singles_early")
            self._apply_singles(angles=angles, pairs=self.pairs_singles_early)

        # 3) FLR2 layer 1 (spin-chain neighbors)
        if self.pairs_flr:
            angles = self.gating_flr1 * view("flr1")
            self._apply_singles(angles=angles, pairs=self.pairs_flr)

        # 4) EXJXlite (echoed EX with one Jastrow)
        ex_gamma = view("ex_gamma")[0]
        self._apply_jastrow_chain(gamma=self.gating_ex * ex_gamma)
        if self.pairs_ex:
            angles = self.gating_ex * view("ex_singles")
            self._apply_singles(angles=angles, pairs=self.pairs_ex)
        self._apply_jastrow_chain(gamma=-self.gating_ex * ex_gamma)

        # 5) FLR2 layer 2
        if self.pairs_flr:
            angles = self.gating_flr2 * view("flr2")
            self._apply_singles(angles=angles, pairs=self.pairs_flr)

        # 6) MES (late): shared or separate
        if self.use_shared_mes:
            self._apply_jastrow_chain(gamma=self.gating_mes * mes_gamma)
        else:
            mes_late = view("mes_gamma_late")[0]
            self._apply_jastrow_chain(gamma=self.gating_mes * mes_late)
