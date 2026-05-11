from typing import cast, Dict, List, Tuple

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class SA_FLR2_DF_EXJXp_V3(BaseVQEAnsatz):
    """SA-FLR2-DF-EXJX+ v3 ansatz: Dual-frame low-rank exchange channels with echo ZZ,
    geminal mixing, and local inter-spin ZZ. Independent of n_qubits.

    Circuit structure (high-level):
      |HF> -> U_orb -> U_F,in -> Stage-1 low-rank exchange + echoes -> U_F,out^† ->
               Stage-2 low-rank exchange + echoes -> local ZZ (inter-spin) -> geminals -> U_CS

    Args:
        device (BaseDevice): backend device wrapper
        hamiltonian (MolecularHamiltonian): molecular Hamiltonian wrapper
        dual_frame_layers (int, optional): number of brickwork SingleExcitation layers per spin partition (in and out). Defaults to 2.
        share_dual_frames (bool, optional): if True, U_F,out uses adjoint of U_F,in params. Defaults to True.
        rank1 (int | None, optional): rank (number of channels) for stage-1 low-rank exchange. Adaptive if None. Defaults to None.
        rank2 (int | None, optional): rank (number of channels) for stage-2 low-rank exchange. Adaptive if None. Defaults to None.
        echo1_layers (int | None, optional): number of echo channels in stage-1; defaults to rank1 if None. Defaults to None.
        echo2_layers (int | None, optional): number of echo channels in stage-2; defaults to rank2 if None. Defaults to None.
        alpha1 (float, optional): gating scale for stage-1 exchange. Defaults to 0.9.
        alpha2 (float, optional): gating scale for stage-2 exchange. Defaults to 0.7.
        alpha_echo1 (float, optional): gating scale for stage-1 echo blocks. Defaults to 0.8.
        alpha_echo2 (float, optional): gating scale for stage-2 echo blocks. Defaults to 0.6.
        alpha_pair_loc (float, optional): gating for local inter-spin ZZ. Defaults to 0.6.
        alpha_pair_mix (float, optional): gating for geminal mixing. Defaults to 0.7.
        spin_map (str, optional): 'interleaved' or 'block' spin partition assumption. Defaults to 'interleaved'.
        init_hf (bool, optional): prepare Hartree-Fock bitstring using active electrons. Defaults to True.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        dual_frame_layers: int = 2,
        share_dual_frames: bool = True,
        rank1: int | None = None,
        rank2: int | None = None,
        echo1_layers: int | None = None,
        echo2_layers: int | None = None,
        alpha1: float = 0.9,
        alpha2: float = 0.7,
        alpha_echo1: float = 0.8,
        alpha_echo2: float = 0.6,
        alpha_pair_loc: float = 0.6,
        alpha_pair_mix: float = 0.7,
        spin_map: str = "interleaved",
        init_hf: bool = True,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)
        self.n_qubits = self.hamiltonian.get_n_qubits()

        # Hyperparameters
        self.dual_frame_layers = int(max(0, dual_frame_layers))
        self.share_dual_frames = bool(share_dual_frames)
        self.alpha1 = float(alpha1)
        self.alpha2 = float(alpha2)
        self.alpha_echo1 = float(alpha_echo1)
        self.alpha_echo2 = float(alpha_echo2)
        self.alpha_pair_loc = float(alpha_pair_loc)
        self.alpha_pair_mix = float(alpha_pair_mix)
        self.spin_map = spin_map if spin_map in {"interleaved", "block"} else "interleaved"
        self.init_hf = bool(init_hf)

        # Spin partitioning
        self.alpha_indices, self.beta_indices = self._build_spin_partitions(self.n_qubits, self.spin_map)
        self.m_alpha = len(self.alpha_indices)
        self.m_beta = len(self.beta_indices)
        self.m = min(self.m_alpha, self.m_beta)

        # Adaptive channel ranks
        if rank1 is None:
            self.rank1 = max(0, min(3, self.m - 1))
        else:
            self.rank1 = max(0, min(int(rank1), max(0, self.m - 1)))
        if rank2 is None:
            self.rank2 = max(0, min(2, self.m - 1))
        else:
            self.rank2 = max(0, min(int(rank2), max(0, self.m - 1)))

        # Echo channels default equal to ranks when unspecified
        self.echo1_layers = self.rank1 if echo1_layers is None else int(max(0, echo1_layers))
        self.echo2_layers = self.rank2 if echo2_layers is None else int(max(0, echo2_layers))

        # Parameter bookkeeping
        self.param_slices: Dict[str, slice] = {}
        offset = 0

        # U_orb(Φ): per-qubit RY,RZ
        orb_params = 2 * self.n_qubits
        self.param_slices["orbital"] = slice(offset, offset + orb_params)
        offset += orb_params

        # U_F,in(Θ_F,in): brickwork mixing within each spin partition
        fin_params = self._count_df_params(self.dual_frame_layers)
        self.param_slices["df_in"] = slice(offset, offset + fin_params)
        offset += fin_params

        # Stage-1 low-rank exchange channels: one parameter per rank
        stg1_params = self.rank1
        self.param_slices["stage1_exch"] = slice(offset, offset + stg1_params)
        offset += stg1_params

        # Stage-1 echo: per rank, two params (theta_g, gamma_g)
        echo1_params = 2 * self.echo1_layers
        self.param_slices["echo1"] = slice(offset, offset + echo1_params)
        offset += echo1_params

        # U_F,out^†(Θ_F,out)
        if self.share_dual_frames:
            self.param_slices["df_out"] = slice(offset, offset)
        else:
            fout_params = fin_params
            self.param_slices["df_out"] = slice(offset, offset + fout_params)
            offset += fout_params

        # Stage-2 low-rank exchange channels
        stg2_params = self.rank2
        self.param_slices["stage2_exch"] = slice(offset, offset + stg2_params)
        offset += stg2_params

        # Stage-2 echo: per rank, two params
        echo2_params = 2 * self.echo2_layers
        self.param_slices["echo2"] = slice(offset, offset + echo2_params)
        offset += echo2_params

        # Local inter-spin ZZ per spatial pair
        pair_loc_params = self.m
        self.param_slices["pair_loc"] = slice(offset, offset + pair_loc_params)
        offset += pair_loc_params

        # Geminal neighbor (double excitation) per adjacent spatial pair
        gem_params = max(0, self.m - 1)
        self.param_slices["geminal"] = slice(offset, offset + gem_params)
        offset += gem_params

        # Global charge-like scaling U_CS(η)
        cs_params = 1
        self.param_slices["cs"] = slice(offset, offset + cs_params)
        offset += cs_params

        self.n_params = offset

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the SA-FLR2-DF-EXJX+ v3 ansatz circuit.

        Args:
            params (qml.numpy.ndarray): parameters to be optimized. Shape is (n_params,).
        """
        n = self.n_qubits
        if n == 0:
            return

        # Prepare HF reference
        if self.init_hf:
            n_e = self._safe_active_electrons()
            n_e = max(0, min(n_e, n))
            occ = qml.numpy.array([1] * n_e + [0] * (n - n_e), dtype=int)
            qml.BasisState(state=occ, wires=range(n))

        s = self.param_slices

        # U_orb(Φ): local RY,RZ on each qubit
        phi = params[s["orbital"]]
        for w in range(n):
            qml.RY(phi=phi[2 * w + 0], wires=w)
            qml.RZ(phi=phi[2 * w + 1], wires=w)

        # U_F,in(Θ_F,in)
        if self.dual_frame_layers > 0:
            th_in = params[s["df_in"]]
            self._apply_dual_frame(theta=th_in, adjoint=False)

        # Stage-1 low-rank exchange across same-spin partitions
        if self.rank1 > 0:
            th1 = params[s["stage1_exch"]]
            self._apply_lowrank_exchange(theta=th1, rank=self.rank1, alpha_gate=self.alpha1)

        # Stage-1 echo blocks
        if self.echo1_layers > 0:
            e1 = params[s["echo1"]]
            self._apply_echo_layers(theta_gamma=e1, layers=self.echo1_layers, alpha_gate=self.alpha_echo1)

        # U_F,out^†(Θ_F,out)
        if self.dual_frame_layers > 0:
            if self.share_dual_frames:
                th_in = params[s["df_in"]]
                self._apply_dual_frame(theta=th_in, adjoint=True)
            else:
                th_out = params[s["df_out"]]
                self._apply_dual_frame(theta=th_out, adjoint=True)

        # Stage-2 low-rank exchange
        if self.rank2 > 0:
            th2 = params[s["stage2_exch"]]
            self._apply_lowrank_exchange(theta=th2, rank=self.rank2, alpha_gate=self.alpha2)

        # Stage-2 echo blocks
        if self.echo2_layers > 0:
            e2 = params[s["echo2"]]
            self._apply_echo_layers(theta_gamma=e2, layers=self.echo2_layers, alpha_gate=self.alpha_echo2)

        # Local inter-spin ZZ
        if self.m > 0:
            th_loc = params[s["pair_loc"]]
            self._apply_pair_local_zz(theta=th_loc, alpha_gate=self.alpha_pair_loc)

        # Geminal neighbor double excitations
        if self.m >= 2:
            xi = params[s["geminal"]]
            self._apply_geminal_neighbors(theta=xi, alpha_gate=self.alpha_pair_mix)

        # U_CS(η): identical RZ on all wires
        eta = params[s["cs"]][0]
        for w in range(n):
            qml.RZ(phi=2.0 * eta, wires=w)

    # -------------------- Helper methods --------------------

    def _safe_active_electrons(self) -> int:
        try:
            ne = int(self.hamiltonian.get_active_electrons())
        except Exception:
            ne = int(self.hamiltonian.get_electrons())
        return max(0, min(ne, self.n_qubits))

    @staticmethod
    def _build_spin_partitions(n_qubits: int, spin_map: str) -> Tuple[List[int], List[int]]:
        if n_qubits <= 1:
            return list(range(n_qubits)), []
        if spin_map == "block":
            half = n_qubits // 2
            alpha = list(range(0, half))
            beta = list(range(half, n_qubits))
            return alpha, beta
        # default: interleaved (even = alpha, odd = beta)
        alpha = list(range(0, n_qubits, 2))
        beta = list(range(1, n_qubits, 2))
        return alpha, beta

    def _brick_pairs(self, L: int, layer: int) -> List[Tuple[int, int]]:
        start = layer % 2
        pairs: List[Tuple[int, int]] = []
        i = start
        while i + 1 < L:
            pairs.append((i, i + 1))
            i += 2
        return pairs

    def _count_df_params(self, layers: int) -> int:
        cnt = 0
        for L in (self.m_alpha, self.m_beta):
            for l in range(layers):
                cnt += len(self._brick_pairs(L, l))
        return cnt

    def _apply_dual_frame(self, theta: qml.numpy.ndarray, adjoint: bool) -> None:
        idx = 0
        partitions = [self.alpha_indices, self.beta_indices]
        lengths = [self.m_alpha, self.m_beta]
        layer_order = range(self.dual_frame_layers - 1, -1, -1) if adjoint else range(self.dual_frame_layers)
        for part, L in zip(partitions, lengths):
            all_pairs: List[List[Tuple[int, int]]] = [self._brick_pairs(L, l) for l in range(self.dual_frame_layers)]
            for l in layer_order:
                pairs = list(reversed(all_pairs[l])) if adjoint else all_pairs[l]
                for (i_loc, j_loc) in pairs:
                    w0 = part[i_loc]
                    w1 = part[j_loc]
                    angle = -theta[idx] if adjoint else theta[idx]
                    qml.SingleExcitation(phi=angle, wires=[w0, w1])
                    idx += 1

    def _pairs_at_separation(self, L: int, sep: int) -> List[Tuple[int, int]]:
        pairs: List[Tuple[int, int]] = []
        for i in range(L - sep):
            pairs.append((i, i + sep))
        return pairs

    def _apply_lowrank_exchange(self, theta: qml.numpy.ndarray, rank: int, alpha_gate: float) -> None:
        # For each channel g, apply exchange within each spin partition for pairs with separation = g+1
        for g in range(rank):
            sep = g + 1
            angle = alpha_gate * theta[g]
            # alpha partition
            pairs_a = self._pairs_at_separation(self.m_alpha, sep)
            for (i, j) in pairs_a:
                w0 = self.alpha_indices[i]
                w1 = self.alpha_indices[j]
                qml.SingleExcitation(phi=angle, wires=[w0, w1])
            # beta partition
            pairs_b = self._pairs_at_separation(self.m_beta, sep)
            for (i, j) in pairs_b:
                w0 = self.beta_indices[i]
                w1 = self.beta_indices[j]
                qml.SingleExcitation(phi=angle, wires=[w0, w1])

    def _apply_echo_layers(self, theta_gamma: qml.numpy.ndarray, layers: int, alpha_gate: float) -> None:
        # theta_gamma: flat [theta_0, gamma_0, theta_1, gamma_1, ...]
        idx = 0
        for g in range(layers):
            theta_g = alpha_gate * theta_gamma[idx]
            gamma_g = alpha_gate * theta_gamma[idx + 1]
            idx += 2
            # Apply echo over same-spin pairs with separation = g+1
            sep = g + 1
            for part, L in ((self.alpha_indices, self.m_alpha), (self.beta_indices, self.m_beta)):
                pairs = self._pairs_at_separation(L, sep)
                for (i, j) in pairs:
                    p = part[i]
                    q = part[j]
                    # Exchange(theta) -> ZZ(gamma) -> Exchange(-theta)
                    qml.SingleExcitation(phi=theta_g, wires=[p, q])
                    qml.IsingZZ(phi=2.0 * gamma_g, wires=[p, q])
                    qml.SingleExcitation(phi=-theta_g, wires=[p, q])

    def _apply_pair_local_zz(self, theta: qml.numpy.ndarray, alpha_gate: float) -> None:
        # Local ZZ on inter-spin spatial pairs (alpha_i, beta_i)
        for i in range(self.m):
            p = self.alpha_indices[i]
            q = self.beta_indices[i]
            qml.IsingZZ(phi=2.0 * (alpha_gate * theta[i]), wires=[p, q])

    def _apply_geminal_neighbors(self, theta: qml.numpy.ndarray, alpha_gate: float) -> None:
        # Double excitation between neighbor spatial pairs (i) <-> (i+1)
        for i in range(self.m - 1):
            a0, b0 = self.alpha_indices[i], self.beta_indices[i]
            a1, b1 = self.alpha_indices[i + 1], self.beta_indices[i + 1]
            qml.DoubleExcitation(phi=alpha_gate * theta[i], wires=[a0, b0, a1, b1])
