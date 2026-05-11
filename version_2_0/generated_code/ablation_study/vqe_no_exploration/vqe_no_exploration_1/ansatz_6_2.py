from typing import cast, List, Tuple, Optional

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class LR2Tone3ToneSJIGXlite(BaseVQEAnsatz):
    """LR-2Tone/3Tone-SJ-IGXlite (v3) ansatz.

    Number-of-qubits agnostic layered circuit with safety-oriented, locality-biased couplings.
    Default settings favor high accuracy with bounded routing via short-distance bins and
    fermionic mixing frames.

    Formula (ordered left-to-right in code):
        |Psi> = U_XJX^S2(early) -> U_F,in -> U_SA^(1) -> U_gem^(G1) -> U_F,out^† ->
                 U_SA^(2) -> U_EXJX,S2^(lite) -> U_gem^(G2) -> U_PED^(lite) ->
                 U_pair_loc^(pruned) -> U_XJX^S2(late) -> (applied after) U_orb on |HF>

    Args:
        device: device wrapper
        hamiltonian: molecular Hamiltonian
        layers_f_in: nearest-neighbor mixing layers in U_F,in (even/odd sublayers). Default 1.
        layers_f_out: mixing layers in U_F,out (will be adjointed). Default 1.
        layers_g1: geminal layers in stage 1 (even/odd). Default 1.
        layers_g2: geminal layers in stage 2 (even/odd). Default 1.
        layers_pair: local pruned pair layers at the end (even/odd). Default 1.
        three_tone_stage1: if True, stage-1 SA uses 3 distance bins; else 2-tone. Default False.
        three_tone_stage2: if True, stage-2 SA uses 3 distance bins; else 2-tone. Default True.
        bins_xjx_early: number of distance bins for early XJX (2-tone recommended). Default 2.
        bins_xjx_late: number of distance bins for late XJX (2-tone recommended). Default 2.
        bins_ex2: number of bins for EXJX (stage 2 echo, lite). Default 2.
        bins_ped: number of bins for PED/Jastrow (lite). Default 3.
        use_fswap_network: insert parameter-free ISWAP swap-network passes to amortize routing. Default True.
        fsn_passes_in: fswap passes before/around stage 1. Default 0.
        fsn_passes_mid: fswap passes between stages 1 and 2. Default 1.
        fsn_passes_out: fswap passes before the final pairing block. Default 0.
        L_max: hard Pauli-string length cap proxy for distance; if None, set to max(16, 2*ceil(log2(n))).
               Distances used in bins are clipped to min(3, n-1, L_max). Default None.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        layers_f_in: int = 1,
        layers_f_out: int = 1,
        layers_g1: int = 1,
        layers_g2: int = 1,
        layers_pair: int = 1,
        three_tone_stage1: bool = False,
        three_tone_stage2: bool = True,
        bins_xjx_early: int = 2,
        bins_xjx_late: int = 2,
        bins_ex2: int = 2,
        bins_ped: int = 3,
        use_fswap_network: bool = True,
        fsn_passes_in: int = 0,
        fsn_passes_mid: int = 1,
        fsn_passes_out: int = 0,
        L_max: Optional[int] = None,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)
        self.n_qubits = self.hamiltonian.get_n_qubits()

        # Hyperparameters (clamped to safe integers)
        self.layers_f_in = max(0, int(layers_f_in))
        self.layers_f_out = max(0, int(layers_f_out))
        self.layers_g1 = max(0, int(layers_g1))
        self.layers_g2 = max(0, int(layers_g2))
        self.layers_pair = max(0, int(layers_pair))
        self.three_tone_stage1 = bool(three_tone_stage1)
        self.three_tone_stage2 = bool(three_tone_stage2)
        self.bins_xjx_early = max(1, int(bins_xjx_early))
        self.bins_xjx_late = max(1, int(bins_xjx_late))
        self.bins_ex2 = max(1, int(bins_ex2))
        self.bins_ped = max(1, int(bins_ped))
        self.use_fswap_network = bool(use_fswap_network)
        self.fsn_passes_in = max(0, int(fsn_passes_in))
        self.fsn_passes_mid = max(0, int(fsn_passes_mid))
        self.fsn_passes_out = max(0, int(fsn_passes_out))

        n = self.n_qubits
        # Safe L_max proxy (for distance cap); clip distances to <= min(3, n-1, L_max)
        if L_max is None:
            # max(16, 2*ceil(log2 n)) with guards for small n
            import math

            self.L_max = 16 if n <= 1 else max(16, 2 * math.ceil(math.log2(max(2, n))))
        else:
            self.L_max = max(1, int(L_max))

        def effective_bins(requested: int) -> int:
            if n <= 1:
                return 0
            d_cap = min(3, n - 1, self.L_max)
            return int(min(requested, d_cap))

        # Parameter counting (only angles; no mid-circuit measurements)
        n_orb = 2 * n  # RZ + RY per qubit
        n_xjx_early = effective_bins(self.bins_xjx_early)
        n_f_in = 2 * self.layers_f_in
        b1_xy = 3 if self.three_tone_stage1 else 2
        b1_zz = 3 if self.three_tone_stage1 else 2
        n_sa1 = effective_bins(b1_xy) + effective_bins(b1_zz)
        n_g1 = 2 * self.layers_g1
        n_f_out = 2 * self.layers_f_out
        b2_xy = 3 if self.three_tone_stage2 else 2
        b2_zz = 3 if self.three_tone_stage2 else 2
        n_sa2 = effective_bins(b2_xy) + effective_bins(b2_zz)
        n_ex2 = effective_bins(self.bins_ex2)
        n_g2 = 2 * self.layers_g2
        n_ped = effective_bins(self.bins_ped)
        n_pair = 2 * self.layers_pair
        n_xjx_late = effective_bins(self.bins_xjx_late)

        self.n_params = (
            n_orb
            + n_xjx_early
            + n_f_in
            + n_sa1
            + n_g1
            + n_f_out
            + n_sa2
            + n_ex2
            + n_g2
            + n_ped
            + n_pair
            + n_xjx_late
        )

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the LR-2Tone/3Tone-SJ-IGXlite ansatz.

        Args:
            params (qml.numpy.ndarray): parameters to be optimized. Shape (n_params,).
                Note: do not reassign 'params'. Index into it as needed.
        """
        n = self.n_qubits
        if n == 0:
            return

        # Prepare a Hartree–Fock-like reference: fill lowest spin orbitals up to electrons
        n_elec = min(self.hamiltonian.get_electrons(), n)
        if n_elec > 0:
            hf_state = qml.numpy.array([1] * n_elec + [0] * (n - n_elec), requires_grad=False)
            qml.BasisState(state=hf_state, wires=range(n))

        # Helpers -------------------------------------------------------------
        def max_d() -> int:
            if n <= 1:
                return 0
            return int(min(3, n - 1, self.L_max))

        def pairs_at_distance(dist: int, start_parity: int) -> List[Tuple[int, int]]:
            ps: List[Tuple[int, int]] = []
            if dist <= 0:
                return ps
            for i in range(start_parity, n - dist, 2):
                ps.append((i, i + dist))
            return ps

        def apply_xy(angle: float, pairs: List[Tuple[int, int]]) -> None:
            for a, b in pairs:
                qml.IsingXX(phi=angle, wires=[a, b])
                qml.IsingYY(phi=angle, wires=[a, b])

        def apply_zz(angle: float, pairs: List[Tuple[int, int]]) -> None:
            for a, b in pairs:
                qml.IsingZZ(phi=angle, wires=[a, b])

        def apply_single_exc(angle: float, pairs: List[Tuple[int, int]]) -> None:
            for a, b in pairs:
                qml.SingleExcitation(phi=angle, wires=[a, b])

        def fswap_pass() -> None:
            # Even layer
            for i in range(0, n - 1, 2):
                qml.ISWAP(wires=[i, i + 1])
            # Odd layer
            for i in range(1, n - 1, 2):
                qml.ISWAP(wires=[i, i + 1])

        def distance_list(count: int) -> List[int]:
            m = max_d()
            if m <= 0:
                return []
            # canonical near/mid/far distances [1,2,3] truncated to m and count
            cand = [d for d in [1, 2, 3] if d <= m]
            return cand[: max(0, min(len(cand), count))]

        # Parameter index -----------------------------------------------------
        idx = 0

        # U_orb: local orbital refiner (per qubit)
        for w in range(n):
            qml.RZ(phi=params[idx + 0], wires=w)
            qml.RY(phi=params[idx + 1], wires=w)
            idx += 2

        # U_XJX^S2 (early): two/three-tone XY with even parity pairs
        for d in distance_list(self.bins_xjx_early):
            ang = params[idx]
            idx += 1
            apply_xy(angle=ang, pairs=pairs_at_distance(dist=d, start_parity=0))

        # Optional fswap passes before stage 1
        if self.use_fswap_network:
            for _ in range(self.fsn_passes_in):
                fswap_pass()

        # U_F,in: NN fermionic mixing (even/odd)
        for _ in range(self.layers_f_in):
            ang_e = params[idx]
            idx += 1
            apply_single_exc(angle=ang_e, pairs=pairs_at_distance(dist=1, start_parity=0))
            ang_o = params[idx]
            idx += 1
            apply_single_exc(angle=ang_o, pairs=pairs_at_distance(dist=1, start_parity=1))

        # Stage 1: SA (two->three tone), then geminal G1
        # SA^(1) XY (even parity)
        b1_xy = 3 if self.three_tone_stage1 else 2
        for d in distance_list(b1_xy):
            ang = params[idx]
            idx += 1
            apply_xy(angle=ang, pairs=pairs_at_distance(dist=d, start_parity=0))
        # SA^(1) ZZ (even parity)
        b1_zz = 3 if self.three_tone_stage1 else 2
        for d in distance_list(b1_zz):
            ang = params[idx]
            idx += 1
            apply_zz(angle=ang, pairs=pairs_at_distance(dist=d, start_parity=0))
        # Geminal G1 (even/odd)
        for _ in range(self.layers_g1):
            ang_ge = params[idx]
            idx += 1
            apply_single_exc(angle=ang_ge, pairs=pairs_at_distance(dist=1, start_parity=0))
            ang_go = params[idx]
            idx += 1
            apply_single_exc(angle=ang_go, pairs=pairs_at_distance(dist=1, start_parity=1))

        # U_F,out^†: adjoint of an NN mixing stack (consume params now and apply adjoint)
        def U_F_out_layered(ev: List[float], od: List[float]) -> None:
            for a in ev:
                apply_single_exc(angle=a, pairs=pairs_at_distance(dist=1, start_parity=0))
            for a in od:
                apply_single_exc(angle=a, pairs=pairs_at_distance(dist=1, start_parity=1))

        if self.layers_f_out > 0:
            ev = [params[idx + 2 * l] for l in range(self.layers_f_out)]
            od = [params[idx + 2 * l + 1] for l in range(self.layers_f_out)]
            idx += 2 * self.layers_f_out
            qml.adjoint(U_F_out_layered)(ev=ev, od=od)

        # Optional fswap passes between stages
        if self.use_fswap_network:
            for _ in range(self.fsn_passes_mid):
                fswap_pass()

        # Stage 2: SA^(2), EXJX(lite), Geminal G2, PED(lite)
        # SA^(2) XY (odd parity)
        b2_xy = 3 if self.three_tone_stage2 else 2
        for d in distance_list(b2_xy):
            ang = params[idx]
            idx += 1
            apply_xy(angle=ang, pairs=pairs_at_distance(dist=d, start_parity=1))
        # SA^(2) ZZ (odd parity)
        b2_zz = 3 if self.three_tone_stage2 else 2
        for d in distance_list(b2_zz):
            ang = params[idx]
            idx += 1
            apply_zz(angle=ang, pairs=pairs_at_distance(dist=d, start_parity=1))
        # EXJX, S2 lite (even parity, two-tone default)
        for d in distance_list(self.bins_ex2):
            ang = params[idx]
            idx += 1
            apply_xy(angle=ang, pairs=pairs_at_distance(dist=d, start_parity=0))
        # Geminal G2 (odd/even swapped to diversify matchings)
        for _ in range(self.layers_g2):
            ang_go = params[idx]
            idx += 1
            apply_single_exc(angle=ang_go, pairs=pairs_at_distance(dist=1, start_parity=1))
            ang_ge = params[idx]
            idx += 1
            apply_single_exc(angle=ang_ge, pairs=pairs_at_distance(dist=1, start_parity=0))
        # PED (lite): ZZ three-tone default with even parity aggregation
        for d in distance_list(self.bins_ped):
            ang = params[idx]
            idx += 1
            apply_zz(angle=ang, pairs=pairs_at_distance(dist=d, start_parity=0))

        # Optional fswap passes before final pairing
        if self.use_fswap_network:
            for _ in range(self.fsn_passes_out):
                fswap_pass()

        # Local pruned pairing at the end (even/odd)
        for _ in range(self.layers_pair):
            ang_e = params[idx]
            idx += 1
            apply_single_exc(angle=ang_e, pairs=pairs_at_distance(dist=1, start_parity=0))
            ang_o = params[idx]
            idx += 1
            apply_single_exc(angle=ang_o, pairs=pairs_at_distance(dist=1, start_parity=1))

        # Final U_XJX^S2 (late): two/three-tone XY with odd parity pairs
        for d in distance_list(self.bins_xjx_late):
            ang = params[idx]
            idx += 1
            apply_xy(angle=ang, pairs=pairs_at_distance(dist=d, start_parity=1))

        # End of circuit (no measurements here).
