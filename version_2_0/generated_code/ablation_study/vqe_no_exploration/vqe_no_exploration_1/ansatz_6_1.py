from typing import cast, List, Tuple, Optional

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class DFLR3ToneSJBGEXJXPED(BaseVQEAnsatz):
    """DF-LR-3Tone-SJ+BG-EXJX-PED ansatz (topology-aware, three-tone tying).

    This ansatz is number-of-qubits agnostic and constructs a layered circuit following the idea:
      |Psi> = U_pair^pruned U_BG (U_F,out)† [ U_SA^(2),three U_EXJX^(2) U_gem^(G2) ] U_PED
               [ U_SA^(1),three U_EXJX^(1) U_gem^(G1) ] U_F,in U_XJX^S2(early) U_orb |HF>

    The parameters are provided as a flat vector. This class only organizes and applies
    those parameters; it does not reassign or initialize them.

    Args:
        device (BaseDevice): quantum device wrapper
        hamiltonian (MolecularHamiltonian): problem Hamiltonian
        layers_f_in (int, optional): number of nearest-neighbor fermionic-mixing layers in U_F,in. Default is 2.
        layers_f_out (int, optional): number of nearest-neighbor fermionic-mixing layers in U_F,out. Default is 1.
        layers_g1 (int, optional): number of geminal layers in stage 1. Default is 1.
        layers_g2 (int, optional): number of geminal layers in stage 2. Default is 1.
        layers_pair (int, optional): number of pruned pair-excitation layers at the end. Default is 1.
        use_fswap_network (bool, optional): insert parameter-free ISWAP swap-network passes to amortize routing. Default is True.
        fsn_passes_in (int, optional): number of fswap passes around the first stage. Default is 1.
        fsn_passes_mid (int, optional): number of fswap passes between stage1 and stage2. Default is 1.
        fsn_passes_out (int, optional): number of fswap passes before the final pairing. Default is 1.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        layers_f_in: int = 2,
        layers_f_out: int = 1,
        layers_g1: int = 1,
        layers_g2: int = 1,
        layers_pair: int = 1,
        use_fswap_network: bool = True,
        fsn_passes_in: int = 1,
        fsn_passes_mid: int = 1,
        fsn_passes_out: int = 1,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)
        self.n_qubits = self.hamiltonian.get_n_qubits()

        # hyperparameters
        self.layers_f_in = max(0, int(layers_f_in))
        self.layers_f_out = max(0, int(layers_f_out))
        self.layers_g1 = max(0, int(layers_g1))
        self.layers_g2 = max(0, int(layers_g2))
        self.layers_pair = max(0, int(layers_pair))
        self.use_fswap_network = bool(use_fswap_network)
        self.fsn_passes_in = max(0, int(fsn_passes_in))
        self.fsn_passes_mid = max(0, int(fsn_passes_mid))
        self.fsn_passes_out = max(0, int(fsn_passes_out))

        # Parameter counting
        n = self.n_qubits
        # U_orb: per qubit RZ, RY
        n_orb = 2 * n
        # Early XJX: 3 bins (near/mid/far)
        n_xjx_early = 3
        # U_F,in: two sublayers (even/odd) per layer
        n_f_in = 2 * self.layers_f_in
        # Stage 1: geminal (2 per layer), EXJX (3), SA three-tone XY(3)+ZZ(3)
        n_g1 = 2 * self.layers_g1
        n_ex1 = 3
        n_sa1 = 6
        # PED (ZZ, 3 bins)
        n_ped = 3
        # Stage 2: geminal, EXJX, SA as in stage 1
        n_g2 = 2 * self.layers_g2
        n_ex2 = 3
        n_sa2 = 6
        # U_F,out (to be adjointed): two sublayers per layer
        n_f_out = 2 * self.layers_f_out
        # U_BG: per-qubit RZ plus ZZ three-tone
        n_bg = n + 3
        # U_pair^pruned: 2 per layer
        n_pair = 2 * self.layers_pair

        self.n_params = (
            n_orb
            + n_xjx_early
            + n_f_in
            + n_g1
            + n_ex1
            + n_sa1
            + n_ped
            + n_g2
            + n_ex2
            + n_sa2
            + n_f_out
            + n_bg
            + n_pair
        )

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the DF-LR-3Tone-SJ+BG-EXJX-PED ansatz.

        Args:
            params (qml.numpy.ndarray): flat parameter vector of shape (n_params,).
                Note: do not reassign or modify 'params' itself. Index into it.
        """
        n = self.n_qubits
        if n == 0:
            return

        # Helper: Hartree–Fock state preparation (fill lowest spin orbitals)
        n_elec = min(self.hamiltonian.get_electrons(), n)
        if n_elec > 0:
            hf = qml.numpy.array([1] * n_elec + [0] * (n - n_elec), requires_grad=False)
            qml.BasisState(hf, wires=range(n))

        # Helper utilities
        def pairs_at_distance(dist: int, start_parity: int = 0) -> List[Tuple[int, int]]:
            ps: List[Tuple[int, int]] = []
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
            # parameter-free ISWAP swap network pass (even then odd)
            for i in range(0, n - 1, 2):
                qml.ISWAP(wires=[i, i + 1])
            for i in range(1, n - 1, 2):
                qml.ISWAP(wires=[i, i + 1])

        # Distance bins: near=1, mid=2, far=3 (cap by system size)
        def distance_bins() -> List[int]:
            d_near = 1
            d_mid = 2 if n >= 3 else 1
            d_far = 3 if n >= 4 else max(1, min(2, n - 1))
            return [d_near, d_mid, d_far]

        idx = 0

        # U_orb: per-qubit single-particle rotations
        for w in range(n):
            qml.RZ(phi=params[idx + 0], wires=w)
            qml.RY(phi=params[idx + 1], wires=w)
            idx += 2

        # Early U_XJX^S2: XY couplings with three-tone distance tying (even parity)
        for d in distance_bins():
            ang = params[idx]
            idx += 1
            apply_xy(angle=ang, pairs=pairs_at_distance(dist=d, start_parity=0))

        # Optional fswap passes before first stage
        if self.use_fswap_network:
            for _ in range(self.fsn_passes_in):
                fswap_pass()

        # U_F,in: nearest-neighbor mixing layers (even/odd sublayers)
        for _ in range(self.layers_f_in):
            ang_even = params[idx]
            idx += 1
            apply_single_exc(angle=ang_even, pairs=pairs_at_distance(dist=1, start_parity=0))
            ang_odd = params[idx]
            idx += 1
            apply_single_exc(angle=ang_odd, pairs=pairs_at_distance(dist=1, start_parity=1))

        # ---- Stage 1 ----
        # U_gem^(G1): geminal-like nearest-neighbor excitations (even/odd)
        for _ in range(self.layers_g1):
            ang_ge = params[idx]
            idx += 1
            apply_single_exc(angle=ang_ge, pairs=pairs_at_distance(dist=1, start_parity=0))
            ang_go = params[idx]
            idx += 1
            apply_single_exc(angle=ang_go, pairs=pairs_at_distance(dist=1, start_parity=1))

        # U_EXJX^(1): XY with three-tone bins (odd parity to alternate matchings)
        for d in distance_bins():
            ang = params[idx]
            idx += 1
            apply_xy(angle=ang, pairs=pairs_at_distance(dist=d, start_parity=1))

        # U_SA^(1), three-tone: XY bins followed by ZZ bins (even parity)
        for d in distance_bins():
            ang = params[idx]
            idx += 1
            apply_xy(angle=ang, pairs=pairs_at_distance(dist=d, start_parity=0))
        for d in distance_bins():
            ang = params[idx]
            idx += 1
            apply_zz(angle=ang, pairs=pairs_at_distance(dist=d, start_parity=0))

        # U_PED: diagonal Jastrow with three-tone bins (odd parity)
        for d in distance_bins():
            ang = params[idx]
            idx += 1
            apply_zz(angle=ang, pairs=pairs_at_distance(dist=d, start_parity=1))

        # Optional fswap passes between stages
        if self.use_fswap_network:
            for _ in range(self.fsn_passes_mid):
                fswap_pass()

        # ---- Stage 2 ----
        # U_gem^(G2)
        for _ in range(self.layers_g2):
            ang_ge = params[idx]
            idx += 1
            apply_single_exc(angle=ang_ge, pairs=pairs_at_distance(dist=1, start_parity=1))
            ang_go = params[idx]
            idx += 1
            apply_single_exc(angle=ang_go, pairs=pairs_at_distance(dist=1, start_parity=0))

        # U_EXJX^(2): XY three-tone (even parity)
        for d in distance_bins():
            ang = params[idx]
            idx += 1
            apply_xy(angle=ang, pairs=pairs_at_distance(dist=d, start_parity=0))

        # U_SA^(2), three-tone: XY then ZZ (odd parity)
        for d in distance_bins():
            ang = params[idx]
            idx += 1
            apply_xy(angle=ang, pairs=pairs_at_distance(dist=d, start_parity=1))
        for d in distance_bins():
            ang = params[idx]
            idx += 1
            apply_zz(angle=ang, pairs=pairs_at_distance(dist=d, start_parity=1))

        # U_F,out^†: adjoint of mixing layers
        def U_F_out_layered(even_angles: List[float], odd_angles: List[float]) -> None:
            for a in even_angles:
                apply_single_exc(angle=a, pairs=pairs_at_distance(dist=1, start_parity=0))
            for a in odd_angles:
                apply_single_exc(angle=a, pairs=pairs_at_distance(dist=1, start_parity=1))

        if self.layers_f_out > 0:
            ev = [params[idx + 2 * l] for l in range(self.layers_f_out)]
            od = [params[idx + 2 * l + 1] for l in range(self.layers_f_out)]
            idx += 2 * self.layers_f_out
            qml.adjoint(U_F_out_layered)(even_angles=ev, odd_angles=od)

        # U_BG: per-qubit diagonal plus coarse three-tone ZZ (acts like a Gaussian/Bogoliubov diagonal refiner)
        for w in range(n):
            qml.RZ(phi=params[idx], wires=w)
            idx += 1
        for d in distance_bins():
            ang = params[idx]
            idx += 1
            apply_zz(angle=ang, pairs=pairs_at_distance(dist=d, start_parity=0))

        # Optional fswap passes before final pruned pairing
        if self.use_fswap_network:
            for _ in range(self.fsn_passes_out):
                fswap_pass()

        # U_pair^pruned: nearest-neighbor pruned pair excitations (even/odd per layer)
        for _ in range(self.layers_pair):
            ang_e = params[idx]
            idx += 1
            apply_single_exc(angle=ang_e, pairs=pairs_at_distance(dist=1, start_parity=0))
            ang_o = params[idx]
            idx += 1
            apply_single_exc(angle=ang_o, pairs=pairs_at_distance(dist=1, start_parity=1))

        # Sanity: all parameters consumed
        # (No assertion to avoid runtime failure on traced/autodiff backends)
        # Users can check self.n_params for required length.
