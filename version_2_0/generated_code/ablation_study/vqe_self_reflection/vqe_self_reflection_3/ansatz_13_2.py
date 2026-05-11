from typing import cast, List, Tuple, Set

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class HFStrictEchoNNAxYSplitUntiedNNPairRingD2DistanceTiedLayerwiseInitDensityBoostersTrainabilityMonitors(
    BaseVQEAnsatz
):
    """HF-Strict EchoNN AXY-split + Untied NN PairRing + d=2 Distance-tied + Layerwise Init,
    Density-Style Boosters & Trainability Monitors (pure-state circuit implementation).

    Operator order (rightmost first):
        |HF> -> U_XY_echo,AXY(NN, untied) -> U_pair_ring(NN, untied)
             -> U_pair^{d=2} (distance-2, shared angle)
             -> U_on (onsite RZ, even/odd tying)
             -> U_JLap^(1) (ZZ, distance-binned)
             -> U_OV,dyad^(AXY) (occupied-virtual, 2 bins, AXY-split)
             -> U_bf (butterfly XY)
             -> [optional booster] U_pair,tree(ζ1) if enable_booster=True

    Notes:
        - Echo realized by bracketing each NN AXY block with ZZ phases: IsingZZ(+alpha_echo) ... IsingZZ(-alpha_echo).
        - Distance-binned Jastrow uses 3 bins: d=1, d=2, d>=3 (ring metric).
        - OV dyads use two bins (near/far) with independent XX/YY angles per bin.
        - Booster (pair-tree) adds sparse long-range XY edges with a single shared angle.
        - This class defines a single deterministic unitary (one expert). Density-style randomized
          training or gating should be implemented in the optimization workflow by selecting which
          blocks/parameters to activate per step. Final state is always pure.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        echo_phase: float = 0.02,
        use_butterfly: bool = True,
        enable_booster: bool = True,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)
        self.n_qubits = self.hamiltonian.get_n_qubits()

        # Hyperparameters (defaults chosen for stable, high-accuracy starts on typical systems)
        self.echo_phase: float = float(echo_phase)
        self.use_butterfly: bool = bool(use_butterfly)
        self.enable_booster: bool = bool(enable_booster)

        # Precompute ring-graph unique edges for distances 1 and 2
        self.nn_edges: List[Tuple[int, int]] = self._ring_edges_unique(n=self.n_qubits, d=1)
        self.d2_edges: List[Tuple[int, int]] = self._ring_edges_unique(n=self.n_qubits, d=2)
        E1 = len(self.nn_edges)

        # Parameter accounting
        # Layer1 AXY on NN: theta_xx[E1] + theta_yy[E1]
        # Pair ring NN: varphi_nn[E1]
        # Distance-2 pair (tied): phi_d2[1]
        # Onsite RZ even/odd: [2]
        # Jastrow^1 bins: [3]
        # OV AXY bins (2) with split: xx[2] + yy[2] => [4]
        # Butterfly kappa: [1] if enabled in params (always counted, but may set to zero externally)
        # Booster zeta1: [1] if enable_booster else [0]
        base_count = 3 * E1 + 1 + 2 + 3 + 4 + 1
        booster_count = 1 if self.enable_booster else 0
        self.n_params = base_count + booster_count

    # --------- helpers ---------
    @staticmethod
    def _ring_edges_unique(n: int, d: int) -> List[Tuple[int, int]]:
        if n < 2 or d % 1 != 0:
            return []
        d = int(d)
        seen: Set[Tuple[int, int]] = set()
        out: List[Tuple[int, int]] = []
        for i in range(n):
            j = (i + d) % n
            if i == j:
                continue
            a, b = (i, j) if i < j else (j, i)
            if (a, b) not in seen:
                seen.add((a, b))
                out.append((a, b))
        return out

    @staticmethod
    def _ring_distance(i: int, j: int, n: int) -> int:
        if n <= 1:
            return 0
        d = abs(j - i)
        return min(d, n - d)

    @staticmethod
    def _pair_tree_edges(n: int) -> List[Tuple[int, int]]:
        # Dyadic-distance edges: d = 1,2,4,... up to < n/2 (unique, unordered)
        if n < 2:
            return []
        edges: Set[Tuple[int, int]] = set()
        d = 1
        while d < n:
            for i in range(n):
                j = (i + d) % n
                if i == j:
                    continue
                a, b = (i, j) if i < j else (j, i)
                edges.add((a, b))
            d *= 2
            if d >= n:
                break
        return sorted(edges)

    def _prep_hf(self) -> None:
        # Fill first Ne spin-orbitals |1> under JW ordering
        ne = int(self.hamiltonian.get_electrons())
        ne = max(0, min(ne, self.n_qubits))
        for w in range(ne):
            qml.X(wires=w)

    # --------- circuit ---------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Apply the ansatz gates in the prescribed order. No measurements here.

        Args:
            params (qml.numpy.ndarray): shape (n_params,)
        """
        self._prep_hf()

        n = self.n_qubits
        if n <= 0:
            return

        # Unpack parameter vector (do not modify params)
        idx = 0
        E1 = len(self.nn_edges)

        theta_xx_1 = params[idx : idx + E1]
        idx += E1
        theta_yy_1 = params[idx : idx + E1]
        idx += E1
        varphi_nn = params[idx : idx + E1]
        idx += E1

        phi_d2 = params[idx]
        idx += 1

        eta_even = params[idx]
        eta_odd = params[idx + 1]
        idx += 2

        j1_b1 = params[idx]
        j1_b2 = params[idx + 1]
        j1_b3 = params[idx + 2]
        idx += 3

        ov_xx_b1 = params[idx]
        ov_xx_b2 = params[idx + 1]
        ov_yy_b1 = params[idx + 2]
        ov_yy_b2 = params[idx + 3]
        idx += 4

        kappa_bf = params[idx]
        idx += 1

        if self.enable_booster:
            zeta1 = params[idx]
            idx += 1
        # End unpack

        # 1) U_XY_echo,AXY on NN edges (untied, strict echo with ZZ bracketing)
        if E1 > 0:
            for e, (i, j) in enumerate(self.nn_edges):
                qml.IsingZZ(phi=self.echo_phase, wires=[i, j])
                qml.IsingXX(phi=theta_xx_1[e], wires=[i, j])
                qml.IsingYY(phi=theta_yy_1[e], wires=[i, j])
                qml.IsingZZ(phi=-self.echo_phase, wires=[i, j])

        # 2) U_pair_ring (NN IsingXY, untied)
        if E1 > 0:
            for e, (i, j) in enumerate(self.nn_edges):
                qml.IsingXY(phi=varphi_nn[e], wires=[i, j])

        # 3) U_pair^{d=2} (distance-tied)
        if len(self.d2_edges) > 0:
            for (i, j) in self.d2_edges:
                qml.IsingXY(phi=phi_d2, wires=[i, j])

        # 4) U_on (onsite RZ with even/odd tying)
        for w in range(n):
            qml.RZ(phi=(eta_even if (w % 2 == 0) else eta_odd), wires=w)

        # 5) U_JLap^(1) (ZZ distance-binned on ring)
        if n >= 2:
            for i in range(n):
                for j in range(i + 1, n):
                    d = self._ring_distance(i=i, j=j, n=n)
                    if d == 1:
                        phi = j1_b1
                    elif d == 2:
                        phi = j1_b2
                    else:
                        phi = j1_b3
                    qml.IsingZZ(phi=phi, wires=[i, j])

        # 6) U_OV,dyad^(AXY) (2 bins near/far; AXY split)
        ne = int(self.hamiltonian.get_electrons())
        ne = max(0, min(ne, n))
        n_occ = ne
        n_virt = max(n - n_occ, 0)
        if n_occ > 0 and n_virt > 0:
            m = min(n_occ, n_virt)
            split = (m + 1) // 2
            for t in range(m):
                i = t
                j = n_occ + t
                near = t < split
                th_xx = ov_xx_b1 if near else ov_xx_b2
                th_yy = ov_yy_b1 if near else ov_yy_b2
                qml.IsingXX(phi=th_xx, wires=[i, j])
                qml.IsingYY(phi=th_yy, wires=[i, j])

        # 7) U_bf (butterfly XY)
        if self.use_butterfly and n >= 2:
            half = n // 2
            for i in range(half):
                j = i + half
                if j < n:
                    qml.IsingXY(phi=kappa_bf, wires=[i, j])

        # 8) Optional booster: U_pair,tree(ζ1) on dyadic distances
        if self.enable_booster and n >= 2:
            for (i, j) in self._pair_tree_edges(n=n):
                qml.IsingXY(phi=zeta1, wires=[i, j])

        # No measurements here; handled by the outer VQE workflow.
