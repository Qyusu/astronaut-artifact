from typing import cast, List, Tuple

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class HFStrictEchoNNAxYSplitUntiedNNPairRingD2PairRingColorTiedRefinedV2(BaseVQEAnsatz):
    """HF-Strict EchoNN AXY-split + Untied NN PairRing + d=2 PairRing (color-tied) — Refined v2.

    Final circuit is a pure-state VQE ansatz. Training-time ensemble/density ideas are handled
    externally by selecting different parameter vectors; this class implements a single expert
    unitary with the operator sequence laid out in the idea.

    Layout (rightmost acts first):
        |HF> -> U_XY_echo(AXY-split) -> U_pair_ring(NN, untied) -> U_pair(d=2, color-tied)
             -> U_on (RZ on-site, parity-tying) -> U_JLap^(1) (ZZ distance-binned)
             -> U_OV_dyad^(AXY) (occupied-virtual bins)
             -> U_bf (butterfly XY)
             -> [ U_JLap^(2) -> U_pair^(2) (color-tied) -> U_AXY^(2) (color-tied) ]

    Args:
        device (BaseDevice): target device wrapper
        hamiltonian (MolecularHamiltonian): molecular Hamiltonian wrapper
        echo_alpha (float): alternating sign strength for strict-echo pattern in first AXY layer
        use_butterfly (bool): include butterfly mixing layer
        use_second_stack (bool): include the second stack [JLap^(2), Pair^(2), AXY^(2)]

    Notes:
        - Hyperparameters have safe defaults tuned for stable high-accuracy starts: small angles, HF ref.
        - Parameter vector format (total length depends on n_qubits via NN edge count E1):
            [ theta_xx^(1)[E1], theta_yy^(1)[E1], varphi_nn[E1],
              phi_d2_A, phi_d2_B,
              eta_even, eta_odd,
              jlap1_bins[3],
              ov_axx_bins[2], ov_ayy_bins[2],
              kappa_bf,
              theta2_xx_color[2], theta2_yy_color[2],
              varphi2_color[2],
              jlap2_bins[3] ]
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        echo_alpha: float = 1.0,
        use_butterfly: bool = True,
        use_second_stack: bool = True,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)
        self.n_qubits = self.hamiltonian.get_n_qubits()

        # Hyperparameters
        self.echo_alpha: float = float(echo_alpha)
        self.use_butterfly: bool = bool(use_butterfly)
        self.use_second_stack: bool = bool(use_second_stack)

        # Precompute unique ring edges for NN distance (avoid duplicates when n_qubits=2)
        def ring_edges_unique(n: int, d: int = 1) -> List[Tuple[int, int]]:
            if n < 2:
                return []
            seen = set()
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

        self.nn_edges: List[Tuple[int, int]] = ring_edges_unique(self.n_qubits, d=1)
        self.E1 = len(self.nn_edges)

        # Total number of parameters used by the circuit given n_qubits and hyperparams
        base_const = 2 + 2 + 3 + 4 + 1  # d2 pair(2) + onsite(2) + jlap1(3) + ov axy(4) + bf(1)
        second_stack = 4 + 2 + 3 if self.use_second_stack else 0  # axy2(4) + pair2(2) + jlap2(3)
        self.n_params = 2 * self.E1 + self.E1 + base_const + second_stack  # xx1, yy1, varphi_nn

    def _prep_hf(self) -> None:
        """Prepare Hartree-Fock occupation under JW-like ordering: fill first N_e electrons."""
        n_e = int(self.hamiltonian.get_electrons())
        n_fill = min(max(n_e, 0), self.n_qubits)
        for w in range(n_fill):
            qml.X(wires=w)

    @staticmethod
    def _ring_distance(i: int, j: int, n: int) -> int:
        if n <= 1:
            return 0
        d = abs(j - i)
        return min(d, n - d)

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the HF-start, echo-AXY, pair-ring, diagonal Jastrow, OV AXY, butterfly, and second stack.

        Args:
            params (qml.numpy.ndarray): trainable parameters of shape (n_params,).
        """
        # 0) Reference state
        self._prep_hf()

        # Helper: index management
        idx = 0
        E1 = self.E1

        # Extract parameter slices (do not modify params itself)
        theta_xx_1 = params[idx : idx + E1]
        idx += E1
        theta_yy_1 = params[idx : idx + E1]
        idx += E1
        varphi_nn = params[idx : idx + E1]
        idx += E1

        phi_d2_A = params[idx]
        phi_d2_B = params[idx + 1]
        idx += 2

        eta_even = params[idx]
        eta_odd = params[idx + 1]
        idx += 2

        # Jastrow (stage 1) bins: d=1, d=2, d>=3
        j1_b1 = params[idx]
        j1_b2 = params[idx + 1]
        j1_b3 = params[idx + 2]
        idx += 3

        # OV AXY bins (2 bins) with split XX/YY
        ov_xx_b1 = params[idx]
        ov_xx_b2 = params[idx + 1]
        ov_yy_b1 = params[idx + 2]
        ov_yy_b2 = params[idx + 3]
        idx += 4

        kappa_bf = params[idx]
        idx += 1

        if self.use_second_stack:
            theta2_xx_A = params[idx]
            theta2_xx_B = params[idx + 1]
            theta2_yy_A = params[idx + 2]
            theta2_yy_B = params[idx + 3]
            idx += 4

            varphi2_A = params[idx]
            varphi2_B = params[idx + 1]
            idx += 2

            j2_b1 = params[idx]
            j2_b2 = params[idx + 1]
            j2_b3 = params[idx + 2]
            idx += 3
        # End of parameter extraction

        n = self.n_qubits
        if n <= 0:
            return

        # 1) U_XY_echo, AXY-split (strict echo alternating sign)
        if E1 > 0:
            for e, (i, j) in enumerate(self.nn_edges):
                sgn = self.echo_alpha if (e % 2 == 0) else -self.echo_alpha
                th_xx = sgn * theta_xx_1[e]
                th_yy = sgn * theta_yy_1[e]
                qml.IsingXX(phi=th_xx, wires=[i, j])
                qml.IsingYY(phi=th_yy, wires=[i, j])

        # 2) U_pair_ring (NN, untied) using IsingXY on ring NN edges
        if E1 > 0:
            for e, (i, j) in enumerate(self.nn_edges):
                qml.IsingXY(phi=varphi_nn[e], wires=[i, j])

        # 3) U_pair^{d=2} (color-tied)
        if n >= 4:
            for s in range(n):
                i = s
                j = (s + 2) % n
                phi_d2 = phi_d2_A if (s % 2 == 0) else phi_d2_B
                if i != j:
                    qml.IsingXY(phi=phi_d2, wires=[min(i, j), max(i, j)])

        # 4) U_on (on-site RZ, parity-tying)
        for w in range(n):
            qml.RZ(phi=(eta_even if (w % 2 == 0) else eta_odd), wires=w)

        # 5) U_JLap^(1) (ZZ distance-binned)
        if n >= 2:
            for i in range(n):
                for j in range(i + 1, n):
                    d = self._ring_distance(i, j, n)
                    if d == 1:
                        phi = j1_b1
                    elif d == 2:
                        phi = j1_b2
                    else:
                        phi = j1_b3
                    qml.IsingZZ(phi=phi, wires=[i, j])

        # 6) U_OV,dyad^(AXY): occupied-virtual split pairs
        n_e = int(self.hamiltonian.get_electrons())
        n_occ = min(max(n_e, 0), n)
        n_virt = max(n - n_occ, 0)
        if n_occ > 0 and n_virt > 0:
            m = min(n_occ, n_virt)
            for t in range(m):
                i = t
                j = n_occ + t
                # 2 bins: near (first half), far (second half)
                bin_sel = 0 if (t < (m // 2 + m % 2)) else 1
                th_xx = ov_xx_b1 if bin_sel == 0 else ov_xx_b2
                th_yy = ov_yy_b1 if bin_sel == 0 else ov_yy_b2
                qml.IsingXX(phi=th_xx, wires=[i, j])
                qml.IsingYY(phi=th_yy, wires=[i, j])

        # 7) U_bf (butterfly XY, single stage)
        if self.use_butterfly and n >= 2:
            half = n // 2
            for i in range(half):
                j = i + half
                if j < n:
                    qml.IsingXY(phi=kappa_bf, wires=[i, j])

        # 8) Second stack: [U_JLap^(2) -> U_pair^(2) -> U_AXY^(2)]
        if self.use_second_stack:
            # 8a) U_JLap^(2)
            if n >= 2:
                for i in range(n):
                    for j in range(i + 1, n):
                        d = self._ring_distance(i, j, n)
                        if d == 1:
                            phi = j2_b1
                        elif d == 2:
                            phi = j2_b2
                        else:
                            phi = j2_b3
                        qml.IsingZZ(phi=phi, wires=[i, j])

            # 8b) U_pair^(2) (color-tied on NN ring)
            if E1 > 0:
                for e, (i, j) in enumerate(self.nn_edges):
                    phi2 = varphi2_A if (e % 2 == 0) else varphi2_B
                    qml.IsingXY(phi=phi2, wires=[i, j])

            # 8c) U_AXY^(2) (color-tied on NN ring)
            if E1 > 0:
                for e, (i, j) in enumerate(self.nn_edges):
                    thxx2 = theta2_xx_A if (e % 2 == 0) else theta2_xx_B
                    thyy2 = theta2_yy_A if (e % 2 == 0) else theta2_yy_B
                    qml.IsingXX(phi=thxx2, wires=[i, j])
                    qml.IsingYY(phi=thyy2, wires=[i, j])

        # No measurements here; handled by the VQE workflow outside this ansatz.
