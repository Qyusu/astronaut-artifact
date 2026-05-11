from typing import cast, Dict, List, Optional, Tuple

import math
import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class EdgeEchoSpecRefinedAnsatz(BaseVQEAnsatz):
    """EDGE-ECHO-SPEC + PairRing→PairTree + Global Mixer + U_on + Sparse Jastrow (Refined)

    This ansatz implements a structured, number-conserving layered circuit:
      HF |→ U_fiber → U_core(two-colored NN) → U_XY_echo_spec → U_pair_ring → U_on → U_mix(butterfly)
           → U_JLap^(1) → [for l=2..L: U_AXY^(l) → U_pair^(l) → U_JLap^(l)]

    Design choices are independent of the number of qubits. Only get_* methods
    of MolecularHamiltonian are used, as required.

    Hyperparameters have robust defaults guided by the proposal:
      - L (layers after the initial Jastrow): default 2
      - S (butterfly mixer stages): default 2, promoted to 3 if n_qubits > 40
      - Dmax (Jastrow/log-chord distance depth): default min(3, ceil(log2(n_qubits)))
      - n_spec_classes (spectator distance classes): default 2 (distances 1 and 2)

    The total trainable parameter count n_params is computed in __init__.

    Args:
        device: QXMT device wrapper
        hamiltonian: MolecularHamiltonian (only get_* methods are used)
        L (int, optional): number of post-mix layers; default 2
        S (int, optional): mixer stages; if None, set to 3 for long chains (n_qubits>40), else 2
        Dmax (int, optional): maximum distance exponent for log-chord Jastrow; if None, set as described
        n_spec_classes (int, optional): spectator distance classes, default 2 (distances 1 and 2)
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        L: int = 2,
        S: Optional[int] = None,
        Dmax: Optional[int] = None,
        n_spec_classes: int = 2,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)
        self.n_qubits: int = int(self.hamiltonian.get_n_qubits())

        # Robust defaults
        if L is None or L < 1:
            L = 2
        self.L: int = L

        if S is None:
            S = 3 if self.n_qubits > 40 else 2
        self.S: int = max(1, int(S))

        if Dmax is None:
            Dmax = min(3, int(math.ceil(math.log2(self.n_qubits))) if self.n_qubits > 1 else 1)
        self.Dmax: int = max(1, int(Dmax))

        self.n_spec_classes: int = max(1, int(n_spec_classes))

        # Precompute wire sets and graph primitives
        self.wires: List[int] = list(range(self.n_qubits))
        self.nn_edges: List[Tuple[int, int]] = self._build_backbone_edges()
        self.nn_edges_color_A, self.nn_edges_color_B = self._two_color_edges(self.nn_edges)
        self.spectators: Dict[Tuple[int, int], Dict[int, List[int]]] = self._build_spectator_map(
            self.nn_edges
        )

        # Pair mapping: interpret consecutive pairs (2k, 2k+1) as on-site spin-pairs
        self.n_pairs: int = self.n_qubits // 2
        self.pair_edges: List[Tuple[int, int, int, int]] = self._build_pair_ring_edges()

        # Butterfly mixer pairs per stage
        self.butterfly_pairs: List[List[Tuple[int, int]]] = [
            self._butterfly_pairs_for_stage(s) for s in range(self.S)
        ]

        # Jastrow distance bins: [1, 2, 4, ..., up to Dmax], clipped by n_qubits
        self.jastrow_distances: List[int] = self._build_jastrow_distances(self.Dmax)
        self.n_bins: int = len(self.jastrow_distances)

        # Parameter bookkeeping and total count
        # Order of params:
        #  - U_fiber: gamma per qubit (n_qubits)
        #  - U_core: theta_core_A (1), theta_core_B (1)
        #  - U_XY_echo_spec: theta_edges (n_edges), beta1 (1), t_beta1 (1), beta_spec (n_spec_classes)
        #  - U_pair_ring: varphi_pair (n_pair_edges)
        #  - U_on: eta_even (1), eta_odd (1)
        #  - U_mix: kappa per stage (S)
        #  - U_JLap^(1): phi bins (n_bins)
        #  - For l in 2..L: [ U_AXY^(l): theta_edges (n_edges), U_pair^(l): varphi (n_pair_edges), U_JLap^(l): phi bins (n_bins) ]
        idx = 0
        self.slice_fiber = slice(idx, idx + self.n_qubits)
        idx += self.n_qubits

        self.idx_core_A = idx
        idx += 1
        self.idx_core_B = idx
        idx += 1

        self.n_edges = len(self.nn_edges)
        self.slice_xy_theta_1 = slice(idx, idx + self.n_edges)
        idx += self.n_edges
        self.idx_beta1 = idx
        idx += 1
        self.idx_tbeta1 = idx
        idx += 1
        self.slice_beta_spec = slice(idx, idx + self.n_spec_classes)
        idx += self.n_spec_classes

        self.n_pair_edges = len(self.pair_edges)
        self.slice_pair_ring = slice(idx, idx + self.n_pair_edges)
        idx += self.n_pair_edges

        self.idx_eta_even = idx
        idx += 1
        self.idx_eta_odd = idx
        idx += 1

        self.slice_kappa = slice(idx, idx + self.S)
        idx += self.S

        self.slice_phi_l1 = slice(idx, idx + self.n_bins)
        idx += self.n_bins

        # Post-mix layers (l=2..L)
        self.slices_xy_layers: List[slice] = []
        self.slices_pair_layers: List[slice] = []
        self.slices_phi_layers: List[slice] = []
        for _ in range(max(0, self.L - 1)):
            s_xy = slice(idx, idx + self.n_edges)
            idx += self.n_edges
            self.slices_xy_layers.append(s_xy)

            s_pr = slice(idx, idx + self.n_pair_edges)
            idx += self.n_pair_edges
            self.slices_pair_layers.append(s_pr)

            s_phi = slice(idx, idx + self.n_bins)
            idx += self.n_bins
            self.slices_phi_layers.append(s_phi)

        self.n_params = idx

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the ansatz circuit.

        Args:
            params (qml.numpy.ndarray): shape (n_params,). Do not reassign.
        """
        # 0) Prepare HF reference (fill first nelec qubits)
        nelec = int(self.hamiltonian.get_electrons())
        nelec = max(0, min(nelec, self.n_qubits))
        for w in range(nelec):
            qml.PauliX(wires=w)

        # 1) U_fiber: local Z phases per qubit
        gammas = params[self.slice_fiber]
        for w, g in enumerate(gammas):
            qml.RZ(phi=g, wires=w)

        # 2) U_core: two-colored NN SingleExcitation network
        theta_core_a = params[self.idx_core_A]
        theta_core_b = params[self.idx_core_B]
        for (p, q) in self.nn_edges_color_A:
            qml.SingleExcitation(phi=theta_core_a, wires=[p, q])
        for (p, q) in self.nn_edges_color_B:
            qml.SingleExcitation(phi=theta_core_b, wires=[p, q])

        # 3) U_XY_echo_spec on NN edges
        theta_edges = params[self.slice_xy_theta_1]
        beta1 = params[self.idx_beta1]
        tbeta1 = params[self.idx_tbeta1]
        beta_spec = params[self.slice_beta_spec]
        # Map spectator distances to beta_spec indices: class 1→idx0, 2→idx1, ...
        def spec_beta_for_dist(d: int) -> float:
            # clamp to available classes
            idx = max(1, min(self.n_spec_classes, d)) - 1
            return beta_spec[idx]

        for e_idx, (p, q) in enumerate(self.nn_edges):
            # spectators pre
            spec = self.spectators.get((p, q), {})
            for d, rs in spec.items():
                for r in rs:
                    qml.IsingZZ(phi=spec_beta_for_dist(d), wires=[r, p])
            # backbone ZZ, XY, backbone ZZ
            qml.IsingZZ(phi=beta1, wires=[p, q])
            qml.SingleExcitation(phi=theta_edges[e_idx], wires=[p, q])
            qml.IsingZZ(phi=tbeta1, wires=[p, q])
            # spectators post (echo with negative angle)
            for d, rs in spec.items():
                for r in rs:
                    qml.IsingZZ(phi=-spec_beta_for_dist(d), wires=[r, p])

        # 4) U_pair,ring: DoubleExcitation along pair ring
        varphi_ring = params[self.slice_pair_ring]
        for j, (a, b, c, d) in enumerate(self.pair_edges):
            qml.DoubleExcitation(phi=varphi_ring[j], wires=[a, b, c, d])

        # 5) U_on: onsite ZZ per pair with two tied parameters (even/odd pairs)
        eta_even = params[self.idx_eta_even]
        eta_odd = params[self.idx_eta_odd]
        for k in range(self.n_pairs):
            i = 2 * k
            if i + 1 < self.n_qubits:
                eta = eta_even if (k % 2 == 0) else eta_odd
                qml.IsingZZ(phi=eta, wires=[i, i + 1])

        # 6) U_mix: butterfly SingleExcitation with shared angle per stage
        kappas = params[self.slice_kappa]
        for s, pairs in enumerate(self.butterfly_pairs):
            ks = kappas[s]
            for (p, q) in pairs:
                qml.SingleExcitation(phi=ks, wires=[p, q])

        # 7) U_JLap^(1): sparse Jastrow tied by distance bins
        phi1 = params[self.slice_phi_l1]
        self._apply_jastrow_layer(phi_bins=phi1)

        # 8) Post-mix layers (l=2..L): AXY, Pair, Jastrow
        for layer in range(max(0, self.L - 1)):
            thetas_l = params[self.slices_xy_layers[layer]]
            varphi_l = params[self.slices_pair_layers[layer]]
            phi_l = params[self.slices_phi_layers[layer]]

            # AXY on NN edges
            for e_idx, (p, q) in enumerate(self.nn_edges):
                qml.SingleExcitation(phi=thetas_l[e_idx], wires=[p, q])

            # Pair layer
            for j, (a, b, c, d) in enumerate(self.pair_edges):
                qml.DoubleExcitation(phi=varphi_l[j], wires=[a, b, c, d])

            # Jastrow layer
            self._apply_jastrow_layer(phi_bins=phi_l)

    # -----------------
    # Helper builders
    # -----------------
    def _build_backbone_edges(self) -> List[Tuple[int, int]]:
        return [(i, i + 1) for i in range(self.n_qubits - 1)]

    def _two_color_edges(
        self, edges: List[Tuple[int, int]]
    ) -> Tuple[List[Tuple[int, int]], List[Tuple[int, int]]]:
        color_a: List[Tuple[int, int]] = []
        color_b: List[Tuple[int, int]] = []
        for (p, q) in edges:
            if p % 2 == 0:
                color_a.append((p, q))
            else:
                color_b.append((p, q))
        return color_a, color_b

    def _build_spectator_map(
        self, edges: List[Tuple[int, int]]
    ) -> Dict[Tuple[int, int], Dict[int, List[int]]]:
        # Choose up to one spectator per distance class relative to p
        specs: Dict[Tuple[int, int], Dict[int, List[int]]] = {}
        for (p, q) in edges:
            dmap: Dict[int, List[int]] = {}
            # distance class 1
            cand1 = []
            if p - 1 >= 0:
                cand1.append(p - 1)
            elif q + 1 < self.n_qubits:
                cand1.append(q + 1)
            if len(cand1) > 0 and self.n_spec_classes >= 1:
                dmap[1] = [cand1[0]]
            # distance class 2
            cand2 = []
            if p - 2 >= 0:
                cand2.append(p - 2)
            elif q + 2 < self.n_qubits:
                cand2.append(q + 2)
            if len(cand2) > 0 and self.n_spec_classes >= 2:
                dmap[2] = [cand2[0]]
            specs[(p, q)] = dmap
        return specs

    def _build_pair_ring_edges(self) -> List[Tuple[int, int, int, int]]:
        # Connect pair (2k,2k+1) to (2k+2,2k+3)
        edges: List[Tuple[int, int, int, int]] = []
        for k in range(self.n_pairs - 1):
            a = 2 * k
            b = a + 1
            c = 2 * (k + 1)
            d = c + 1
            if d < self.n_qubits:
                edges.append((a, b, c, d))
        return edges

    def _butterfly_pairs_for_stage(self, s: int) -> List[Tuple[int, int]]:
        pairs: List[Tuple[int, int]] = []
        step = 1 << (s + 1)
        half = 1 << s
        if step <= 0:
            return pairs
        for start in range(0, self.n_qubits, step):
            for j in range(half):
                i = start + j
                k = i + half
                if i < self.n_qubits and k < min(start + step, self.n_qubits):
                    pairs.append((i, k))
        return pairs

    def _build_jastrow_distances(self, Dmax: int) -> List[int]:
        ds: List[int] = []
        # include 1 always if possible
        if self.n_qubits > 1:
            ds.append(1)
        # add powers of two: 2, 4, 8, ... up to Dmax
        pow_val = 1
        for _ in range(max(0, Dmax - 1)):
            pow_val *= 2
            if pow_val < self.n_qubits:
                ds.append(pow_val)
        # unique and sorted
        ds = sorted(set(ds))
        return ds

    def _apply_jastrow_layer(self, phi_bins) -> None:
        # Apply IsingZZ tied by distance bins
        for b_idx, d in enumerate(self.jastrow_distances):
            phi = phi_bins[b_idx]
            # all pairs with |i-j| == d
            for i in range(self.n_qubits - d):
                j = i + d
                qml.IsingZZ(phi=phi, wires=[i, j])
