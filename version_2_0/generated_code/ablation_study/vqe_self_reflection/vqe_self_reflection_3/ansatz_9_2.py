from typing import cast, Dict, List, Optional, Tuple

import math
import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class EdgeEchoPairTreeSu2MixerAnsatz(BaseVQEAnsatz):
    """EDGE‑ECHO + Untied Pair‑Ring → Pair‑Tree Booster + Global SU(2)‑Equivariant Mixer (pre‑Jastrow) + U_on.

    The circuit structure (device-size independent):
      |HF> → U_fiber → U_core(two-colored NN, spin-adapted) → U_XY_echo(edge) → U_pair,ring(untied)
             → U_pair,tree(level-tied) → U_mix^{SU(2)}(S stages) → U_on(irrep-tied surrogate)
             → U_JLap^(1) → [for l=2..L: U_AXY^(l) → U_pair^(l) → U_JLap^(l)]

    Number and Sz are conserved. Only MolecularHamiltonian.get_* methods are used.

    Args:
        device: wrapped device
        hamiltonian: MolecularHamiltonian
        L: total layers (>=1). Default 2.
        S: butterfly mixer stages. If None: 3 if n_qubits>40 else 2.
        L_tree: pair-tree levels. If None: 2 if n_spatial>6 else 1.
        Dmax: Jastrow distance depth. If None: min(3, ceil(log2(n_spatial)))
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        L: int = 2,
        S: Optional[int] = None,
        L_tree: Optional[int] = None,
        Dmax: Optional[int] = None,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)
        self.n_qubits: int = int(self.hamiltonian.get_n_qubits())
        # spatial orbitals assumed interleaved spin mapping: (2k -> alpha, 2k+1 -> beta)
        self.n_spatial: int = max(0, self.n_qubits // 2)

        # Hyperparameters with robust defaults
        if L is None or L < 1:
            L = 2
        self.L: int = int(L)

        if S is None:
            S = 3 if self.n_qubits > 40 else 2
        self.S: int = max(1, int(S))

        if L_tree is None:
            L_tree = 2 if self.n_spatial > 6 else 1
        self.L_tree: int = max(0, int(L_tree))

        if Dmax is None:
            Dmax = (
                min(3, int(math.ceil(math.log2(self.n_spatial))) if self.n_spatial > 1 else 1)
            )
        self.Dmax: int = max(1, int(Dmax))

        # Wire lists
        self.wires: List[int] = list(range(self.n_qubits))

        # Build spatial NN backbone and two-coloring
        self.nn_edges_spatial: List[Tuple[int, int]] = self._build_spatial_backbone()
        self.nn_edges_A, self.nn_edges_B = self._two_color_spatial(self.nn_edges_spatial)

        # SU(2)-equivariant mixer pairs (spatial) per stage
        self.mixer_pairs_spatial: List[List[Tuple[int, int]]] = [
            self._butterfly_pairs_for_stage_spatial(s) for s in range(self.S)
        ]

        # Pair ring edges (spatial consecutive pairs) for DoubleExcitation
        self.pair_ring_edges_spatial: List[Tuple[int, int]] = [
            (k, k + 1) for k in range(max(0, self.n_spatial - 1))
        ]

        # Pair tree edges per level (balanced log chords)
        self.tree_edges_levels: List[List[Tuple[int, int]]] = [
            self._tree_edges_for_level(level) for level in range(self.L_tree)
        ]

        # Jastrow distance bins over spatial alpha wires
        self.jastrow_distances: List[int] = self._build_jastrow_distances(self.Dmax)
        self.n_bins: int = len(self.jastrow_distances)

        # Parameter bookkeeping
        idx = 0
        # U_fiber: per-qubit phases
        self.slice_fiber = slice(idx, idx + self.n_qubits)
        idx += self.n_qubits

        # U_core: two colors
        self.idx_core_A = idx
        idx += 1
        self.idx_core_B = idx
        idx += 1

        # U_XY_echo(edge): per NN spatial edge + global betas
        self.n_nn_edges = len(self.nn_edges_spatial)
        self.slice_xy_theta_1 = slice(idx, idx + self.n_nn_edges)
        idx += self.n_nn_edges
        self.idx_beta1 = idx
        idx += 1
        self.idx_tbeta1 = idx
        idx += 1

        # U_pair,ring: untied per edge
        self.n_pair_ring = len(self.pair_ring_edges_spatial)
        self.slice_pair_ring = slice(idx, idx + self.n_pair_ring)
        idx += self.n_pair_ring

        # U_pair,tree: one zeta per level
        self.slice_pair_tree = slice(idx, idx + self.L_tree)
        idx += self.L_tree

        # U_mix^{SU(2)}: one kappa per stage
        self.slice_kappa = slice(idx, idx + self.S)
        idx += self.S

        # U_on: two tied (even/odd spatial index) onsite singlet phases
        self.idx_eta_even = idx
        idx += 1
        self.idx_eta_odd = idx
        idx += 1

        # U_JLap^(1): n_bins parameters
        self.slice_phi_l1 = slice(idx, idx + self.n_bins)
        idx += self.n_bins

        # Post-mix layers (l = 2..L): AXY (per nn edge), Pair (per ring edge), Jastrow (bins)
        self.slices_xy_layers: List[slice] = []
        self.slices_pair_layers: List[slice] = []
        self.slices_phi_layers: List[slice] = []
        for _ in range(max(0, self.L - 1)):
            s_xy = slice(idx, idx + self.n_nn_edges)
            idx += self.n_nn_edges
            self.slices_xy_layers.append(s_xy)

            s_pr = slice(idx, idx + self.n_pair_ring)
            idx += self.n_pair_ring
            self.slices_pair_layers.append(s_pr)

            s_phi = slice(idx, idx + self.n_bins)
            idx += self.n_bins
            self.slices_phi_layers.append(s_phi)

        self.n_params = idx

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the ansatz circuit.

        Args:
            params (qml.numpy.ndarray): parameters to be optimized. The shape is (n_params,).
        """
        # Hartree-Fock reference: occupy first nelec qubits
        nelec = int(self.hamiltonian.get_electrons())
        nelec = max(0, min(nelec, self.n_qubits))
        for w in range(nelec):
            qml.PauliX(wires=w)

        # U_fiber: local Z phases (small hardware depth)
        gammas = params[self.slice_fiber]
        for w, g in enumerate(gammas):
            qml.RZ(phi=g, wires=w)

        # U_core: two-colored NN spin-adapted orbital rotations
        theta_core_a = params[self.idx_core_A]
        theta_core_b = params[self.idx_core_B]
        for (p, q) in self.nn_edges_A:
            self._orbital_rotation(phi=theta_core_a, p=p, q=q)
        for (p, q) in self.nn_edges_B:
            self._orbital_rotation(phi=theta_core_b, p=p, q=q)

        # U_XY_echo(edge): per-edge spin-adapted rotation echoed by global ZZ on alpha wires
        theta_edges = params[self.slice_xy_theta_1]
        beta1 = params[self.idx_beta1]
        tbeta1 = params[self.idx_tbeta1]
        for e_idx, (p, q) in enumerate(self.nn_edges_spatial):
            pa = 2 * p
            qa = 2 * q
            if pa < self.n_qubits and qa < self.n_qubits:
                qml.IsingZZ(phi=beta1, wires=[pa, qa])
            self._orbital_rotation(phi=theta_edges[e_idx], p=p, q=q)
            if pa < self.n_qubits and qa < self.n_qubits:
                qml.IsingZZ(phi=tbeta1, wires=[pa, qa])

        # U_pair,ring: untied DoubleExcitation per consecutive spatial pair
        varphi_ring = params[self.slice_pair_ring]
        for j, (p, q) in enumerate(self.pair_ring_edges_spatial):
            self._pair_exchange(phi=varphi_ring[j], p=p, q=q)

        # U_pair,tree: level-tied DoubleExcitation over log-chords
        zetas = params[self.slice_pair_tree]
        for level, edges in enumerate(self.tree_edges_levels):
            if level < len(zetas):
                z = zetas[level]
                for (p, q) in edges:
                    self._pair_exchange(phi=z, p=p, q=q)

        # U_mix^{SU(2)}: SU(2)-equivariant butterfly orbital rotations (identical on alpha,beta)
        kappas = params[self.slice_kappa]
        for s, pairs in enumerate(self.mixer_pairs_spatial):
            ks = kappas[s]
            for (p, q) in pairs:
                self._orbital_rotation(phi=ks, p=p, q=q)

        # U_on: onsite singlet phases (even/odd spatial index tied)
        eta_even = params[self.idx_eta_even]
        eta_odd = params[self.idx_eta_odd]
        for p in range(self.n_spatial):
            a = 2 * p
            b = a + 1
            if b < self.n_qubits:
                eta = eta_even if (p % 2 == 0) else eta_odd
                qml.IsingZZ(phi=eta, wires=[a, b])

        # U_JLap^(1): sparse Jastrow by spatial distance bins (alpha wires)
        phi1 = params[self.slice_phi_l1]
        self._apply_jastrow_layer(phi_bins=phi1)

        # Post-mix layers (l=2..L)
        for layer in range(max(0, self.L - 1)):
            thetas_l = params[self.slices_xy_layers[layer]]
            varphi_l = params[self.slices_pair_layers[layer]]
            phil = params[self.slices_phi_layers[layer]]

            # U_AXY^(l): per-edge spin-adapted Givens
            for e_idx, (p, q) in enumerate(self.nn_edges_spatial):
                self._orbital_rotation(phi=thetas_l[e_idx], p=p, q=q)

            # U_pair^(l): ring edges again
            for j, (p, q) in enumerate(self.pair_ring_edges_spatial):
                self._pair_exchange(phi=varphi_l[j], p=p, q=q)

            # U_JLap^(l)
            self._apply_jastrow_layer(phi_bins=phil)

    # -----------------
    # Internal builders and primitives
    # -----------------
    def _build_spatial_backbone(self) -> List[Tuple[int, int]]:
        # Chain backbone over spatial orbitals
        return [(k, k + 1) for k in range(max(0, self.n_spatial - 1))]

    def _two_color_spatial(
        self, edges: List[Tuple[int, int]]
    ) -> Tuple[List[Tuple[int, int]], List[Tuple[int, int]]]:
        a: List[Tuple[int, int]] = []
        b: List[Tuple[int, int]] = []
        for (p, q) in edges:
            (a if (p % 2 == 0) else b).append((p, q))
        return a, b

    def _butterfly_pairs_for_stage_spatial(self, s: int) -> List[Tuple[int, int]]:
        # FFT-like bit-reversed butterfly over spatial indices
        pairs: List[Tuple[int, int]] = []
        step = 1 << (s + 1)
        half = 1 << s
        if step <= 0 or self.n_spatial <= 1:
            return pairs
        for start in range(0, self.n_spatial, step):
            for j in range(half):
                i = start + j
                k = i + half
                if i < self.n_spatial and k < min(start + step, self.n_spatial):
                    pairs.append((i, k))
        return pairs

    def _tree_edges_for_level(self, level: int) -> List[Tuple[int, int]]:
        # Binary tree chords with stride = 2^(level+1)
        edges: List[Tuple[int, int]] = []
        stride = 1 << (level + 1)
        if stride <= 1:
            return edges
        for start in range(0, self.n_spatial - stride, stride):
            p = start
            q = start + stride
            if q < self.n_spatial:
                edges.append((p, q))
        return edges

    def _build_jastrow_distances(self, Dmax: int) -> List[int]:
        ds: List[int] = []
        if self.n_spatial > 1:
            ds.append(1)
        pow_val = 1
        for _ in range(max(0, Dmax - 1)):
            pow_val *= 2
            if pow_val < self.n_spatial:
                ds.append(pow_val)
        return sorted(set(ds))

    def _orbital_rotation(self, phi: float, p: int, q: int) -> None:
        # Spin-adapted SU(2)-equivariant single-particle mixer: identical angle on alpha,beta
        a_p = 2 * p
        b_p = a_p + 1
        a_q = 2 * q
        b_q = a_q + 1
        if b_q < self.n_qubits:
            qml.OrbitalRotation(phi=phi, wires=[a_p, b_p, a_q, b_q])

    def _pair_exchange(self, phi: float, p: int, q: int) -> None:
        # Seniority-zero pair exchange between spatial orbitals p and q
        a_p = 2 * p
        b_p = a_p + 1
        a_q = 2 * q
        b_q = a_q + 1
        if b_q < self.n_qubits:
            qml.DoubleExcitation(phi=phi, wires=[a_p, b_p, a_q, b_q])

    def _apply_jastrow_layer(self, phi_bins) -> None:
        # Diagonal ZZ phases tied by spatial distance bins on alpha wires
        for b_idx, d in enumerate(self.jastrow_distances):
            phi = phi_bins[b_idx]
            for p in range(self.n_spatial - d):
                q = p + d
                pa = 2 * p
                qa = 2 * q
                if qa < self.n_qubits:
                    qml.IsingZZ(phi=phi, wires=[pa, qa])
