from typing import List, Tuple, Optional, cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math


class SBJS2PEAnsatz(BaseVQEAnsatz):
    """SBJ-S2-PE (Second-Order Backflow with Spin-Adapted Spatial Jastrow and Paired OV Exchange).

    This ansatz uses a second-order BCH sandwich per block around a mixer that
    combines OV exchanges and paired (seniority-zero) exchanges, together with a
    spin-adapted spatial Jastrow built from ZZ couplings that preserve S^2.

    The circuit prepares the HF reference state and then applies B blocks:
        U_mix(Φ/2) · U_J(Γ/2) · U_mix(-Φ) · U_J(Γ/2) · U_mix(Φ/2).

    Hyperparameters default to values expected to work well across small molecules.

    Args:
        device: target device
        hamiltonian: molecular Hamiltonian (only allowed get_* methods are used)
        blocks: number of second-order sandwich blocks (B)
        k_edge: max OV edges per occupied spatial orbital for U_OV
        c_pair: paired OV ratio per occupied (P = ceil(c_pair * n_occ))
        distances: explicit distance set D (spatial orbital separations). If None, defaults to [1,2,4] trimmed to system size
        layout: spin-orbital layout, currently 'interleaved' (pα=2p, pβ=2p+1)
        edge_threshold: kept for API completeness (not used without Fock data)
        distance_threshold: kept for API completeness (not used without Fock data)
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        blocks: int = 2,
        k_edge: int = 3,
        c_pair: float = 1.5,
        distances: Optional[List[int]] = None,
        layout: str = "interleaved",
        edge_threshold: float = 0.03,
        distance_threshold: float = 1e-3,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # Basic sizes
        self.n_qubits: int = self.hamiltonian.get_n_qubits()
        self.n_spin_orb: int = self.hamiltonian.get_spin_orbitals()
        # Align to device wires
        if self.n_spin_orb != self.n_qubits:
            # Use the minimum to be safe if a discrepancy appears
            self.n_spin_orb = min(self.n_spin_orb, self.n_qubits)
        self.n_spatial: int = self.n_spin_orb // 2

        # Electron counts (closed-shell by default if even electrons)
        nelec_total: int = self.hamiltonian.get_electrons()
        n_alpha: int = min((nelec_total + 1) // 2, self.n_spatial)
        n_beta: int = min(nelec_total // 2, self.n_spatial)
        self.n_occ_spatial: int = min(n_alpha, n_beta)  # closed-shell core

        # Store hyperparameters
        self.blocks: int = max(1, int(blocks))
        self.k_edge: int = max(0, int(k_edge))
        self.c_pair: float = max(0.0, float(c_pair))
        self.layout: str = layout
        self.edge_threshold: float = float(edge_threshold)
        self.distance_threshold: float = float(distance_threshold)

        # Spin-orbital wire mapping (interleaved)
        self._alpha = lambda p: 2 * p
        self._beta = lambda p: 2 * p + 1

        # Prepare HF bitstring (|HF>) in the chosen layout
        self.hf_state = self._build_hf_state(n_alpha=n_alpha, n_beta=n_beta)

        # Distance set D (fallback to {1,2,4} trimmed by system size)
        if distances is None:
            default_D = [1, 2, 4]
        else:
            default_D = list(sorted({d for d in distances if isinstance(d, int) and d > 0}))
        self.D: List[int] = [d for d in default_D if d < self.n_spatial]

        # Construct OV edges (spatial pairs i in O, a in V) using nearest-index heuristic
        self.ov_edges: List[Tuple[int, int]] = self._build_ov_edges()
        # Construct paired OV targets (subset of i->a), prioritizing nearest index distance
        self.paired_edges: List[Tuple[int, int]] = self._build_paired_edges()

        # Edge-coloring (matchings) for parallel application without wire conflicts (by spatial indices)
        self.ov_layers: List[List[Tuple[int, int]]] = self._greedy_matchings(self.ov_edges)
        self.pair_layers: List[List[Tuple[int, int]]] = self._greedy_matchings(self.paired_edges)

        # Parameter accounting per block
        self.E_ov: int = len(self.ov_edges)
        self.P_pair: int = len(self.paired_edges)
        self.D_count: int = len(self.D)
        self.block_n_params: int = 2 * self.E_ov + self.P_pair + self.D_count

        # Total parameters for all blocks
        self.n_params = self.blocks * self.block_n_params

    def _build_hf_state(self, n_alpha: int, n_beta: int):
        bits = [0] * self.n_spin_orb
        for p in range(n_alpha):
            if 2 * p < self.n_spin_orb:
                bits[self._alpha(p)] = 1
        for p in range(n_beta):
            if 2 * p + 1 < self.n_spin_orb:
                bits[self._beta(p)] = 1
        return qml.numpy.array(bits, dtype=int)

    def _build_ov_edges(self) -> List[Tuple[int, int]]:
        edges: List[Tuple[int, int]] = []
        n_occ = self.n_occ_spatial
        n_virt_start = n_occ
        if self.k_edge == 0 or n_occ == 0 or self.n_spatial - n_virt_start <= 0:
            return edges
        for i in range(n_occ):
            # Candidate virtuals ranked by |a - i|, then by a
            candidates = list(range(n_virt_start, self.n_spatial))
            candidates.sort(key=lambda a: (abs(a - i), a))
            keep = candidates[: self.k_edge]
            for a in keep:
                edges.append((i, a))
        # Deduplicate while preserving order
        seen = set()
        uniq: List[Tuple[int, int]] = []
        for e in edges:
            if e not in seen:
                uniq.append(e)
                seen.add(e)
        return uniq

    def _build_paired_edges(self) -> List[Tuple[int, int]]:
        # Number of paired targets
        P_target = int(math.ceil(self.c_pair * max(0, self.n_occ_spatial)))
        if P_target <= 0:
            return []
        # Prioritize nearest-distance OV edges first
        ranked = sorted(self._build_all_pairs_from_ov(self.ov_edges), key=lambda x: (abs(x[1] - x[0]), x[0], x[1]))
        # Fallback to nearest i->a if OV empty
        if not ranked:
            for i in range(self.n_occ_spatial):
                for a in range(self.n_occ_spatial, self.n_spatial):
                    ranked.append((i, a))
            ranked.sort(key=lambda x: (abs(x[1] - x[0]), x[0], x[1]))
        # Select top P_target distinct pairs
        pairs: List[Tuple[int, int]] = []
        seen = set()
        for e in ranked:
            if e in seen:
                continue
            pairs.append(e)
            seen.add(e)
            if len(pairs) >= P_target:
                break
        return pairs

    @staticmethod
    def _build_all_pairs_from_ov(edges: List[Tuple[int, int]]) -> List[Tuple[int, int]]:
        return list(edges)

    @staticmethod
    def _greedy_matchings(edges: List[Tuple[int, int]]) -> List[List[Tuple[int, int]]]:
        remaining = list(edges)
        layers: List[List[Tuple[int, int]]] = []
        while remaining:
            used = set()
            layer: List[Tuple[int, int]] = []
            rest: List[Tuple[int, int]] = []
            for (i, a) in remaining:
                if (i not in used) and (a not in used):
                    layer.append((i, a))
                    used.add(i)
                    used.add(a)
                else:
                    rest.append((i, a))
            layers.append(layer)
            remaining = rest
        return layers

    def _apply_exchange(self, w1: int, w2: int, theta: float, phi: float) -> None:
        # Relative phase then number-conserving exchange
        if phi != 0.0:
            qml.RZ(phi=phi, wires=w1)
            qml.RZ(phi=-phi, wires=w2)
        qml.SingleExcitation(phi=theta, wires=[w1, w2])

    def _apply_ov_mixer(self, params_block: qml.numpy.ndarray, scale: float, sign: float) -> None:
        # OV exchanges: two parameters per edge (theta, phi), tied across spins
        for layer in self.ov_layers:
            for (i, a) in layer:
                idx = self._ov_index(i, a)
                theta = sign * scale * params_block[2 * idx]
                phi = sign * scale * params_block[2 * idx + 1]
                # alpha
                self._apply_exchange(self._alpha(i), self._alpha(a), theta, phi)
                # beta
                self._apply_exchange(self._beta(i), self._beta(a), theta, phi)
        # Paired OV channel: one angle per spatial pair (no phase)
        base = 2 * self.E_ov
        for layer in self.pair_layers:
            for (i, a) in layer:
                k = self._pair_index(i, a)
                vartheta = sign * scale * params_block[base + k]
                # Apply tied spin exchanges (seniority-zero)
                self._apply_exchange(self._alpha(i), self._alpha(a), vartheta, 0.0)
                self._apply_exchange(self._beta(i), self._beta(a), vartheta, 0.0)

    def _apply_spatial_jastrow(self, params_block: qml.numpy.ndarray, scale: float) -> None:
        # Spin-adapted Jastrow: for each distance d in D, one shared angle gamma_d
        base = 2 * self.E_ov + self.P_pair
        for t, d in enumerate(self.D):
            gamma = scale * params_block[base + t]
            if gamma == 0.0:
                continue
            # For all spatial pairs |p-q| = d
            for p in range(self.n_spatial - d):
                q = p + d
                # Decompose exp(-i gamma (Zpα+Zpβ)(Zqα+Zqβ)) into 4 commuting ZZ terms
                # Each exp(-i gamma Z_i Z_j) corresponds to IsingZZ(phi=2*gamma)
                qml.IsingZZ(phi=2.0 * gamma, wires=[self._alpha(p), self._alpha(q)])
                qml.IsingZZ(phi=2.0 * gamma, wires=[self._alpha(p), self._beta(q)])
                qml.IsingZZ(phi=2.0 * gamma, wires=[self._beta(p), self._alpha(q)])
                qml.IsingZZ(phi=2.0 * gamma, wires=[self._beta(p), self._beta(q)])

    def _ov_index(self, i: int, a: int) -> int:
        # Map (i,a) to index in self.ov_edges
        # Assumes (i,a) exists
        return self.ov_edges.index((i, a))

    def _pair_index(self, i: int, a: int) -> int:
        return self.paired_edges.index((i, a))

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the SBJ-S2-PE ansatz circuit.

        Args:
            params (qml.numpy.ndarray): shape (n_params,). Parameters are ordered per block as
                [OV: (theta_0, phi_0, theta_1, phi_1, ...), Pairs: (vartheta_0, ...), Jastrow: (gamma_d0, ...)].
        """
        # Prepare HF reference
        qml.BasisState(state=self.hf_state, wires=list(range(self.n_spin_orb)))

        if self.block_n_params == 0:
            return

        # Apply B blocks with symmetric second-order sandwich
        for b in range(self.blocks):
            base = b * self.block_n_params
            block_params = params[base : base + self.block_n_params]

            # U_mix(+Φ/2)
            self._apply_ov_mixer(params_block=block_params, scale=0.5, sign=+1.0)
            # U_J(Γ/2)
            self._apply_spatial_jastrow(params_block=block_params, scale=0.5)
            # U_mix(-Φ)
            self._apply_ov_mixer(params_block=block_params, scale=1.0, sign=-1.0)
            # U_J(Γ/2)
            self._apply_spatial_jastrow(params_block=block_params, scale=0.5)
            # U_mix(+Φ/2)
            self._apply_ov_mixer(params_block=block_params, scale=0.5, sign=+1.0)
