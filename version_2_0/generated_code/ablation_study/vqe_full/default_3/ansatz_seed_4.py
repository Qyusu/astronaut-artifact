from typing import cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
from typing import List, Tuple, Optional, Dict
import numpy as np
import math


class HSACG(BaseVQEAnsatz):
    """Hamiltonian-Sketched Alternating Commuting Groups (HS-ACG).

    This implementation forms two families of commuting groups per layer:
      - Diagonal groups (ZZ-like terms)
      - Off-diagonal groups (XY flip-flop terms)

    Each group is assigned a single parameter per layer. By default, one two-qubit pair
    is selected per group (keeping O(N) gates per layer). If a weight matrix is provided,
    it guides pair importance and optionally scales the generated rotations.

    Args:
        device: Backend device wrapper.
        hamiltonian: Molecular Hamiltonian (only get_* methods are used).
        beta: Group budget scaling; total groups per layer G = round(beta * N / 2), min 2. Default 1.0.
        L: Number of layers. If None, set by diag/off weight imbalance (2 or 3). Default None.
        weight_matrix: Optional (N x N) symmetric guidance matrix; diagonal ignored. Default None.
        scale_by_weight: If True, gate angles are scaled by the pair weight. Default True.
        alternate_group_order: Rotate groups across layers to diversify ordering. Default True.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        beta: float = 1.0,
        L: Optional[int] = None,
        weight_matrix: Optional[np.ndarray] = None,
        scale_by_weight: bool = True,
        alternate_group_order: bool = True,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # System sizes
        self.n_qubits: int = int(self.hamiltonian.get_n_qubits())
        n_active_elec = self.hamiltonian.get_active_electrons()
        n_total_elec = self.hamiltonian.get_electrons()
        ne = n_active_elec if n_active_elec is not None and n_active_elec > 0 else n_total_elec
        self.n_elec: int = int(ne) if ne is not None else 0
        self.n_elec = int(max(0, min(self.n_elec, self.n_qubits)))

        # Hyperparameters
        self.beta: float = float(beta)
        self.scale_by_weight: bool = bool(scale_by_weight)
        self.alternate_group_order: bool = bool(alternate_group_order)

        # Guidance weights
        self._W: np.ndarray = self._build_weights(weight_matrix)

        # Build candidate pair list sorted by weight (descending)
        self._pairs_sorted: List[Tuple[float, int, int]] = self._sorted_pairs(self._W)

        # Determine group counts
        G_total = int(max(2, round(self.beta * max(1, self.n_qubits) / 2))) if self.n_qubits > 1 else 0
        G_diag = max(1, G_total // 2) if G_total > 0 else 0
        G_off = max(1, G_total - G_diag) if G_total > 0 else 0

        # Select groups (one pair per group by default)
        self.groups_diag: List[Dict] = self._select_groups(G_diag, prefer="diag") if G_diag > 0 else []
        self.groups_off: List[Dict] = self._select_groups(G_off, prefer="off", used=set((g["pair"][0], g["pair"][1]) for g in self.groups_diag)) if G_off > 0 else []

        # Auto-select L if needed based on imbalance
        if L is None:
            w_diag = float(sum(g["weight"] for g in self.groups_diag))
            w_off = float(sum(g["weight"] for g in self.groups_off))
            denom = w_diag + w_off + 1e-12
            imbalance = abs(w_off - w_diag) / denom
            self.L: int = 2 + (1 if imbalance > 0.3 else 0)
            self.L = int(min(4, max(1, self.L)))
        else:
            self.L = int(max(1, L))

        # Parameter count
        self.groups_per_layer = len(self.groups_diag) + len(self.groups_off)
        self.params_per_layer: int = self.groups_per_layer
        self.n_params = self.L * self.params_per_layer

    def _build_weights(self, weight_matrix: Optional[np.ndarray]) -> np.ndarray:
        N = self.n_qubits
        W = np.zeros((N, N), dtype=float)
        if N <= 1:
            return W
        if weight_matrix is not None and isinstance(weight_matrix, np.ndarray) and weight_matrix.shape == (N, N):
            W = 0.5 * (weight_matrix.astype(float) + weight_matrix.astype(float).T)
            np.fill_diagonal(W, 0.0)
            return W
        # Default heuristic: nearer pairs are stronger
        for i in range(N):
            for j in range(i + 1, N):
                w = 1.0 / (1.0 + abs(i - j))
                W[i, j] = w
                W[j, i] = w
        np.fill_diagonal(W, 0.0)
        return W

    def _sorted_pairs(self, W: np.ndarray) -> List[Tuple[float, int, int]]:
        N = W.shape[0]
        pairs: List[Tuple[float, int, int]] = []
        for i in range(N):
            for j in range(i + 1, N):
                w = float(W[i, j])
                if w > 0.0:
                    pairs.append((w, i, j))
        pairs.sort(key=lambda x: x[0], reverse=True)
        return pairs

    def _select_groups(self, G: int, prefer: str, used: Optional[set] = None) -> List[Dict]:
        """Select G groups, each containing a single two-qubit pair.

        prefer: 'diag' or 'off' (for metadata only).
        """
        groups: List[Dict] = []
        if G <= 0:
            return groups
        if used is None:
            used = set()
        for (w, i, j) in self._pairs_sorted:
            key = (i, j)
            if key in used:
                continue
            groups.append({"type": prefer, "pair": (i, j), "weight": abs(float(w))})
            used.add(key)
            if len(groups) >= G:
                break
        # If not enough, fill with nearest-neighbor leftovers
        N = self.n_qubits
        if len(groups) < G:
            for a in range(N - 1):
                key = (a, a + 1)
                if key in used:
                    continue
                groups.append({"type": prefer, "pair": key, "weight": 1.0})
                used.add(key)
                if len(groups) >= G:
                    break
        return groups

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define HS-ACG circuit.

        Parameter order per layer: all diagonal groups then all off-diagonal groups.
        Each group carries one parameter used for its associated pair (scaled by weight if enabled).
        """
        N = self.n_qubits
        if N == 0:
            return

        # Hartree–Fock reference (fill lowest spin-orbitals)
        occ = [1] * int(min(self.n_elec, N)) + [0] * int(max(0, N - min(self.n_elec, N)))
        qml.BasisState(state=occ, wires=list(range(N)))

        if self.params_per_layer == 0:
            return

        p_idx = 0
        nd = len(self.groups_diag)
        noff = len(self.groups_off)

        for layer in range(self.L):
            # Optional rotation of group order to add diversity
            diag_indices = list(range(nd))
            off_indices = list(range(noff))
            if self.alternate_group_order and nd > 0:
                sh = layer % nd
                diag_indices = diag_indices[sh:] + diag_indices[:sh]
            if self.alternate_group_order and noff > 0:
                sh = layer % noff
                off_indices = off_indices[sh:] + off_indices[:sh]

            # Diagonal (ZZ-like) groups
            for gi in diag_indices:
                theta = params[p_idx]
                p_idx += 1
                i, j = self.groups_diag[gi]["pair"]
                w = self.groups_diag[gi]["weight"] if self.scale_by_weight else 1.0
                qml.IsingZZ(phi=2.0 * w * theta, wires=(i, j))

            # Off-diagonal (XY flip-flop) groups
            for gi in off_indices:
                theta = params[p_idx]
                p_idx += 1
                i, j = self.groups_off[gi]["pair"]
                w = self.groups_off[gi]["weight"] if self.scale_by_weight else 1.0
                qml.IsingXY(phi=-2.0 * w * theta, wires=(i, j))
        # End of circuit