from typing import cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
from typing import List, Tuple, Optional
import numpy as np


class SPHEA(BaseVQEAnsatz):
    """Spin-Projected Particle-Conserving HEA with Ancilla Flags (SP-HEA).

    Layer order per L:
      1) XY exchange on a ring or screened edges
      2) Onsite phases RZ
      3) Spin quasi-projection (ancilla-controlled ZZ and optional controlled XY)

    Args:
        device: Backend device wrapper.
        hamiltonian: Molecular Hamiltonian (only get_* methods are used).
        L: Number of layers. Default 3; for open-shell (odd electron) default 4.
        entangler_pattern: 'ring' (default) or 'screened'.
        include_phase_layer: Whether to include per-qubit RZ after XY. Default True.
        use_ancilla: If True and ancilla_wire provided, use controlled projector. Otherwise fallback to uncontrolled projector. Default True.
        ancilla_wire: Wire index for ancilla. If None, projector uses uncontrolled ZZ/XY fallback. Default None.
        alpha_screen: Edge budget factor if pattern='screened'; selects M=int(alpha_screen*N) XY pairs. Default 1.0.
        alpha_s: Fraction of N for controlled-XY links in projector (K_xx=int(alpha_s*N)). Default 0.25.
        use_controlled_xy: Enable controlled-XY links in projector. Default: True for open-shell (odd electrons), else False.
        spin_trotter_steps: M in the Trotterized projector. Default 1.
        spin_proj_scale: Global scale c multiplying phi/M inside projector. Default 1.0.
        weight_matrix: Optional (N x N) symmetric weights guiding screened edges and projector links; diagonal ignored.
        scale_by_weight: Scale projector controlled-XY angles by pair weight. Default True.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        L: Optional[int] = None,
        entangler_pattern: str = "ring",
        include_phase_layer: bool = True,
        use_ancilla: bool = True,
        ancilla_wire: Optional[int] = None,
        alpha_screen: float = 1.0,
        alpha_s: float = 0.25,
        use_controlled_xy: Optional[bool] = None,
        spin_trotter_steps: int = 1,
        spin_proj_scale: float = 1.0,
        weight_matrix: Optional[np.ndarray] = None,
        scale_by_weight: bool = True,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # Sizes
        self.n_qubits: int = int(self.hamiltonian.get_n_qubits())
        n_active_elec = self.hamiltonian.get_active_electrons()
        n_total_elec = self.hamiltonian.get_electrons()
        ne = n_active_elec if n_active_elec is not None and n_active_elec > 0 else n_total_elec
        self.n_elec: int = int(ne) if ne is not None else 0
        self.n_elec = int(max(0, min(self.n_elec, self.n_qubits)))

        # Hyperparameters
        self.entangler_pattern: str = entangler_pattern if entangler_pattern in {"ring", "screened"} else "ring"
        self.include_phase_layer: bool = bool(include_phase_layer)
        self.use_ancilla: bool = bool(use_ancilla)
        self.ancilla_wire: Optional[int] = int(ancilla_wire) if ancilla_wire is not None else None
        self.alpha_screen: float = float(alpha_screen)
        self.alpha_s: float = float(alpha_s)
        self.spin_trotter_steps: int = max(1, int(spin_trotter_steps))
        self.spin_proj_scale: float = float(spin_proj_scale)
        self.scale_by_weight: bool = bool(scale_by_weight)

        # Auto-enable controlled XY for open-shell (odd electrons)
        if use_controlled_xy is None:
            self.use_controlled_xy: bool = (self.n_elec % 2 == 1)
        else:
            self.use_controlled_xy = bool(use_controlled_xy)

        # Auto-select L
        if L is None:
            self.L: int = 4 if (self.n_elec % 2 == 1) else 3
        else:
            self.L = int(max(1, L))

        # Guidance weights
        self._W: np.ndarray = self._build_weights(weight_matrix)

        # Build entangling XY edges
        self.xy_edges: List[Tuple[int, int]] = self._build_xy_edges()

        # Build same-spatial pairs (alpha-beta pairs) for projector
        self.ab_pairs: List[Tuple[int, int]] = self._alpha_beta_pairs()

        # Build controlled-XY projector links across different spatial orbitals
        self.proj_xy_pairs: List[Tuple[int, int]] = self._build_proj_xy_pairs()

        # Parameter counts per layer
        xy_params = len(self.xy_edges)
        rz_params = self.n_qubits if self.include_phase_layer else 0
        proj_params = 1  # one phi per layer
        self.params_per_layer: int = xy_params + rz_params + proj_params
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
        # Heuristic: nearer pairs stronger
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

    def _build_xy_edges(self) -> List[Tuple[int, int]]:
        N = self.n_qubits
        if N <= 1:
            return []
        if self.entangler_pattern == "ring":
            if N == 2:
                return [(0, 1)]
            return [(i, (i + 1) % N) for i in range(N)]
        # screened: take top M=int(alpha_screen*N) pairs
        pairs_sorted = self._sorted_pairs(self._W)
        M = int(max(1, round(self.alpha_screen * N)))
        M = min(M, len(pairs_sorted))
        return [(i, j) for (_, i, j) in pairs_sorted[:M]]

    def _alpha_beta_pairs(self) -> List[Tuple[int, int]]:
        # Assume spin-orbital ordering (alpha, beta) per spatial orbital: (2k, 2k+1)
        pairs: List[Tuple[int, int]] = []
        for k in range(self.n_qubits // 2):
            i = 2 * k
            j = 2 * k + 1
            if j < self.n_qubits:
                pairs.append((i, j))
        return pairs

    def _build_proj_xy_pairs(self) -> List[Tuple[int, int]]:
        if not self.use_controlled_xy or self.n_qubits <= 2:
            return []
        # Select K=int(alpha_s*N) strongest inter-spatial pairs excluding alpha-beta pairs
        K = int(max(0, round(self.alpha_s * self.n_qubits)))
        if K == 0:
            return []
        ab_set = set(self.ab_pairs)
        pairs_sorted = self._sorted_pairs(self._W)
        selected: List[Tuple[int, int]] = []
        used = set()
        for (_, i, j) in pairs_sorted:
            key = (i, j)
            if key in ab_set:
                continue
            if (i in used) or (j in used):
                continue
            selected.append((i, j))
            used.add(i)
            used.add(j)
            if len(selected) >= K:
                break
        # Fallback to nearest-neighbor if none selected
        if not selected:
            for a in range(self.n_qubits - 1):
                key = (a, a + 1)
                if key in ab_set:
                    continue
                selected.append(key)
                if len(selected) >= K:
                    break
        return selected

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """SP-HEA circuit definition.

        Parameter order per layer:
          - XY entanglers on self.xy_edges (betas)
          - Per-qubit RZ (gammas) if enabled
          - Spin projector global angle phi
        """
        N = self.n_qubits
        if N == 0:
            return

        # Hartree–Fock reference state
        occ = [1] * int(min(self.n_elec, N)) + [0] * int(max(0, N - min(self.n_elec, N)))
        qml.BasisState(state=occ, wires=list(range(N)))

        if self.params_per_layer == 0:
            return

        p_idx = 0
        for layer in range(self.L):
            # XY exchange block
            for (i, j) in self.xy_edges:
                beta = params[p_idx]
                p_idx += 1
                qml.IsingXY(phi=-2.0 * beta, wires=(i, j))

            # Onsite phases
            if self.include_phase_layer:
                for w in range(N):
                    gamma = params[p_idx]
                    p_idx += 1
                    qml.RZ(phi=gamma, wires=w)

            # Spin quasi-projection (one global phi)
            phi = params[p_idx]
            p_idx += 1
            zeta = (self.spin_proj_scale * phi) / float(self.spin_trotter_steps)

            # Controlled ZZ on alpha-beta pairs (or fallback to uncontrolled)
            if self.use_ancilla and (self.ancilla_wire is not None):
                # Optional toggle for controlled-XY portion
                if self.use_controlled_xy and len(self.proj_xy_pairs) > 0:
                    qml.RY(phi=np.pi / 2.0, wires=self.ancilla_wire)
                for (i, j) in self.ab_pairs:
                    op = qml.IsingZZ(phi=2.0 * zeta, wires=(i, j))
                    qml.ctrl(op=op, control=self.ancilla_wire)
                # Controlled XY links (scaled by weights if requested)
                for (i, j) in self.proj_xy_pairs:
                    scale = float(self._W[i, j]) if self.scale_by_weight else 1.0
                    op_xy = qml.IsingXY(phi=-2.0 * (zeta * scale), wires=(i, j))
                    qml.ctrl(op=op_xy, control=self.ancilla_wire)
                if self.use_controlled_xy and len(self.proj_xy_pairs) > 0:
                    qml.RY(phi=-np.pi / 2.0, wires=self.ancilla_wire)
            else:
                # Fallback: uncontrolled ZZ on alpha-beta pairs using same zeta
                for (i, j) in self.ab_pairs:
                    qml.IsingZZ(phi=2.0 * zeta, wires=(i, j))
                # Optional uncontrolled XY links for mixing
                for (i, j) in self.proj_xy_pairs:
                    scale = float(self._W[i, j]) if self.scale_by_weight else 1.0
                    qml.IsingXY(phi=-2.0 * (zeta * scale), wires=(i, j))
        # End of circuit
