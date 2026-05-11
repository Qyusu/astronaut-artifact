from typing import List, Tuple, Dict, Optional, cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math


class DPTGOSPELAnsatz(BaseVQEAnsatz):
    """DPT-GOSPEL: Distance‑Binned, Paired, and Tied GOSPEL with Layer Sharing and a Circulant Booster.

    Number-preserving, spin-paired GOSPEL variant with distance-binned parameter tying for XY/ZZ
    exchanges, layer sharing via per-layer scalars, optional intra-orbital ZZ stabilizers, per-qubit
    phase layers, and a delocalizing circulant XY booster.

    The operator layout adapts automatically to the Hamiltonian size and does not depend on the
    physical device size. All trainable variables (params) are provided externally by the optimizer.

    Args:
        device (BaseDevice): QXMT device wrapper
        hamiltonian (MolecularHamiltonian): molecular Hamiltonian wrapper
        alpha_g (float, optional): operator budget factor, ~ceil(alpha_g * M) edges selected. Default 1.25.
        tau_pg (float, optional): projected-gradient threshold proxy (kept for API compatibility). Default 0.10.
        L_main (Optional[int], optional): number of repeated main layers. If None, set to 2 for M<=8 else 3.
        degree_cap (Optional[int], optional): max degree per spatial orbital in selected edge graph. Default 3.
        include_intra_zz (Optional[bool], optional): include intra-orbital ZZ stabilizers (treated as distance d=0
            in ZZ binning). If None, enabled for M<=12 else disabled. Default None.
        phase_layer (bool, optional): include per-qubit Z-phase layer in each main layer. Default True.
        circulant (bool, optional): append a delocalizing circulant XY layer. Default True.
        include_d3 (bool, optional): include distance d=3 in circulant set. Default False.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        alpha_g: float = 1.25,
        tau_pg: float = 0.10,
        L_main: Optional[int] = None,
        degree_cap: Optional[int] = None,
        include_intra_zz: Optional[bool] = None,
        phase_layer: bool = True,
        circulant: bool = True,
        include_d3: bool = False,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # Sizes
        self.n_qubits: int = self.hamiltonian.get_n_qubits()
        self.M: int = self.n_qubits // 2  # number of spatial orbitals

        # Hyperparameters
        self.alpha_g: float = float(alpha_g)
        self.tau_pg: float = float(tau_pg)
        self.degree_cap: int = int(3 if degree_cap is None else degree_cap)
        self.phase_layer: bool = bool(phase_layer)
        self.circulant: bool = bool(circulant)
        self.include_d3: bool = bool(include_d3)
        if L_main is None:
            self.L_main: int = 2 if self.M <= 8 else 3
        else:
            self.L_main: int = int(L_main)
        if include_intra_zz is None:
            self.include_intra_zz: bool = self.M <= 12
        else:
            self.include_intra_zz: bool = bool(include_intra_zz)

        # Wire mapping for spin pairs
        self.alpha_wire = lambda p: 2 * p
        self.beta_wire = lambda p: 2 * p + 1

        # Select spatial pairs (edges) with degree-cap and ring-distance prioritization
        self.xy_edges: List[Tuple[int, int]] = self._select_spatial_pairs()
        self.zz_edges: List[Tuple[int, int]] = list(self.xy_edges)

        # Distance bins present in the selected edges (1..floor(M/2))
        self.distance_bins: List[int] = self._compute_distance_bins(self.xy_edges)
        # Bin index maps
        self.xy_bin_index: Dict[int, int] = {d: i for i, d in enumerate(self.distance_bins)}
        # ZZ bins include d=0 for intra-orbital stabilizers if enabled
        zz_bins = list(self.distance_bins)
        if self.include_intra_zz and self.M > 0:
            zz_bins = [0] + zz_bins
        self.zz_distance_bins: List[int] = zz_bins
        self.zz_bin_index: Dict[int, int] = {d: i for i, d in enumerate(self.zz_distance_bins)}

        # Circulant distances D = {1,2,4,... <= floor(M/2)} (+ optional d=3)
        self.circ_distances: List[int] = []
        if self.circulant and self.M >= 2:
            max_d = self.M // 2
            d = 1
            while d <= max_d:
                self.circ_distances.append(d)
                d *= 2
            if self.include_d3 and 3 <= max_d and 3 not in self.circ_distances:
                self.circ_distances.append(3)
            self.circ_distances.sort()

        # Parameter count
        n_xy_bins = len(self.distance_bins)
        n_zz_bins = len(self.zz_distance_bins)
        n_phase = self.n_qubits if self.phase_layer else 0
        n_circ = len(self.circ_distances)
        # Base distance-bin angles (XY + ZZ) + per-layer scalars (s_XY, s_ZZ) + phases per layer + circulant angles
        self.n_params: int = (n_xy_bins + n_zz_bins) + (2 * self.L_main) + (self.L_main * n_phase) + n_circ

    # ------------------------------
    # Helpers
    # ------------------------------
    def _ring_distance(self, p: int, q: int) -> int:
        M = self.M
        d = abs(p - q)
        return min(d, M - d)

    def _select_spatial_pairs(self) -> List[Tuple[int, int]]:
        """Greedy edge selection on a ring with logarithmic-distance prioritization and degree cap.

        Budget: K = ceil(alpha_g * M). Distances ordered as 1,2,4,..., then remaining increasing.
        """
        M = self.M
        if M <= 1:
            return []

        max_d = M // 2
        prioritized: List[int] = []
        d = 1
        while d <= max_d:
            prioritized.append(d)
            d *= 2
        # Add remaining distances
        for d in range(1, max_d + 1):
            if d not in prioritized:
                prioritized.append(d)

        # Candidate unique edges by distance
        candidates: List[Tuple[int, int]] = []
        for d in prioritized:
            for p in range(M):
                q = (p + d) % M
                if p < q:
                    candidates.append((p, q))

        K = min(len(candidates), max(1, math.ceil(self.alpha_g * max(M, 1))))
        deg = [0] * M
        selected: List[Tuple[int, int]] = []
        for (p, q) in candidates:
            if len(selected) >= K:
                break
            if deg[p] >= self.degree_cap or deg[q] >= self.degree_cap:
                continue
            selected.append((p, q))
            deg[p] += 1
            deg[q] += 1

        # Fallback to nearest-neighbor chain if empty
        if not selected and M >= 2:
            for p in range(M - 1):
                selected.append((p, p + 1))
                if len(selected) >= K:
                    break

        return selected

    def _compute_distance_bins(self, edges: List[Tuple[int, int]]) -> List[int]:
        bins = sorted(list({self._ring_distance(p, q) for (p, q) in edges}))
        return bins

    def _prepare_hf_reference(self) -> None:
        """Prepare a closed-shell HF reference state using available electron counts."""
        # Determine electron count robustly
        n_elec = 0
        try:
            n_elec = int(self.hamiltonian.get_active_electrons())
        except Exception:
            try:
                n_elec = int(self.hamiltonian.get_electrons())
            except Exception:
                n_elec = 0
        n_elec = max(0, min(n_elec, self.n_qubits))

        n_pairs = n_elec // 2
        leftover = n_elec % 2

        for p in range(min(n_pairs, self.M)):
            aw = self.alpha_wire(p)
            bw = self.beta_wire(p)
            if aw < self.n_qubits:
                qml.X(wires=aw)
            if bw < self.n_qubits:
                qml.X(wires=bw)
        if leftover == 1 and n_pairs < self.M:
            aw = self.alpha_wire(n_pairs)
            if aw < self.n_qubits:
                qml.X(wires=aw)

    # ------------------------------
    # Circuit
    # ------------------------------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Construct the DPT-GOSPEL circuit.

        Parameter ordering in params:
          - Base XY distance-bin angles: for d in self.distance_bins
          - Base ZZ distance-bin angles: for d in self.zz_distance_bins (includes 0 if intra-zz enabled)
          - Per-layer scalars: [s_XY^(0), s_ZZ^(0), s_XY^(1), s_ZZ^(1), ...]
          - Optional phases per layer: for l in 0..L_main-1, for wires 0..n_qubits-1
          - Circulant angles: for d in self.circ_distances
        """
        self._prepare_hf_reference()

        idx = 0
        # Extract base XY/ZZ distance-bin angles
        n_xy_bins = len(self.distance_bins)
        n_zz_bins = len(self.zz_distance_bins)
        base_xy = params[idx : idx + n_xy_bins]
        idx += n_xy_bins
        base_zz = params[idx : idx + n_zz_bins]
        idx += n_zz_bins

        # Per-layer scalars
        s_xy: List[float] = []
        s_zz: List[float] = []
        for _ in range(self.L_main):
            s_xy.append(params[idx])
            s_zz.append(params[idx + 1])
            idx += 2

        # Optional phase angles per layer
        phase_slices: List[qml.numpy.ndarray] = []
        if self.phase_layer and self.n_qubits > 0:
            for _ in range(self.L_main):
                phase_slices.append(params[idx : idx + self.n_qubits])
                idx += self.n_qubits

        # Main layers
        for l in range(self.L_main):
            sxy = s_xy[l]
            szz = s_zz[l]

            # XY on selected edges, spin-paired, distance-binned by d(p,q)
            for (p, q) in self.xy_edges:
                d = self._ring_distance(p, q)
                bidx = self.xy_bin_index[d]
                theta = sxy * base_xy[bidx]
                # alpha channel: exp(-i theta/2 (XX+YY)) via commuting PauliRot
                aw = self.alpha_wire(p)
                bw = self.alpha_wire(q)
                if aw < self.n_qubits and bw < self.n_qubits:
                    qml.PauliRot(theta=theta, pauli_word="XX", wires=(aw, bw))
                    qml.PauliRot(theta=theta, pauli_word="YY", wires=(aw, bw))
                # beta channel
                aw = self.beta_wire(p)
                bw = self.beta_wire(q)
                if aw < self.n_qubits and bw < self.n_qubits:
                    qml.PauliRot(theta=theta, pauli_word="XX", wires=(aw, bw))
                    qml.PauliRot(theta=theta, pauli_word="YY", wires=(aw, bw))

            # ZZ on selected edges, spin-paired, distance-binned
            for (p, q) in self.zz_edges:
                d = self._ring_distance(p, q)
                bidx = self.zz_bin_index[d]
                zeta = szz * base_zz[bidx]
                aw = self.alpha_wire(p)
                bw = self.alpha_wire(q)
                if aw < self.n_qubits and bw < self.n_qubits:
                    qml.PauliRot(theta=zeta, pauli_word="ZZ", wires=(aw, bw))
                aw = self.beta_wire(p)
                bw = self.beta_wire(q)
                if aw < self.n_qubits and bw < self.n_qubits:
                    qml.PauliRot(theta=zeta, pauli_word="ZZ", wires=(aw, bw))

            # Optional intra-orbital ZZ stabilizers (distance bin d=0)
            if self.include_intra_zz and self.M > 0:
                bidx0 = self.zz_bin_index[0]
                eta0 = szz * base_zz[bidx0]
                for p in range(self.M):
                    aw = self.alpha_wire(p)
                    bw = self.beta_wire(p)
                    if aw < self.n_qubits and bw < self.n_qubits:
                        qml.PauliRot(theta=eta0, pauli_word="ZZ", wires=(aw, bw))

            # Per-qubit Z phase layer
            if self.phase_layer and self.n_qubits > 0:
                phases = phase_slices[l]
                for w in range(self.n_qubits):
                    qml.RZ(phi=phases[w], wires=w)

        # Circulant booster: spin-paired XY at distances in self.circ_distances
        if len(self.circ_distances) > 0 and self.M > 1:
            for d in self.circ_distances:
                kappa = params[idx]
                idx += 1
                # two-color schedule to avoid conflicts
                for color in (0, 1):
                    for p in range(color, self.M, 2):
                        q = (p + d) % self.M
                        if p == q:
                            continue
                        # alpha
                        aw = self.alpha_wire(p)
                        bw = self.alpha_wire(q)
                        if aw < self.n_qubits and bw < self.n_qubits:
                            qml.PauliRot(theta=kappa, pauli_word="XX", wires=(aw, bw))
                            qml.PauliRot(theta=kappa, pauli_word="YY", wires=(aw, bw))
                        # beta
                        aw = self.beta_wire(p)
                        bw = self.beta_wire(q)
                        if aw < self.n_qubits and bw < self.n_qubits:
                            qml.PauliRot(theta=kappa, pauli_word="XX", wires=(aw, bw))
                            qml.PauliRot(theta=kappa, pauli_word="YY", wires=(aw, bw))

        return
