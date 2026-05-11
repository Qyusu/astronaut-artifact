from typing import cast, List, Tuple, Dict, Optional

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class PGSCirculant(BaseVQEAnsatz):
    """PGS-Circulant: Spin-Paired GOSPEL with Projected Screening and a Delocalizing Circulant Mixer (Refined v2)

    This ansatz prepares an HF reference, optional local pre-rotations, L_main color-scheduled
    spin-paired XY/ZZ layers with per-qubit phases, a low-parameter circulant XY booster, and optional
    final local phase refinements. The construction adapts to the number of qubits and keeps depth low
    via edge-color scheduling.

    Hyperparameters are provided with accuracy-oriented defaults and can be overridden.

    Args:
        device (BaseDevice): execution device wrapper
        hamiltonian (MolecularHamiltonian): molecular Hamiltonian (only get_* methods are used)
        L_main (Optional[int], optional): number of main layers. If None, set by system size
            (2 for very small, 3 for medium, 4 for larger systems), capped at 4. Defaults to None.
        pre_rotations (bool, optional): include optional local pre-rotation layer RY then RZ per qubit.
            Defaults to True for better geometry and accuracy.
        post_rotations (bool, optional): include optional final local RZ layer. Defaults to False.
        circulant_mode (str, optional): chord distance mode for circulant booster. One of
            {"auto", "log", "dense"}. Defaults to "auto".
        include_irregular_chords (Optional[bool], optional): include irregular chords (e.g., d=3,5) in
            circulant booster when mode is auto. If None, enabled for M>=6. Defaults to None.
        K_c_max (int, optional): target maximum edge-color count for scheduling. Defaults to 2.
        delta_max (Optional[int], optional): per-orbital degree cap for selected operator graph.
            If None, set to 2 (ring) to keep colorability K_c<=2. Defaults to None.
        alpha_g (float, optional): scaled operator budget coefficient (kept for API completeness).
            Defaults to 1.25.
        tau_pg (float, optional): projected-gradient acceptance threshold (kept for API completeness).
            Defaults to 0.10.
        epsilon (float, optional): Gram regularizer epsilon (kept for API completeness). Defaults to 1e-8.
        qgt_reg (float, optional): QGT Tikhonov regularization lambda (kept for API completeness).
            Defaults to 1e-3.

    Note:
        - Only get_* methods of MolecularHamiltonian are used, complying with interface restrictions.
        - Operator-screening specifics are approximated here by a sparse, degree-capped ring with
          color scheduling, plus a circulant mixer for long-range delocalization.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        L_main: Optional[int] = None,
        pre_rotations: bool = True,
        post_rotations: bool = False,
        circulant_mode: str = "auto",
        include_irregular_chords: Optional[bool] = None,
        K_c_max: int = 2,
        delta_max: Optional[int] = None,
        alpha_g: float = 1.25,
        tau_pg: float = 0.10,
        epsilon: float = 1e-8,
        qgt_reg: float = 1e-3,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # Core sizes and mappings
        self.n_qubits: int = self.hamiltonian.get_n_qubits()
        # Orbital pairing: wires (2p -> pα, 2p+1 -> pβ)
        self.M: int = max(0, self.n_qubits // 2)

        # Hyperparameters and defaults
        self.pre_rotations: bool = bool(pre_rotations)
        self.post_rotations: bool = bool(post_rotations)
        self.circulant_mode: str = circulant_mode
        self.K_c_max: int = int(K_c_max)
        self.alpha_g: float = float(alpha_g)
        self.tau_pg: float = float(tau_pg)
        self.epsilon: float = float(epsilon)
        self.qgt_reg: float = float(qgt_reg)

        # Degree cap: keep sparse ring by default to ensure K_c<=2
        self.delta_max: int = int(2 if delta_max is None else max(1, delta_max))

        # L_main default based on size (proxy for gradient coverage), capped at 4
        if L_main is None:
            if self.M <= 2:
                self.L_main = 2
            elif self.M <= 8:
                self.L_main = 3
            else:
                self.L_main = 4
        else:
            self.L_main = int(max(1, min(4, L_main)))

        # Circulant irregular chords default heuristic
        if include_irregular_chords is None:
            self.include_irregular_chords = self.M >= 6
        else:
            self.include_irregular_chords = bool(include_irregular_chords)

        # Build operator graphs (spin-paired XY and ZZ) under constraints
        self.xy_edges: List[Tuple[int, int]] = self._build_sparse_operator_graph()
        self.zz_edges: List[Tuple[int, int]] = list(self.xy_edges)

        # Color scheduling (greedy edge coloring)
        self.xy_colors: List[List[Tuple[int, int]]] = self._greedy_edge_coloring(self.xy_edges, self.M)
        self.zz_colors: List[List[Tuple[int, int]]] = self._greedy_edge_coloring(self.zz_edges, self.M)

        # Respect K_c_max by possibly merging extra colors (ring ensures <=2 by construction)
        if len(self.xy_colors) > self.K_c_max:
            self.xy_colors = self._truncate_merge_colors(self.xy_colors, self.K_c_max)
        if len(self.zz_colors) > self.K_c_max:
            self.zz_colors = self._truncate_merge_colors(self.zz_colors, self.K_c_max)

        # Circulant chord distances
        self.circ_distances: List[int] = self._compute_circulant_distances(
            self.M, self.circulant_mode, self.include_irregular_chords
        )

        # Parameter count
        pre_count = 2 * self.n_qubits if self.pre_rotations else 0
        per_layer_count = len(self.xy_edges) + len(self.zz_edges) + self.n_qubits
        main_count = self.L_main * per_layer_count
        circ_count = len(self.circ_distances)
        post_count = self.n_qubits if self.post_rotations else 0
        self.n_params: int = pre_count + main_count + circ_count + post_count

    def _build_sparse_operator_graph(self) -> List[Tuple[int, int]]:
        """Construct a sparse, degree-capped operator graph over M orbitals.

        Default is a ring (nearest neighbors) to keep degree=2 and K_c<=2; optionally,
        a minimal set of next-nearest chords is added if delta_max>2.
        """
        edges: List[Tuple[int, int]] = []
        M = self.M
        if M <= 1:
            return edges

        # Nearest-neighbor ring
        for p in range(M):
            q = (p + 1) % M
            if p < q or (p + 1) % M == 0:  # avoid duplicates like (q,p) except wrap
                a, b = (p, q) if p < q else (q, p)
                if a != b and (a, b) not in edges:
                    edges.append((a, b))

        if self.delta_max > 2 and M >= 4:
            # Add sparse next-nearest chords on alternating sites to keep degree <=3
            degree: Dict[int, int] = {i: 0 for i in range(M)}
            for a, b in edges:
                degree[a] += 1
                degree[b] += 1
            for p in range(0, M, 2):
                q = (p + 2) % M
                a, b = (p, q) if p < q else (q, p)
                if a == b:
                    continue
                if degree[a] < self.delta_max and degree[b] < self.delta_max:
                    if (a, b) not in edges:
                        edges.append((a, b))
                        degree[a] += 1
                        degree[b] += 1
        # Sort edges for deterministic parameter ordering
        edges = [(min(a, b), max(a, b)) for (a, b) in edges]
        edges = sorted(list(set(edges)))
        return edges

    def _greedy_edge_coloring(self, edges: List[Tuple[int, int]], n_nodes: int) -> List[List[Tuple[int, int]]]:
        """Greedy edge coloring: groups edges so that no two in the same group share a vertex."""
        if not edges:
            return []
        # For deterministic behavior, sort edges
        edges_sorted = sorted([(min(a, b), max(a, b)) for (a, b) in edges])
        # Assign colors
        color_groups: List[List[Tuple[int, int]]] = []
        # Track used colors per node
        used: List[Dict[int, bool]] = [dict() for _ in range(n_nodes)]
        for (u, v) in edges_sorted:
            color = 0
            while True:
                if not used[u].get(color, False) and not used[v].get(color, False):
                    break
                color += 1
            if color >= len(color_groups):
                color_groups.append([])
            color_groups[color].append((u, v))
            used[u][color] = True
            used[v][color] = True
        return color_groups

    def _truncate_merge_colors(self, colors: List[List[Tuple[int, int]]], kmax: int) -> List[List[Tuple[int, int]]]:
        """Merge extra color groups into the first kmax groups sequentially (conservative fallback)."""
        if len(colors) <= kmax:
            return colors
        merged: List[List[Tuple[int, int]]] = [list(g) for g in colors[:kmax]]
        for g in colors[kmax:]:
            # Append into the smallest current group to balance sizes
            sizes = [len(x) for x in merged]
            idx = int(sizes.index(min(sizes)))
            merged[idx].extend(g)
        return merged

    def _compute_circulant_distances(self, M: int, mode: str, include_irregular: bool) -> List[int]:
        """Compute circulant chord distances D.

        - 'log': distances 1,2,4,... up to floor(M/2)
        - 'dense': distances 1..floor(M/2)
        - 'auto': 'log' plus irregular d in {3,5} when size suggests
        """
        if M <= 1:
            return []
        dmax = max(1, M // 2)
        D: List[int] = []
        if mode == "dense":
            D = list(range(1, dmax + 1))
        else:
            # log
            d = 1
            while d <= dmax:
                D.append(d)
                d *= 2
            if mode == "auto" and include_irregular:
                if 3 <= dmax and 3 not in D:
                    D.append(3)
                if 5 <= dmax and 5 not in D and M >= 10:
                    D.append(5)
        # Deduplicate and sort
        D = sorted(list(set([int(x) for x in D if 1 <= x <= dmax])))
        return D

    def _prepare_hf_state(self) -> None:
        """Prepare the Hartree-Fock reference |phi_HF> as a computational basis state.

        Occupy the first n_e spin orbitals according to interleaved (pα,pβ) ordering.
        """
        # Prefer active quantities when provided; fallback to total counts
        try:
            n_e = int(self.hamiltonian.get_active_electrons())
        except Exception:
            n_e = int(self.hamiltonian.get_electrons())
        if n_e <= 0:
            try:
                n_e = int(self.hamiltonian.get_electrons())
            except Exception:
                n_e = 0
        n_e = max(0, min(n_e, self.n_qubits))
        # Flip first n_e qubits to |1>
        for w in range(n_e):
            qml.PauliX(wires=w)

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the PGS-Circulant ansatz.

        Args:
            params (qml.numpy.ndarray): flattened vector of trainable parameters with shape (n_params,).
        """
        # 1) HF reference
        self._prepare_hf_state()

        idx = 0

        # 2) Optional pre-rotations: per qubit RY then RZ
        if self.pre_rotations:
            for w in range(self.n_qubits):
                qml.RY(phi=params[idx], wires=w)
                idx += 1
                qml.RZ(phi=params[idx], wires=w)
                idx += 1

        # Helper to map orbital index -> (alpha_wire, beta_wire)
        def ab_wires(p: int) -> Tuple[int, int]:
            return 2 * p, 2 * p + 1

        # 3) Main variational body: L_main layers with color scheduling
        for _layer in range(self.L_main):
            # XY paired generators (spin-conserving)
            for color_edges in self.xy_colors:
                for (p, q) in color_edges:
                    if p < 0 or q < 0 or p >= self.M or q >= self.M:
                        continue
                    a_alpha, a_beta = ab_wires(p)
                    b_alpha, b_beta = ab_wires(q)
                    theta = params[idx]
                    # G^{XY,pair} via IsingXY on alpha and beta channels
                    # IsingXY(phi) = exp(i*phi/4*(XX+YY)); set phi = -2*theta -> exp(-i*theta/2*(XX+YY))
                    qml.IsingXY(phi=-2.0 * theta, wires=[a_alpha, b_alpha])
                    qml.IsingXY(phi=-2.0 * theta, wires=[a_beta, b_beta])
                    idx += 1
            # ZZ paired generators
            for color_edges in self.zz_colors:
                for (p, q) in color_edges:
                    if p < 0 or q < 0 or p >= self.M or q >= self.M:
                        continue
                    a_alpha, a_beta = ab_wires(p)
                    b_alpha, b_beta = ab_wires(q)
                    zeta = params[idx]
                    # IsingZZ(phi) = exp(-i*phi/2*ZZ); matches exp(-i*zeta/2*ZZ) with phi=zeta
                    qml.IsingZZ(phi=zeta, wires=[a_alpha, b_alpha])
                    qml.IsingZZ(phi=zeta, wires=[a_beta, b_beta])
                    idx += 1
            # Per-qubit Z phases
            for w in range(self.n_qubits):
                qml.RZ(phi=params[idx], wires=w)
                idx += 1

        # 4) Circulant booster: distance-shared parameters across all orbitals
        for d in self.circ_distances:
            kappa = params[idx]
            if self.M >= 2:
                for p in range(self.M):
                    q = (p + d) % self.M
                    a_alpha, a_beta = ab_wires(p)
                    b_alpha, b_beta = ab_wires(q)
                    qml.IsingXY(phi=-2.0 * kappa, wires=[a_alpha, b_alpha])
                    qml.IsingXY(phi=-2.0 * kappa, wires=[a_beta, b_beta])
            idx += 1

        # 5) Optional final local rotations (phases)
        if self.post_rotations:
            for w in range(self.n_qubits):
                qml.RZ(phi=params[idx], wires=w)
                idx += 1

        # No measurement operations here; the outer VQE framework will handle expectations.
