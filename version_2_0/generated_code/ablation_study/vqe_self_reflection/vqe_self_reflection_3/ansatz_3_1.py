from typing import cast, Dict, List, Tuple

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math


class CoreEchoPAXYJLap(BaseVQEAnsatz):
    """CORE-ECHO PAXY-JLap ansatz.

    Particle-number and Sz-preserving, number-conserving XY-style ansatz with:
      - Symmetry fiber (nearest-neighbour Givens mix)
      - Guaranteed core XY ring
      - L main layers of echoed XY on a screened sparse graph, optional pair-exchange,
        and sparse graph-Laplacian Jastrow (distance-tied)
      - Optional circulant XY booster

    Notes:
      - Uses number-preserving building blocks (SingleExcitation, DoubleExcitation) and ZZ phases.
      - Prepares |HF> via BasisState from electron count and spin-orbital count.
      - Edge screening and parameter tying are derived from system size only (no integrals assumed).

    Args:
        device: qxmt device wrapper
        hamiltonian: MolecularHamiltonian (only get_* methods are used)
        mapping (str, optional): logical mapping label ('parity' default, 'jw' option). Informational.
        L (int, optional): main layer count. Default 2.
        L_pair (int, optional): number of pair-exchange layers (0,1,2). Default 1.
        delta_xy (int, optional): per-vertex degree cap for XY graph screening. Default auto.
        delta_pair (int, optional): per-vertex degree cap for pair graph screening. Default auto.
        d_max (int, optional): maximum distance for long-range connections. Default auto.
        jastrow_tying (str, optional): 'distance' tying for Jastrow. Default 'distance'.
        use_ring_core (bool, optional): include ring closure in core XY. Default True.
        use_circulant (bool, optional): enable circulant XY booster. Default True.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        mapping: str = "parity",
        L: int = 2,
        L_pair: int = 1,
        delta_xy: int | None = None,
        delta_pair: int | None = None,
        d_max: int | None = None,
        jastrow_tying: str = "distance",
        use_ring_core: bool = True,
        use_circulant: bool = True,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # System sizes
        self.n_qubits: int = self.hamiltonian.get_n_qubits()
        # Assume spin-orbital model: n_qubits = 2 * n_spatial
        self.n_spatial: int = max(1, self.n_qubits // 2)
        self.n_elec: int = self.hamiltonian.get_active_electrons()

        # Hyperparameters and conservative defaults
        self.mapping: str = mapping
        self.L: int = max(0, int(L))
        self.L_pair: int = max(0, min(2, int(L_pair)))
        # Auto degree caps
        if delta_xy is None:
            # min(3, max(2, round(0.5 * N_orb/10))) from idea
            self.delta_xy: int = int(min(3, max(2, round(0.5 * self.n_spatial / 10))))
        else:
            self.delta_xy = int(delta_xy)
        if delta_pair is None:
            self.delta_pair: int = 3 if self.n_spatial > 24 else 2
        else:
            self.delta_pair = int(delta_pair)
        # Auto D_max
        if d_max is None:
            self.d_max: int = int(min(3, math.ceil(math.log2(max(2, self.n_spatial)))))
        else:
            self.d_max = max(1, int(d_max))
        self.jastrow_tying: str = jastrow_tying
        self.use_ring_core: bool = bool(use_ring_core)
        self.use_circulant: bool = bool(use_circulant)

        # Precompute structure: edges and schedules
        # Core nearest-neighbour (NN) edges on spatial orbitals
        self.core_edges: List[Tuple[int, int]] = self._build_core_edges()

        # Screened XY edges up to distance d_max with per-vertex cap delta_xy
        self.xy_edges_by_d: Dict[int, List[Tuple[int, int]]] = self._build_screened_edges(
            d_max=self.d_max, degree_cap=self.delta_xy
        )
        self.xy_total_edges: int = sum(len(v) for v in self.xy_edges_by_d.values())

        # Pair-exchange screened edges (shorter range, capped)
        self.pair_edges: List[Tuple[int, int]] = self._build_screened_edges(
            d_max=min(self.d_max, 3), degree_cap=self.delta_pair
        )[1] if self.n_spatial > 1 else []
        # Merge in additional distances for pairs under cap
        if self.n_spatial > 1:
            degl: Dict[int, int] = {p: 0 for p in range(self.n_spatial)}
            for (p, q) in self.pair_edges:
                degl[p] += 1
                degl[q] += 1
            for d in range(2, min(self.d_max, 3) + 1):
                for (p, q) in self._edges_at_distance(d):
                    if degl[p] < self.delta_pair and degl[q] < self.delta_pair:
                        if (p, q) not in self.pair_edges:
                            self.pair_edges.append((p, q))
                            degl[p] += 1
                            degl[q] += 1

        # Jastrow edges: use the XY set (sparse Laplacian support)
        self.j_edges_by_d: Dict[int, List[Tuple[int, int]]] = self.xy_edges_by_d

        # Circulant booster uses distances [2..d_max]
        # Parameter counts ------------------------------------------------------
        self.n_gamma: int = max(0, self.n_spatial - 1)  # fiber
        if self.n_spatial <= 1:
            self.n_core: int = 0
        elif self.use_ring_core and self.n_spatial > 2:
            self.n_core = self.n_spatial
        else:
            self.n_core = self.n_spatial - 1

        self.alpha_bins_per_layer: int = self.d_max
        self.jastrow_bins_per_layer: int = self.d_max
        self.xy_params_per_layer: int = self.xy_total_edges
        self.pair_params_total: int = self.L_pair * len(self.pair_edges)
        self.circ_params: int = (self.d_max - 1) if (self.use_circulant and self.d_max >= 2) else 0

        self.n_params: int = (
            self.n_gamma
            + self.n_core
            + self.L * (self.alpha_bins_per_layer + self.xy_params_per_layer + self.jastrow_bins_per_layer)
            + self.pair_params_total
            + self.circ_params
        )

    # ---------------------------- Helpers ---------------------------------
    def _build_core_edges(self) -> List[Tuple[int, int]]:
        edges: List[Tuple[int, int]] = []
        if self.n_spatial <= 1:
            return edges
        # NN chain
        for p in range(self.n_spatial - 1):
            edges.append((p, p + 1))
        # Optional ring closure
        if self.use_ring_core and self.n_spatial > 2:
            edges.append((self.n_spatial - 1, 0))
        return edges

    def _edges_at_distance(self, d: int) -> List[Tuple[int, int]]:
        pairs: List[Tuple[int, int]] = []
        if d <= 0 or self.n_spatial <= 1:
            return pairs
        for p in range(self.n_spatial - d):
            q = p + d
            pairs.append((p, q))
        return pairs

    def _build_screened_edges(self, d_max: int, degree_cap: int) -> Dict[int, List[Tuple[int, int]]]:
        # Greedy screening by increasing distance with local degree cap
        by_d: Dict[int, List[Tuple[int, int]]] = {d: [] for d in range(1, max(1, d_max) + 1)}
        deg: Dict[int, int] = {p: 0 for p in range(self.n_spatial)}
        for d in range(1, max(1, d_max) + 1):
            for (p, q) in self._edges_at_distance(d):
                if deg[p] < degree_cap and deg[q] < degree_cap:
                    by_d[d].append((p, q))
                    deg[p] += 1
                    deg[q] += 1
        return by_d

    def _apply_single_excitation(self, phi, p: int, q: int) -> None:
        # same parameter tied across spins (alpha/beta mirrored)
        wa = [2 * p, 2 * q]
        wb = [2 * p + 1, 2 * q + 1]
        qml.SingleExcitation(phi=phi, wires=wa)
        qml.SingleExcitation(phi=phi, wires=wb)

    def _apply_zz_pair(self, phi, p: int, q: int) -> None:
        # ZZ on same-spin pairs
        qml.IsingZZ(phi=phi, wires=[2 * p, 2 * q])
        qml.IsingZZ(phi=phi, wires=[2 * p + 1, 2 * q + 1])

    def _apply_jastrow_all_cross(self, phi, p: int, q: int) -> None:
        # Implement (approximate) (n_p-1)(n_q-1) via ZZ across all spin combos
        qml.IsingZZ(phi=phi, wires=[2 * p, 2 * q])
        qml.IsingZZ(phi=phi, wires=[2 * p + 1, 2 * q + 1])
        qml.IsingZZ(phi=phi, wires=[2 * p, 2 * q + 1])
        qml.IsingZZ(phi=phi, wires=[2 * p + 1, 2 * q])

    def _apply_double_excitation_pair(self, phi, p: int, q: int) -> None:
        # Pair exchange p <-> q, preserving seniority-zero
        wires4 = [2 * p, 2 * p + 1, 2 * q, 2 * q + 1]
        qml.DoubleExcitation(phi=phi, wires=wires4)

    def _hf_bitstring(self) -> List[int]:
        occ = [0] * self.n_qubits
        n_alpha = self.n_elec // 2 + (self.n_elec % 2)
        n_beta = self.n_elec // 2
        # Fill spatial orbitals in order
        for p in range(min(n_alpha, self.n_spatial)):
            occ[2 * p] = 1
        for p in range(min(n_beta, self.n_spatial)):
            occ[2 * p + 1] = 1
        return occ

    # ----------------------------- Circuit --------------------------------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the CORE-ECHO PAXY-JLap circuit.

        Args:
            params (qml.numpy.ndarray): flattened vector of trainable parameters (n_params,)
        """
        # 0) Prepare Hartree-Fock reference |HF>
        hf = self._hf_bitstring()
        qml.BasisState(state=hf, wires=list(range(self.n_qubits)))

        idx = 0
        # Symmetry fiber U_fiber(γ): NN Givens-like (one γ per NN spatial link)
        if self.n_gamma > 0:
            gammas = params[idx : idx + self.n_gamma]
            idx += self.n_gamma
            # 2-color schedule NN chain (even p, then odd p)
            for parity in (0, 1):
                for local_i, p in enumerate(range(self.n_spatial - 1)):
                    if p % 2 == parity:
                        phi = gammas[p]
                        self._apply_single_excitation(phi=phi, p=p, q=p + 1)

        # Guaranteed core XY ring U_core(θ_core)
        if self.n_core > 0:
            core_thetas = params[idx : idx + self.n_core]
            idx += self.n_core
            # Build ring or chain order aligned with stored core_edges
            # 2-color schedule by p parity
            # Map parameter per edge in order
            for parity in (0, 1):
                for e_i, (p, q) in enumerate(self.core_edges):
                    if p % 2 == parity:
                        theta = core_thetas[e_i]
                        self._apply_single_excitation(phi=theta, p=p, q=q)

        # Main stack: L layers
        for l in range(self.L):
            # Echoed screened XY: α distance-binned, θ per edge
            # α bins per layer
            alpha_bins = params[idx : idx + self.alpha_bins_per_layer]
            idx += self.alpha_bins_per_layer
            # θ per screened edge (in the fixed order of xy_edges_by_d)
            # collect ordered list of edges for this layer
            layer_edges: List[Tuple[int, int]] = []
            edge_dists: List[int] = []
            for d in range(1, self.d_max + 1):
                eds = self.xy_edges_by_d.get(d, [])
                layer_edges.extend(eds)
                edge_dists.extend([d] * len(eds))
            thetas = params[idx : idx + len(layer_edges)]
            idx += len(layer_edges)

            # Implement echo per distance: ZZ(alpha_d) -> XY(theta_e) -> ZZ(-alpha_d)
            # Pre ZZ by distance
            for d in range(1, self.d_max + 1):
                alpha_d = alpha_bins[d - 1]
                if len(self.xy_edges_by_d.get(d, [])) == 0:
                    continue
                for (p, q) in self.xy_edges_by_d[d]:
                    # Use phi = 2*alpha to realize e^{-i alpha Z Z}
                    self._apply_zz_pair(phi=2.0 * alpha_d, p=p, q=q)
            # XY entanglers with 2-color schedule per distance
            cursor = 0
            for d in range(1, self.d_max + 1):
                edges_d = self.xy_edges_by_d.get(d, [])
                if not edges_d:
                    continue
                # two-color by parity of p
                for parity in (0, 1):
                    for (p, q) in edges_d:
                        if p % 2 == parity:
                            theta = thetas[cursor]
                            cursor += 1
                            self._apply_single_excitation(phi=theta, p=p, q=q)
                # ensure cursor advanced by len(edges_d)
                remaining = len(edges_d) - (sum(1 for (p, _) in edges_d if p % 2 == 0) + sum(1 for (p, _) in edges_d if p % 2 == 1))
                if remaining != 0:
                    # no-op; cursor already matched by explicit increment
                    pass
            # Post ZZ by distance with negative angle
            for d in range(1, self.d_max + 1):
                alpha_d = alpha_bins[d - 1]
                if len(self.xy_edges_by_d.get(d, [])) == 0:
                    continue
                for (p, q) in self.xy_edges_by_d[d]:
                    self._apply_zz_pair(phi=-2.0 * alpha_d, p=p, q=q)

            # Seniority-zero pair exchange after first XY layer (l==0)
            if l == 0 and self.L_pair > 0 and len(self.pair_edges) > 0:
                # First pair layer
                phis1 = params[idx : idx + len(self.pair_edges)]
                idx += len(self.pair_edges)
                for e_i, (p, q) in enumerate(self.pair_edges):
                    self._apply_double_excitation_pair(phi=phis1[e_i], p=p, q=q)
                # Optional second pair layer
                if self.L_pair == 2:
                    phis2 = params[idx : idx + len(self.pair_edges)]
                    idx += len(self.pair_edges)
                    for e_i, (p, q) in enumerate(self.pair_edges):
                        self._apply_double_excitation_pair(phi=phis2[e_i], p=p, q=q)

            # Jastrow graph-Laplacian, distance-tied ϕ per layer
            jphis = params[idx : idx + self.jastrow_bins_per_layer]
            idx += self.jastrow_bins_per_layer
            for d in range(1, self.d_max + 1):
                phi_d = jphis[d - 1]
                for (p, q) in self.j_edges_by_d.get(d, []):
                    self._apply_jastrow_all_cross(phi=phi_d, p=p, q=q)

        # Optional circulant booster: one λ per distance d >= 2
        if self.circ_params > 0:
            lambdas = params[idx : idx + self.circ_params]
            idx += self.circ_params
            for d in range(2, self.d_max + 1):
                lam = lambdas[d - 2]
                # 2-color per distance
                edges_d = self._edges_at_distance(d)
                for parity in (0, 1):
                    for (p, q) in edges_d:
                        if p % 2 == parity:
                            self._apply_single_excitation(phi=lam, p=p, q=q)

        # Safety: idx should match n_params
        # (No measurement operations here; the VQE driver will attach expectation values.)
        return
