from typing import cast, Dict, List, Tuple

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math


class APEXCoreEchoJLap(BaseVQEAnsatz):
    """APEX-CORE-ECHO-JLap ansatz.

    Number- and Sz-preserving ansatz with:
      - Fiber: spin-adapted orbital Givens (qml.OrbitalRotation) on nearest neighbours
      - Guaranteed XY core on nearest neighbours (two-color schedule)
      - L layers: echoed XY with per-distance ZZ phases and XY(β,θ) on a screened sparse graph,
        optional seniority-zero pair exchange on l=1, and sparse graph-Laplacian Jastrow
      - Optional circulant long-range XY booster

    All hyperparameters have default values and the ansatz scales automatically with system size.

    Args:
        device: device wrapper
        hamiltonian: MolecularHamiltonian (use only allowed getters)
        mapping (str): informational mapping label ('parity' default, 'jw' optional)
        L (int): number of main layers (default 2)
        L_pair (int): number of pair-exchange layers inserted after first XY layer (0..2, default 1)
        delta_xy (int|None): per-vertex degree cap for XY screening (default auto)
        delta_pair (int|None): per-vertex degree cap for pair screening (default auto)
        d_max (int|None): maximum graph distance considered (default auto = min(2, ceil(log2 N)))
        jastrow_tying (str): parameter tying mode for Jastrow ('distance' default)
        use_ring_core (bool): include ring closure in core XY (default True)
        use_circulant (bool): enable circulant booster (default True)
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

        # System sizes (use only allowed getters)
        self.n_qubits: int = self.hamiltonian.get_n_qubits()
        self.n_elec: int = self.hamiltonian.get_active_electrons()
        # Assume interleaved spin-orbital layout: (p,alpha)=2p, (p,beta)=2p+1
        self.n_spatial: int = max(1, self.n_qubits // 2)

        # Hyperparameters
        self.mapping: str = mapping
        self.L: int = max(0, int(L))
        self.L_pair: int = max(0, min(2, int(L_pair)))
        if delta_xy is None:
            # Default cap: min(3, max(2, round(0.5*N/10)))
            self.delta_xy: int = int(min(3, max(2, round(0.5 * self.n_spatial / 10))))
        else:
            self.delta_xy = int(delta_xy)
        if delta_pair is None:
            self.delta_pair: int = 3 if self.n_spatial > 24 else 2
        else:
            self.delta_pair = int(delta_pair)
        if d_max is None:
            self.d_max: int = int(min(2, math.ceil(math.log2(max(2, self.n_spatial)))))
        else:
            self.d_max = max(1, int(d_max))
        self.jastrow_tying: str = jastrow_tying
        self.use_ring_core: bool = bool(use_ring_core)
        self.use_circulant: bool = bool(use_circulant)

        # Topology construction -------------------------------------------------
        self.core_edges: List[Tuple[int, int]] = self._build_core_edges()
        self.xy_edges_by_d: Dict[int, List[Tuple[int, int]]] = self._build_screened_edges(
            d_max=self.d_max, degree_cap=self.delta_xy
        )
        self.xy_total_edges: int = sum(len(v) for v in self.xy_edges_by_d.values())

        # Pair edges: short-range and stricter cap
        self.pair_edges: List[Tuple[int, int]] = []
        if self.n_spatial > 1:
            base = self._build_screened_edges(d_max=min(self.d_max, 2), degree_cap=self.delta_pair)
            # start from nearest-neighbour
            self.pair_edges.extend(base.get(1, []))
            # greedily add distance-2 respecting cap
            deg: Dict[int, int] = {p: 0 for p in range(self.n_spatial)}
            for (p, q) in self.pair_edges:
                deg[p] += 1
                deg[q] += 1
            for (p, q) in base.get(2, []):
                if deg[p] < self.delta_pair and deg[q] < self.delta_pair:
                    self.pair_edges.append((p, q))
                    deg[p] += 1
                    deg[q] += 1

        # Jastrow edges share XY sparse support (distance tying)
        self.j_edges_by_d: Dict[int, List[Tuple[int, int]]] = self.xy_edges_by_d

        # Parameter counts ------------------------------------------------------
        # Fiber: one OrbitalRotation per NN spatial link
        self.n_gamma: int = max(0, self.n_spatial - 1)
        # Core: one theta per core edge (ring if enabled)
        self.n_core: int = len(self.core_edges)
        # Per-layer bins and XY params (θ and β per edge)
        self.alpha_bins_per_layer: int = self.d_max
        self.jastrow_bins_per_layer: int = self.d_max
        self.xy_thetas_per_layer: int = self.xy_total_edges
        self.xy_betas_per_layer: int = self.xy_total_edges
        # Pair params only on l==0: L_pair * |pair_edges|
        self.pair_params_total: int = self.L_pair * len(self.pair_edges)
        # Circulant λ per distance 2..d_max
        self.circ_params: int = (self.d_max - 1) if (self.use_circulant and self.d_max >= 2) else 0

        self.n_params: int = (
            self.n_gamma
            + self.n_core
            + self.L
            * (
                self.alpha_bins_per_layer
                + self.xy_thetas_per_layer
                + self.xy_betas_per_layer
                + self.jastrow_bins_per_layer
            )
            + self.pair_params_total
            + self.circ_params
        )

    # ---------------------------- Helpers ---------------------------------
    def _build_core_edges(self) -> List[Tuple[int, int]]:
        edges: List[Tuple[int, int]] = []
        if self.n_spatial <= 1:
            return edges
        for p in range(self.n_spatial - 1):
            edges.append((p, p + 1))
        if self.use_ring_core and self.n_spatial > 2:
            edges.append((self.n_spatial - 1, 0))
        return edges

    def _edges_at_distance(self, d: int) -> List[Tuple[int, int]]:
        if d <= 0 or self.n_spatial <= 1:
            return []
        return [(p, p + d) for p in range(self.n_spatial - d)]

    def _build_screened_edges(self, d_max: int, degree_cap: int) -> Dict[int, List[Tuple[int, int]]]:
        by_d: Dict[int, List[Tuple[int, int]]] = {d: [] for d in range(1, max(1, d_max) + 1)}
        deg: Dict[int, int] = {p: 0 for p in range(self.n_spatial)}
        for d in range(1, max(1, d_max) + 1):
            for (p, q) in self._edges_at_distance(d):
                if deg[p] < degree_cap and deg[q] < degree_cap:
                    by_d[d].append((p, q))
                    deg[p] += 1
                    deg[q] += 1
        return by_d

    def _w_alpha(self, p: int) -> int:
        return 2 * p

    def _w_beta(self, p: int) -> int:
        return 2 * p + 1

    def _apply_xy_beta_theta(self, theta, beta, p: int, q: int) -> None:
        # Implement XY(β,θ) using phase frames around SingleExcitation for both spins
        for w_p, w_q in ((self._w_alpha(p), self._w_alpha(q)), (self._w_beta(p), self._w_beta(q))):
            qml.RZ(phi=beta / 2.0, wires=w_p)
            qml.RZ(phi=-beta / 2.0, wires=w_q)
            qml.SingleExcitation(phi=theta, wires=[w_p, w_q])
            qml.RZ(phi=-beta / 2.0, wires=w_p)
            qml.RZ(phi=beta / 2.0, wires=w_q)

    def _apply_xy_theta_only(self, theta, p: int, q: int) -> None:
        # Core XY without β
        for w_p, w_q in ((self._w_alpha(p), self._w_alpha(q)), (self._w_beta(p), self._w_beta(q))):
            qml.SingleExcitation(phi=theta, wires=[w_p, w_q])

    def _apply_zz_echo(self, alpha, p: int, q: int, sign: float) -> None:
        # ZZ phases on same-spin pairs; IsingZZ(phi) = exp(-i phi/2 Z⊗Z)
        phi = sign * 2.0 * alpha
        qml.IsingZZ(phi=phi, wires=[self._w_alpha(p), self._w_alpha(q)])
        qml.IsingZZ(phi=phi, wires=[self._w_beta(p), self._w_beta(q)])

    def _apply_jastrow_bin(self, phi, p: int, q: int) -> None:
        # Approximate (n_p-1)(n_q-1) via ZZ on all spin combinations (commuting set)
        qml.IsingZZ(phi=phi, wires=[self._w_alpha(p), self._w_alpha(q)])
        qml.IsingZZ(phi=phi, wires=[self._w_beta(p), self._w_beta(q)])
        qml.IsingZZ(phi=phi, wires=[self._w_alpha(p), self._w_beta(q)])
        qml.IsingZZ(phi=phi, wires=[self._w_beta(p), self._w_alpha(q)])

    def _apply_pair_exchange(self, varphi, p: int, q: int) -> None:
        # Seniority-zero pair exchange between spatial orbitals p and q
        wires4 = [self._w_alpha(p), self._w_beta(p), self._w_alpha(q), self._w_beta(q)]
        qml.FermionicDoubleExcitation(weight=varphi, wires1=wires4[:2], wires2=wires4[2:])

    def _hf_bitstring(self) -> List[int]:
        occ = [0] * self.n_qubits
        n_alpha = self.n_elec // 2 + (self.n_elec % 2)
        n_beta = self.n_elec // 2
        for p in range(min(n_alpha, self.n_spatial)):
            occ[self._w_alpha(p)] = 1
        for p in range(min(n_beta, self.n_spatial)):
            occ[self._w_beta(p)] = 1
        return occ

    # ----------------------------- Circuit --------------------------------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the APEX-CORE-ECHO-JLap circuit.

        Args:
            params (qml.numpy.ndarray): flattened parameter vector of length self.n_params
        """
        # Prepare HF reference
        qml.BasisState(state=self._hf_bitstring(), wires=list(range(self.n_qubits)))

        idx = 0
        # Fiber: spin-adapted orbital rotations on NN pairs (2-color schedule)
        if self.n_gamma > 0:
            gammas = params[idx : idx + self.n_gamma]
            idx += self.n_gamma
            for parity in (0, 1):
                for p in range(self.n_spatial - 1):
                    if p % 2 == parity:
                        w = [self._w_alpha(p), self._w_beta(p), self._w_alpha(p + 1), self._w_beta(p + 1)]
                        qml.OrbitalRotation(phi=gammas[p], wires=w)

        # Guaranteed XY core (NN ring or chain)
        if self.n_core > 0:
            core_thetas = params[idx : idx + self.n_core]
            idx += self.n_core
            e = 0
            for parity in (0, 1):
                for (p, q) in self.core_edges:
                    if p % 2 == parity:
                        self._apply_xy_theta_only(theta=core_thetas[e], p=p, q=q)
                        e += 1

        # Main layers
        for l in range(self.L):
            # Distance-binned α for echo
            alpha_bins = params[idx: idx + self.alpha_bins_per_layer]
            idx += self.alpha_bins_per_layer

            # XY(β,θ) per screened edge (order: increasing distance, then listed order)
            layer_edges: List[Tuple[int, int]] = []
            for d in range(1, self.d_max + 1):
                layer_edges.extend(self.xy_edges_by_d.get(d, []))
            thetas = params[idx: idx + len(layer_edges)]
            idx += len(layer_edges)
            betas = params[idx: idx + len(layer_edges)]
            idx += len(layer_edges)

            # Pre-echo ZZ: e^{-i α ZZ}
            for d in range(1, self.d_max + 1):
                alpha_d = alpha_bins[d - 1]
                for (p, q) in self.xy_edges_by_d.get(d, []):
                    self._apply_zz_echo(alpha=alpha_d, p=p, q=q, sign=+1.0)

            # XY with 2-color schedule per distance
            cursor = 0
            for d in range(1, self.d_max + 1):
                edges_d = self.xy_edges_by_d.get(d, [])
                if not edges_d:
                    continue
                for parity in (0, 1):
                    for (p, q) in edges_d:
                        if p % 2 == parity:
                            self._apply_xy_beta_theta(theta=thetas[cursor], beta=betas[cursor], p=p, q=q)
                            cursor += 1

            # Post-echo ZZ: e^{+i α ZZ} (inverse sign)
            for d in range(1, self.d_max + 1):
                alpha_d = alpha_bins[d - 1]
                for (p, q) in self.xy_edges_by_d.get(d, []):
                    self._apply_zz_echo(alpha=alpha_d, p=p, q=q, sign=-1.0)

            # Pair exchange only after first XY layer
            if l == 0 and self.L_pair > 0 and len(self.pair_edges) > 0:
                # up to two pair layers
                for _k in range(self.L_pair):
                    varphis = params[idx: idx + len(self.pair_edges)]
                    idx += len(self.pair_edges)
                    for j, (p, q) in enumerate(self.pair_edges):
                        self._apply_pair_exchange(varphi=varphis[j], p=p, q=q)

            # Jastrow distance-tied per layer
            jphis = params[idx: idx + self.jastrow_bins_per_layer]
            idx += self.jastrow_bins_per_layer
            for d in range(1, self.d_max + 1):
                phi_d = jphis[d - 1]
                for (p, q) in self.j_edges_by_d.get(d, []):
                    self._apply_jastrow_bin(phi=phi_d, p=p, q=q)

        # Optional circulant booster: λ per distance d=2..d_max
        if self.circ_params > 0:
            lambdas = params[idx: idx + self.circ_params]
            idx += self.circ_params
            for d in range(2, self.d_max + 1):
                lam = lambdas[d - 2]
                edges_d = self._edges_at_distance(d)
                for parity in (0, 1):
                    for (p, q) in edges_d:
                        if p % 2 == parity:
                            self._apply_xy_theta_only(theta=lam, p=p, q=q)

        return
