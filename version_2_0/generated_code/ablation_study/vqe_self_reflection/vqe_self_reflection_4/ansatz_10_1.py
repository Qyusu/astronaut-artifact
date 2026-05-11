from typing import cast, List, Tuple

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math


class DegeneracyAwareR2GeminalPairModeMixingDualMatchingSandwichRank3GlobalZZAnsatz(BaseVQEAnsatz):
    """Degeneracy-Aware r=2 Geminal + Pair-Mode Mixing + Dual-Matching Sandwich + Rank-3 Global ZZ (final-refinement)

    Mapping-agnostic, spin-tied design using XY/ZZ primitives. Works for any number of qubits.

    Hyperparameters are auto-chosen from system size with safe defaults.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        L_layers: int = 2,  # number of dual-matching sandwich layers
        include_premix: bool = True,  # U_G^{min}
        include_brickwork: bool = True,  # BW distances up to 4
        include_dyad: bool | None = None,  # long-range dyadic if m>=8
        include_rank3: bool = True,  # global rank-3 ZZ
        tau_zz: float = 5e-3,  # truncation threshold for rank-3 pairwise mode
        include_pair_density: bool = True,  # pair-density stir RZ per spatial orbital
        include_intra_pair_zz: bool = True,  # ZZ within spatial pair
        include_pairmix: bool = True,  # XY within spatial pair
        include_ring: bool | None = None,  # ring-XY across spatial neighbors with wrap
        include_bridges: bool | None = None,  # mirror bridges
        enable_r2: bool | None = None,  # enable r=2 geminal block (2 gadgets) else r=1 (1 gadget)
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # System size
        self.n_qubits: int = self.hamiltonian.get_n_qubits()
        # interpret as 2*m spin orbitals when even; if odd, drop last as dangling
        self.m_spatial: int = max(1, self.n_qubits // 2)
        self.two_spin_blocks: bool = self.n_qubits >= 2 * self.m_spatial

        # Hyperparameters and auto-defaults
        self.L_layers: int = max(0, int(L_layers))
        self.include_premix: bool = bool(include_premix)
        self.include_brickwork: bool = bool(include_brickwork)

        if include_dyad is None:
            self.include_dyad: bool = self.m_spatial >= 8 and (self.m_spatial % 2 == 0)
        else:
            self.include_dyad = bool(include_dyad)

        self.include_rank3: bool = bool(include_rank3)
        self.tau_zz: float = float(tau_zz)

        self.include_pair_density: bool = bool(include_pair_density)
        self.include_intra_pair_zz: bool = bool(include_intra_pair_zz)
        self.include_pairmix: bool = bool(include_pairmix)

        if include_ring is None:
            self.include_ring: bool = self.m_spatial >= 3
        else:
            self.include_ring = bool(include_ring)

        if include_bridges is None:
            self.include_bridges: bool = self.m_spatial >= 4
        else:
            self.include_bridges = bool(include_bridges)

        if enable_r2 is None:
            # simple deterministic rule: enable r=2 for moderate/large active spaces
            self.enable_r2: bool = self.m_spatial >= 4
        else:
            self.enable_r2 = bool(enable_r2)

        # Derived structures
        self.max_distance: int = min(4, max(0, self.m_spatial - 1)) if self.include_brickwork else 0

        # Precompute rank-3 vectors (length = n_qubits), spin-tied by spatial index
        self.rank3_vectors: List[List[float]] = self._build_rank3_vectors()

        # Precompute geminal edges (spatial pairs)
        self.geminal_edges: List[Tuple[int, int]] = self._select_geminal_edges()

        # Count parameters
        self.n_params: int = 0
        # U_G^{min} two shared angles
        if self.include_premix and self.m_spatial >= 2:
            self.n_params += 2
        # Brickwork distances
        self.n_params += self.max_distance
        # Dyadic long-range
        if self.include_dyad and self.m_spatial >= 2 and (self.m_spatial % 2 == 0):
            self.n_params += 1
        # Rank-3 (three scalars)
        if self.include_rank3 and self.n_qubits >= 2:
            self.n_params += 3
        # Pair-density RZ per spatial orbital
        if self.include_pair_density:
            self.n_params += self.m_spatial
        # Intra-pair ZZ per spatial orbital
        if self.include_intra_pair_zz and self.two_spin_blocks:
            self.n_params += self.m_spatial
        # Pair-mode mixing XY within spatial pair
        if self.include_pairmix and self.two_spin_blocks:
            self.n_params += self.m_spatial
        # Dual-matching sandwich: 2 shared params per layer (even/odd)
        if self.m_spatial >= 2:
            self.n_params += 2 * max(0, int(self.L_layers))
        # Ring
        if self.include_ring and self.m_spatial >= 2:
            self.n_params += 1
        # Bridges
        if self.include_bridges and self.m_spatial >= 2:
            self.n_params += 1
        # Geminals: r=2 → 2 gadgets, else 1 (if at least one edge exists)
        if len(self.geminal_edges) > 0:
            self.n_params += len(self.geminal_edges)

    def _alpha(self, p: int) -> int:
        return p

    def _beta(self, p: int) -> int:
        return self.m_spatial + p

    def _have_beta(self) -> bool:
        return self.two_spin_blocks

    def _neighbor_edges(self, d: int) -> List[Tuple[int, int]]:
        if d <= 0:
            return []
        m = self.m_spatial
        return [(i, i + d) for i in range(0, max(0, m - d))]

    def _even_matching(self) -> List[Tuple[int, int]]:
        m = self.m_spatial
        return [(i, i + 1) for i in range(0, m - 1, 2)]

    def _odd_matching(self) -> List[Tuple[int, int]]:
        m = self.m_spatial
        return [(i, i + 1) for i in range(1, m - 1, 2)]

    def _ring_edges(self) -> List[Tuple[int, int]]:
        m = self.m_spatial
        if m < 2:
            return []
        return [(i, (i + 1) % m) for i in range(m)]

    def _mirror_bridges(self) -> List[Tuple[int, int]]:
        m = self.m_spatial
        return [(i, m - 1 - i) for i in range(0, m // 2)]

    def _apply_spatial_edge_xy(self, p: int, q: int, phi: float) -> None:
        # alpha channel
        if self._alpha(p) < self.n_qubits and self._alpha(q) < self.n_qubits:
            qml.IsingXY(phi=phi, wires=[self._alpha(p), self._alpha(q)])
        # beta channel (spin-tied)
        if self._have_beta():
            if self._beta(p) < self.n_qubits and self._beta(q) < self.n_qubits:
                qml.IsingXY(phi=phi, wires=[self._beta(p), self._beta(q)])

    def _apply_spatial_edge_zz(self, p: int, q: int, phi: float) -> None:
        if self._alpha(p) < self.n_qubits and self._alpha(q) < self.n_qubits:
            qml.IsingZZ(phi=phi, wires=[self._alpha(p), self._alpha(q)])
        if self._have_beta():
            if self._beta(p) < self.n_qubits and self._beta(q) < self.n_qubits:
                qml.IsingZZ(phi=phi, wires=[self._beta(p), self._beta(q)])

    def _apply_intra_pair(self, p: int, *, xy_phi: float | None = None, zz_phi: float | None = None, rz_phi: float | None = None) -> None:
        # wires within a spatial pair
        a = self._alpha(p)
        b = self._beta(p) if self._have_beta() else None
        if b is not None and b < self.n_qubits:
            if xy_phi is not None:
                qml.IsingXY(phi=xy_phi, wires=[a, b])
            if zz_phi is not None:
                qml.IsingZZ(phi=zz_phi, wires=[a, b])
        # single-qubit Z stirs (apply to both spin channels if present)
        if rz_phi is not None:
            if a < self.n_qubits:
                qml.RZ(phi=rz_phi, wires=a)
            if self._have_beta() and (b is not None) and b < self.n_qubits:
                qml.RZ(phi=rz_phi, wires=b)

    def _build_rank3_vectors(self) -> List[List[float]]:
        # vectors over all qubits, spin-tied by spatial index i % m
        n = self.n_qubits
        m = self.m_spatial
        if n == 0:
            return [[], [], []]
        v0 = [1.0 for _ in range(n)]
        v1 = [1.0 if ((i % m) % 2 == 0) else -1.0 for i in range(n)] if m > 0 else [1.0 for _ in range(n)]
        v2 = []
        for i in range(n):
            si = (i % m) if m > 0 else 0
            val = math.sin(2.0 * math.pi * (si / max(1, m))) if m > 0 else 0.0
            v2.append(val)
        return [v0, v1, v2]

    def _select_geminal_edges(self) -> List[Tuple[int, int]]:
        # choose up to 2 disjoint spatial pairs near edges
        m = self.m_spatial
        edges: List[Tuple[int, int]] = []
        if m >= 2:
            edges.append((0, 1))
        if self.enable_r2 and m >= 4:
            edges.append((m - 2, m - 1))
        return edges

    def _prepare_hf(self) -> None:
        # prepare closed-shell HF by flipping first n_alpha and first n_beta orbitals
        n_so = self.n_qubits
        m = self.m_spatial
        # prefer active electrons if set sensibly
        n_active_e = self.hamiltonian.get_active_electrons()
        if n_active_e <= 0 or n_active_e > n_so:
            n_elec = min(self.hamiltonian.get_electrons(), n_so)
        else:
            n_elec = n_active_e
        n_alpha = min(m, n_elec // 2)
        n_beta = min(m, n_elec - n_alpha)
        for i in range(n_alpha):
            if i < n_so:
                qml.PauliX(wires=i)
        for j in range(n_beta):
            w = m + j
            if w < n_so:
                qml.PauliX(wires=w)

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the ansatz circuit.

        Args:
            params (qml.numpy.ndarray): parameters updated by the optimizer, shape (n_params,).
        """
        # Reference state
        self._prepare_hf()

        pidx = 0
        m = self.m_spatial

        # U_G^{min}: two shared XY angles on nearest neighbors (spin-tied)
        if self.include_premix and m >= 2:
            chi1 = params[pidx]; pidx += 1
            chi2 = params[pidx]; pidx += 1
            for (u, v) in self._neighbor_edges(1):
                self._apply_spatial_edge_xy(u, v, chi1)
            # a second pass with different shared angle
            for (u, v) in self._neighbor_edges(1):
                self._apply_spatial_edge_xy(u, v, chi2)

        # Brickwork at distances 1..min(4, m-1)
        for d in range(1, self.max_distance + 1):
            theta_d = params[pidx]; pidx += 1
            for (u, v) in self._neighbor_edges(d):
                self._apply_spatial_edge_xy(u, v, theta_d)

        # Dyadic long-range (i, i+m/2)
        if self.include_dyad and (m % 2 == 0) and m >= 2:
            theta_long = params[pidx]; pidx += 1
            half = m // 2
            for i in range(half):
                self._apply_spatial_edge_xy(i, i + half, theta_long)

        # Rank-3 global ZZ via truncated pairwise expansion
        if self.include_rank3 and self.n_qubits >= 2:
            lam0 = params[pidx]; pidx += 1
            lam1 = params[pidx]; pidx += 1
            lam2 = params[pidx]; pidx += 1
            lambdas = [lam0, lam1, lam2]
            for t in range(3):
                v = self.rank3_vectors[t]
                # apply ZZ terms for pairs p<q if |v_p v_q| >= tau
                for p in range(self.n_qubits):
                    vp = v[p]
                    if vp == 0.0:
                        continue
                    for q in range(p + 1, self.n_qubits):
                        vq = v[q]
                        prod = vp * vq
                        if abs(prod) >= self.tau_zz and prod != 0.0:
                            # IsingZZ(phi) = exp(-i phi/2 Z⊗Z); need phi = 4*lambda*vp*vq
                            phi = 4.0 * lambdas[t] * prod
                            qml.IsingZZ(phi=phi, wires=[p, q])

        # Pair-density stirs: per spatial orbital RZ on both spin channels
        if self.include_pair_density:
            for p in range(m):
                eta_p = params[pidx]; pidx += 1
                self._apply_intra_pair(p, rz_phi=eta_p)

        # Intra-pair ZZ (seniority-preserving) per spatial orbital
        if self.include_intra_pair_zz and self._have_beta():
            for p in range(m):
                eps_p = params[pidx]; pidx += 1
                self._apply_intra_pair(p, zz_phi=eps_p)

        # Pair-mode mixing XY within each spatial pair
        if self.include_pairmix and self._have_beta():
            for p in range(m):
                nu_p = params[pidx]; pidx += 1
                self._apply_intra_pair(p, xy_phi=nu_p)

        # r=2 geminals (pair-hopping) on selected spatial edges, spin-tied XY on both channels
        for (u, v) in self.geminal_edges:
            kappa = params[pidx]; pidx += 1
            self._apply_spatial_edge_xy(u, v, kappa)

        # Dual-matching sandwich layers with shared angles per matching
        if m >= 2:
            for _ in range(self.L_layers):
                theta_even = params[pidx]; pidx += 1
                for (u, v) in self._even_matching():
                    self._apply_spatial_edge_xy(u, v, theta_even)
                theta_odd = params[pidx]; pidx += 1
                for (u, v) in self._odd_matching():
                    self._apply_spatial_edge_xy(u, v, theta_odd)

        # Ring-XY with wrap-around (shared angle)
        if self.include_ring and m >= 2:
            zeta = params[pidx]; pidx += 1
            for (u, v) in self._ring_edges():
                self._apply_spatial_edge_xy(u, v, zeta)

        # Mirror bridges across the chain (shared angle)
        if self.include_bridges and m >= 2:
            bridge = params[pidx]; pidx += 1
            for (u, v) in self._mirror_bridges():
                self._apply_spatial_edge_xy(u, v, bridge)

        # done
        return
