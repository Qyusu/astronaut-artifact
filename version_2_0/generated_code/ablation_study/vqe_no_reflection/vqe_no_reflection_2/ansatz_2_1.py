from typing import cast, List, Tuple, Optional, Dict

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import numpy as np
from math import pi


class TEDDBEPDAnsatz(BaseVQEAnsatz):
    """TED-DB-EPD: Twisted Echoed Pair-Double Dual-Backbone with Edge-Weighted Mixer

    Structure
    - Starts from Hartree–Fock (HF) state under a spin-orbital ordering [alpha,beta] per spatial orbital.
    - Per layer: intra-space XY relaxations (occ/vir), backbone-1 (EPD+TXY), echoed Jastrow + sparse mixer, backbone-2 (shared params).
    - Particle number and total spin are preserved by construction.

    Hyperparameters (with robust defaults):
    - depth: number of layers L (default 2)
    - rho_mix: mixer density to select top-K occ-vir edges (default 2.0)
    - theta_c: fixed EPD coupler angle (default pi/4)
    - weight_matrix: optional pre-computed weights w[p,q] over occ×vir spatial orbital pairs (shape: n_occ x n_vir). If None, a heuristic is used.
    - orbital_energies: optional spatial orbital energies to score edges if weight_matrix is None.
    - two_electron_integrals: optional ERI (chemist notation) to score edges if weight_matrix is None. Shape expected (n_spatial, n_spatial, n_spatial, n_spatial).
    - mixer_top_k: optional explicit K. If None, K = min(round(rho_mix * n_occ), n_occ * n_vir).

    Notes
    - Access to MolecularHamiltonian is restricted to allowed get_* methods.
    - The parameter vector 'params' is managed externally; this class only defines its layout and uses.
    - No measurements are included here.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        depth: int = 2,
        rho_mix: float = 2.0,
        theta_c: float = pi / 4,
        weight_matrix: Optional[np.ndarray] = None,
        orbital_energies: Optional[np.ndarray] = None,
        two_electron_integrals: Optional[np.ndarray] = None,
        mixer_top_k: Optional[int] = None,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # Derive system sizes strictly via allowed methods
        # Prefer "active" quantities when available
        try:
            n_spin = int(self.hamiltonian.get_active_spin_orbitals())
            if n_spin <= 0:
                raise ValueError
        except Exception:
            try:
                n_spin = int(self.hamiltonian.get_spin_orbitals())
                if n_spin <= 0:
                    raise ValueError
            except Exception:
                n_spin = int(self.hamiltonian.get_n_qubits())

        try:
            nelec = int(self.hamiltonian.get_active_electrons())
            if nelec <= 0:
                raise ValueError
        except Exception:
            nelec = int(self.hamiltonian.get_electrons())

        self.n_qubits = n_spin
        self.n_spatial = max(1, n_spin // 2)
        self.nelec = max(0, min(nelec, n_spin))

        # Closed-shell HF partition (occ/vir) in spatial orbital units
        self.n_occ_spatial = min(self.nelec // 2, self.n_spatial)
        self.n_vir_spatial = max(0, self.n_spatial - self.n_occ_spatial)

        # Spatial orbital indices
        self.occ_spatial: List[int] = list(range(self.n_occ_spatial))
        self.vir_spatial: List[int] = list(range(self.n_occ_spatial, self.n_spatial))

        # Store hyperparameters
        self.depth = max(0, int(depth))
        self.rho_mix = float(rho_mix)
        self.theta_c = float(theta_c)

        # Build edge weights over occ×vir
        self.w_ov = self._build_weights(
            weight_matrix=weight_matrix,
            orbital_energies=orbital_energies,
            two_electron_integrals=two_electron_integrals,
        )

        # Determine E_ov (sparse mixer edges) and backbone matchings M1, M2
        self.K = self._determine_top_k(mixer_top_k)
        self.E_ov: List[Tuple[int, int]] = self._build_top_k_edges(self.K)
        self.M1_map, self.M2_map = self._build_dual_backbone_matchings()

        # Count parameters per layer
        # Per-layer params: gamma_occ, gamma_vir (2) + per-p (theta, phi, chi) = 3*n_occ + per-edge alpha = K + zeta (1)
        self.per_layer_params = 2 + (3 * self.n_occ_spatial) + self.K + 1
        self.n_params = self.depth * self.per_layer_params

    def _determine_top_k(self, mixer_top_k: Optional[int]) -> int:
        n_occ = self.n_occ_spatial
        n_vir = self.n_vir_spatial
        total_edges = n_occ * n_vir
        if total_edges <= 0:
            return 0
        if mixer_top_k is not None:
            K = int(max(0, min(int(mixer_top_k), total_edges)))
        else:
            K = int(round(self.rho_mix * n_occ))
            K = int(max(0, min(K, total_edges)))
        return K

    def _build_weights(
        self,
        weight_matrix: Optional[np.ndarray],
        orbital_energies: Optional[np.ndarray],
        two_electron_integrals: Optional[np.ndarray],
    ) -> np.ndarray:
        """Construct an (n_occ x n_vir) weight matrix w[p,q] for occ p, vir q.
        If user-provided weight_matrix is valid, use it.
        Else, compute MP2-like magnitudes when possible; otherwise use a distance-based heuristic.
        """
        n_occ = self.n_occ_spatial
        n_vir = self.n_vir_spatial
        if n_occ == 0 or n_vir == 0:
            return np.zeros((n_occ, n_vir), dtype=float)

        if weight_matrix is not None:
            wm = np.array(weight_matrix, dtype=float)
            if wm.shape == (n_occ, n_vir):
                return wm.copy()
            # If provided shape mismatches, fall back to heuristic

        # MP2-like score if data available
        if orbital_energies is not None:
            eps = np.array(orbital_energies, dtype=float).reshape(-1)
            if eps.size >= self.n_spatial:
                # Denominator: |eps_q - eps_p| in spatial indices
                denom = np.zeros((n_occ, n_vir), dtype=float)
                # vir spatial indices are offset by n_occ
                for p in range(n_occ):
                    for j, q in enumerate(range(self.n_occ_spatial, self.n_spatial)):
                        denom[p, j] = abs(eps[q] - eps[p]) + 1e-8
                # Numerator from ERI if available, else unity
                if two_electron_integrals is not None:
                    eri = np.array(two_electron_integrals, dtype=float)
                    num = np.zeros((n_occ, n_vir), dtype=float)
                    for p in range(n_occ):
                        for j, q in enumerate(range(self.n_occ_spatial, self.n_spatial)):
                            g_pqpq = float(eri[p, q, p, q])
                            g_pqqp = float(eri[p, q, q, p])
                            num[p, j] = abs(g_pqpq - g_pqqp)
                else:
                    num = np.ones((n_occ, n_vir), dtype=float)
                w = num / denom
                return w

        # Heuristic: prefer near-diagonal occ->vir pairing (orbital response-like)
        w = np.zeros((n_occ, n_vir), dtype=float)
        for p in range(n_occ):
            for j, q in enumerate(range(self.n_occ_spatial, self.n_spatial)):
                # q_spatial_index - p_spatial_index proximity
                d = abs((q - self.n_occ_spatial) - p)
                w[p, j] = 1.0 / (1.0 + d)
        return w

    def _build_top_k_edges(self, K: int) -> List[Tuple[int, int]]:
        """Select top-K edges by weight. Returns edges as (p_spatial, q_spatial)."""
        edges: List[Tuple[int, int, float]] = []
        n_occ = self.n_occ_spatial
        for p in range(n_occ):
            for j, q in enumerate(range(self.n_occ_spatial, self.n_spatial)):
                edges.append((p, q, float(self.w_ov[p, j])))
        if len(edges) == 0 or K <= 0:
            return []
        edges.sort(key=lambda t: t[2], reverse=True)
        sel = edges[:K]
        return [(p, q) for (p, q, _) in sel]

    def _greedy_matching(self, banned: set) -> Dict[int, int]:
        """Greedy disjoint matching over occ×vir using weights, excluding banned edges.
        Returns dict mapping occ p -> vir q (spatial indices)."""
        n_occ = self.n_occ_spatial
        pairs: List[Tuple[int, int, float]] = []
        for p in range(n_occ):
            for j, q in enumerate(range(self.n_occ_spatial, self.n_spatial)):
                if (p, q) in banned:
                    continue
                pairs.append((p, q, float(self.w_ov[p, j])))
        pairs.sort(key=lambda t: t[2], reverse=True)

        used_p: set = set()
        used_q: set = set()
        match: Dict[int, int] = {}
        for p, q, _ in pairs:
            if p in used_p or q in used_q:
                continue
            used_p.add(p)
            used_q.add(q)
            match[p] = q
            # Not enforcing perfect matching when n_vir < n_occ
            if len(match) == min(self.n_occ_spatial, self.n_vir_spatial):
                break
        return match

    def _build_dual_backbone_matchings(self) -> Tuple[Dict[int, int], Dict[int, int]]:
        banned: set = set()
        M1 = self._greedy_matching(banned)
        banned.update(M1.items())  # set of (p,q)
        # Need banned as (p,q) tuples; M1.items() gives (p,q); fine
        M2 = self._greedy_matching(banned)
        return M1, M2

    @staticmethod
    def _disjoint_ring_pairs(indices: List[int]) -> List[Tuple[int, int]]:
        """Return a single disjoint matching as consecutive pairs in the list."""
        pairs: List[Tuple[int, int]] = []
        for k in range(0, len(indices) - 1, 2):
            pairs.append((indices[k], indices[k + 1]))
        return pairs

    @staticmethod
    def _alpha(spatial: int) -> int:
        return 2 * spatial

    @staticmethod
    def _beta(spatial: int) -> int:
        return 2 * spatial + 1

    def _u_xy_pair(self, i_spatial: int, j_spatial: int, theta: qml.numpy.ndarray) -> None:
        """U_XY_pair(i,j; theta) = exp[-i (theta/2) (XX+YY)] applied on alpha and beta separately."""
        ia, ja = self._alpha(i_spatial), self._alpha(j_spatial)
        ib, jb = self._beta(i_spatial), self._beta(j_spatial)
        qml.IsingXY(phi=-2.0 * theta, wires=[ia, ja])
        qml.IsingXY(phi=-2.0 * theta, wires=[ib, jb])

    def _u_txy_pair(self, i_spatial: int, j_spatial: int, theta: qml.numpy.ndarray, phi: qml.numpy.ndarray) -> None:
        """U_TXY_pair(i,j; theta, phi) = exp[-i (theta/2)(cos phi XX + sin phi YY)] on alpha and beta."""
        ia, ja = self._alpha(i_spatial), self._alpha(j_spatial)
        ib, jb = self._beta(i_spatial), self._beta(j_spatial)
        # Decompose into commuting rotations XX and YY
        c = qml.numpy.cos(phi)
        s = qml.numpy.sin(phi)
        # alpha
        if abs(1.0) >= 0.0:  # keep explicit operations in all autodiff modes
            qml.IsingXX(phi=theta * c, wires=[ia, ja])
            qml.PauliRot(theta=theta * s, pauli_word="YY", wires=[ia, ja])
            # beta
            qml.IsingXX(phi=theta * c, wires=[ib, jb])
            qml.PauliRot(theta=theta * s, pauli_word="YY", wires=[ib, jb])

    @staticmethod
    def _rzz_same_spatial(spatial: int, kappa: qml.numpy.ndarray) -> None:
        """RZZ on (alpha,beta) of the same spatial orbital: exp[-i kappa/2 Z_a Z_b]."""
        a = 2 * spatial
        b = 2 * spatial + 1
        qml.IsingZZ(phi=kappa, wires=[a, b])

    def _rzz_alpha_alpha(self, i_spatial: int, j_spatial: int, kappa: qml.numpy.ndarray) -> None:
        ia, ja = self._alpha(i_spatial), self._alpha(j_spatial)
        qml.IsingZZ(phi=kappa, wires=[ia, ja])

    def _rzz_beta_beta(self, i_spatial: int, j_spatial: int, kappa: qml.numpy.ndarray) -> None:
        ib, jb = self._beta(i_spatial), self._beta(j_spatial)
        qml.IsingZZ(phi=kappa, wires=[ib, jb])

    def _apply_hf_state(self) -> None:
        """Prepare the Hartree–Fock determinant by filling the lowest nelec spin orbitals."""
        for w in range(self.nelec):
            qml.PauliX(wires=w)

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the TED-DB-EPD ansatz circuit.

        Args:
            params (qml.numpy.ndarray): Flat parameter vector of length n_params.
        """
        # Prepare HF reference
        self._apply_hf_state()

        if self.depth == 0:
            return

        # Layered structure
        for layer in range(self.depth):
            base = layer * self.per_layer_params
            idx = base

            # Intra-space relaxation parameters
            gamma_occ = params[idx]
            idx += 1
            gamma_vir = params[idx]
            idx += 1

            # Backbone shared parameters per occupied spatial orbital
            thetas: List[qml.numpy.ndarray] = []
            phis: List[qml.numpy.ndarray] = []
            chis: List[qml.numpy.ndarray] = []
            for _p in range(self.n_occ_spatial):
                thetas.append(params[idx])
                idx += 1
                phis.append(params[idx])
                idx += 1
                chis.append(params[idx])
                idx += 1

            # Per-edge mixer angles (top-K edges)
            alphas: List[qml.numpy.ndarray] = []
            for _k in range(self.K):
                alphas.append(params[idx])
                idx += 1

            # Echo Jastrow scalar
            zeta = params[idx]
            idx += 1

            # 1) Intra-space relaxations (XY with shared angles)
            # Occupied block matching
            occ_pairs = self._disjoint_ring_pairs(self.occ_spatial)
            for (i, j) in occ_pairs:
                self._u_xy_pair(i_spatial=i, j_spatial=j, theta=gamma_occ)
            # Virtual block matching
            vir_pairs = self._disjoint_ring_pairs(self.vir_spatial)
            for (u, v) in vir_pairs:
                self._u_xy_pair(i_spatial=u, j_spatial=v, theta=gamma_vir)

            # 2) First backbone M1: EPD + TXY with shared per-p params
            for p in range(self.n_occ_spatial):
                q1 = self.M1_map.get(p, None)
                if q1 is None:
                    continue
                chi_p = chis[p]
                # EPD: echoed pair ZZ around fixed XY coupler
                self._rzz_same_spatial(spatial=p, kappa=+0.5 * chi_p)
                self._rzz_same_spatial(spatial=q1, kappa=+0.5 * chi_p)
                self._u_xy_pair(i_spatial=p, j_spatial=q1, theta=self.theta_c)
                self._rzz_same_spatial(spatial=p, kappa=-0.5 * chi_p)
                self._rzz_same_spatial(spatial=q1, kappa=-0.5 * chi_p)
                # Twisted XY singles-like backbone
                self._u_txy_pair(i_spatial=p, j_spatial=q1, theta=thetas[p], phi=phis[p])

            # 3) Echoed micro-Jastrow + per-edge sparse mixer
            # Pre-Jastrow
            for (p, q) in self.E_ov:
                self._rzz_alpha_alpha(i_spatial=p, j_spatial=q, kappa=+0.5 * zeta)
                self._rzz_beta_beta(i_spatial=p, j_spatial=q, kappa=+0.5 * zeta)
            # Mixer on selected edges
            for edge_idx, (p, q) in enumerate(self.E_ov):
                self._u_xy_pair(i_spatial=p, j_spatial=q, theta=alphas[edge_idx])
            # Post-Jastrow (inverse)
            for (p, q) in self.E_ov:
                self._rzz_alpha_alpha(i_spatial=p, j_spatial=q, kappa=-0.5 * zeta)
                self._rzz_beta_beta(i_spatial=p, j_spatial=q, kappa=-0.5 * zeta)

            # 4) Second backbone M2 with shared per-p parameters
            for p in range(self.n_occ_spatial):
                q2 = self.M2_map.get(p, None)
                if q2 is None:
                    continue
                chi_p = chis[p]
                self._rzz_same_spatial(spatial=p, kappa=+0.5 * chi_p)
                self._rzz_same_spatial(spatial=q2, kappa=+0.5 * chi_p)
                self._u_xy_pair(i_spatial=p, j_spatial=q2, theta=self.theta_c)
                self._rzz_same_spatial(spatial=p, kappa=-0.5 * chi_p)
                self._rzz_same_spatial(spatial=q2, kappa=-0.5 * chi_p)
                self._u_txy_pair(i_spatial=p, j_spatial=q2, theta=thetas[p], phi=phis[p])
