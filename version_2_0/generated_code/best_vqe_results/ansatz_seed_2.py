from typing import cast, Dict, List, Optional, Tuple

import numpy as np
import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class LRFHA(BaseVQEAnsatz):
    """Low-Rank Factorized Hamiltonian Ansatz (LRF-HA).

    This ansatz constructs collective correlation channels by factorizing a
    proxy coupling matrix derived from orbital layout and HF occupancy.
    It alternates diagonal ZZ (Jastrow-like) and number-conserving XY hopping
    terms per factor, sharing weights across selected edges.

    Only allowed MolecularHamiltonian methods are used.

    Args:
        device (BaseDevice): Target device wrapper.
        hamiltonian (MolecularHamiltonian): Molecular Hamiltonian.
        layers (int, optional): Number of layers L. Defaults to 3.
        norm_coverage (float, optional): Target cumulative spectral coverage for
            rank selection (0<..<=1). Defaults to 0.98.
        per_factor_edges (Optional[int], optional): Max kept pairs per factor T.
            Defaults to None -> T = min(3*N, N*(N-1)/4).
        restrict_xy_occvir (bool, optional): Restrict XY pairs to HF occ-vir.
            Defaults to True.
        small_angle (float, optional): Nominal small-angle scale for typical
            parameter initialization (external). Defaults to 0.05.

    Notes:
        - Parameters are passed via 'params' during optimization; this class
          defines their count and the circuit structure.
        - Parameter layout per layer: [alpha_K for K=1..R, beta_K for K=1..R].
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        layers: int = 3,
        norm_coverage: float = 0.98,
        per_factor_edges: Optional[int] = None,
        restrict_xy_occvir: bool = True,
        small_angle: float = 0.05,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # System sizes
        self.n_qubits: int = int(self.hamiltonian.get_n_qubits())
        N = self.n_qubits
        n_elec_active = int(self.hamiltonian.get_active_electrons())
        n_elec_full = int(self.hamiltonian.get_electrons())
        n_elec = n_elec_active if n_elec_active > 0 else n_elec_full
        n_spatial = max(1, N // 2)

        # Spin-resolved electron numbers (alpha first, then beta block)
        n_alpha = min(n_spatial, (n_elec + 1) // 2)
        n_beta = min(n_spatial, n_elec - n_alpha)

        # Hyperparameters
        self.layers: int = max(1, int(layers))
        self.norm_coverage: float = float(norm_coverage)
        self.restrict_xy_occvir: bool = bool(restrict_xy_occvir)
        self.small_angle: float = float(small_angle)

        # HF reference state |Phi_HF>
        self.hf_state = self._build_hf_state(N=N, n_spatial=n_spatial, n_alpha=n_alpha, n_beta=n_beta)

        # Occupation sets for XY restriction
        self.occ_wires = set([i for i in range(0, n_alpha)] + [n_spatial + j for j in range(0, n_beta)])
        self.vir_wires = set([w for w in range(N) if w not in self.occ_wires])

        # Build a symmetric nonnegative proxy coupling matrix (|h|-like)
        M = self._proxy_coupling_matrix(N=N, n_spatial=n_spatial, occ_wires=self.occ_wires)

        # Low-rank factorization of M using eigen-decomposition
        eigvals, eigvecs = np.linalg.eigh(M)
        # keep nonnegative spectrum (numerical floor)
        eps = 1e-12
        pos_mask = eigvals > eps
        eigvals = eigvals[pos_mask]
        eigvecs = eigvecs[:, pos_mask]
        if eigvals.size == 0:
            # fallback: rank-1 uniform mode
            eigvals = np.array([1.0])
            eigvecs = np.ones((N, 1)) / np.sqrt(N)
        # sort by descending eigenvalue magnitude
        order = np.argsort(eigvals)[::-1]
        eigvals = eigvals[order]
        eigvecs = eigvecs[:, order]

        # Choose rank R to reach coverage, capped
        sq = eigvals**2
        total_sq = float(np.sum(sq)) if float(np.sum(sq)) > 0 else 1.0
        cumsum = np.cumsum(sq)
        R_sel = int(np.searchsorted(cumsum / total_sq, self.norm_coverage, side="left") + 1)
        R_max = min(8, max(1, int(np.ceil(N / 4))))
        self.R: int = int(max(1, min(R_sel, R_max)))

        # Edges per factor (sparsification)
        default_T = min(3 * N, (N * (N - 1)) // 4) if N >= 2 else 0
        self.T: int = int(default_T if per_factor_edges is None else max(0, int(per_factor_edges)))

        # Precompute factor edges and normalized coefficients per channel
        self.zz_pairs: List[List[Tuple[int, int, float]]] = []  # per factor K: list of (p,q,c_Kpq)
        self.xy_pairs: List[List[Tuple[int, int, float]]] = []  # per factor K: list of (p,q,c_Kpq)

        for k in range(self.R):
            lam = float(eigvals[k])
            u = np.abs(eigvecs[:, k])  # nonnegative weights; parameter signs handled by angles
            # build all p<q pairs with raw coefficients
            pairs: List[Tuple[int, int, float]] = []
            for p in range(N - 1):
                up = float(u[p])
                for q in range(p + 1, N):
                    uq = float(u[q])
                    c_raw = lam * up * uq
                    if c_raw > 0.0:
                        pairs.append((p, q, c_raw))
            # sort by magnitude
            pairs.sort(key=lambda t: t[2], reverse=True)

            # Select ZZ pairs (top-T)
            pairs_zz = pairs[: self.T] if self.T > 0 else pairs
            ssum_zz = float(sum(c for _, _, c in pairs_zz))
            if ssum_zz <= 0.0 and len(pairs_zz) > 0:
                ssum_zz = float(len(pairs_zz))
            norm_pairs_zz: List[Tuple[int, int, float]] = []
            for p, q, c in pairs_zz:
                coeff = c / ssum_zz if ssum_zz > 0 else 0.0
                norm_pairs_zz.append((p, q, coeff))
            self.zz_pairs.append(norm_pairs_zz)

            # Select XY pairs (respect occ-vir if requested), then top-T
            if self.restrict_xy_occvir:
                pairs_xy_all = [(p, q, c) for (p, q, c) in pairs if ((p in self.occ_wires and q in self.vir_wires) or (q in self.occ_wires and p in self.vir_wires))]
            else:
                pairs_xy_all = pairs
            pairs_xy = pairs_xy_all[: self.T] if self.T > 0 else pairs_xy_all
            ssum_xy = float(sum(c for _, _, c in pairs_xy))
            if ssum_xy <= 0.0 and len(pairs_xy) > 0:
                ssum_xy = float(len(pairs_xy))
            norm_pairs_xy: List[Tuple[int, int, float]] = []
            for p, q, c in pairs_xy:
                coeff = c / ssum_xy if ssum_xy > 0 else 0.0
                norm_pairs_xy.append((p, q, coeff))
            self.xy_pairs.append(norm_pairs_xy)

        # Total number of parameters: per layer 2R (alphas and betas)
        self.n_params = int(self.layers * (2 * self.R))

    def _build_hf_state(self, N: int, n_spatial: int, n_alpha: int, n_beta: int):
        state = [0] * N
        for i in range(min(n_alpha, n_spatial)):
            state[i] = 1
        for j in range(min(n_beta, n_spatial)):
            w = n_spatial + j
            if w < N:
                state[w] = 1
        return qml.numpy.array(state, dtype=int)

    def _proxy_coupling_matrix(self, N: int, n_spatial: int, occ_wires: set) -> np.ndarray:
        # Distance-based, HF-aware proxy for |h| with enhanced occ-vir and near-neighbour strength
        if N <= 1:
            return np.zeros((N, N))
        M = np.zeros((N, N), dtype=float)
        sigma = max(1.0, N / 4.0)
        for p in range(N - 1):
            sp_p = p if p < n_spatial else p - n_spatial
            spin_p = 0 if p < n_spatial else 1
            for q in range(p + 1, N):
                sp_q = q if q < n_spatial else q - n_spatial
                spin_q = 0 if q < n_spatial else 1
                dist = abs(sp_p - sp_q)
                base = np.exp(-dist / sigma)
                # Spin and occupancy heuristics
                same_spin = 1.1 if spin_p == spin_q else 0.95
                both_occ = (p in occ_wires) and (q in occ_wires)
                both_vir = (p not in occ_wires) and (q not in occ_wires)
                occvir = not (both_occ or both_vir)
                occvir_boost = 1.5 if occvir and spin_p == spin_q else 1.0
                pair_type = 0.9 if both_occ or both_vir else 1.0
                nn_boost = 1.2 if dist == 1 else 1.0
                w = base * same_spin * occvir_boost * pair_type * nn_boost
                M[p, q] = w
                M[q, p] = w
        # small diagonal to ensure positive definiteness
        np.fill_diagonal(M, np.maximum(1e-6, 1e-3 * np.mean(M) if np.any(M > 0) else 1e-6))
        return M

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the LRF-HA ansatz circuit.

        Parameter order per layer: [alpha_1..alpha_R, beta_1..beta_R].
        """
        N = self.n_qubits
        qml.BasisState(state=self.hf_state, wires=list(range(N)))

        idx = 0
        for _ in range(self.layers):
            # Alphas for ZZ channel
            alphas = [params[idx + k] for k in range(self.R)]
            idx += self.R
            # Betas for XY channel
            betas = [params[idx + k] for k in range(self.R)]
            idx += self.R

            # Apply per-factor ZZ and XY blocks
            for k in range(self.R):
                a_k = alphas[k]
                for (p, q, c) in self.zz_pairs[k]:
                    # IsingZZ(phi) = exp(i * phi/2 * Z⊗Z); set phi = -2 * a_k * c
                    qml.IsingZZ(phi=-2.0 * a_k * c, wires=[p, q])
                b_k = betas[k]
                for (p, q, c) in self.xy_pairs[k]:
                    # IsingXY(phi) = exp(i * phi/4 * (XX+YY)); set phi = -2 * b_k * c
                    qml.IsingXY(phi=-2.0 * b_k * c, wires=[p, q])
