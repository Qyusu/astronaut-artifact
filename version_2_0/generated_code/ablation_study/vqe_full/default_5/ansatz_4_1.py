from typing import cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.

import itertools
import math


class LRXJSU2DAHsymAGP(BaseVQEAnsatz):
    """Compiled LRXJ with SU(2)-Scalar Diagonal, Symmetric DAH, and Real-Space AGP Pair Network (LRXJ–SU2–DAHsym–AGP).

    This ansatz is number-of-qubits agnostic and automatically adapts to the active space size
    defined by the provided MolecularHamiltonian. It prepares the HF reference state and then
    applies L layers of structured, SU(2)-inspired operations consisting of:
      - Inter-bin XY networks with low-rank distance kernels (LRXJ block)
      - SU(2)-scalar diagonal terms (on-site pair ZZ and inter-orbital ZZ within bins)
      - Symmetric DAH intra-bin sandwich: Z-diagonal half phases around XY exchange
      - Real-space AGP-style pair network within bins (same-spin XY couplings)

    Hyperparameters have robust defaults chosen for high accuracy on typical small active spaces.

    Args:
        device (BaseDevice): quantum device wrapper
        hamiltonian (MolecularHamiltonian): molecular Hamiltonian wrapper
        L (int, optional): number of repeated layers. Defaults to 2.
        D (int | None, optional): number of spatial-orbital bins. If None, set to min(3, N_spatial).
            Defaults to None.
        rxy_rank (int | None, optional): rank R for the inter-bin XY low-rank kernel. If None, set to
            min(2, max(1, N_spatial//4)). Defaults to None.
        rxy_gammas (tuple[float, ...] | None, optional): decay rates for distance kernels exp(-gamma*|i-j|).
            If None, use (0.7, 0.25) truncated to rxy_rank. Defaults to None.
        prepare_hf (bool, optional): whether to initialize the Hartree-Fock reference state. Defaults to True.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        L: int = 2,
        D: int | None = None,
        rxy_rank: int | None = None,
        rxy_gammas: tuple[float, ...] | None = None,
        prepare_hf: bool = True,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)
        self.n_qubits = self.hamiltonian.get_n_qubits()

        # spin-orbitals = qubits; spatial orbitals = spin_orbitals // 2
        self.n_so = self.n_qubits
        self.n_spatial = max(1, self.n_so // 2)

        # Hyperparameters with adaptive defaults
        self.L = max(1, int(L))
        self.D = int(D) if D is not None else min(3, self.n_spatial)
        self.D = max(1, min(self.D, self.n_spatial))

        if rxy_rank is None:
            self.rxy_rank = min(2, max(1, self.n_spatial // 4))
        else:
            self.rxy_rank = max(1, int(rxy_rank))

        if rxy_gammas is None or len(rxy_gammas) == 0:
            base_gammas = (0.7, 0.25, 0.12, 0.06)
            self.rxy_gammas = tuple(base_gammas[: self.rxy_rank])
        else:
            self.rxy_gammas = tuple(rxy_gammas[: self.rxy_rank])
            if len(self.rxy_gammas) < self.rxy_rank:
                # pad with the last value for completeness
                self.rxy_gammas = self.rxy_gammas + (self.rxy_gammas[-1],) * (
                    self.rxy_rank - len(self.rxy_gammas)
                )

        self.prepare_hf = bool(prepare_hf)

        # Build binning over spatial orbitals (contiguous bins by default)
        self.bins = self._make_bins(self.n_spatial, self.D)

        # Intra-bin unordered spatial-orbital pairs per bin
        self.intra_pairs_per_bin: list[list[tuple[int, int]]] = [
            list(itertools.combinations(bin_spatials, 2)) for bin_spatials in self.bins
        ]

        # Inter-bin unordered edges for XY network; also record edge target-bin as the bin of the larger index's bin
        self.xy_edges: list[tuple[int, int]] = []  # pairs of spatial orbital indices (i, a), i < a
        self.xy_edge_target_bin: list[int] = []
        bin_index_of = {}
        for d, b in enumerate(self.bins):
            for p in b:
                bin_index_of[p] = d
        for d1 in range(self.D):
            for d2 in range(d1 + 1, self.D):
                for i in self.bins[d1]:
                    for a in self.bins[d2]:
                        if i != a:
                            p, q = (i, a) if i < a else (a, i)
                            self.xy_edges.append((p, q))
                            # choose target bin as the bin of the larger spatial index (q)
                            self.xy_edge_target_bin.append(bin_index_of[q])

        # Precompute low-rank distance kernel weights W[e, k] = exp(-gamma_k * |i - j|), normalized per k
        self.W_xy = None
        if len(self.xy_edges) > 0 and self.rxy_rank > 0:
            import numpy as _np  # local import to avoid polluting namespace unnecessarily

            E = len(self.xy_edges)
            self.W_xy = _np.zeros((E, self.rxy_rank), dtype=float)
            dists = _np.array([abs(i - j) for (i, j) in self.xy_edges], dtype=float)
            for k, gamma in enumerate(self.rxy_gammas):
                wk = _np.exp(-gamma * dists)
                m = float(wk.max()) if wk.size > 0 else 1.0
                if m <= 0.0:
                    m = 1.0
                self.W_xy[:, k] = wk / m

        # Parameter count per layer:
        #   beta_k (Rxy), delta_d (D), lambda_d (D), eta (1), zeta_d (D), theta_d (D), kappa_d (D)
        self.params_per_layer = self.rxy_rank + 5 * self.D + 1
        self.n_params = self.L * self.params_per_layer

    def _make_bins(self, n_spatial: int, D: int) -> list[list[int]]:
        # contiguous, near-equal-sized bins
        bins: list[list[int]] = [[] for _ in range(D)]
        if D <= 1:
            bins[0] = list(range(n_spatial))
            return bins
        size = math.ceil(n_spatial / D)
        idx = 0
        for d in range(D):
            start = d * size
            end = min(n_spatial, start + size)
            bins[d] = list(range(start, end))
            idx = end
            if idx >= n_spatial:
                break
        # ensure no empty trailing bins beyond n_spatial
        bins = [b for b in bins if len(b) > 0]
        # If due to rounding we reduced D, keep D consistent internally
        self.D = len(bins)
        return bins

    def _spatial_to_spin(self, p: int) -> tuple[int, int]:
        # Map spatial orbital index to (alpha, beta) qubit wires
        return 2 * p, 2 * p + 1

    def _hf_bitstring(self) -> list[int]:
        # Build HF occupation bitstring: fill lowest spin-orbitals with active electrons
        try:
            n_elec = int(self.hamiltonian.get_active_electrons())
        except Exception:
            try:
                n_elec = int(self.hamiltonian.get_electrons())
            except Exception:
                n_elec = self.n_so  # fallback: fully occupied if unknown; will be clipped below
        n_elec = max(0, min(n_elec, self.n_so))
        occ = [1] * n_elec + [0] * (self.n_so - n_elec)
        return occ

    def _param_slices(self, layer: int) -> tuple[slice, slice, slice, slice, slice, slice, slice]:
        # Return slices for (beta, delta, lambda, eta, zeta, theta, kappa) for a given layer
        off = layer * self.params_per_layer
        i0 = off
        i1 = i0 + self.rxy_rank
        i2 = i1 + self.D
        i3 = i2 + self.D
        i4 = i3 + 1
        i5 = i4 + self.D
        i6 = i5 + self.D
        i7 = i6 + self.D
        return slice(i0, i1), slice(i1, i2), slice(i2, i3), slice(i3, i4), slice(i4, i5), slice(i5, i6), slice(i6, i7)

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the LRXJ–SU2–DAHsym–AGP ansatz.

        Args:
            params (qml.numpy.ndarray): trainable parameters, shape (n_params,).
                Access parameters by index; do not reassign `params` itself.
        """
        # Prepare HF reference state
        if self.prepare_hf:
            hf = qml.numpy.array(self._hf_bitstring(), dtype=int)
            qml.BasisState(state=hf, wires=range(self.n_qubits))

        # Shortcuts
        n_spatial = self.n_spatial
        D = self.D

        for layer in range(self.L):
            sl_beta, sl_delta, sl_lambda, sl_eta, sl_zeta, sl_theta, sl_kappa = self._param_slices(layer)

            # Extract layer parameters by view (no reassignment to params)
            beta_vec = params[sl_beta]  # shape (Rxy,)
            delta_bins = params[sl_delta]  # shape (D,)
            lambda_bins = params[sl_lambda]  # shape (D,)
            eta = params[sl_eta]  # scalar
            zeta_bins = params[sl_zeta]  # shape (D,)
            theta_bins = params[sl_theta]  # shape (D,)
            kappa_bins = params[sl_kappa]  # shape (D,)

            # 1) Inter-bin LRXJ XY network: for each edge e=(i,a) and spin s
            if len(self.xy_edges) > 0:
                # Build theta_eff(e) = sum_k beta_k W_k(e) + delta_{bin(a)}
                # W_xy can be None if rxy_rank==0, handle gracefully
                for e_idx, (i, a) in enumerate(self.xy_edges):
                    # target bin is the bin of the larger index (stored)
                    b = self.xy_edge_target_bin[e_idx]
                    theta_eff = delta_bins[b]
                    if self.W_xy is not None and self.rxy_rank > 0:
                        # qml.numpy.dot between beta and weights for this edge
                        theta_eff = theta_eff + qml.numpy.dot(beta_vec, self.W_xy[e_idx])

                    ia_alpha = (self._spatial_to_spin(i)[0], self._spatial_to_spin(a)[0])
                    ia_beta = (self._spatial_to_spin(i)[1], self._spatial_to_spin(a)[1])
                    # exp(i theta (XX+YY)) = IsingXX(-2theta) @ IsingYY(-2theta)
                    qml.IsingXX(phi=-2.0 * theta_eff, wires=ia_alpha)
                    qml.IsingYY(phi=-2.0 * theta_eff, wires=ia_alpha)
                    qml.IsingXX(phi=-2.0 * theta_eff, wires=ia_beta)
                    qml.IsingYY(phi=-2.0 * theta_eff, wires=ia_beta)

            # 2) SU(2)-scalar diagonal terms
            # 2a) On-site pair term: exp(i eta sum_p (n_p - 1)^2) -> product over p of ZZ(alpha,beta) with angle=-eta
            for p in range(n_spatial):
                pa, pb = self._spatial_to_spin(p)
                qml.IsingZZ(phi=-eta, wires=(pa, pb))

            # 2b) Intra-bin density-density: exp(i lambda_d sum_{(p,q) in B_d} (n_p-1)(n_q-1))
            # (n_p-1)(n_q-1) = 1/4 (Z_pα + Z_pβ)(Z_qα + Z_qβ), each ZZ term via IsingZZ with angle = -lambda_d/2
            for d in range(D):
                lam = lambda_bins[d]
                zz_angle = -0.5 * lam
                for (p, q) in self.intra_pairs_per_bin[d]:
                    pa, pb = self._spatial_to_spin(p)
                    qa, qb = self._spatial_to_spin(q)
                    qml.IsingZZ(phi=zz_angle, wires=(pa, qa))
                    qml.IsingZZ(phi=zz_angle, wires=(pa, qb))
                    qml.IsingZZ(phi=zz_angle, wires=(pb, qa))
                    qml.IsingZZ(phi=zz_angle, wires=(pb, qb))

            # 3) Symmetric DAH intra-bin sandwich
            # For each (i,j) in bin d: Z-phase half, XY exchange, Z-phase half again
            for d in range(D):
                zeta = zeta_bins[d]
                theta = theta_bins[d]
                # left/right diagonal half: e^{ i (zeta/2) (n_i + n_j - 1) } -> four RZ with angle = zeta/2
                rz_angle = 0.5 * zeta  # because RZ(phi) implements exp(-i phi/2 Z)
                for (i, j) in self.intra_pairs_per_bin[d]:
                    ia, ib = self._spatial_to_spin(i)
                    ja, jb = self._spatial_to_spin(j)

                    # Left half
                    qml.RZ(phi=rz_angle / 1.0, wires=ia)
                    qml.RZ(phi=rz_angle / 1.0, wires=ib)
                    qml.RZ(phi=rz_angle / 1.0, wires=ja)
                    qml.RZ(phi=rz_angle / 1.0, wires=jb)

                    # Exchange XY on same spins with shared angle theta
                    qml.IsingXX(phi=-2.0 * theta, wires=(ia, ja))
                    qml.IsingYY(phi=-2.0 * theta, wires=(ia, ja))
                    qml.IsingXX(phi=-2.0 * theta, wires=(ib, jb))
                    qml.IsingYY(phi=-2.0 * theta, wires=(ib, jb))

                    # Right half
                    qml.RZ(phi=rz_angle / 1.0, wires=ia)
                    qml.RZ(phi=rz_angle / 1.0, wires=ib)
                    qml.RZ(phi=rz_angle / 1.0, wires=ja)
                    qml.RZ(phi=rz_angle / 1.0, wires=jb)

            # 4) Real-space AGP pair network within bins: same-spin XY across (p,q)
            for d in range(D):
                kappa = kappa_bins[d]
                if abs(kappa) == 0.0:
                    continue
                for (p, q) in self.intra_pairs_per_bin[d]:
                    pa, pb = self._spatial_to_spin(p)
                    qa, qb = self._spatial_to_spin(q)
                    qml.IsingXX(phi=-2.0 * kappa, wires=(pa, qa))
                    qml.IsingYY(phi=-2.0 * kappa, wires=(pa, qa))
                    qml.IsingXX(phi=-2.0 * kappa, wires=(pb, qb))
                    qml.IsingYY(phi=-2.0 * kappa, wires=(pb, qb))

        # No measurements here; handled externally by the VQE workflow
