from typing import cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.

import itertools
import math


class LRXJSU2DAHsymkAGP(BaseVQEAnsatz):
    """Compiled LRXJ–SU2–DAHsym–kAGP ansatz (momentum-space pair transport).

    Layers consist of:
      1) Inter-bin low-rank XY backbone (LRXJ)
      2) SU(2)-scalar diagonal: on-site pair and intra-bin density-density
      3) Symmetric DAH sandwich (Z-phase – XY – Z-phase) within bins
      4) Momentum-space AGP-like pair transport inside an FFFT sandwich per spin sector

    Defaults target high accuracy on typical small/medium active spaces.

    Args:
        device: wrapped device (unused here, handled by BaseVQEAnsatz)
        hamiltonian: molecular Hamiltonian wrapper
        L: number of layers (default 2)
        D: number of bins over spatial (and momentum) orbitals; if None, set to min(3, N_spatial)
        rxy_rank: rank R for low-rank XY weights; if None, set to min(2, max(1, N_spatial//4))
        rxy_gammas: tuple of kernel decays for distance weights; if None, use (0.7, 0.25, ...)
        prepare_hf: prepare Hartree–Fock reference (default True)
        ffft_depth: brick-wall depth for fermionic-FFT mixer per spin; if None, ceil(log2(N_spatial))
        ffft_angle: mixing angle for each nearest-neighbour Givens-like mixer (default pi/4)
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
        ffft_depth: int | None = None,
        ffft_angle: float = math.pi / 4.0,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)
        self.n_qubits = self.hamiltonian.get_n_qubits()

        # Derived sizes
        self.n_so = self.n_qubits
        self.n_spatial = max(1, self.n_so // 2)

        # Hyperparameters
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
                self.rxy_gammas = self.rxy_gammas + (self.rxy_gammas[-1],) * (
                    self.rxy_rank - len(self.rxy_gammas)
                )

        self.prepare_hf = bool(prepare_hf)

        # FFFT mixer configuration
        if ffft_depth is None:
            self.ffft_depth = 1 if self.n_spatial <= 1 else int(math.ceil(math.log2(self.n_spatial)))
        else:
            self.ffft_depth = max(1, int(ffft_depth))
        self.ffft_angle = float(ffft_angle)

        # Bins over spatial (and momentum) orbitals: contiguous partition
        self.bins = self._make_bins(self.n_spatial, self.D)

        # Intra-bin unordered spatial pairs per bin
        self.intra_pairs_per_bin: list[list[tuple[int, int]]] = [
            list(itertools.combinations(bin_spatials, 2)) for bin_spatials in self.bins
        ]

        # Inter-bin edges for XY backbone
        self.xy_edges: list[tuple[int, int]] = []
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
                            self.xy_edge_target_bin.append(bin_index_of[q])

        # Low-rank distance kernel weights for XY (
        # W_xy[e, k] = exp(-gamma_k * |i-j|), normalized per k
        self.W_xy = None
        if len(self.xy_edges) > 0 and self.rxy_rank > 0:
            import numpy as _np

            E = len(self.xy_edges)
            self.W_xy = _np.zeros((E, self.rxy_rank), dtype=float)
            dists = _np.array([abs(i - j) for (i, j) in self.xy_edges], dtype=float)
            for k, gamma in enumerate(self.rxy_gammas):
                wk = _np.exp(-gamma * dists)
                m = float(wk.max()) if wk.size > 0 else 1.0
                if m <= 0.0:
                    m = 1.0
                self.W_xy[:, k] = wk / m

        # Parameter accounting per layer:
        # beta (R), delta (D), lambda (D), eta (1), zeta (D), theta (D), kappa_tilde (D)
        self.params_per_layer = self.rxy_rank + 5 * self.D + 1
        self.n_params = self.L * self.params_per_layer

    def _make_bins(self, n_spatial: int, D: int) -> list[list[int]]:
        bins: list[list[int]] = [[] for _ in range(max(1, D))]
        if D <= 1:
            bins[0] = list(range(n_spatial))
            self.D = 1
            return bins
        size = math.ceil(n_spatial / D)
        for d in range(D):
            start = d * size
            end = min(n_spatial, start + size)
            if start < end:
                bins[d] = list(range(start, end))
        bins = [b for b in bins if len(b) > 0]
        self.D = len(bins)
        return bins

    def _spatial_to_spin(self, p: int) -> tuple[int, int]:
        return 2 * p, 2 * p + 1

    def _hf_bitstring(self) -> list[int]:
        try:
            n_elec = int(self.hamiltonian.get_active_electrons())
        except Exception:
            try:
                n_elec = int(self.hamiltonian.get_electrons())
            except Exception:
                n_elec = self.n_so
        n_elec = max(0, min(n_elec, self.n_so))
        return [1] * n_elec + [0] * (self.n_so - n_elec)

    def _param_slices(self, layer: int) -> tuple[slice, slice, slice, slice, slice, slice, slice]:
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

    def _apply_xy(self, wires_pair: tuple[int, int], angle: qml.numpy.ndarray | float) -> None:
        qml.IsingXX(phi=-2.0 * angle, wires=wires_pair)
        qml.IsingYY(phi=-2.0 * angle, wires=wires_pair)

    def _ffft_chain(self, spin_offset: int) -> None:
        # Brick-wall nearest-neighbour Givens-like mixers to emulate FFFT per spin chain
        if self.n_spatial <= 1:
            return
        wires_chain = [2 * p + spin_offset for p in range(self.n_spatial)]
        phi = self.ffft_angle
        for _ in range(self.ffft_depth):
            # even bonds
            for j in range(0, self.n_spatial - 1, 2):
                self._apply_xy((wires_chain[j], wires_chain[j + 1]), phi)
            # odd bonds
            for j in range(1, self.n_spatial - 1, 2):
                self._apply_xy((wires_chain[j], wires_chain[j + 1]), phi)

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the LRXJ–SU2–DAHsym–kAGP circuit.

        Args:
            params (qml.numpy.ndarray): flat parameter vector of length n_params.
        """
        # HF reference
        if self.prepare_hf:
            hf = qml.numpy.array(self._hf_bitstring(), dtype=int)
            qml.BasisState(state=hf, wires=range(self.n_qubits))

        n_spatial = self.n_spatial
        D = self.D

        for layer in range(self.L):
            sl_beta, sl_delta, sl_lambda, sl_eta, sl_zeta, sl_theta, sl_kappa = self._param_slices(layer)
            beta_vec = params[sl_beta]
            delta_bins = params[sl_delta]
            lambda_bins = params[sl_lambda]
            eta = params[sl_eta]
            zeta_bins = params[sl_zeta]
            theta_bins = params[sl_theta]
            kappa_bins = params[sl_kappa]

            # 1) Inter-bin LRXJ XY backbone
            if len(self.xy_edges) > 0:
                for e_idx, (i, a) in enumerate(self.xy_edges):
                    b = self.xy_edge_target_bin[e_idx]
                    theta_eff = delta_bins[b]
                    if self.W_xy is not None and self.rxy_rank > 0:
                        theta_eff = theta_eff + qml.numpy.dot(beta_vec, self.W_xy[e_idx])
                    ia_alpha = (self._spatial_to_spin(i)[0], self._spatial_to_spin(a)[0])
                    ia_beta = (self._spatial_to_spin(i)[1], self._spatial_to_spin(a)[1])
                    self._apply_xy(ia_alpha, theta_eff)
                    self._apply_xy(ia_beta, theta_eff)

            # 2) SU(2)-scalar diagonal
            # 2a) On-site pair: exp(i * eta * 0.5 * Z_a Z_b) -> IsingZZ(-eta)
            for p in range(n_spatial):
                pa, pb = self._spatial_to_spin(p)
                qml.IsingZZ(phi=-eta, wires=(pa, pb))

            # 2b) Intra-bin density-density
            for d in range(D):
                lam = lambda_bins[d]
                zz_angle = -0.5 * lam  # 0.25 * (-2) = -0.5
                for (p, q) in self.intra_pairs_per_bin[d]:
                    pa, pb = self._spatial_to_spin(p)
                    qa, qb = self._spatial_to_spin(q)
                    qml.IsingZZ(phi=zz_angle, wires=(pa, qa))
                    qml.IsingZZ(phi=zz_angle, wires=(pa, qb))
                    qml.IsingZZ(phi=zz_angle, wires=(pb, qa))
                    qml.IsingZZ(phi=zz_angle, wires=(pb, qb))

            # 3) Symmetric DAH intra-bin
            for d in range(D):
                zeta = zeta_bins[d]
                theta = theta_bins[d]
                rz_phi = 0.5 * zeta
                for (i, j) in self.intra_pairs_per_bin[d]:
                    ia, ib = self._spatial_to_spin(i)
                    ja, jb = self._spatial_to_spin(j)
                    # Left diagonal
                    qml.RZ(phi=rz_phi, wires=ia)
                    qml.RZ(phi=rz_phi, wires=ib)
                    qml.RZ(phi=rz_phi, wires=ja)
                    qml.RZ(phi=rz_phi, wires=jb)
                    # Exchange
                    self._apply_xy((ia, ja), theta)
                    self._apply_xy((ib, jb), theta)
                    # Right diagonal
                    qml.RZ(phi=rz_phi, wires=ia)
                    qml.RZ(phi=rz_phi, wires=ib)
                    qml.RZ(phi=rz_phi, wires=ja)
                    qml.RZ(phi=rz_phi, wires=jb)

            # 4) kAGP inside FFFT sandwich
            # Forward F (approximate fermionic FFT) per spin
            self._ffft_chain(spin_offset=0)  # alpha
            self._ffft_chain(spin_offset=1)  # beta

            # Momentum-space pair transport within bins
            for d in range(D):
                kappa = kappa_bins[d]
                if abs(kappa) == 0.0:
                    continue
                for (p, q) in self.intra_pairs_per_bin[d]:
                    pa, pb = self._spatial_to_spin(p)
                    qa, qb = self._spatial_to_spin(q)
                    self._apply_xy((pa, qa), kappa)
                    self._apply_xy((pb, qb), kappa)

            # Inverse F (apply adjoint by reversing brick-wall with negative angle)
            # Using qml.adjoint to invert exactly the sequence defined by _ffft_chain.
            qml.adjoint(self._ffft_chain)(spin_offset=1)
            qml.adjoint(self._ffft_chain)(spin_offset=0)

        # No measurements here; handled by the outer VQE driver
