from typing import cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class SAGA_LRP2_K2_PalPlus_V3(BaseVQEAnsatz):
    """SAGA-LRP2-K2-Pal+ (v3) ansatz with QR-hardening (Gram-Schmidt),
    soft-selection singles mixer, and palindromic backbone.

    The circuit is independent of the number of qubits and builds all
    sets and angles from the Hamiltonian-provided system size.

    Hyperparameters use robust defaults inspired by the idea description.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        depth: int = 2,
        s_max: int = 8,
        tau: float = 0.1,
        eps_reg: float = 1e-8,
        c0: float = 0.2,
        use_soft_selection: bool = True,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # System sizes via allowed getters only
        self.n_qubits = self.hamiltonian.get_n_qubits()
        nspin_active = 0
        try:
            nspin_active = self.hamiltonian.get_active_spin_orbitals()
        except Exception:
            nspin_active = 0
        if nspin_active and nspin_active <= self.n_qubits:
            self.n_spin_orbitals = nspin_active
        else:
            try:
                self.n_spin_orbitals = self.hamiltonian.get_spin_orbitals()
            except Exception:
                self.n_spin_orbitals = self.n_qubits

        self.n_spatial = max(1, self.n_spin_orbitals // 2)

        # Electron count for HF state preparation
        nelec_active = 0
        try:
            nelec_active = self.hamiltonian.get_active_electrons()
        except Exception:
            nelec_active = 0
        if nelec_active and nelec_active <= self.n_spin_orbitals:
            self.n_electrons = nelec_active
        else:
            self.n_electrons = self.hamiltonian.get_electrons()

        # Hyperparameters
        self.depth = max(1, int(depth))
        self.s_max = max(1, int(s_max))
        self.tau = float(tau)
        self.eps_reg = float(eps_reg)
        self.c0 = float(c0)
        self.use_soft_selection = bool(use_soft_selection)

        # Derived sets
        self.n_occ_spatial = max(0, min(self.n_spatial, self.n_electrons // 2))
        self.occ_spatial = list(range(self.n_occ_spatial))
        self.vir_spatial = list(range(self.n_occ_spatial, self.n_spatial))

        # Backbone edges (K=2 nearest-neighbor palindromic backbone)
        # Pairs of adjacent spatial orbitals (i, i+1)
        self.backbone_edges = [(i, i + 1) for i in range(max(0, self.n_spatial - 1))]

        # Parameter count per layer:
        # - Raw factor matrix X in R^{N_sp x 2}: 2*N_sp
        # - 2 unconstrained scalars u_r for positive scales c_r: +2
        # - 2 gamma_pair scalars (one per rank component): +2
        # - 1 gamma_single scalar for singles mixer: +1
        # Total per layer = 2*N_sp + 5
        self.n_params_per_layer = 2 * self.n_spatial + 5
        self.n_params = self.depth * self.n_params_per_layer

    def _hf_prep(self) -> None:
        """Prepare a closed-shell Hartree-Fock reference consistent with
        spin-paired ordering [p_alpha, p_beta, (p+1)_alpha, (p+1)_beta, ...]."""
        import numpy as _np

        occ = _np.zeros(self.n_qubits, dtype=int)
        # Fill doubly-occupied spatial orbitals first
        for p in range(self.n_occ_spatial):
            a = 2 * p
            b = 2 * p + 1
            if a < self.n_qubits:
                occ[a] = 1
            if b < self.n_qubits and (2 * (p + 1)) <= self.n_electrons:
                # Only set beta if we still have electrons left after alpha fill
                occ[b] = 1
        # Handle possible odd electron (unpaired alpha)
        if (self.n_electrons % 2) == 1:
            p = self.n_occ_spatial
            a = 2 * p
            if a < self.n_qubits:
                occ[a] = 1
        qml.BasisState(state=occ, wires=range(self.n_qubits))

    def _spatial_pair_to_wires(self, p: int, q: int):
        """Map two spatial orbitals (p, q) to wires for OrbitalRotation under
        spin-paired JW ordering: [p_alpha, q_alpha, p_beta, q_beta]."""
        return [2 * p, 2 * q, 2 * p + 1, 2 * q + 1]

    def _soft_weights(self, p: int):
        """Soft-selection weights over a superset S_p of virtuals for occupied p.
        Heuristic scores use inverse distance in index space and temperature tau.
        Returns a list of (q, weight) with q in virtuals superset.
        """
        import numpy as _np

        if not self.vir_spatial:
            return []
        # Rank virtuals by proximity to p in index space
        vir_sorted = sorted(self.vir_spatial, key=lambda q: abs(q - p))
        S = vir_sorted[: min(self.s_max, len(vir_sorted))]
        if not self.use_soft_selection or self.tau <= 0.0:
            # Hard-uniform fallback among top-k
            w = 1.0 / max(1, len(S))
            return [(q, w) for q in S]
        # Scores: larger for closer q
        scores = _np.array([-abs(q - p) for q in S], dtype=float)
        scores = scores / max(self.tau, 1e-8)
        # stable softmax
        m = _np.max(scores)
        ex = _np.exp(scores - m)
        w = ex / (_np.sum(ex) + 1e-12)
        return list(zip(S, w.tolist()))

    def _gs_rank2(self, X: "qml.numpy.ndarray"):
        """Stable differentiable Gram-Schmidt for N_sp x 2, with Tikhonov eps.
        Returns two orthonormal columns q1, q2 as (N_sp,) arrays.
        """
        import pennylane.numpy as np

        y1 = X[:, 0]
        y2 = X[:, 1]
        # q1
        n1 = np.sqrt(np.dot(y1, y1) + self.eps_reg)
        q1 = y1 / n1
        # q2 orthogonalized
        proj = np.dot(q1, y2)
        r = y2 - proj * q1
        n2 = np.sqrt(np.dot(r, r) + self.eps_reg)
        q2 = r / n2
        return q1, q2

    def _layer(self, params: "qml.numpy.ndarray", layer_idx: int) -> None:
        """One palindromic layer with K=2 backbone and singles mixer."""
        import pennylane.numpy as np

        # Slice parameters for this layer
        base = layer_idx * self.n_params_per_layer
        # Raw factor matrix X (N_sp x 2)
        X_flat = params[base : base + 2 * self.n_spatial]
        base += 2 * self.n_spatial
        X = np.reshape(X_flat, (self.n_spatial, 2))
        # Positive scales via softplus offset
        u1 = params[base]
        u2 = params[base + 1]
        base += 2
        softplus = lambda u: np.log1p(np.exp(u))
        c1 = self.c0 + softplus(u1)
        c2 = self.c0 + softplus(u2)
        # Orthonormal columns (QR hardening via GS + eps)
        q1, q2 = self._gs_rank2(X)
        s1 = c1 * q1
        s2 = c2 * q2
        # Pair gammas (per-rank)
        g1 = params[base]
        g2 = params[base + 1]
        base += 2
        # Singles mixer global scale
        g_single = params[base]
        # Palindromic backbone: forward half (phi/2), mixer, reverse half (phi/2)
        # Precompute backbone thetas
        thetas = []
        for (p, q) in self.backbone_edges:
            theta = g1 * s1[p] * s1[q] + g2 * s2[p] * s2[q]
            thetas.append(theta)
        # Forward half
        for (edge, theta) in zip(self.backbone_edges, thetas):
            p, q = edge
            if (2 * q + 1) < self.n_qubits:
                qml.OrbitalRotation(phi=theta * 0.5, wires=self._spatial_pair_to_wires(p, q))
        # Singles mixer with soft-selection
        if self.occ_spatial and self.vir_spatial and g_single != 0.0:
            for p in self.occ_spatial:
                for (q, w) in self._soft_weights(p):
                    if (2 * q + 1) < self.n_qubits:
                        phi = g_single * w
                        qml.OrbitalRotation(phi=phi, wires=self._spatial_pair_to_wires(p, q))
        # Reverse half
        for (edge, theta) in zip(reversed(self.backbone_edges), reversed(thetas)):
            p, q = edge
            if (2 * q + 1) < self.n_qubits:
                qml.OrbitalRotation(phi=theta * 0.5, wires=self._spatial_pair_to_wires(p, q))

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the SAGA-LRP2-K2-Pal+ (v3) ansatz circuit.

        Args:
            params (qml.numpy.ndarray): flattened trainable parameters of shape (n_params,).
                Do not reassign or modify 'params' itself.
        """
        # Hartree-Fock initialization
        self._hf_prep()

        # Apply depth layers
        for l in range(self.depth):
            self._layer(params=params, layer_idx=l)
