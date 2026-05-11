from typing import cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class SAGA_LRP2G_K2_Pal_ASR_CW(BaseVQEAnsatz):
    """SAGA‑LRP2G‑K2‑Pal‑ASR‑CW ansatz.

    - Rank-2 low-rank pair block with Stiefel reparameterization (Givens-like columns)
    - K=2 backbone (|p-q|=1 and |p-q|=2 spatial pairs), palindromic structure
    - Canonical residual correction u = y / ||y|| with scalar alpha_corr
    - Spin-adapted singles microblocks (occ→vir) with soft weights

    The circuit is size-adaptive and independent of the number of qubits.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        depth: int = 3,
        eps_reg: float = 1e-8,
        # singles softmax temperature and schedule knobs (static here)
        tau: float = 0.2,
        micro_near_k: int = 2,
        micro_far_k: int = 2,
        # early-layer scheduling for singles
        enable_microblocks: bool = True,
        l_early: int | None = None,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # System sizes via allowed getters only
        self.n_qubits = self.hamiltonian.get_n_qubits()
        try:
            n_spin_orb = self.hamiltonian.get_active_spin_orbitals()
            if not isinstance(n_spin_orb, int) or n_spin_orb <= 0:
                n_spin_orb = self.hamiltonian.get_spin_orbitals()
        except Exception:
            n_spin_orb = self.hamiltonian.get_spin_orbitals()
        self.n_spin_orbitals = n_spin_orb
        self.n_spatial = max(1, self.n_spin_orbitals // 2)

        try:
            ne_act = self.hamiltonian.get_active_electrons()
            if not isinstance(ne_act, int) or ne_act <= 0:
                ne_act = self.hamiltonian.get_electrons()
        except Exception:
            ne_act = self.hamiltonian.get_electrons()
        self.n_electrons = ne_act

        # Occupied/virtual partition (closed-shell by default)
        self.n_occ_spatial = max(0, min(self.n_spatial, self.n_electrons // 2))
        self.occ_spatial = list(range(self.n_occ_spatial))
        self.vir_spatial = list(range(self.n_occ_spatial, self.n_spatial))

        # Palindromic backbone edges: K=2 (|p-q| in {1,2})
        edges_1 = [(p, p + 1) for p in range(max(0, self.n_spatial - 1))]
        edges_2 = [(p, p + 2) for p in range(max(0, self.n_spatial - 2))]
        # keep unique ordered pairs
        self.G_edges = edges_1 + edges_2

        # Hyperparameters
        self.depth = max(1, int(depth))
        self.eps_reg = float(eps_reg)
        self.tau = float(tau)
        self.micro_near_k = max(0, int(micro_near_k))
        self.micro_far_k = max(0, int(micro_far_k))
        self.enable_microblocks = bool(enable_microblocks)
        if l_early is None:
            self.l_early = max(1, min(2, (self.depth + 2) // 3))
        else:
            self.l_early = max(1, int(l_early))

        # Parameterization per layer:
        # - X (N_sp x 2): 2*N_sp
        # - y (N_sp) for residual direction: +N_sp
        # - Scalars: gamma_pair1, gamma_pair2, alpha_corr, gamma_occ, gamma_vir, gamma_near, gamma_far -> +7
        self.n_params_per_layer = 3 * self.n_spatial + 7
        self.n_params = self.depth * self.n_params_per_layer

    def _hf_prep(self) -> None:
        """Prepare a closed-shell HF reference in spin-paired ordering."""
        import numpy as _np

        occ = _np.zeros(self.n_qubits, dtype=int)
        # Fill alpha/beta pairs
        electrons_left = max(0, self.n_electrons)
        for p in range(self.n_spatial):
            if electrons_left <= 0:
                break
            a = 2 * p
            b = 2 * p + 1
            if a < self.n_qubits:
                occ[a] = 1
                electrons_left -= 1
            if electrons_left > 0 and b < self.n_qubits:
                occ[b] = 1
                electrons_left -= 1
        qml.BasisState(state=occ, wires=range(self.n_qubits))

    def _pair_wires(self, p: int, q: int) -> list[int]:
        """Map spatial orbitals (p,q) to wires for a spin-adapted rotation."""
        return [2 * p, 2 * q, 2 * p + 1, 2 * q + 1]

    def _stiefel_rank2(self, X):
        """S = X (X^T X + eps I)^{-1/2} for N_sp x 2 using eigendecomposition."""
        import pennylane.numpy as np

        G = np.transpose(X) @ X
        G = G + self.eps_reg * np.eye(2)
        vals, vecs = np.linalg.eigh(G)
        vals = np.clip(vals, a_min=self.eps_reg, a_max=None)
        inv_sqrt = np.diag(1.0 / np.sqrt(vals))
        G_inv_sqrt = vecs @ inv_sqrt @ np.transpose(vecs)
        S = X @ G_inv_sqrt
        s1 = S[:, 0]
        s2 = S[:, 1]
        return s1, s2

    def _softmax_weights(self, scores, temperature):
        import pennylane.numpy as np

        scores = np.array(scores, dtype=float)
        t = max(temperature, 1e-8)
        x = scores / t
        m = np.max(x)
        ex = np.exp(x - m)
        den = np.sum(ex) + 1e-12
        return ex / den

    def _u_from_y(self, y):
        import pennylane.numpy as np

        nrm = np.sqrt(np.sum(y * y) + self.eps_reg)
        return y / nrm

    def _apply_occ_vir_mix(self, scale_half: float) -> None:
        # Adjacent Givens inside occupied and virtual subspaces
        for p in range(max(0, self.n_occ_spatial - 1)):
            q = p + 1
            if (2 * q + 1) < self.n_qubits:
                qml.OrbitalRotation(phi=scale_half, wires=self._pair_wires(p, q))
        for idx in range(max(0, len(self.vir_spatial) - 1)):
            p = self.vir_spatial[idx]
            q = self.vir_spatial[idx + 1]
            if (2 * q + 1) < self.n_qubits:
                qml.OrbitalRotation(phi=scale_half, wires=self._pair_wires(p, q))

    def _is_nonzero(self, x) -> bool:
        """Robust nonzero check that works with autograd/ArrayBox scalars without breaking differentiability."""
        import numpy as _np
        arr = qml.math.toarray(x)
        # Convert to a Python bool via NumPy without invoking float(ArrayBox)
        val = _np.asarray(arr).reshape(-1)[0]
        return bool(val != 0.0)

    def _microblocks(self, layer_idx: int, gamma_near: float, gamma_far: float, g_mag):
        import pennylane.numpy as np

        if not self.enable_microblocks:
            return
        # Early-layer schedule
        if layer_idx >= self.l_early and (layer_idx % 2) == 1:
            # Interleave every other layer after early phase
            return
        if not self.occ_spatial or not self.vir_spatial:
            return
        for p in self.occ_spatial:
            # rank virtuals by proximity
            vir_sorted = sorted(self.vir_spatial, key=lambda q: abs(q - p))
            # near and far sets
            near = vir_sorted[: min(self.micro_near_k, len(vir_sorted))]
            far = vir_sorted[min(self.micro_near_k, len(vir_sorted)) : min(self.micro_near_k + self.micro_far_k, len(vir_sorted))]
            # weights via softmax on negative distance
            if near:
                s_near = [-abs(q - p) for q in near]
                w_near = self._softmax_weights(scores=s_near, temperature=self.tau)
                for q, w in zip(near, w_near):
                    if (2 * q + 1) < self.n_qubits:
                        phi = gamma_near * g_mag[p] * w
                        if self._is_nonzero(phi):
                            qml.OrbitalRotation(phi=phi, wires=self._pair_wires(p, q))
            if far:
                s_far = [-abs(q - p) for q in far]
                w_far = self._softmax_weights(scores=s_far, temperature=self.tau)
                for q, w in zip(far, w_far):
                    if (2 * q + 1) < self.n_qubits:
                        phi = gamma_far * g_mag[p] * w
                        if self._is_nonzero(phi):
                            qml.OrbitalRotation(phi=phi, wires=self._pair_wires(p, q))

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the SAGA‑LRP2G‑K2‑Pal‑ASR‑CW ansatz.

        Args:
            params (qml.numpy.ndarray): parameters to be optimized. Shape (n_params,).
        """
        import pennylane.numpy as np

        # Prepare reference state
        self._hf_prep()

        # Layered palindromic structure
        for l in range(self.depth):
            base = l * self.n_params_per_layer
            # X (N_sp x 2)
            X_flat = params[base : base + 2 * self.n_spatial]
            base += 2 * self.n_spatial
            X = np.reshape(X_flat, (self.n_spatial, 2))
            # y (N_sp) and u
            y = params[base : base + self.n_spatial]
            base += self.n_spatial
            u = self._u_from_y(y)
            # Scalars
            gamma_pair1 = params[base]
            gamma_pair2 = params[base + 1]
            alpha_corr = params[base + 2]
            gamma_occ = params[base + 3]
            gamma_vir = params[base + 4]
            gamma_near = params[base + 5]
            gamma_far = params[base + 6]

            # Stiefel reparam for rank-2 factors
            s1, s2 = self._stiefel_rank2(X)
            # group magnitude for singles weighting (normalized to [0,1])
            g_mag = np.sqrt(s1 * s1 + s2 * s2)
            gmax = np.max(g_mag) + 1e-12
            g_mag = g_mag / gmax

            # Precompute pair angles (half for forward, half for backward)
            thetas = []
            for (p, q) in self.G_edges:
                if (2 * q + 1) >= self.n_qubits:
                    thetas.append(0.0)
                    continue
                theta = (
                    gamma_pair1 * s1[p] * s1[q]
                    + gamma_pair2 * s2[p] * s2[q]
                    + alpha_corr * (u[p] + u[q])
                )
                thetas.append(theta)

            # Palindrome: U_occ/vir half → pair half → singles → pair half → U_vir/occ half
            self._apply_occ_vir_mix(scale_half=gamma_occ * 0.5)
            # virtual half with its own scale
            self._apply_occ_vir_mix(scale_half=gamma_vir * 0.5)

            # forward half of pair block
            for (edge, theta) in zip(self.G_edges, thetas):
                p, q = edge
                if (2 * q + 1) < self.n_qubits and self._is_nonzero(theta):
                    qml.OrbitalRotation(phi=0.5 * theta, wires=self._pair_wires(p, q))

            # singles microblocks (occ→vir)
            self._microblocks(layer_idx=l, gamma_near=gamma_near, gamma_far=gamma_far, g_mag=g_mag)

            # reverse half of pair block (reverse order for better cancellation)
            for (edge, theta) in zip(reversed(self.G_edges), reversed(thetas)):
                p, q = edge
                if (2 * q + 1) < self.n_qubits and self._is_nonzero(theta):
                    qml.OrbitalRotation(phi=0.5 * theta, wires=self._pair_wires(p, q))

            # close palindrome
            self._apply_occ_vir_mix(scale_half=gamma_vir * 0.5)
            self._apply_occ_vir_mix(scale_half=gamma_occ * 0.5)
