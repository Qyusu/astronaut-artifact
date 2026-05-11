from typing import List, Tuple, Optional, cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import numpy as _np


class LRJAGv3(BaseVQEAnsatz):
    """LR-JAGv3: Low-Rank Jastrow–Givens Ansatz

    Structure per layer (ell):
      - Number-preserving Givens layer via SingleExcitation on even/odd pairs
      - Low-rank Jastrow block: product over ranks r of exp(-i theta_{ell,r} (sum_p w_{r,p} Z_p)^2)
        compiled exactly into commuting pairwise ZZ rotations
      - Local Z-phase per qubit

    Hyperparameters are chosen to be robust defaults across system sizes.

    Args:
        device (BaseDevice): quantum device wrapper
        hamiltonian (MolecularHamiltonian): problem Hamiltonian descriptor
        L (int, optional): number of layers. Defaults to 2.
        R_eff (int, optional): number of Jastrow ranks. Defaults to 2.
        share_weights (bool, optional): share rank weight vectors across layers. Defaults to True.
        givens_connectivity (str, optional): 'linear' currently supported. Defaults to 'linear'.
        use_ancilla (bool, optional): placeholder to enable ancilla-register gadget; current
            implementation compiles to pairwise ZZ (ancilla-free) for portability. Defaults to False.
        w_scale (float, optional): global scaling for weight vectors. Defaults to 1.0.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        L: int = 2,
        R_eff: int = 2,
        share_weights: bool = True,
        givens_connectivity: str = "linear",
        use_ancilla: bool = False,
        w_scale: float = 1.0,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)
        self.n_qubits: int = self.hamiltonian.get_n_qubits()

        # Hyperparameters
        self.L: int = max(1, int(L))
        self.R_eff: int = max(1, int(R_eff))
        self.share_weights: bool = bool(share_weights)
        self.givens_connectivity: str = str(givens_connectivity)
        self.use_ancilla: bool = bool(use_ancilla)
        self.w_scale: float = float(w_scale)

        # Pair pattern for Givens (linear even-odd)
        self._pairs_even, self._pairs_odd = self._linear_even_odd_pairs(self.n_qubits)
        self._n_pairs: int = len(self._pairs_even) + len(self._pairs_odd)

        # Parameter layout
        # Order: [GIVENS | ZPHASE | JASTROW_THETA | WEIGHTS]
        n_givens = self.L * self._n_pairs
        n_zphase = self.L * self.n_qubits
        n_theta = self.L * self.R_eff
        if self.share_weights:
            n_weights = self.R_eff * self.n_qubits
        else:
            n_weights = self.L * self.R_eff * self.n_qubits

        self._sizes = {
            "givens": n_givens,
            "zphase": n_zphase,
            "theta": n_theta,
            "weights": n_weights,
        }

        self.n_params: int = n_givens + n_zphase + n_theta + n_weights

    def _linear_even_odd_pairs(self, n: int) -> Tuple[List[Tuple[int, int]], List[Tuple[int, int]]]:
        pairs_even: List[Tuple[int, int]] = []
        pairs_odd: List[Tuple[int, int]] = []
        # even pairs: (0,1), (2,3), ...
        for i in range(0, n - 1, 2):
            pairs_even.append((i, i + 1))
        # odd pairs: (1,2), (3,4), ...
        for i in range(1, n - 1, 2):
            pairs_odd.append((i, i + 1))
        return pairs_even, pairs_odd

    def _hf_prepare(self) -> None:
        # Prepare Hartree–Fock reference |1...10...0> using active electrons if available
        n_active_e = self.hamiltonian.get_active_electrons()
        if isinstance(n_active_e, int) and n_active_e > 0:
            n_fill = min(n_active_e, self.n_qubits)
        else:
            n_fill = min(self.hamiltonian.get_electrons(), self.n_qubits)
        for w in range(n_fill):
            qml.X(wires=w)

    def _apply_givens_layer(self, angles_ell: _np.ndarray) -> None:
        # angles_ell has length self._n_pairs; first map to even, then odd pattern
        idx = 0
        for (i, j) in self._pairs_even:
            qml.SingleExcitation(phi=angles_ell[idx], wires=[i, j])
            idx += 1
        for (i, j) in self._pairs_odd:
            qml.SingleExcitation(phi=angles_ell[idx], wires=[i, j])
            idx += 1

    def _apply_low_rank_jastrow_pairwise(self, theta_lr: float, w_vec: _np.ndarray) -> None:
        # Implements exp(-i theta (sum_p w_p Z_p)^2) up to a global phase,
        # using commuting IsingZZ rotations with phi = 4 * theta * w_p * w_q
        n = self.n_qubits
        if n < 2:
            return
        for p in range(n - 1):
            wp = w_vec[p]
            if abs(wp) == 0.0:
                continue
            for q in range(p + 1, n):
                wq = w_vec[q]
                if abs(wq) == 0.0:
                    continue
                phi = 4.0 * theta_lr * wp * wq
                if phi != 0.0:
                    qml.IsingZZ(phi=phi, wires=[p, q])

    def _slice_params(self, params: qml.numpy.ndarray):
        # Return views following the declared layout
        n_giv = self._sizes["givens"]
        n_z = self._sizes["zphase"]
        n_th = self._sizes["theta"]
        # slices
        s0 = 0
        s1 = s0 + n_giv
        s2 = s1 + n_z
        s3 = s2 + n_th
        giv = params[s0:s1]
        zph = params[s1:s2]
        the = params[s2:s3]
        wts = params[s3:]
        return giv, zph, the, wts

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the LR-JAGv3 ansatz.

        Args:
            params (qml.numpy.ndarray): flat vector of parameters with shape (n_params,).
                Layout:
                  - GIVENS angles: L * (N-1) entries
                  - ZPHASE angles: L * N entries
                  - JASTROW thetas: L * R_eff entries
                  - WEIGHTS: (R_eff * N) if share_weights else (L * R_eff * N)
        """
        N = self.n_qubits
        if N == 0:
            return

        # 0) Reference state
        self._hf_prepare()

        # 1) Unpack params
        givens_flat, zphase_flat, theta_flat, weights_flat = self._slice_params(params)

        # Helper to access per-layer views
        def view_givens_layer(ell: int):
            start = ell * self._n_pairs
            end = start + self._n_pairs
            return givens_flat[start:end]

        def view_zphase_layer(ell: int):
            start = ell * N
            end = start + N
            return zphase_flat[start:end]

        def view_theta_layer(ell: int):
            start = ell * self.R_eff
            end = start + self.R_eff
            return theta_flat[start:end]

        def view_weights(ell: int) -> _np.ndarray:
            if self.share_weights:
                return weights_flat.reshape(self.R_eff, N)
            # layer-specific weights
            base = ell * (self.R_eff * N)
            return weights_flat[base : base + self.R_eff * N].reshape(self.R_eff, N)

        # 2) Layers
        for ell in range(self.L):
            # 2a) Givens (number-preserving) layer
            angles_ell = view_givens_layer(ell)
            self._apply_givens_layer(angles_ell)

            # 2b) Low-rank Jastrow block (compiled to ZZ)
            theta_ell = view_theta_layer(ell)
            W_ell = view_weights(ell)  # shape (R_eff, N)
            for r in range(self.R_eff):
                theta_lr = theta_ell[r]
                w_vec = self.w_scale * W_ell[r]
                self._apply_low_rank_jastrow_pairwise(theta_lr, w_vec)

            # 2c) Local Z phases
            z_ell = view_zphase_layer(ell)
            for p in range(N):
                qml.RZ(phi=z_ell[p], wires=p)

        # Note: No measurements here by design.
