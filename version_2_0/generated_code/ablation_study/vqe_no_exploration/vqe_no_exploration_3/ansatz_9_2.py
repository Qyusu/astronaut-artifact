from typing import cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
from typing import List, Tuple
import numpy as np
import math


class SAGCLSXCSDAPE(BaseVQEAnsatz):
    """Spin-Adapted GC-LSX-CS-DAPE (SA-GC-LSX-CS-DAPE)

    Number-conserving, spin-adapted, globally-compressed ansatz with commuting-sandwich
    Jastrow blocks, LSX (distance-s XY) mixers, pair-exchange (PEX), an optional DAPE
    parity-echo micro-layer, and a G2-style spin-adapted Givens mixer. The trainable
    parameter count is independent of system size (number of qubits).

    Args:
        device (BaseDevice): target device
        hamiltonian (MolecularHamiltonian): molecular Hamiltonian
        n_layers (int, optional): number of macro-layers L. Defaults to 4.
        s_list (List[int] | None, optional): XY distances applied per layer. Defaults to [1, 2, 4].
        use_dape (bool, optional): enable DAPE parity-echo block. Defaults to True.
        beta_seed (float, optional): seed XY amplitude (rad). Defaults to 0.04.
        kappa_seed (float, optional): seed PEX amplitude (rad). Defaults to 0.02.
        givens_prep_strength (float, optional): small pre-pass SA-Givens angle (rad). Defaults to 0.02.
        g2_angle (float, optional): fixed G2 sandwich angle used in Jastrow conjugation (rad). Defaults to 0.30.
        dape_triplet_stride (int, optional): stride for selecting disjoint (p,q=r-1,r) triplets. Defaults to 2.
        hex_stride (int, optional): stride for HEX cross-spin micro-layer. Defaults to 2.
        nnn_stride (int, optional): stride for NNN PEX layout (distance-2). Defaults to 2.

    Notes:
        - Spin-orbital wires use interleaved ordering per spatial orbital p: (2p -> alpha, 2p+1 -> beta).
        - HF reference is prepared deterministically using the electron count.
        - No measurements are included; this class only defines state preparation.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        n_layers: int = 4,
        s_list: List[int] | None = None,
        use_dape: bool = True,
        beta_seed: float = 0.04,
        kappa_seed: float = 0.02,
        givens_prep_strength: float = 0.02,
        g2_angle: float = 0.30,
        dape_triplet_stride: int = 2,
        hex_stride: int = 2,
        nnn_stride: int = 2,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)
        self.n_qubits = self.hamiltonian.get_n_qubits()
        self.n_electrons = self.hamiltonian.get_electrons()

        # Hyperparameters
        self.n_layers = int(max(0, n_layers))
        self.s_list: List[int] = [1, 2, 4] if s_list is None else list(s_list)
        self.use_dape = bool(use_dape)
        self.beta_seed = float(beta_seed)
        self.kappa_seed = float(kappa_seed)
        self.givens_prep_strength = float(givens_prep_strength)
        self.g2_angle = float(g2_angle)
        self.dape_triplet_stride = max(1, int(dape_triplet_stride))
        self.hex_stride = max(1, int(hex_stride))
        self.nnn_stride = max(1, int(nnn_stride))

        # Derived quantities from Hamiltonian
        self.n_spatial = max(0, self.n_qubits // 2)

        # Precompute connectivity/colorings independent of parameters
        self.edges_even, self.edges_odd = self._build_color_edges()
        self.pairs_by_s = self._build_same_spin_pairs_by_s(self.s_list)
        self.triplets = self._build_triplets(self.dape_triplet_stride)
        self.nnn_edges = self._build_nnn_edges(self.nnn_stride)

        # Parameter layout per layer (constant size, independent of qubits):
        # [ xi, beta_J, eta, kappa_even, kappa_odd,
        #   beta_s for each s in s_list,
        #   beta_pairZ, zeta_pairZ, chi_hex, lam_dape, kappa2 ]
        self.n_per_layer = 5 + len(self.s_list) + 5  # constant per layer
        self.n_params = self.n_layers * self.n_per_layer

    # ---------------------------- wire helpers ----------------------------
    def _w_alpha(self, p: int) -> int:
        return 2 * p

    def _w_beta(self, p: int) -> int:
        return 2 * p + 1

    # Utility to safely check if a (possibly differentiable) scalar equals zero
    def _is_zero(self, x) -> bool:
        try:
            return bool(qml.math.allclose(x, 0.0))
        except Exception:
            try:
                return float(x) == 0.0
            except Exception:
                return False

    # -------------------------- connectivity builders --------------------------
    def _build_color_edges(self) -> Tuple[List[Tuple[int, int]], List[Tuple[int, int]]]:
        even: List[Tuple[int, int]] = []
        odd: List[Tuple[int, int]] = []
        for p in range(self.n_spatial - 1):
            e = (p, p + 1)
            if p % 2 == 0:
                even.append(e)
            else:
                odd.append(e)
        return even, odd

    def _build_same_spin_pairs_by_s(self, s_list: List[int]) -> dict[int, List[Tuple[int, int]]]:
        out: dict[int, List[Tuple[int, int]]] = {}
        for s in s_list:
            pairs: List[Tuple[int, int]] = []
            if s > 0:
                for p in range(self.n_spatial - s):
                    pairs.append((p, p + s))
            out[s] = pairs
        return out

    def _build_triplets(self, stride: int) -> List[Tuple[int, int, int]]:
        trips: List[Tuple[int, int, int]] = []
        for p in range(0, self.n_spatial - 2, stride):
            trips.append((p, p + 1, p + 2))
        return trips

    def _build_nnn_edges(self, stride: int) -> List[Tuple[int, int]]:
        edges: List[Tuple[int, int]] = []
        for p in range(0, self.n_spatial - 2, stride):
            edges.append((p, p + 2))
        return edges

    # ------------------------------- gate blocks -------------------------------
    def _single_excitation_same_spin(self, pairs: List[Tuple[int, int]], angle: float) -> None:
        if self._is_zero(angle):
            return
        for (i, j) in pairs:
            if 0 <= j < self.n_spatial:
                qml.SingleExcitation(phi=angle, wires=[self._w_alpha(i), self._w_alpha(j)])
                qml.SingleExcitation(phi=angle, wires=[self._w_beta(i), self._w_beta(j)])

    def _xy_same_spin(self, pairs: List[Tuple[int, int]], angle: float) -> None:
        if self._is_zero(angle):
            return
        # Emulate XY(theta) = exp(-i theta/2 (XX + YY)) using IsingXX and IsingYY, supported on lightning.gpu
        theta = 0.5 * angle
        for (i, j) in pairs:
            if 0 <= j < self.n_spatial:
                qml.IsingXX(phi=theta, wires=[self._w_alpha(i), self._w_alpha(j)])
                qml.IsingYY(phi=theta, wires=[self._w_alpha(i), self._w_alpha(j)])
                qml.IsingXX(phi=theta, wires=[self._w_beta(i), self._w_beta(j)])
                qml.IsingYY(phi=theta, wires=[self._w_beta(i), self._w_beta(j)])

    def _isingzz_same_spin(self, pairs: List[Tuple[int, int]], angle: float) -> None:
        if self._is_zero(angle):
            return
        for (i, j) in pairs:
            if 0 <= j < self.n_spatial:
                qml.IsingZZ(phi=angle, wires=[self._w_alpha(i), self._w_alpha(j)])
                qml.IsingZZ(phi=angle, wires=[self._w_beta(i), self._w_beta(j)])

    def _pairZ_conjugated(self, beta_half: float, zeta: float) -> None:
        if self._is_zero(beta_half) and self._is_zero(zeta):
            return
        # Emulate XY(theta) with IsingXX+IsingYY
        theta = 0.5 * beta_half
        for p in range(self.n_spatial):
            wa = self._w_alpha(p)
            wb = self._w_beta(p)
            if not self._is_zero(beta_half):
                qml.IsingXX(phi=theta, wires=[wa, wb])
                qml.IsingYY(phi=theta, wires=[wa, wb])
            if not self._is_zero(zeta):
                qml.IsingZZ(phi=zeta, wires=[wa, wb])
            if not self._is_zero(beta_half):
                qml.IsingXX(phi=-theta, wires=[wa, wb])
                qml.IsingYY(phi=-theta, wires=[wa, wb])

    def _pex_edges(self, edges: List[Tuple[int, int]], angle: float) -> None:
        if self._is_zero(angle):
            return
        for (p, q) in edges:
            if 0 <= q < self.n_spatial:
                qml.DoubleExcitation(
                    phi=angle,
                    wires=[self._w_alpha(p), self._w_beta(p), self._w_alpha(q), self._w_beta(q)],
                )

    def _hex_micro(self, chi: float) -> None:
        if self._is_zero(chi):
            return
        for p in range(0, self.n_spatial - 1, self.hex_stride):
            qml.SingleExcitation(phi=chi, wires=[self._w_alpha(p), self._w_beta(p + 1)])
            qml.SingleExcitation(phi=chi, wires=[self._w_beta(p), self._w_alpha(p + 1)])

    def _dape_parity_echo(self, lam: float) -> None:
        if (not self.use_dape) or self._is_zero(lam):
            return
        half = 0.5 * lam
        rz_angle = 0.5 * lam
        for (p, q, r) in self.triplets:
            qml.DoubleExcitation(
                phi=half,
                wires=[self._w_alpha(p), self._w_beta(p), self._w_alpha(r), self._w_beta(r)],
            )
            qml.RZ(phi=rz_angle, wires=self._w_alpha(q))
            qml.RZ(phi=rz_angle, wires=self._w_beta(q))
            qml.DoubleExcitation(
                phi=half,
                wires=[self._w_alpha(p), self._w_beta(p), self._w_alpha(r), self._w_beta(r)],
            )

    def _g2_sandwich_jastrow(self, eta: float, beta_J: float) -> None:
        # Apply G2^dag (fixed), then Jastrow conjugated by XY in color groups, then G2 (fixed)
        if self.g2_angle != 0.0:
            self._single_excitation_same_spin(self.edges_even + self.edges_odd, -self.g2_angle)
        if not self._is_zero(beta_J):
            self._xy_same_spin(self.edges_even, 0.5 * beta_J)
            self._xy_same_spin(self.edges_odd, 0.5 * beta_J)
        if not self._is_zero(eta):
            self._isingzz_same_spin(self.edges_even, eta)
            self._isingzz_same_spin(self.edges_odd, eta)
        if not self._is_zero(beta_J):
            self._xy_same_spin(self.edges_even, -0.5 * beta_J)
            self._xy_same_spin(self.edges_odd, -0.5 * beta_J)
        if self.g2_angle != 0.0:
            self._single_excitation_same_spin(self.edges_even + self.edges_odd, +self.g2_angle)

    # -------------------------------- circuit --------------------------------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the SA-GC-LSX-CS-DAPE ansatz.

        Args:
            params (qml.numpy.ndarray): shape (n_params,). Parameters in fixed per-layer order:
                [ xi, beta_J, eta, kappa_even, kappa_odd,
                  beta_s for s in s_list,
                  beta_pairZ, zeta_pairZ, chi_hex, lam_dape, kappa2 ] repeated for each layer.
        """
        # HF reference state from electron count
        n = int(self.n_qubits)
        e = int(self.n_electrons)
        if n > 0:
            occ = np.zeros(shape=(n,), dtype=int)
            occ[: min(e, n)] = 1
            qml.BasisState(state=occ, wires=range(n))

        # Small SA-Givens pre-pass to improve initial gradients
        if self.givens_prep_strength != 0.0 and self.n_spatial > 1:
            self._single_excitation_same_spin(self.edges_even, self.givens_prep_strength)
            self._single_excitation_same_spin(self.edges_odd, 0.5 * self.givens_prep_strength)

        # Seed XY and PEX
        if self.beta_seed != 0.0 and self.n_spatial > 1:
            self._xy_same_spin(self.edges_even + self.edges_odd, self.beta_seed)
        if self.kappa_seed != 0.0 and self.n_spatial > 1:
            self._pex_edges(self.edges_even + self.edges_odd, self.kappa_seed)

        # Macro-layers
        idx = 0
        for _ in range(self.n_layers):
            xi = params[idx]; idx += 1
            beta_J = params[idx]; idx += 1
            eta = params[idx]; idx += 1
            kappa_even = params[idx]; idx += 1
            kappa_odd = params[idx]; idx += 1
            beta_s_vals: List[float] = []
            for _s in self.s_list:
                beta_s_vals.append(params[idx]); idx += 1
            beta_pairZ = params[idx]; idx += 1
            zeta_pairZ = params[idx]; idx += 1
            chi_hex = params[idx]; idx += 1
            lam_dape = params[idx]; idx += 1
            kappa2 = params[idx]; idx += 1

            # PairZ on each spatial orbital with XY conjugation inside the pair
            if self.n_spatial > 0:
                self._pairZ_conjugated(beta_half=0.5 * beta_pairZ, zeta=zeta_pairZ)

            # Global XY by specified distances s (same-spin)
            for s, b in zip(self.s_list, beta_s_vals):
                pairs_s = self.pairs_by_s.get(s, [])
                if pairs_s:
                    self._xy_same_spin(pairs_s, b)

            # Jastrow commuting sandwich inside fixed G2 basis
            if self.n_spatial > 1:
                self._g2_sandwich_jastrow(eta=eta, beta_J=beta_J)

            # PEX on color groups (NN)
            if self.n_spatial > 1:
                if not self._is_zero(kappa_even):
                    self._pex_edges(self.edges_even, kappa_even)
                if not self._is_zero(kappa_odd):
                    self._pex_edges(self.edges_odd, kappa_odd)

            # NNN PEX sparse layout
            if self.n_spatial > 2 and not self._is_zero(kappa2):
                self._pex_edges(self.nnn_edges, kappa2)

            # HEX micro-layer (cross-spin staggered)
            if self.n_spatial > 1 and not self._is_zero(chi_hex):
                self._hex_micro(chi=chi_hex)

            # DAPE parity-echo fallback over disjoint triplets
            if self.n_spatial > 2 and self.use_dape and not self._is_zero(lam_dape):
                self._dape_parity_echo(lam=lam_dape)

            # Spin-adapted Givens mixer (NN same-spin single excitations)
            if self.n_spatial > 1 and not self._is_zero(xi):
                self._single_excitation_same_spin(self.edges_even + self.edges_odd, xi)

        # End of ansatz (no measurements)
