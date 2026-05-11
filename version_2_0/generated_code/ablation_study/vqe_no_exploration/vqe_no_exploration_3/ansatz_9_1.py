from typing import List, Tuple, cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class ISCSSAPEXv23(BaseVQEAnsatz):
    """IS-CS-SAPEX v2.3 — Shot-Certified LSX + DAPE (compiled parity-echo fallback)

    A scalable, number-conserving ansatz implementing the IS-CS-SAPEX v2.3 idea with
    seed layers, Jastrow-conjugated mixing, pair-exchange (PEX), HEX micro-layers,
    DAPE parity-echo sequences, and spin-adapted Givens-style mixers.

    Parameter count is independent of the number of qubits: all many-qubit gate
    instances within a sublayer share a single trainable scalar per sublayer/group.

    Args:
        device (BaseDevice): target quantum device
        hamiltonian (MolecularHamiltonian): molecular Hamiltonian
        n_layers (int, optional): number of SAPEX macro-layers. Defaults to 3.
        s_list (List[int], optional): XY distances per layer (in spatial orbital units). Defaults to [1, 2, 4].
        use_dape (bool, optional): enable DAPE parity-echo micro-layer. Defaults to True.
        beta_seed (float, optional): seed XY amplitude (radians). Defaults to 0.04.
        kappa_seed (float, optional): seed PEX amplitude (radians). Defaults to 0.02.
        givens_prep_strength (float, optional): CV-Givens pre-pass angle (radians). Defaults to 0.02.
        g2_angle (float, optional): fixed G2 sandwich angle for Jastrow conjugation (radians). Defaults to 0.25.
        dape_triplet_stride (int, optional): stride between disjoint triplets (in spatial orbitals). Defaults to 3.
        hex_stride (int, optional): stride for HEX layout to avoid overlap. Defaults to 2.
        nnn_stride (int, optional): stride for NNN PEX layout to avoid overlap. Defaults to 3.

    Notes:
        - Uses interleaved spin-orbital wire convention: for spatial orbital p, wires are (2p: alpha, 2p+1: beta).
        - Prepares the Hartree–Fock reference deterministically from electron count.
        - No measurement operations are included; this is a pure state-preparation ansatz.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        n_layers: int = 3,
        s_list: List[int] | None = None,
        use_dape: bool = True,
        beta_seed: float = 0.04,
        kappa_seed: float = 0.02,
        givens_prep_strength: float = 0.02,
        g2_angle: float = 0.25,
        dape_triplet_stride: int = 3,
        hex_stride: int = 2,
        nnn_stride: int = 3,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)
        self.n_qubits = self.hamiltonian.get_n_qubits()
        self.n_electrons = self.hamiltonian.get_electrons()

        # Hyperparameters (with defaults chosen per v2.3 recommendations)
        self.n_layers = int(max(0, n_layers))
        self.s_list = [1, 2, 4] if s_list is None else list(s_list)
        self.use_dape = bool(use_dape)
        self.beta_seed = float(beta_seed)
        self.kappa_seed = float(kappa_seed)
        self.givens_prep_strength = float(givens_prep_strength)
        self.g2_angle = float(g2_angle)
        self.dape_triplet_stride = max(1, int(dape_triplet_stride))
        self.hex_stride = max(1, int(hex_stride))
        self.nnn_stride = max(1, int(nnn_stride))

        # Derived structure
        self.n_spatial = max(0, self.n_qubits // 2)
        self.color_edges_even, self.color_edges_odd = self._build_color_edges()
        self.same_spin_pairs_by_s = self._build_same_spin_pairs_by_s(self.s_list)
        self.triplets = self._build_triplets(self.dape_triplet_stride)
        self.nnn_edges = self._build_nnn_edges(self.nnn_stride)

        # Total number of trainable parameters per layer (independent of qubit count)
        # Order per layer:
        # [ xi, beta_J, eta, kappa_even, kappa_odd, beta_s (for each s in s_list),
        #   beta_pairZ, zeta_pairZ, chi_hex, lambda_dape, kappa2 ]
        self.n_per_layer = 5 + len(self.s_list) + 5  # = len(s_list) + 10
        self.n_params = self.n_layers * self.n_per_layer

    # ---------------------------- helper indexers ----------------------------
    def _w_alpha(self, p: int) -> int:
        return 2 * p

    def _w_beta(self, p: int) -> int:
        return 2 * p + 1

    def _build_color_edges(self) -> Tuple[List[Tuple[int, int]], List[Tuple[int, int]]]:
        # Nearest-neighbor spatial edges, 2-coloring by parity of the left index
        edges_even: List[Tuple[int, int]] = []
        edges_odd: List[Tuple[int, int]] = []
        for p in range(self.n_spatial - 1):
            edge = (p, p + 1)
            if p % 2 == 0:
                edges_even.append(edge)
            else:
                edges_odd.append(edge)
        return edges_even, edges_odd

    def _build_same_spin_pairs_by_s(self, s_list: List[int]) -> dict[int, List[Tuple[int, int]]]:
        pairs_by_s: dict[int, List[Tuple[int, int]]] = {}
        for s in s_list:
            pairs: List[Tuple[int, int]] = []
            if s > 0:
                for p in range(self.n_spatial - s):
                    pairs.append((p, p + s))
            pairs_by_s[s] = pairs
        return pairs_by_s

    def _build_triplets(self, stride: int) -> List[Tuple[int, int, int]]:
        trips: List[Tuple[int, int, int]] = []
        for p in range(0, self.n_spatial - 2, stride):
            q = p + 1
            r = p + 2
            trips.append((p, q, r))
        return trips

    def _build_nnn_edges(self, stride: int) -> List[Tuple[int, int]]:
        edges: List[Tuple[int, int]] = []
        for p in range(0, self.n_spatial - 2, stride):
            edges.append((p, p + 2))
        return edges

    # ---------------------------- gate helpers ----------------------------
    def _apply_single_excitation_same_spin(self, pairs: List[Tuple[int, int]], angle) -> None:
        for (i, j) in pairs:
            if 0 <= j < self.n_spatial:
                qml.SingleExcitation(phi=angle, wires=[self._w_alpha(i), self._w_alpha(j)])
                qml.SingleExcitation(phi=angle, wires=[self._w_beta(i), self._w_beta(j)])

    def _apply_xy_same_spin(self, pairs: List[Tuple[int, int]], angle) -> None:
        # Implement XY( angle ) = exp(-i angle/2 (XX + YY)) using IsingXX and IsingYY
        for (i, j) in pairs:
            if 0 <= j < self.n_spatial:
                qml.IsingXX(phi=angle, wires=[self._w_alpha(i), self._w_alpha(j)])
                qml.IsingYY(phi=angle, wires=[self._w_alpha(i), self._w_alpha(j)])
                qml.IsingXX(phi=angle, wires=[self._w_beta(i), self._w_beta(j)])
                qml.IsingYY(phi=angle, wires=[self._w_beta(i), self._w_beta(j)])

    def _apply_isingzz_same_spin(self, pairs: List[Tuple[int, int]], angle) -> None:
        for (i, j) in pairs:
            if 0 <= j < self.n_spatial:
                qml.IsingZZ(phi=angle, wires=[self._w_alpha(i), self._w_alpha(j)])
                qml.IsingZZ(phi=angle, wires=[self._w_beta(i), self._w_beta(j)])

    def _apply_pairZ_conjugated(self, beta_half, zeta) -> None:
        # For each spatial orbital p, apply: XY( +beta/2 ) -> ZZ(zeta) -> XY( -beta/2 ) on (alpha, beta)
        for p in range(self.n_spatial):
            wa = self._w_alpha(p)
            wb = self._w_beta(p)
            qml.IsingXX(phi=beta_half, wires=[wa, wb])
            qml.IsingYY(phi=beta_half, wires=[wa, wb])
            qml.IsingZZ(phi=zeta, wires=[wa, wb])
            qml.IsingXX(phi=-beta_half, wires=[wa, wb])
            qml.IsingYY(phi=-beta_half, wires=[wa, wb])

    def _apply_pex_edges(self, edges: List[Tuple[int, int]], angle) -> None:
        for (p, q) in edges:
            if 0 <= q < self.n_spatial:
                qml.DoubleExcitation(phi=angle, wires=[self._w_alpha(p), self._w_beta(p), self._w_alpha(q), self._w_beta(q)])

    def _apply_hex_micro(self, chi) -> None:
        # Cross-spin nearest-neighbor cross couplings, staggered by hex_stride to avoid overlap
        for p in range(0, self.n_spatial - 1, self.hex_stride):
            qml.SingleExcitation(phi=chi, wires=[self._w_alpha(p), self._w_beta(p + 1)])
            qml.SingleExcitation(phi=chi, wires=[self._w_beta(p), self._w_alpha(p + 1)])

    def _apply_dape_parity_echo(self, lam) -> None:
        # Parity-echo compiled fallback: e^{A} e^{B} e^{A}
        # A = -i (lam/2) G_PEX ; implemented as DoubleExcitation(lam/2)
        # B = -i (lam/4) Z_q^{tot}; implemented by RZ(angle=lam/2) on qα and qβ
        if not self.use_dape:
            return
        half = 0.5 * lam
        rz_angle = 0.5 * lam
        for (p, q, r) in self.triplets:
            # First A
            qml.DoubleExcitation(phi=half, wires=[self._w_alpha(p), self._w_beta(p), self._w_alpha(r), self._w_beta(r)])
            # B on middle orbital q (both spins)
            qml.RZ(phi=rz_angle, wires=self._w_alpha(q))
            qml.RZ(phi=rz_angle, wires=self._w_beta(q))
            # Second A (echo)
            qml.DoubleExcitation(phi=half, wires=[self._w_alpha(p), self._w_beta(p), self._w_alpha(r), self._w_beta(r)])

    def _apply_g2_sandwich_jastrow(self, eta, beta_J) -> None:
        # G2^† U_J^S G2 with fixed G2 angle (spin-preserving nearest-neighbor single excitations)
        if self.g2_angle != 0.0:
            self._apply_single_excitation_same_spin(self.color_edges_even + self.color_edges_odd, -self.g2_angle)
        # pre-rotate
        self._apply_xy_same_spin(self.color_edges_even, 0.5 * beta_J)
        self._apply_xy_same_spin(self.color_edges_odd, 0.5 * beta_J)
        # ZZ Jastrow
        self._apply_isingzz_same_spin(self.color_edges_even, eta)
        self._apply_isingzz_same_spin(self.color_edges_odd, eta)
        # post-rotate
        self._apply_xy_same_spin(self.color_edges_even, -0.5 * beta_J)
        self._apply_xy_same_spin(self.color_edges_odd, -0.5 * beta_J)
        if self.g2_angle != 0.0:
            self._apply_single_excitation_same_spin(self.color_edges_even + self.color_edges_odd, +self.g2_angle)

    # ------------------------------- circuit -------------------------------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the IS-CS-SAPEX v2.3 ansatz circuit.

        Args:
            params (qml.numpy.ndarray): shape (n_params,). Trainable parameters in the
                fixed order per layer described in __init__.
        """
        # 1) Prepare HF reference |HF> from electron count (fill first n_electrons spin-orbitals)
        n = self.n_qubits
        e = int(self.n_electrons)
        if n > 0:
            bitstring = qml.numpy.zeros(shape=(n,), dtype=int)
            bitstring[: min(e, n)] = 1
            qml.BasisState(state=bitstring, wires=range(n))

        # 2) Deterministic CV-Givens pre-pass (small amplitude, number-conserving)
        if self.givens_prep_strength != 0.0 and self.n_spatial > 1:
            self._apply_single_excitation_same_spin(self.color_edges_even, self.givens_prep_strength)
            self._apply_single_excitation_same_spin(self.color_edges_odd, 0.5 * self.givens_prep_strength)

        # 3) Seed XY over same-spin nearest neighbors
        if self.beta_seed != 0.0 and self.n_spatial > 1:
            self._apply_xy_same_spin(self.color_edges_even + self.color_edges_odd, self.beta_seed)

        # 4) Seed PEX over nearest-neighbor spatial pairs
        if self.kappa_seed != 0.0 and self.n_spatial > 1:
            self._apply_pex_edges(self.color_edges_even + self.color_edges_odd, self.kappa_seed)

        # 5) Variational macro-layers
        idx = 0
        for _ in range(self.n_layers):
            # Unpack per-layer parameters in the agreed fixed order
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

            # U_pairZ with XY conjugation on each (alpha,beta) pair
            if self.n_spatial > 0:
                self._apply_pairZ_conjugated(beta_half=0.5 * beta_pairZ, zeta=zeta_pairZ)

            # Global XY layers at selected spatial distances s (same spin)
            for s, beta_s in zip(self.s_list, beta_s_vals):
                pairs_s = self.same_spin_pairs_by_s.get(s, [])
                if pairs_s:
                    self._apply_xy_same_spin(pairs_s, beta_s)

            # Jastrow G2-sandwiched block (same-spin ZZ with XY conjugation inside fixed G2 basis)
            if self.n_spatial > 1:
                self._apply_g2_sandwich_jastrow(eta=eta, beta_J=beta_J)

            # PEX by color groups (nearest-neighbor spatial pairs)
            if self.n_spatial > 1:
                self._apply_pex_edges(self.color_edges_even, kappa_even)
                self._apply_pex_edges(self.color_edges_odd, kappa_odd)

            # NNN PEX (disjoint layout)
            if self.n_spatial > 2:
                self._apply_pex_edges(self.nnn_edges, kappa2)

            # HEX micro-layer (cross-spin staggered)
            if self.n_spatial > 1:
                self._apply_hex_micro(chi=chi_hex)

            # DAPE parity-echo fallback (disjoint triplets)
            if self.n_spatial > 2 and self.use_dape:
                self._apply_dape_parity_echo(lam=lam_dape)

            # Spin-adapted Givens mixer (nearest-neighbor same-spin single excitations)
            if self.n_spatial > 1:
                self._apply_single_excitation_same_spin(self.color_edges_even + self.color_edges_odd, xi)

        # End of circuit (no measurements here)
