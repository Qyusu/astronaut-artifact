from typing import cast, List, Tuple

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class HEXkEXSandR2PPAnsatz(BaseVQEAnsatz):
    """HEX-Seeded k-Space Exchange with SU(2)-Exact Scheduling, Bounded Depth Coloring,
    and Soft‑Toggle Promotion (HEX-kEX-SandR2++)

    This ansatz implements layer-wise exchange interactions on a chain of spatial orbitals
    using spin-tied (alpha/beta) pair operations. It uses a deterministic bounded-depth
    edge scheduling that is independent of the number of qubits (it adapts to any size),
    employs a per-round parameter sharing to keep parameter count modest, and includes
    soft-toggle promotion by applying both XY and HEX blocks on the same supports.

    Key building blocks (per selected pair of spatial orbitals p, q):
      - XY(p,q; phi): qml.IsingXY on (pα,qα) and (pβ,qβ)
      - HEX(p,q; theta): two FermionicSWAP rotations (pα↔qα, pβ↔qβ) with angle theta
        followed by a diagonal density phase exp[i (theta/4) N_p N_q], implemented exactly
        via single-qubit RZ and IsingZZ across all cross-spin pairs. This preserves the
        intended SU(2) scalar structure when used on spin blocks.
      - On-site PairZ sandwich per spatial orbital p: S(p; β/2) · exp{-i ζ (2n_{pα}n_{pβ}-n_{pα}-n_{pβ})} · S(p; -β/2),
        where the diagonal factor simplifies to a single IsingZZ(ζ) up to a global phase.

    Scheduling:
      - Spatial orbitals are arranged as a linear chain. For step sizes s ∈ {1, 2} (NN and range-2),
        disjoint matchings are executed in two rounds by parity of the left index p.
      - This produces at most 4 two‑qubit rounds per macro layer (2 for s=1 and 2 for s=2 when enabled),
        independent of qubit count.

    Soft-toggle promotion:
      - Both XY and HEX are compiled on each active edge per round. The HEX angle defaults to a
        very small epsilon; optimizers can promote HEX by increasing its parameter while reducing XY.

    Args:
        device (BaseDevice): QXMT device wrapper
        hamiltonian (MolecularHamiltonian): molecular Hamiltonian interface
        layers (int, optional): number of macro layers. Defaults to 2.
        use_range2 (bool, optional): include range-2 (p, p+2) couplings. Defaults to True.
        enable_seed (bool, optional): apply a small seeded exchange on NN before layers. Defaults to True.
        kappa_seed (float, optional): seed XY angle for NN edges (radians). Defaults to 0.12.
        chi_seed (float, optional): seed HEX angle for NN edges (radians). Defaults to 0.04.
        soft_toggle_epsilon (float, optional): default small HEX angle scale for soft-toggle when
            initializing parameters externally. Here used only to suggest design; actual params
            are supplied by the optimizer. Defaults to 1e-3.

    Notes:
        - The ansatz automatically prepares the Hartree–Fock state based on the electron count.
        - Parameter sharing per round keeps parameter count modest and independent of system size.
        - No measurements are performed in this circuit; only the state preparation and unitary evolution are defined.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        layers: int = 2,
        use_range2: bool = True,
        enable_seed: bool = True,
        kappa_seed: float = 0.12,
        chi_seed: float = 0.04,
        soft_toggle_epsilon: float = 1e-3,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)
        self.n_qubits = self.hamiltonian.get_n_qubits()

        # Hyperparameters
        self.layers: int = max(1, int(layers))
        self.use_range2: bool = bool(use_range2)
        self.enable_seed: bool = bool(enable_seed)
        self.kappa_seed: float = float(kappa_seed)
        self.chi_seed: float = float(chi_seed)
        self.soft_toggle_epsilon: float = float(soft_toggle_epsilon)

        # Spin-orbital and spatial-orbital counts (using active space if provided)
        try:
            n_so = int(self.hamiltonian.get_active_spin_orbitals())
            if n_so <= 0:
                n_so = int(self.hamiltonian.get_spin_orbitals())
        except Exception:
            n_so = int(self.hamiltonian.get_spin_orbitals())
        self.n_spin_orbitals: int = min(self.n_qubits, n_so)
        self.n_spatial_orbitals: int = max(0, self.n_spin_orbitals // 2)

        # Build deterministic rounds of disjoint edges for s=1 (and s=2 if enabled) on a linear chain
        self.rounds: List[List[Tuple[int, int]]] = self._build_rounds(
            n_spatial=self.n_spatial_orbitals, use_range2=self.use_range2
        )
        self.n_rounds: int = len(self.rounds)

        # Parameterization: per layer
        #   - PairZ (on-site) sandwich: 2 params per layer -> beta_pairZ, zeta_pairZ
        #   - Per round (shared across all edges of that round):
        #       theta_mix, eta_diag, alpha_xy, gamma_hex  => 4 params per round per layer
        self.n_params = self.layers * (2 + 4 * self.n_rounds)

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the HEX-kEX-SandR2++ ansatz circuit.

        Args:
            params (qml.numpy.ndarray): trainable parameters with shape (n_params,).
                Indexing convention per layer l and round r:
                  - PairZ per layer: beta_pairZ[l], zeta_pairZ[l]
                  - For each round r in [0, n_rounds): theta_mix[l,r], eta_diag[l,r], alpha_xy[l,r], gamma_hex[l,r]
        """
        # 1) Prepare Hartree–Fock reference
        n_occ = 0
        try:
            n_occ = int(self.hamiltonian.get_active_electrons())
            if n_occ <= 0:
                n_occ = int(self.hamiltonian.get_electrons())
        except Exception:
            n_occ = int(self.hamiltonian.get_electrons())
        n_occ = max(0, min(n_occ, self.n_spin_orbitals))
        for w in range(n_occ):
            if w < self.n_qubits:
                qml.X(wires=w)

        # Optional small seeded pre-exchange on NN edges
        if self.enable_seed and self.n_spatial_orbitals >= 2:
            # NN edges with two disjoint rounds (parity based)
            nn_rounds = self._build_rounds(self.n_spatial_orbitals, use_range2=False)
            for edges in nn_rounds:
                for (p, q) in edges:
                    a_p, b_p = self._orbital_wires(p)
                    a_q, b_q = self._orbital_wires(q)
                    if a_p is None or a_q is None or b_p is None or b_q is None:
                        continue
                    # Seed XY
                    qml.IsingXY(phi=self.kappa_seed, wires=[a_p, a_q])
                    qml.IsingXY(phi=self.kappa_seed, wires=[b_p, b_q])
                    # Seed HEX (small)
                    self._apply_hex_pair(theta=self.chi_seed, p=p, q=q)

        # 2) Macro layers
        idx = 0
        for _ in range(self.layers):
            # On-site PairZ sandwiches across all spatial orbitals
            if self.n_spatial_orbitals > 0:
                beta_pairZ = params[idx]
                idx += 1
                zeta_pairZ = params[idx]
                idx += 1
                for p in range(self.n_spatial_orbitals):
                    a_p, b_p = self._orbital_wires(p)
                    if a_p is None or b_p is None:
                        continue
                    # S_g(β/2) U_ZZ(ζ) S_g(-β/2) with S_g realized by XY on (pα, pβ)
                    qml.IsingXY(phi=beta_pairZ, wires=[a_p, b_p])
                    # exp{-i ζ (2n_a n_b - n_a - n_b)} == global * IsingZZ(ζ)
                    qml.IsingZZ(phi=zeta_pairZ, wires=[a_p, b_p])
                    qml.IsingXY(phi=-beta_pairZ, wires=[a_p, b_p])

            # Per-round shared parameters; apply to all edges in that round
            for edges in self.rounds:
                theta_mix = params[idx]
                idx += 1
                eta_diag = params[idx]
                idx += 1
                alpha_xy = params[idx]
                idx += 1
                gamma_hex = params[idx]
                idx += 1

                for (p, q) in edges:
                    a_p, b_p = self._orbital_wires(p)
                    a_q, b_q = self._orbital_wires(q)
                    if a_p is None or a_q is None or b_p is None or b_q is None:
                        continue

                    # S_{g}(θ/2)
                    qml.IsingXY(phi=theta_mix / 2.0, wires=[a_p, a_q])
                    qml.IsingXY(phi=theta_mix / 2.0, wires=[b_p, b_q])

                    # U_J^S: simple diagonal Jastrow on sites p and q
                    qml.IsingZZ(phi=eta_diag, wires=[a_p, b_p])
                    qml.IsingZZ(phi=eta_diag, wires=[a_q, b_q])

                    # S_{g}(-θ/2)
                    qml.IsingXY(phi=-theta_mix / 2.0, wires=[a_p, a_q])
                    qml.IsingXY(phi=-theta_mix / 2.0, wires=[b_p, b_q])

                    # U_PEX^g: XY exchange (active path)
                    qml.IsingXY(phi=alpha_xy, wires=[a_p, a_q])
                    qml.IsingXY(phi=alpha_xy, wires=[b_p, b_q])

                    # Soft-toggle HEX path (initially small, can be promoted by optimizer)
                    self._apply_hex_pair(theta=gamma_hex, p=p, q=q)

        # Done (no measurements here)

    # ----------------------------
    # Helper methods
    # ----------------------------
    def _orbital_wires(self, p: int) -> Tuple[int | None, int | None]:
        """Return (alpha_wire, beta_wire) for spatial orbital p if in range, else (None, None)."""
        a = 2 * p
        b = 2 * p + 1
        if a >= self.n_qubits or b >= self.n_qubits:
            return (None, None)
        return (a, b)

    def _build_rounds(self, n_spatial: int, use_range2: bool) -> List[List[Tuple[int, int]]]:
        """Deterministic disjoint edge rounds on a linear chain for s=1 (and s=2 optionally).

        For each step s, two rounds are created using parity of the left index p. This ensures
        disjoint pairs within a round for any chain length.
        """
        rounds: List[List[Tuple[int, int]]] = []
        steps = [1]
        if use_range2 and n_spatial >= 3:
            steps.append(2)
        for s in steps:
            for parity in (0, 1):
                edges: List[Tuple[int, int]] = []
                for p in range(parity, max(0, n_spatial - s), 2):
                    q = p + s
                    if q < n_spatial:
                        edges.append((p, q))
                if edges:
                    rounds.append(edges)
        return rounds

    def _apply_hex_pair(self, theta: float, p: int, q: int) -> None:
        """Apply the per-pair HEX unitary between spatial orbitals p and q with angle theta.

        Decomposition used:
          U_hex(theta) = [FSWAP^theta on (pα,qα) and (pβ,qβ)] · exp[i (theta/4) N_p N_q]
        with N_p = n_{pα} + n_{pβ}. The density phase is implemented exactly (up to a global
        phase) by single-qubit RZ and IsingZZ across the four relevant qubits.
        """
        a_p, b_p = self._orbital_wires(p)
        a_q, b_q = self._orbital_wires(q)
        if a_p is None or b_p is None or a_q is None or b_q is None:
            return

        # i) Spin-tied fermionic swaps (partial) on alpha and beta
        qml.FermionicSWAP(phi=theta, wires=[a_p, a_q])
        qml.FermionicSWAP(phi=theta, wires=[b_p, b_q])

        # ii) Density phase exp[i (theta/4) N_p N_q]
        # For a single term e^{i a n_i n_j}, we have RZ on i and j with phi=a/2 and ZZ with phi=-a/2
        # Here a = theta/4 per term; four terms total. Aggregated result:
        #   - For each of the four qubits: RZ(phi = theta/4)
        #   - For the four cross pairs: IsingZZ(phi = -theta/8)
        rz_phi = theta / 4.0
        zz_phi = -theta / 8.0

        qml.RZ(phi=rz_phi, wires=a_p)
        qml.RZ(phi=rz_phi, wires=b_p)
        qml.RZ(phi=rz_phi, wires=a_q)
        qml.RZ(phi=rz_phi, wires=b_q)

        qml.IsingZZ(phi=zz_phi, wires=[a_p, a_q])
        qml.IsingZZ(phi=zz_phi, wires=[b_p, b_q])
        qml.IsingZZ(phi=zz_phi, wires=[a_p, b_q])
        qml.IsingZZ(phi=zz_phi, wires=[b_p, a_q])
