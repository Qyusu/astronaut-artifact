from typing import cast, List, Tuple, Optional

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class GCEXSkEXR2Ansatz(BaseVQEAnsatz):
    """GC-EXS-kEX-R2: compiler-aware, spin-tied FFFT, bounded-round SU(2)-exchange with soft-toggle.

    Design highlights
    - Spin-tied fermionic-FFT (FFFT): implemented via qml.OrbitalRotation with identical angles
      on both spin channels (alpha/beta handled automatically), ensuring SU(2) symmetry of the
      single-particle transform. Used once (pre-layer) with its adjoint sandwiching a k-space
      exchange block.
    - Bounded two-qubit rounds independent of qubit count: disjoint edge rounds are parity-based
      for s=1 (and optionally s=2). Per round, parameters are shared across all edges.
    - Soft-toggle: both XY and HEX exchanges are applied on each active edge; optimizer can
      promote HEX by increasing its angle while decreasing XY.

    Hyperparameters have safe, accuracy-oriented defaults. Trainable parameters are provided
    externally via the `params` array.

    Args:
        device: QXMT device wrapper
        hamiltonian: MolecularHamiltonian
        layers: number of macro layers (L). Defaults to 2.
        use_range2: include range-2 (p, p+2) couplings. Defaults to True.
        include_ffft: include the spin-tied FFFT sandwich with k-space exchange before layers. Defaults to True.
        include_kex: include the k-space exchange inside the FFFT sandwich. Defaults to True.
        ffft_rounds: number of parity rounds in the FFFT ladder (per pass). Defaults to 2.
        enable_seed: apply small real-space seed exchanges on NN before any other block. Defaults to True.
        kappa_seed: seed XY angle (radians). Defaults to 0.10.
        chi_seed: seed HEX angle (radians). Defaults to 0.02.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        layers: int = 2,
        use_range2: bool = True,
        include_ffft: bool = True,
        include_kex: bool = True,
        ffft_rounds: int = 2,
        enable_seed: bool = True,
        kappa_seed: float = 0.10,
        chi_seed: float = 0.02,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)
        self.n_qubits = self.hamiltonian.get_n_qubits()

        # Hyperparameters
        self.layers: int = max(1, int(layers))
        self.use_range2: bool = bool(use_range2)
        self.include_ffft: bool = bool(include_ffft)
        self.include_kex: bool = bool(include_kex)
        self.ffft_rounds: int = max(1, int(ffft_rounds))
        self.enable_seed: bool = bool(enable_seed)
        self.kappa_seed: float = float(kappa_seed)
        self.chi_seed: float = float(chi_seed)

        # Determine spin/spatial orbital counts using allowed API only
        try:
            n_so = int(self.hamiltonian.get_active_spin_orbitals())
            if n_so <= 0:
                n_so = int(self.hamiltonian.get_spin_orbitals())
        except Exception:
            n_so = int(self.hamiltonian.get_spin_orbitals())
        self.n_spin_orbitals: int = min(self.n_qubits, n_so)
        self.n_spatial_orbitals: int = max(0, self.n_spin_orbitals // 2)

        # Build fixed (parity-based) disjoint matchings for s=1 and optionally s=2
        self.rounds: List[List[Tuple[int, int]]] = self._build_rounds(
            n_spatial=self.n_spatial_orbitals, use_range2=self.use_range2
        )
        self.n_rounds: int = len(self.rounds)

        # Parameterization (shared per round, independent of system size):
        # Global k-space stage (optional):
        #   - phi_ffft (1) and gamma_k (1) => 2 params total
        # Per layer:
        #   - pairZ on-site: beta_pairZ (1)
        #   - per round: theta_mix, eta_diag, kappa_xy, gamma_hex => 4 * n_rounds
        #   - terminal spin-adapted Givens: phi_g (1)
        per_layer = 1 + 4 * self.n_rounds + 1
        global_kstage = 2 if (self.include_ffft and self.include_kex and self.n_spatial_orbitals >= 2) else 0
        self.n_params = global_kstage + self.layers * per_layer

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Construct the GC-EXS-kEX-R2 ansatz circuit.

        Param indexing:
          - If k-space stage enabled: [phi_ffft, gamma_k]
          - For each layer l in [0..L-1]:
              beta_pairZ,
              for each round r in rounds: theta_mix[l,r], eta_diag[l,r], kappa_xy[l,r], gamma_hex[l,r],
              phi_givens[l]
        """
        # Prepare HF reference (fill lowest spin orbitals)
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

        # Optional real-space seed on NN edges
        if self.enable_seed and self.n_spatial_orbitals >= 2:
            nn_rounds = self._build_rounds(n_spatial=self.n_spatial_orbitals, use_range2=False)
            for edges in nn_rounds:
                for (p, q) in edges:
                    a_p, b_p = self._orbital_wires(p)
                    a_q, b_q = self._orbital_wires(q)
                    if a_p is None or b_p is None or a_q is None or b_q is None:
                        continue
                    qml.IsingXY(phi=self.kappa_seed, wires=[a_p, a_q])
                    qml.IsingXY(phi=self.kappa_seed, wires=[b_p, b_q])
                    self._apply_hex_pair(theta=self.chi_seed, p=p, q=q)

        idx = 0

        # Optional k-space stage: FFFT(phi) -> HEX on NN with gamma_k -> FFFT^\dagger(phi)
        if self.include_ffft and self.include_kex and self.n_spatial_orbitals >= 2:
            phi_ffft = params[idx]
            idx += 1
            gamma_k = params[idx]
            idx += 1

            self._apply_ffft(phi=phi_ffft, inverse=False)
            # Use NN rounds only for k-space exchange
            nn_rounds = self._build_rounds(n_spatial=self.n_spatial_orbitals, use_range2=False)
            for edges in nn_rounds:
                for (p, q) in edges:
                    self._apply_hex_pair(theta=gamma_k, p=p, q=q)
            self._apply_ffft(phi=phi_ffft, inverse=True)

        # Macro layers
        for _ in range(self.layers):
            # On-site pair Z (shared parameter across all spatial orbitals)
            if self.n_spatial_orbitals > 0:
                beta_pairZ = params[idx]
                idx += 1
                for p in range(self.n_spatial_orbitals):
                    a_p, b_p = self._orbital_wires(p)
                    if a_p is None or b_p is None:
                        continue
                    qml.IsingZZ(phi=beta_pairZ, wires=[a_p, b_p])

            # Rounds over selected edges (s=1 and optional s=2)
            for edges in self.rounds:
                theta_mix = params[idx]
                idx += 1
                eta_diag = params[idx]
                idx += 1
                kappa_xy = params[idx]
                idx += 1
                gamma_hex = params[idx]
                idx += 1

                for (p, q) in edges:
                    a_p, b_p = self._orbital_wires(p)
                    a_q, b_q = self._orbital_wires(q)
                    if a_p is None or b_p is None or a_q is None or b_q is None:
                        continue

                    # Spin-adapted sandwich S_g(θ/2) · U_J · S_g(-θ/2)
                    qml.IsingXY(phi=theta_mix / 2.0, wires=[a_p, a_q])
                    qml.IsingXY(phi=theta_mix / 2.0, wires=[b_p, b_q])
                    # Diagonal Jastrow on both sites
                    qml.IsingZZ(phi=eta_diag, wires=[a_p, b_p])
                    qml.IsingZZ(phi=eta_diag, wires=[a_q, b_q])
                    qml.IsingXY(phi=-theta_mix / 2.0, wires=[a_p, a_q])
                    qml.IsingXY(phi=-theta_mix / 2.0, wires=[b_p, b_q])

                    # Parallel XY and HEX (soft-toggle capable)
                    qml.IsingXY(phi=kappa_xy, wires=[a_p, a_q])
                    qml.IsingXY(phi=kappa_xy, wires=[b_p, b_q])
                    self._apply_hex_pair(theta=gamma_hex, p=p, q=q)

            # Terminal spin-adapted Givens (shared angle)
            phi_g = params[idx]
            idx += 1
            self._apply_givens_chain(phi=phi_g)

        # end circuit (no measurements here)

    # ----------------------------
    # Helper methods
    # ----------------------------
    def _orbital_wires(self, p: int) -> Tuple[Optional[int], Optional[int]]:
        a = 2 * p
        b = 2 * p + 1
        if a >= self.n_qubits or b >= self.n_qubits:
            return (None, None)
        return (a, b)

    def _build_rounds(self, n_spatial: int, use_range2: bool) -> List[List[Tuple[int, int]]]:
        rounds: List[List[Tuple[int, int]]] = []
        # s = 1 always when possible
        for parity in (0, 1):
            edges: List[Tuple[int, int]] = []
            for p in range(parity, max(0, n_spatial - 1), 2):
                q = p + 1
                if q < n_spatial:
                    edges.append((p, q))
            if edges:
                rounds.append(edges)
        # s = 2 optional
        if use_range2 and n_spatial >= 3:
            for parity in (0, 1):
                edges: List[Tuple[int, int]] = []
                for p in range(parity, max(0, n_spatial - 2), 2):
                    q = p + 2
                    if q < n_spatial:
                        edges.append((p, q))
                if edges:
                    rounds.append(edges)
        return rounds

    def _apply_hex_pair(self, theta: float, p: int, q: int) -> None:
        # U_hex(theta) with spin-tied partial fermionic swaps and exact density phase
        a_p, b_p = self._orbital_wires(p)
        a_q, b_q = self._orbital_wires(q)
        if a_p is None or b_p is None or a_q is None or b_q is None:
            return
        qml.FermionicSWAP(phi=theta, wires=[a_p, a_q])
        qml.FermionicSWAP(phi=theta, wires=[b_p, b_q])
        # exp[i (theta/4) N_p N_q] implementation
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

    def _apply_givens_chain(self, phi: float) -> None:
        # Spin-adapted Givens rotations (two parity rounds) via OrbitalRotation
        M = self.n_spatial_orbitals
        if M < 2:
            return
        # Parity 0 pairs (0,1), (2,3), ...
        for p in range(0, M - 1, 2):
            self._orbital_rotation_pair(p, p + 1, phi)
        # Parity 1 pairs (1,2), (3,4), ...
        for p in range(1, M - 1, 2):
            self._orbital_rotation_pair(p, p + 1, phi)

    def _apply_ffft(self, phi: float, inverse: bool) -> None:
        # Simple ladder FFFT with `ffft_rounds` passes of two parity matchings
        M = self.n_spatial_orbitals
        if M < 2:
            return
        ang = -phi if inverse else phi
        for _ in range(self.ffft_rounds):
            # Parity 0
            for p in range(0, M - 1, 2):
                self._orbital_rotation_pair(p, p + 1, ang)
            # Parity 1
            for p in range(1, M - 1, 2):
                self._orbital_rotation_pair(p, p + 1, ang)

    def _orbital_rotation_pair(self, p: int, q: int, phi: float) -> None:
        a_p, b_p = self._orbital_wires(p)
        a_q, b_q = self._orbital_wires(q)
        if a_p is None or b_p is None or a_q is None or b_q is None:
            return
        qml.OrbitalRotation(phi=phi, wires=[a_p, b_p, a_q, b_q])
