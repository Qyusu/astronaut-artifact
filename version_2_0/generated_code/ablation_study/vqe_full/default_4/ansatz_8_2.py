from typing import List, Optional, Tuple, cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class S2AwareSigmaPiUG1AdaptiveTiledUGAnsatz(BaseVQEAnsatz):
    """S2‑Aware S2-σπ-UG1 + Adaptive TiledUG (Sectorized) with Continuous SU(2) Mixing.

    Spin-aware, CAS-style HEA with:
      - HF reference preparation (JW with spatial grouping: (p↑, p↓)).
      - Seed UG and intra-orbital ZZ on HOMO→LUMO pairs (up to k_ref = 2 by default).
      - σ/π sectorized UG1 chain (even/odd spatial indices) and cross-bridges.
      - Adaptive TiledUG with continuous SU(2) mixing per distance-bin and group (σ–σ, π–π, σ–π),
        realized via short Trotterization between XX+YY (cheap) and Heisenberg S·S (exact) generators.
      - Layer-wise scaling and ABρ echo (ρ provided as hyperparameters; compilation-aware but trainable
        angles only in params).

    Defaults target high accuracy for typical small-to-mid CAS while keeping parameter count modest
    (tied per group and distance).

    Args:
        device: Execution device.
        hamiltonian: MolecularHamiltonian (only get_* methods are used).
        layers (int): Number of macro TiledUG layers (>=1). Default 2.
        max_distance (Optional[int]): Max spatial distance d used in TiledUG and density Jastrow.
            If None, set to min(3, m-1).
        l1_jastrow_distance (int): Max distance used for the initial density Jastrow. Default 1.
        interleaved_spin (bool): If True, wires are (p↑, p↓, p+1↑, p+1↓, ...). Default True.
        use_seed (bool): Include seed UG and intra-orbital ZZ on HOMO/LUMO pairs. Default True.
        n_trotter (int): Trotter steps for mixed generator e^{-i s ((1-w)A + w B)}. Default 2.
        theta_scale_base (float): Base scale for CRUG/TiledUG angles at layer 1 of the macro stack. Default 1.0.
        theta_scale_decay (float): Per-layer decay (<1 for decay) for angles beyond first macro layer. Default 0.7.
        lambda_scale_base (float): Base scale for density Jastrow at the first macro layer. Default 1.0.
        lambda_scale_decay (float): Per-layer decay for density Jastrow. Default 0.7.
        echo_rhos (Optional[List[float]]): Echo strengths per macro layer (applied to UG part), length >= layers.
            If None, defaults to [0.8] + [0.6]*(layers-1).
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        layers: int = 2,
        max_distance: Optional[int] = None,
        l1_jastrow_distance: int = 1,
        interleaved_spin: bool = True,
        use_seed: bool = True,
        n_trotter: int = 2,
        theta_scale_base: float = 1.0,
        theta_scale_decay: float = 0.7,
        lambda_scale_base: float = 1.0,
        lambda_scale_decay: float = 0.7,
        echo_rhos: Optional[List[float]] = None,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)
        self.n_qubits = self.hamiltonian.get_n_qubits()

        # Registry sizes from Hamiltonian (only using allowed getters)
        self.n_spin_orbitals = self.n_qubits
        self.n_spatial_orbitals = max(1, self.n_spin_orbitals // 2)
        self.n_electrons = int(self.hamiltonian.get_electrons())

        # Hyperparameters
        self.layers = max(1, int(layers))
        self.interleaved_spin = bool(interleaved_spin)
        self.use_seed = bool(use_seed)
        self.n_trotter = max(1, int(n_trotter))
        self.theta_scale_base = float(theta_scale_base)
        self.theta_scale_decay = float(theta_scale_decay)
        self.lambda_scale_base = float(lambda_scale_base)
        self.lambda_scale_decay = float(lambda_scale_decay)

        m = self.n_spatial_orbitals
        self.max_distance = (min(3, max(1, m - 1)) if max_distance is None else max(1, min(int(max_distance), max(1, m - 1))))
        self.l1_jastrow_distance = max(0, min(int(l1_jastrow_distance), max(0, m - 1)))

        # Macro-layer echo coefficients (hyperparameters, not trainable in params)
        if echo_rhos is None:
            base_list = [0.8] + [0.6] * max(0, self.layers - 1)
            self.echo_rhos = base_list[: self.layers]
        else:
            if len(echo_rhos) < self.layers:
                last = echo_rhos[-1] if echo_rhos else 0.8
                self.echo_rhos = list(echo_rhos) + [last] * (self.layers - len(echo_rhos))
            else:
                self.echo_rhos = echo_rhos[: self.layers]

        # Seed count: up to 2 occupied→virtual spatial pairs if available
        occ_spatial = min(m, max(0, self.n_electrons // 2))
        virt_spatial = max(0, m - occ_spatial)
        self.k_ref = 0
        if self.use_seed and occ_spatial > 0 and virt_spatial > 0:
            self.k_ref = min(2, occ_spatial, virt_spatial)

        # Group definitions: 0=σσ (even-even), 1=ππ (odd-odd), 2=σπ (even-odd)
        self._groups = ("ss", "pp", "sp")
        self._G = len(self._groups)
        self._D = self.max_distance

        # Parameter layout (flat vector):
        #  [ seed_theta[0..k_ref-1], seed_phi[0..k_ref-1],
        #    ug1_sigma, ug1_pi, ug1_cross,
        #    theta[g=0..G-1, d=1..D]  (G*D entries),
        #    xi[g=0..G-1, d=1..D]     (G*D entries)  -> w = 0.5*(tanh(xi)+1)
        #    alpha_l1,                (1)
        #    lambda_d[d=1..D] ]       (D)
        self._idx_seed_theta = 0
        self._idx_seed_phi = self._idx_seed_theta + self.k_ref
        self._idx_ug1_sigma = self._idx_seed_phi + self.k_ref
        self._idx_ug1_pi = self._idx_ug1_sigma + 1
        self._idx_ug1_cross = self._idx_ug1_pi + 1
        self._idx_theta_start = self._idx_ug1_cross + 1
        self._idx_xi_start = self._idx_theta_start + (self._G * self._D)
        self._idx_alpha_l1 = self._idx_xi_start + (self._G * self._D)
        self._idx_lambda_start = self._idx_alpha_l1 + 1
        self.n_params = self._idx_lambda_start + self._D

    # --------------------- helpers ---------------------
    def _sp_wire(self, P: int, spin: int) -> int:
        if self.interleaved_spin:
            return 2 * P + spin
        base = 0 if spin == 0 else self.n_spatial_orbitals
        return base + P

    @staticmethod
    def _apply_xxyy(theta: float, wires: Tuple[int, int]) -> None:
        qml.IsingXX(theta, wires=wires)
        qml.IsingYY(theta, wires=wires)

    @staticmethod
    def _apply_heisenberg(alpha: float, wires: Tuple[int, int]) -> None:
        beta = 0.5 * alpha  # gives e^{-i alpha/4 (XX+YY+ZZ)}
        qml.IsingXX(beta, wires=wires)
        qml.IsingYY(beta, wires=wires)
        qml.IsingZZ(beta, wires=wires)

    def _layer_scales(self) -> Tuple[List[float], List[float]]:
        s_theta: List[float] = []
        s_lambda: List[float] = []
        for l in range(self.layers):
            s_theta.append(self.theta_scale_base * (self.theta_scale_decay ** l))
            s_lambda.append(self.lambda_scale_base * (self.lambda_scale_decay ** l))
        return s_theta, s_lambda

    def _pairs_by_group_and_distance(self, g: int, d: int) -> List[Tuple[int, int]]:
        m = self.n_spatial_orbitals
        pairs: List[Tuple[int, int]] = []
        for P in range(0, m - d):
            Q = P + d
            if g == 0:  # σσ: even-even
                if (P % 2 == 0) and (Q % 2 == 0):
                    pairs.append((P, Q))
            elif g == 1:  # ππ: odd-odd
                if (P % 2 == 1) and (Q % 2 == 1):
                    pairs.append((P, Q))
            else:  # σπ: mixed parity
                if (P % 2) != (Q % 2):
                    pairs.append((P, Q))
        return pairs

    # --------------------- circuit ---------------------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Build the ansatz circuit.

        params indexing:
          [0..k_ref-1]           -> seed UG angles θ_seed
          [k_ref..2*k_ref-1]     -> seed intra-orbital ZZ angles φ_seed
          next 3                 -> ug1_sigma, ug1_pi, ug1_cross
          next G*D               -> theta[g,d]
          next G*D               -> xi[g,d] (mixing; w = 0.5*(tanh(xi)+1))
          next 1                 -> alpha_l1 (density Jastrow L1)
          next D                 -> lambda_d[d]
        """
        m = self.n_spatial_orbitals
        if m <= 0:
            return

        # Prepare HF reference |Φ_HF> under JW (fill first n_electrons spin orbitals)
        ne = min(self.n_electrons, self.n_qubits)
        for w in range(ne):
            qml.X(wires=w)

        # Seed UG and intra-orbital ZZ on up to k_ref HOMO→LUMO spatial pairs
        occ = max(0, self.n_electrons // 2)
        if self.k_ref > 0 and occ > 0 and occ < m:
            for k in range(self.k_ref):
                i_sp = max(0, occ - 1 - k)
                a_sp = min(m - 1, occ + k)
                theta_seed = params[self._idx_seed_theta + k]
                for spin in (0, 1):
                    wi = self._sp_wire(i_sp, spin)
                    wa = self._sp_wire(a_sp, spin)
                    self._apply_xxyy(theta_seed, (wi, wa))
                phi_seed = params[self._idx_seed_phi + k]
                qml.IsingZZ(phi_seed, wires=(self._sp_wire(i_sp, 0), self._sp_wire(i_sp, 1)))
                qml.IsingZZ(phi_seed, wires=(self._sp_wire(a_sp, 0), self._sp_wire(a_sp, 1)))

        # σ/π sectorized UG1 and cross-bridges (nearest neighbours in each set)
        if m >= 2:
            ug1_sigma = params[self._idx_ug1_sigma]
            ug1_pi = params[self._idx_ug1_pi]
            ug1_cross = params[self._idx_ug1_cross]
            # σ sector: even indices
            even_idxs = [p for p in range(m) if p % 2 == 0]
            for spin in (0, 1):
                for idx in range(len(even_idxs) - 1):
                    P = even_idxs[idx]
                    Q = even_idxs[idx + 1]
                    self._apply_xxyy(ug1_sigma, (self._sp_wire(P, spin), self._sp_wire(Q, spin)))
            # π sector: odd indices
            odd_idxs = [p for p in range(m) if p % 2 == 1]
            for spin in (0, 1):
                for idx in range(len(odd_idxs) - 1):
                    P = odd_idxs[idx]
                    Q = odd_idxs[idx + 1]
                    self._apply_xxyy(ug1_pi, (self._sp_wire(P, spin), self._sp_wire(Q, spin)))
            # Cross bridges: adjacent even-odd (P, P+1) with P even
            for spin in (0, 1):
                for P in range(0, m - 1, 2):
                    Q = P + 1
                    self._apply_xxyy(ug1_cross, (self._sp_wire(P, spin), self._sp_wire(Q, spin)))

        # Initial density Jastrow (L1) up to l1_jastrow_distance
        if self.l1_jastrow_distance > 0:
            alpha_l1 = params[self._idx_alpha_l1]
            for d in range(1, self.l1_jastrow_distance + 1):
                for P in range(0, m - d):
                    Q = P + d
                    qml.IsingZZ(alpha_l1, wires=(self._sp_wire(P, 0), self._sp_wire(Q, 0)))
                    qml.IsingZZ(alpha_l1, wires=(self._sp_wire(P, 1), self._sp_wire(Q, 1)))

        # Pre-extract TiledUG base params
        # theta and xi are ordered by g-major then d (d=1..D) compacted in 0-based arrays
        thetas: List = []
        xis: List = []
        for g in range(self._G):
            for d in range(1, self._D + 1):
                idx = g * self._D + (d - 1)
                thetas.append(params[self._idx_theta_start + idx])
                xis.append(params[self._idx_xi_start + idx])
        lambdas: List = [params[self._idx_lambda_start + (d - 1)] for d in range(1, self._D + 1)]

        # Macro layers with ABρ echo and continuous mixing
        s_theta_layers, s_lambda_layers = self._layer_scales()
        for Lidx in range(self.layers):
            s_th = s_theta_layers[Lidx]
            s_lm = s_lambda_layers[Lidx]
            rho = float(self.echo_rhos[Lidx]) if Lidx < len(self.echo_rhos) else 0.8

            # Forward A: mixed UG (cheap/exact) via short Trotter
            for g in range(self._G):
                for d in range(1, self._D + 1):
                    base_theta = thetas[g * self._D + (d - 1)]
                    xi = xis[g * self._D + (d - 1)]
                    w = 0.5 * (qml.math.tanh(xi) + 1.0)  # in [0,1]
                    angle_seg = (s_th * base_theta) / float(self.n_trotter)

                    pairs = self._pairs_by_group_and_distance(g, d)
                    if not pairs:
                        continue
                    for _ in range(self.n_trotter):
                        # cheap part (1-w): XX+YY on spin-aligned
                        ang_c = (1.0 - w) * angle_seg
                        for (P, Q) in pairs:
                            for spin in (0, 1):
                                self._apply_xxyy(ang_c, (self._sp_wire(P, spin), self._sp_wire(Q, spin)))
                        # exact part (w): Heisenberg S·S on spin-aligned
                        ang_e = w * angle_seg
                        for (P, Q) in pairs:
                            self._apply_heisenberg(ang_e, (self._sp_wire(P, 0), self._sp_wire(Q, 0)))
                            self._apply_heisenberg(ang_e, (self._sp_wire(P, 1), self._sp_wire(Q, 1)))

            # B: density Jastrow per distance (ZZ on aligned spins)
            for d in range(1, self._D + 1):
                lam = s_lm * lambdas[d - 1]
                for P in range(0, m - d):
                    Q = P + d
                    qml.IsingZZ(lam, wires=(self._sp_wire(P, 0), self._sp_wire(Q, 0)))
                    qml.IsingZZ(lam, wires=(self._sp_wire(P, 1), self._sp_wire(Q, 1)))

            # ρ-echo: partial inverse on UG part (cheap and exact components)
            if rho != 0.0:
                for g in range(self._G):
                    for d in range(1, self._D + 1):
                        base_theta = thetas[g * self._D + (d - 1)]
                        xi = xis[g * self._D + (d - 1)]
                        w = 0.5 * (qml.math.tanh(xi) + 1.0)
                        angle_seg = (-rho * s_th * base_theta) / float(self.n_trotter)

                        pairs = self._pairs_by_group_and_distance(g, d)
                        if not pairs:
                            continue
                        for _ in range(self.n_trotter):
                            ang_c = (1.0 - w) * angle_seg
                            for (P, Q) in pairs:
                                for spin in (0, 1):
                                    self._apply_xxyy(ang_c, (self._sp_wire(P, spin), self._sp_wire(Q, spin)))
                            ang_e = w * angle_seg
                            for (P, Q) in pairs:
                                self._apply_heisenberg(ang_e, (self._sp_wire(P, 0), self._sp_wire(Q, 0)))
                                self._apply_heisenberg(ang_e, (self._sp_wire(P, 1), self._sp_wire(Q, 1)))
