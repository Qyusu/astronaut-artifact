from typing import cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math


class S2ConstrainedSigmaPiUGJProjectedRho(BaseVQEAnsatz):
    """S2‑Constrained S2-σπ-UG-J with Projected‑ρ and compressed UG/Jastrow.

    Structure (independent of qubit count):
      - Hartree–Fock reference preparation from electron count.
      - Optional seeded singlet geminal(s) HOMO↔LUMO with on-site ZZ biases.
      - Compressed UG via blocked all-to-all tiles, repeated sweeps (spin-tied on α/β).
      - Compressed Jastrow: distance-binned (default) or low-rank (rank-J) same-spin ZZ.
      - Sectorized AB layers (cycles): σσ per-distance, ππ per-distance, σπ mixed, each with XY echoes using learnable ρ_A and ρ_B (to be projected in classical loop).

    Notes:
      - This class only defines the circuit. ρ projection/Lagrangian control is performed externally in the training loop.
      - Parameters are consumed in the exact order used below and counted in __init__ as n_params.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        *,
        # Seed
        enable_seed: bool = True,
        seed_pairs: int = 1,
        # UG compression
        ug_tile_size: int = 4,
        ug_sweeps: int = 3,
        # Jastrow compression
        jastrow_mode: str = "distance",  # "distance" or "lowrank"
        jastrow_layers: int = 1,
        jastrow_max_range: int | None = None,
        jastrow_rank: int | None = None,  # used if jastrow_mode == "lowrank"
        jastrow_gamma_base: float = 0.6,  # shape of u_k vectors if lowrank
        # AB sectorization
        ab_cycles: int = 1,  # number of (A,B) cycles
        ab_max_range: int | None = None,
        # Bridges disabled by default for simplicity/portability
        spin_ordering: str = "interleaved",
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # System sizes
        self.n_qubits = self.hamiltonian.get_n_qubits()
        self.n_spin_orb = int(self.hamiltonian.get_spin_orbitals())
        self.n_elec = int(self.hamiltonian.get_electrons())

        # Use the number of available device wires to cap spatial orbitals to avoid invalid wire indices
        dev_wires = None
        try:
            dev_wires = getattr(self.device, "num_wires", None)
            if dev_wires is None and hasattr(self.device, "wires"):
                dev_wires = len(self.device.wires)  # type: ignore[arg-type]
        except Exception:
            dev_wires = None
        available_qubits = int(min(self.n_qubits, dev_wires)) if dev_wires is not None else int(self.n_qubits)
        self.n_spatial = max(1, min(int(self.n_spin_orb), available_qubits) // 2)

        # Hyperparameters
        self.enable_seed = bool(enable_seed)
        self.req_seed_pairs = max(0, int(seed_pairs))

        self.ug_tile_size = max(2, int(ug_tile_size))
        self.ug_sweeps = max(0, int(ug_sweeps))

        self.jastrow_mode = jastrow_mode
        self.jastrow_layers = max(0, int(jastrow_layers))
        self.jastrow_gamma_base = float(jastrow_gamma_base)

        # ranges
        max_range_possible = max(1, self.n_spatial - 1)
        self.jastrow_max_range = (
            min(max_range_possible, int(jastrow_max_range))
            if jastrow_max_range is not None
            else min(2, max_range_possible)
        )
        self.ab_max_range = (
            min(max_range_possible, int(ab_max_range))
            if ab_max_range is not None
            else min(2, max_range_possible)
        )

        self.ab_cycles = max(0, int(ab_cycles))
        self.spin_ordering = spin_ordering

        # Derived structures
        self._init_sector_sets()
        self._init_seed_availability()
        self._init_distance_lists()
        self._init_blocking_scheme()
        self._init_lowrank_jastrow(jastrow_rank)

        # Count parameters
        self.n_params = self._count_parameters()

    # ---------- index helpers ----------
    def _alpha(self, p: int) -> int:
        return 2 * p

    def _beta(self, p: int) -> int:
        return 2 * p + 1

    def _pairs_distance(self, d: int) -> list[tuple[int, int]]:
        m = self.n_spatial
        if d <= 0 or d >= m:
            return []
        return [(p, p + d) for p in range(m - d)]

    def _init_sector_sets(self) -> None:
        m = self.n_spatial
        self.sigma_set = {p for p in range(m) if p % 2 == 0}
        self.pi_set = {p for p in range(m) if p % 2 == 1}

    def _sigma_sigma_pairs(self, d: int) -> list[tuple[int, int]]:
        return [(p, q) for (p, q) in self._pairs_distance(d) if p in self.sigma_set and q in self.sigma_set]

    def _pi_pi_pairs(self, d: int) -> list[tuple[int, int]]:
        return [(p, q) for (p, q) in self._pairs_distance(d) if p in self.pi_set and q in self.pi_set]

    def _sigma_pi_pairs_upto(self, max_d: int) -> list[tuple[int, int]]:
        pairs: list[tuple[int, int]] = []
        for d in range(1, min(max_d, self.n_spatial - 1) + 1):
            for p, q in self._pairs_distance(d):
                if (p in self.sigma_set and q in self.pi_set) or (p in self.pi_set and q in self.sigma_set):
                    pairs.append((p, q))
        return pairs

    def _init_seed_availability(self) -> None:
        occ_spatial = max(0, min(self.n_spatial, self.n_elec // 2))
        virt_spatial = max(0, self.n_spatial - occ_spatial)
        self.max_seed_pairs = min(self.req_seed_pairs, max(0, min(occ_spatial, virt_spatial)))

    def _init_distance_lists(self) -> None:
        self.jastrow_dists = [d for d in range(1, self.jastrow_max_range + 1) if self._pairs_distance(d)]
        self.ab_dists = [d for d in range(1, self.ab_max_range + 1) if self._pairs_distance(d)]
        self.has_sigma_pi = len(self._sigma_pi_pairs_upto(self.ab_max_range)) > 0

    def _init_blocking_scheme(self) -> None:
        # Deterministic offset tiling between sweeps
        m = self.n_spatial
        t = min(self.ug_tile_size, m)
        self.blocking: list[list[tuple[int, int]]] = []  # per sweep: list of (block_start, block_end)
        if self.ug_sweeps <= 0 or t < 2:
            return
        for s in range(self.ug_sweeps):
            start = 0 if (s % 2 == 0) else (t // 2)
            starts = list(range(start, m, t))
            blocks: list[tuple[int, int]] = []
            for st in starts:
                en = min(m, st + t)
                if en - st >= 2:
                    blocks.append((st, en))
            self.blocking.append(blocks)

    def _init_lowrank_jastrow(self, jrank: int | None) -> None:
        # Build u_k vectors (length n_spatial) for low-rank Jastrow if selected
        self.jastrow_rank = 0
        self.jastrow_u_vectors: list[list[float]] = []
        if self.jastrow_mode != "lowrank" or self.jastrow_layers == 0:
            return
        m = self.n_spatial
        # default rank: m//4 (>=1)
        rank = jrank if jrank is not None else max(1, m // 4)
        self.jastrow_rank = max(1, int(rank))
        # centers around HOMO region with varying gamma
        occ_spatial = max(0, min(m, self.n_elec // 2))
        center = occ_spatial - 1 if occ_spatial > 0 else 0
        for k in range(self.jastrow_rank):
            gamma = self.jastrow_gamma_base * (1.0 + 0.5 * k)
            vec = [0.0] * m
            for p in range(m):
                val = math.exp(-gamma * abs(p - center))
                vec[p] = float(val)
            # normalize max to 1 for stability
            vmax = max(1e-12, max(vec))
            vec = [v / vmax for v in vec]
            self.jastrow_u_vectors.append(vec)

    # ---------- parameter counting ----------
    def _count_parameters(self) -> int:
        m = self.n_spatial
        n = 0
        # Seeds
        if self.enable_seed and self.max_seed_pairs > 0 and m >= 2:
            n += 2 * self.max_seed_pairs
        # UG blocked all-to-all inside each tile per sweep
        if self.ug_sweeps > 0 and m >= 2 and len(self.blocking) > 0:
            for blocks in self.blocking:
                for (st, en) in blocks:
                    b = en - st
                    n += b * (b - 1) // 2
        # Jastrow
        if self.jastrow_layers > 0:
            if self.jastrow_mode == "distance":
                n += self.jastrow_layers * len(self.jastrow_dists)
            elif self.jastrow_mode == "lowrank":
                n += self.jastrow_layers * max(0, self.jastrow_rank)
        # ρ_A and ρ_B (global scalars)
        if self.ab_cycles > 0:
            n += 2
        # AB sectorized layers (A and B per cycle)
        for _ in range(self.ab_cycles):
            # A
            for d in self.ab_dists:
                if len(self._sigma_sigma_pairs(d)) > 0:
                    n += 1
            for d in self.ab_dists:
                if len(self._pi_pi_pairs(d)) > 0:
                    n += 1
            if self.has_sigma_pi:
                n += 1
            # B
            for d in self.ab_dists:
                if len(self._sigma_sigma_pairs(d)) > 0:
                    n += 1
            for d in self.ab_dists:
                if len(self._pi_pi_pairs(d)) > 0:
                    n += 1
            if self.has_sigma_pi:
                n += 1
        return n

    # ---------- gate helpers ----------
    def _apply_xy_spintied(self, angle: float, pairs_spatial: list[tuple[int, int]]) -> None:
        # IsingXY: U = exp(i * phi/4 (XX+YY)). Our target exp(-i * angle/4 (XX+YY)) ⇒ phi = -angle
        phi = -angle
        for p, q in pairs_spatial:
            qml.IsingXY(phi=phi, wires=[self._alpha(p), self._alpha(q)])
            qml.IsingXY(phi=phi, wires=[self._beta(p), self._beta(q)])

    def _apply_xy_spintied_echo(self, angle: float, pairs_spatial: list[tuple[int, int]], rho: float) -> None:
        phi = rho * angle
        for p, q in pairs_spatial:
            qml.IsingXY(phi=phi, wires=[self._alpha(p), self._alpha(q)])
            qml.IsingXY(phi=phi, wires=[self._beta(p), self._beta(q)])

    def _apply_zz_spintied(self, lam: float, pairs_spatial: list[tuple[int, int]]) -> None:
        for p, q in pairs_spatial:
            qml.IsingZZ(phi=lam, wires=[self._alpha(p), self._alpha(q)])
            qml.IsingZZ(phi=lam, wires=[self._beta(p), self._beta(q)])

    def _apply_seed_block(self, theta: float, phi_on_site: float, i_sp: int, a_sp: int) -> None:
        self._apply_xy_spintied(theta, [(i_sp, a_sp)])
        qml.IsingZZ(phi=phi_on_site, wires=[self._alpha(i_sp), self._beta(i_sp)])
        qml.IsingZZ(phi=phi_on_site, wires=[self._alpha(a_sp), self._beta(a_sp)])

    # ---------- circuit ----------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Build the S2‑Constrained, compressed UG/Jastrow, ABρ echoed circuit.

        Args:
            params (qml.numpy.ndarray): flat parameter vector with shape (n_params,).
        """
        idx = 0

        # Hartree–Fock reference state
        for w in range(min(self.n_elec, self.n_qubits)):
            qml.X(wires=w)

        m = self.n_spatial

        # Seeds: HOMO↔LUMO and neighbors
        if self.enable_seed and self.max_seed_pairs > 0 and m >= 2:
            occ_spatial = max(0, min(m, self.n_elec // 2))
            for k in range(self.max_seed_pairs):
                i_sp = max(0, occ_spatial - 1 - k)
                a_sp = min(m - 1, occ_spatial + k)
                if i_sp < a_sp:
                    theta = params[idx]; idx += 1
                    phi_on = params[idx]; idx += 1
                    self._apply_seed_block(theta=theta, phi_on_site=phi_on, i_sp=i_sp, a_sp=a_sp)

        # Compressed UG: blocked all-to-all tiles per sweep (spin-tied)
        if self.ug_sweeps > 0 and m >= 2 and len(self.blocking) > 0:
            for blocks in self.blocking:
                for (st, en) in blocks:
                    # all unordered pairs inside [st, en)
                    for p in range(st, en):
                        for q in range(p + 1, en):
                            angle = params[idx]; idx += 1
                            self._apply_xy_spintied(angle, [(p, q)])

        # Compressed Jastrow
        if self.jastrow_layers > 0:
            if self.jastrow_mode == "distance":
                for _ in range(self.jastrow_layers):
                    for d in self.jastrow_dists:
                        lam = params[idx]; idx += 1
                        self._apply_zz_spintied(lam, self._pairs_distance(d))
            elif self.jastrow_mode == "lowrank" and self.jastrow_rank > 0:
                # Use pairs within jastrow_max_range to keep circuits local
                limited_pairs: list[tuple[int, int]] = []
                for d in range(1, self.jastrow_max_range + 1):
                    limited_pairs.extend(self._pairs_distance(d))
                for _ in range(self.jastrow_layers):
                    for r in range(self.jastrow_rank):
                        s_k = params[idx]; idx += 1
                        u = self.jastrow_u_vectors[r]
                        # implement two-body contribution ~ s_k * u_p * u_q
                        for (p, q) in limited_pairs:
                            eff = s_k * (u[p] * u[q])
                            if abs(eff) > 0.0:
                                self._apply_zz_spintied(eff, [(p, q)])

        # Global ρ parameters for AB echoes (projected externally)
        if self.ab_cycles > 0:
            rho_A = params[idx]; idx += 1
            rho_B = params[idx]; idx += 1
        else:
            rho_A = 1.0
            rho_B = 1.0

        # AB cycles: each contains A then B with XY echoes
        for _cyc in range(self.ab_cycles):
            # ----- A layer -----
            # store angles to echo
            theta_sigma_A: list[tuple[float, int]] = []  # (angle, d)
            theta_pi_A: list[tuple[float, int]] = []
            # σσ per-distance
            for d in self.ab_dists:
                pairs = self._sigma_sigma_pairs(d)
                if len(pairs) == 0:
                    continue
                ang = params[idx]; idx += 1
                self._apply_xy_spintied(ang, pairs)
                theta_sigma_A.append((ang, d))
            # ππ per-distance
            for d in self.ab_dists:
                pairs = self._pi_pi_pairs(d)
                if len(pairs) == 0:
                    continue
                ang = params[idx]; idx += 1
                self._apply_xy_spintied(ang, pairs)
                theta_pi_A.append((ang, d))
            # σπ mixed
            if self.has_sigma_pi:
                ang_sp = params[idx]; idx += 1
                pairs_sp = self._sigma_pi_pairs_upto(self.ab_max_range)
                self._apply_xy_spintied(ang_sp, pairs_sp)
            else:
                ang_sp = 0.0
                pairs_sp = []
            # Echo with rho_A
            for ang, d in theta_sigma_A:
                self._apply_xy_spintied_echo(ang, self._sigma_sigma_pairs(d), rho=rho_A)
            for ang, d in theta_pi_A:
                self._apply_xy_spintied_echo(ang, self._pi_pi_pairs(d), rho=rho_A)
            if self.has_sigma_pi and len(pairs_sp) > 0:
                self._apply_xy_spintied_echo(ang_sp, pairs_sp, rho=rho_A)

            # ----- B layer -----
            theta_sigma_B: list[tuple[float, int]] = []
            theta_pi_B: list[tuple[float, int]] = []
            for d in self.ab_dists:
                pairs = self._sigma_sigma_pairs(d)
                if len(pairs) == 0:
                    continue
                ang = params[idx]; idx += 1
                self._apply_xy_spintied(ang, pairs)
                theta_sigma_B.append((ang, d))
            for d in self.ab_dists:
                pairs = self._pi_pi_pairs(d)
                if len(pairs) == 0:
                    continue
                ang = params[idx]; idx += 1
                self._apply_xy_spintied(ang, pairs)
                theta_pi_B.append((ang, d))
            if self.has_sigma_pi:
                ang_sp_B = params[idx]; idx += 1
                pairs_sp_B = self._sigma_pi_pairs_upto(self.ab_max_range)
                self._apply_xy_spintied(ang_sp_B, pairs_sp_B)
            else:
                ang_sp_B = 0.0
                pairs_sp_B = []
            # Echo with rho_B
            for ang, d in theta_sigma_B:
                self._apply_xy_spintied_echo(ang, self._sigma_sigma_pairs(d), rho=rho_B)
            for ang, d in theta_pi_B:
                self._apply_xy_spintied_echo(ang, self._pi_pi_pairs(d), rho=rho_B)
            if self.has_sigma_pi and len(pairs_sp_B) > 0:
                self._apply_xy_spintied_echo(ang_sp_B, pairs_sp_B, rho=rho_B)

        return
