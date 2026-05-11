from typing import cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import warnings

# Suppress external NumPy deprecation warnings unrelated to this ansatz logic
warnings.filterwarnings(
    "ignore",
    message="__array_wrap__ must accept context and return_scalar arguments",
    category=DeprecationWarning,
)


class S2SigmaPiUGJLongRangeBoosterABrho(BaseVQEAnsatz):
    """S2-σπ-UG-J + Long-Range Booster with sectorized ABρ.

    Design summary (hardware-agnostic):
      - HF reference preparation.
      - Seeded singlet geminal (Givens on HOMO↔LUMO) + on-site ZZ bias.
      - Spin-tied UG mesh (IsingXY) on spatial nearest neighbors for α and β.
      - Distance-bucket Jastrow ZZ (same-spin pairs) with configurable range/layers.
      - Long-Range Booster: XY forward + ZZ + XY echo scaled by ρ_boost for d∈{2,3} and d≥4 buckets.
      - Sectorized ABρ layers (l≥2): tied XY angles per sector group (σσ, ππ per distance; σπ group) with backward echo ρ_layer.
      - Sparse spin-tied bridges between a correlated cluster and the rest (XY + ZZ), per layer and bridge type.

    Defaults target robust accuracy for typical small/medium CAS with manageable parameter count.

    Hyperparameters:
      - layers (int): number of ABρ macro layers (L). layer 1 is pre-AB (seed+UG+J+LR booster), layers 2..L use ABρ.
      - ug_depth (int): number of UG (Clements-style) entangling passes (spin-tied).
      - jastrow_layers (int): number of Jastrow ZZ passes (tied by distance).
      - jastrow_max_range (int|None): max spatial distance for Jastrow; None => auto=min(2, m-1).
      - ab_max_range (int|None): max spatial distance for σσ/ππ ABρ couplings; None => auto=min(2, m-1).
      - enable_seed (bool): include HOMO-LUMO singlet geminal + on-site ZZ.
      - seed_pairs (int): number of HOMO→LUMO-like seed pairs (capped by availability).
      - enable_long_range_booster (bool): include LR booster buckets.
      - rho_boost (float): echo scale for LR booster (0<rho<=1).
      - rho_layer (float): echo scale for ABρ layers (l≥2).
      - cluster_size (int|None): size of central correlated cluster for bridges; None => auto=min(4, m).
      - bridge_layers (int|None): how many layers apply bridges; None => all layers (L).
      - spin_ordering (str): 'interleaved' means (α_p, β_p, α_{p+1}, β_{p+1}, ...). Currently only 'interleaved'.

    Note:
      - params is a flat vector with n_params entries; indexing order exactly matches the application order in circuit().
      - All gates are S^2-friendly primitives (IsingXY/IsingZZ and spin-tied applications).
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        *,
        layers: int = 2,
        ug_depth: int = 2,
        jastrow_layers: int = 1,
        jastrow_max_range: int | None = None,
        ab_max_range: int | None = None,
        enable_seed: bool = True,
        seed_pairs: int = 1,
        enable_long_range_booster: bool = True,
        rho_boost: float = 0.5,
        rho_layer: float = 0.7,
        cluster_size: int | None = None,
        bridge_layers: int | None = None,
        spin_ordering: str = "interleaved",
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # Resolve number of wires from the executing device when available; fall back to Hamiltonian
        dev_nq = None
        try:
            if hasattr(device, "get_n_qubits"):
                dev_nq = int(device.get_n_qubits())
        except Exception:
            dev_nq = None
        if dev_nq is None:
            try:
                pl_dev = getattr(device, "qml_device", None) or getattr(device, "device", None) or getattr(device, "_device", None)
                if pl_dev is not None and hasattr(pl_dev, "num_wires"):
                    dev_nq = int(pl_dev.num_wires)
            except Exception:
                dev_nq = None
        if dev_nq is None and hasattr(device, "num_wires"):
            try:
                dev_nq = int(getattr(device, "num_wires"))
            except Exception:
                dev_nq = None
        if dev_nq is None:
            dev_nq = int(self.hamiltonian.get_n_qubits())
        self.n_qubits = dev_nq

        # System sizes (via allowed API only)
        self.n_spin_orb = int(self.hamiltonian.get_spin_orbitals())
        self.n_elec = int(self.hamiltonian.get_electrons())
        # Use the actual device wire count to determine spatial orbitals to avoid wire mismatches
        self.n_spatial = max(1, self.n_qubits // 2)

        # Hyperparameters
        self.layers = max(1, int(layers))
        self.ug_depth = max(0, int(ug_depth))
        self.jastrow_layers = max(0, int(jastrow_layers))
        self.jastrow_max_range = (
            min(max(1, self.n_spatial - 1), int(jastrow_max_range))
            if jastrow_max_range is not None
            else min(2, max(1, self.n_spatial - 1))
        )
        self.ab_max_range = (
            min(max(1, self.n_spatial - 1), int(ab_max_range))
            if ab_max_range is not None
            else min(2, max(1, self.n_spatial - 1))
        )
        self.enable_seed = bool(enable_seed)
        self.req_seed_pairs = max(0, int(seed_pairs))
        self.enable_long_range_booster = bool(enable_long_range_booster)
        self.rho_boost = float(rho_boost)
        self.rho_layer = float(rho_layer)
        self.spin_ordering = spin_ordering

        # Cluster and bridges
        default_cluster = min(4, self.n_spatial)
        self.cluster_size = max(2, int(cluster_size)) if cluster_size is not None else default_cluster
        self.cluster_size = min(self.cluster_size, self.n_spatial)
        self.bridge_layers = int(bridge_layers) if bridge_layers is not None else self.layers
        self.bridge_layers = max(0, min(self.bridge_layers, self.layers))

        # Precompute index structures
        self._init_index_structures()

        # Count parameters (must match circuit consumption)
        self.n_params = self._count_parameters()

    # ---------- helpers (indexing and pairs) ----------
    def _alpha(self, p: int) -> int:
        # interleaved mapping: (α_p, β_p)
        return 2 * p

    def _beta(self, p: int) -> int:
        return 2 * p + 1

    def _pairs_distance(self, d: int) -> list[tuple[int, int]]:
        # spatial pairs with |p-q|=d
        m = self.n_spatial
        if d <= 0 or d >= m:
            return []
        return [(p, p + d) for p in range(m - d)]

    def _sigma_set(self) -> set[int]:
        # sectorization by parity: even->sigma, odd->pi
        return {p for p in range(self.n_spatial) if p % 2 == 0}

    def _pi_set(self) -> set[int]:
        return {p for p in range(self.n_spatial) if p % 2 == 1}

    def _sigma_sigma_pairs(self, d: int) -> list[tuple[int, int]]:
        S = self._sigma_set()
        return [(p, q) for (p, q) in self._pairs_distance(d) if p in S and q in S]

    def _pi_pi_pairs(self, d: int) -> list[tuple[int, int]]:
        P = self._pi_set()
        return [(p, q) for (p, q) in self._pairs_distance(d) if p in P and q in P]

    def _sigma_pi_pairs_upto(self, max_d: int) -> list[tuple[int, int]]:
        S = self._sigma_set()
        P = self._pi_set()
        pairs: list[tuple[int, int]] = []
        for d in range(1, min(max_d, self.n_spatial - 1) + 1):
            for p, q in self._pairs_distance(d):
                if (p in S and q in P) or (p in P and q in S):
                    pairs.append((p, q))
        return pairs

    def _cluster_indices(self) -> list[int]:
        # choose cluster around HOMO region
        occ_spatial = max(0, min(self.n_spatial, self.n_elec // 2))
        center = occ_spatial - 1 if occ_spatial > 0 else 0
        half = self.cluster_size // 2
        start = max(0, center - half)
        end = min(self.n_spatial, start + self.cluster_size)
        start = max(0, end - self.cluster_size)
        return list(range(start, end))

    def _bridge_edges(self) -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:
        # b=1: nearest outside neighbors; b=2: second neighbors outside
        C = set(self._cluster_indices())
        m = self.n_spatial
        E1: set[tuple[int, int]] = set()
        E2: set[tuple[int, int]] = set()
        for p in C:
            for delta, store in [(1, E1), (2, E2)]:
                for sgn in (-1, 1):
                    q = p + sgn * delta
                    if 0 <= q < m and q not in C:
                        edge = (min(p, q), max(p, q))
                        store.add(edge)
        return (sorted(E1), sorted(E2))

    def _has_any_pairs(self, pairs: list[tuple[int, int]]) -> bool:
        return len(pairs) > 0

    def _init_index_structures(self) -> None:
        # distances lists
        self.jastrow_dists: list[int] = [
            d for d in range(1, self.jastrow_max_range + 1) if self._pairs_distance(d)
        ]
        self.ab_dists: list[int] = [
            d for d in range(1, self.ab_max_range + 1) if self._pairs_distance(d)
        ]

        # Long-range booster groups
        pairs_2 = self._pairs_distance(2)
        pairs_3 = self._pairs_distance(3)
        self.lr_pairs_23: list[tuple[int, int]] = sorted(list({*pairs_2, *pairs_3}))
        self.lr_pairs_ge4: list[tuple[int, int]] = []
        for d in range(4, max(4, self.n_spatial)):
            self.lr_pairs_ge4.extend(self._pairs_distance(d))
        # ensure unique
        self.lr_pairs_ge4 = sorted(list(set(self.lr_pairs_ge4)))

        # Bridges
        self.bridge_E1, self.bridge_E2 = self._bridge_edges()

        # Seed availability
        occ_spatial = max(0, min(self.n_spatial, self.n_elec // 2))
        virt_spatial = max(0, self.n_spatial - occ_spatial)
        self.max_seed_pairs = min(self.req_seed_pairs, max(0, min(occ_spatial, virt_spatial)))

    def _count_parameters(self) -> int:
        m = self.n_spatial
        n = 0

        # Seeds: 2 params per seed (XY angle, on-site ZZ)
        if self.enable_seed and self.max_seed_pairs > 0 and m >= 2:
            n += 2 * self.max_seed_pairs

        # UG mesh: one angle per nearest-neighbor pair per UG depth (spin-tied)
        # Clements: floor(m/2) pairs per pass
        n += self.ug_depth * (m // 2)

        # Jastrow: one parameter per distance bucket per layer (spin-tied, shared across all pairs of that distance)
        n += self.jastrow_layers * len(self.jastrow_dists)

        # Long-range booster: for each active bucket, kappa and lambda_boost (2 params)
        if self.enable_long_range_booster:
            if self._has_any_pairs(self.lr_pairs_23):
                n += 2
            if self._has_any_pairs(self.lr_pairs_ge4):
                n += 2

        # ABρ layers (layers 2..L): per layer -> σσ per-d, ππ per-d, σπ single
        if self.layers >= 2:
            per_layer = 2 * len(self.ab_dists) + 1
            n += (self.layers - 1) * per_layer

        # Bridges: for each active bridge set b∈{1,2} per layer used -> 2 params (XY and ZZ)
        active_b = 0
        if self.bridge_layers > 0:
            if self._has_any_pairs(self.bridge_E1):
                active_b += 1
            if self._has_any_pairs(self.bridge_E2):
                active_b += 1
            n += self.bridge_layers * (2 * active_b)

        return n

    # ---------- gate application helpers ----------
    def _apply_xy_spintied(self, angle: float, pairs_spatial: list[tuple[int, int]]) -> None:
        # IsingXY implements exp(i * phi/4 * (XX+YY)); to get e^{-i/4 * angle * (XX+YY)}, use phi = -angle
        phi = -angle
        for p, q in pairs_spatial:
            a1, b1 = self._alpha(p), self._alpha(q)
            a2, b2 = self._beta(p), self._beta(q)
            qml.IsingXY(phi=phi, wires=[a1, b1])
            qml.IsingXY(phi=phi, wires=[a2, b2])

    def _apply_xy_spintied_back(self, angle: float, pairs_spatial: list[tuple[int, int]], rho: float) -> None:
        # echo: + i * rho*angle /4 * (XX+YY) => phi = +rho*angle
        phi = rho * angle
        for p, q in pairs_spatial:
            a1, b1 = self._alpha(p), self._alpha(q)
            a2, b2 = self._beta(p), self._beta(q)
            qml.IsingXY(phi=phi, wires=[a1, b1])
            qml.IsingXY(phi=phi, wires=[a2, b2])

    def _apply_zz_spintied(self, lam: float, pairs_spatial: list[tuple[int, int]]) -> None:
        # Same-spin ZZ e^{-i lam/2 ZZ} on αα and ββ
        for p, q in pairs_spatial:
            qml.IsingZZ(phi=lam, wires=[self._alpha(p), self._alpha(q)])
            qml.IsingZZ(phi=lam, wires=[self._beta(p), self._beta(q)])

    def _apply_seed_block(self, theta: float, phi_on_site: float, i_sp: int, a_sp: int) -> None:
        # Givens on (i<->a) both spins + on-site ZZ at i and a
        self._apply_xy_spintied(theta, [(i_sp, a_sp)])
        # on-site ZZ: Z_alpha Z_beta on each spatial orbital (IsingZZ with those two wires)
        qml.IsingZZ(phi=phi_on_site, wires=[self._alpha(i_sp), self._beta(i_sp)])
        qml.IsingZZ(phi=phi_on_site, wires=[self._alpha(a_sp), self._beta(a_sp)])

    # ---------- circuit ----------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the S2-σπ-UG-J + Long-Range Booster with sectorized ABρ ansatz.

        Args:
            params (qml.numpy.ndarray): flat parameter vector with shape (n_params,).
        """
        idx = 0

        # Hartree-Fock reference: fill first n_elec spin orbitals
        for w in range(min(self.n_elec, self.n_qubits)):
            qml.X(wires=w)

        m = self.n_spatial

        # Seeded singlet geminal(s)
        if self.enable_seed and self.max_seed_pairs > 0 and m >= 2:
            occ_spatial = max(0, min(m, self.n_elec // 2))
            # Seed k=1 at HOMO (i=occ-1) and LUMO (a=occ)
            for k in range(self.max_seed_pairs):
                i_sp = max(0, occ_spatial - 1 - k)
                a_sp = min(m - 1, occ_spatial + k)
                if i_sp < a_sp:
                    theta = params[idx]; idx += 1
                    phi_on = params[idx]; idx += 1
                    self._apply_seed_block(theta=theta, phi_on_site=phi_on, i_sp=i_sp, a_sp=a_sp)

        # UG spin-tied Clements mesh on nearest neighbors
        # layer parity alternates starting positions: even(0): (0,1),(2,3)...; odd(1): (1,2),(3,4)...
        for dlayer in range(self.ug_depth):
            start = dlayer % 2
            pairs = [(p, p + 1) for p in range(start, m - 1, 2)]
            for _ in pairs:
                angle = params[idx]; idx += 1
                self._apply_xy_spintied(angle, [(_[0], _[1])])

        # Jastrow ZZ passes (distance-tied)
        for _ in range(self.jastrow_layers):
            for d in self.jastrow_dists:
                lam = params[idx]; idx += 1
                self._apply_zz_spintied(lam, self._pairs_distance(d))

        # Long-Range Booster: XY -> ZZ -> XY_back with rho_boost
        if self.enable_long_range_booster:
            if self._has_any_pairs(self.lr_pairs_23):
                kappa = params[idx]; idx += 1
                lam_b = params[idx]; idx += 1
                self._apply_xy_spintied(kappa, self.lr_pairs_23)
                self._apply_zz_spintied(lam_b, self.lr_pairs_23)
                self._apply_xy_spintied_back(kappa, self.lr_pairs_23, rho=self.rho_boost)
            if self._has_any_pairs(self.lr_pairs_ge4):
                kappa = params[idx]; idx += 1
                lam_b = params[idx]; idx += 1
                self._apply_xy_spintied(kappa, self.lr_pairs_ge4)
                self._apply_zz_spintied(lam_b, self.lr_pairs_ge4)
                self._apply_xy_spintied_back(kappa, self.lr_pairs_ge4, rho=self.rho_boost)

        # ABρ sectorized layers (layers 2..L)
        if self.layers >= 2:
            for _layer in range(2, self.layers + 1):
                # σσ per-distance
                for d in self.ab_dists:
                    theta_sd = params[idx]; idx += 1
                    self._apply_xy_spintied(theta_sd, self._sigma_sigma_pairs(d))
                # ππ per-distance
                for d in self.ab_dists:
                    theta_pd = params[idx]; idx += 1
                    self._apply_xy_spintied(theta_pd, self._pi_pi_pairs(d))
                # σπ mixed (aggregate up to ab_max_range)
                theta_sp = params[idx]; idx += 1
                pairs_sp = self._sigma_pi_pairs_upto(self.ab_max_range)
                self._apply_xy_spintied(theta_sp, pairs_sp)
                # Echo back with rho_layer
                # (Angles are re-fetched below to mirror the forward order for correct echo.)
                # We must re-fetch last used angles to echo correctly.
                # Re-apply with stored angles: recompute sequences to mirror application order
                # σσ back
                off = idx - (1 + len(self.ab_dists) + len(self.ab_dists))
                # angles used in order: [σσ(d1..), ππ(d1..), σπ]
                # retrieve them from params for echo but do NOT modify params
                # σσ back
                k = off
                for d in self.ab_dists:
                    theta_sd_back = params[k]; k += 1
                    self._apply_xy_spintied_back(theta_sd_back, self._sigma_sigma_pairs(d), rho=self.rho_layer)
                # ππ back
                for d in self.ab_dists:
                    theta_pd_back = params[k]; k += 1
                    self._apply_xy_spintied_back(theta_pd_back, self._pi_pi_pairs(d), rho=self.rho_layer)
                # σπ back
                theta_sp_back = params[k]
                self._apply_xy_spintied_back(theta_sp_back, pairs_sp, rho=self.rho_layer)

        # Bridges (on first bridge_layers layers)
        if self.bridge_layers > 0:
            active_layers = min(self.bridge_layers, self.layers)
            for _layer in range(active_layers):
                if self._has_any_pairs(self.bridge_E1):
                    theta_b1 = params[idx]; idx += 1
                    lam_b1 = params[idx]; idx += 1
                    self._apply_xy_spintied(theta_b1, self.bridge_E1)
                    self._apply_zz_spintied(lam_b1, self.bridge_E1)
                if self._has_any_pairs(self.bridge_E2):
                    theta_b2 = params[idx]; idx += 1
                    lam_b2 = params[idx]; idx += 1
                    self._apply_xy_spintied(theta_b2, self.bridge_E2)
                    self._apply_zz_spintied(lam_b2, self.bridge_E2)

        # Safety: idx should match n_params
        # (intentionally no measurement here)
        return
