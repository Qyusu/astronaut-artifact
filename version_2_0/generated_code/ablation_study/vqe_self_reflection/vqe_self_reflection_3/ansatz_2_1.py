from typing import cast, List, Tuple

import math
import numpy as np
import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
from pennylane import numpy as pnp
import warnings

# Suppress NumPy 2.0 deprecation warnings originating from third-party libraries
warnings.filterwarnings(
    "ignore",
    message="__array_wrap__ must accept context and return_scalar arguments",
    category=DeprecationWarning,
)


class PAXYFiberIrrep(BaseVQEAnsatz):
    """PAXY-Fiber-Irrep: Pair-Boosted Screened XY+Jastrow with Symmetry Fiber and Selective Irrep Tying.

    This ansatz preserves particle number and Sz via spin-locked, spin-adapted Givens rotations
    and density-density Jastrow phases. It prepares an HF reference, applies a short Givens fiber,
    then stacks L layers consisting of a distance-binned Jastrow (ZZ), a shared pair-hopping block,
    and screened XY (orbital-rotation) layers. A final circulant XY booster by distance follows.

    Hyperparameters are automatically set from system size to keep O(N log N) parameters by default.

    Args:
        device (BaseDevice): quantum device wrapper
        hamiltonian (MolecularHamiltonian): molecular Hamiltonian (only get_* methods are used)
        L (int | None): number of main layers; default is auto (2 or 3 near half-filling)
        L_pair (int | None): effective pair-layer repetitions (parameters are shared across layers);
            default auto (1, or 2 near half-filling)
        delta_XY (int | None): per-orbital screening distance cap for XY edges; default auto
        delta_pair (int | None): per-orbital screening distance cap for pair edges; default auto
        delta_ZZ (int | None): distance cap for Jastrow ZZ bins; default auto
        D_max (int | None): max distance for circulant XY booster; default auto
        fiber_depth (int): number of spin-locked nearest-neighbor Givens fiber layers before the stack
        use_fiber (bool): whether to apply the fiber preconditioner
        use_circ (bool): whether to apply the final circulant XY booster
        tie_irrep_ZZ (bool): tie Jastrow parameters by distance bins (conservative tying)
        tie_irrep_XY (bool): if True, tie XY by distance bins (off by default)
        orbital_mapping (str): mapping hint (not used internally, kept for completeness)
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        L: int | None = None,
        L_pair: int | None = None,
        delta_XY: int | None = None,
        delta_pair: int | None = None,
        delta_ZZ: int | None = None,
        D_max: int | None = None,
        fiber_depth: int = 1,
        use_fiber: bool = True,
        use_circ: bool = True,
        tie_irrep_ZZ: bool = True,
        tie_irrep_XY: bool = False,
        orbital_mapping: str = "parity",
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # System sizes (ALLOWED METHODS ONLY)
        # Prefer spin-orbital count as the number of qubits; fall back to get_n_qubits
        n_spin_orb: int = (
            int(self.hamiltonian.get_spin_orbitals())
            if hasattr(self.hamiltonian, "get_spin_orbitals")
            else int(self.hamiltonian.get_n_qubits())
        )
        if n_spin_orb <= 0:
            n_spin_orb = int(self.hamiltonian.get_n_qubits())
        self.n_qubits: int = int(n_spin_orb)
        self.n_spatial: int = max(1, self.n_qubits // 2)

        # Electron count and simple filling model for HF reference
        nelec_active = 0
        if hasattr(self.hamiltonian, "get_active_electrons"):
            nelec_active = int(self.hamiltonian.get_active_electrons())
        nelec_total = int(self.hamiltonian.get_electrons())
        self.nelec: int = nelec_active if nelec_active > 0 else nelec_total
        # balanced alpha/beta when possible
        self.n_alpha: int = (self.nelec + 1) // 2
        self.n_beta: int = self.nelec // 2
        self.n_docc: int = min(self.n_spatial, min(self.n_alpha, self.n_beta))  # doubly occupied spatial orbitals in HF
        self.half_filling_ratio: float = (self.nelec / max(1, 2 * self.n_spatial))

        # Default hyperparameters (auto)
        N = max(2, self.n_spatial)
        if L is None:
            # 3 layers near half-filling for accuracy, otherwise 2
            L = 3 if abs(self.half_filling_ratio - 0.5) <= 0.15 else 2
        if L_pair is None:
            # enable a stronger pair layer near half-filling
            L_pair = 2 if abs(self.half_filling_ratio - 0.5) <= 0.15 else 1
        if delta_XY is None:
            delta_XY = max(3, int(round(math.log2(N))))
        if delta_pair is None:
            delta_pair = max(1, int(round(math.log2(N))) - 1)
        if delta_ZZ is None:
            delta_ZZ = max(3, int(round(math.log2(N))) + 1)
        if D_max is None:
            D_max = min(3, int(math.ceil(math.log2(N))))

        # Store hyperparameters
        self.L: int = int(L)
        self.L_pair: int = int(max(1, L_pair))
        self.delta_XY: int = int(max(1, min(delta_XY, self.n_spatial - 1)))
        self.delta_pair: int = int(max(1, min(delta_pair, self.n_spatial - 1)))
        self.delta_ZZ: int = int(max(1, min(delta_ZZ, self.n_spatial - 1)))
        self.D_max: int = int(max(1, min(D_max, self.n_spatial - 1)))
        self.fiber_depth: int = int(max(0, fiber_depth))
        self.use_fiber: bool = bool(use_fiber)
        self.use_circ: bool = bool(use_circ)
        self.tie_irrep_ZZ: bool = bool(tie_irrep_ZZ)
        self.tie_irrep_XY: bool = bool(tie_irrep_XY)
        self.orbital_mapping: str = str(orbital_mapping)

        # Precompute screened edge sets (spatial-orbital indices)
        self.xy_pairs: List[Tuple[int, int]] = self._generate_xy_pairs(self.n_spatial, self.delta_XY)
        self.pair_pairs: List[Tuple[int, int]] = self._generate_pair_pairs(self.n_spatial, self.n_docc, self.delta_pair)
        # Jastrow uses distance bins 1..delta_ZZ (tied by distance)

        # Parameter layout (flat params)
        self._n_fiber = self.fiber_depth * max(0, self.n_spatial - 1) if self.use_fiber else 0
        self._K_XY = len(self.xy_pairs)
        if self.tie_irrep_XY:
            # tie XY by distance bin instead of per-edge
            # number of XY params per layer becomes delta_XY
            self._K_XY_effective = self.delta_XY
        else:
            self._K_XY_effective = self._K_XY
        self._n_xy = self.L * self._K_XY_effective

        self._n_zz = self.L * self.delta_ZZ  # distance-binned Jastrow per layer

        # pair parameters are shared across layers; optionally repeated L_pair times (tied copies)
        self._K_pair = len(self.pair_pairs)
        self._n_pair = max(1, self.L_pair) * self._K_pair

        self._n_circ = self.D_max if self.use_circ else 0

        # Build slices
        off = 0
        self._sl_fiber = (off, off + self._n_fiber)
        off = self._sl_fiber[1]
        self._sl_xy = (off, off + self._n_xy)
        off = self._sl_xy[1]
        self._sl_zz = (off, off + self._n_zz)
        off = self._sl_zz[1]
        self._sl_pair = (off, off + self._n_pair)
        off = self._sl_pair[1]
        self._sl_circ = (off, off + self._n_circ)
        off = self._sl_circ[1]

        self.n_params = off

    def _spatial_to_spin(self, p: int) -> Tuple[int, int]:
        # Interleaved spin ordering assumed: (alpha, beta) adjacent per spatial orbital
        return 2 * p, 2 * p + 1

    def _generate_xy_pairs(self, M: int, delta: int) -> List[Tuple[int, int]]:
        pairs: List[Tuple[int, int]] = []
        for d in range(1, delta + 1):
            for p in range(0, M - d):
                q = p + d
                pairs.append((p, q))
        return pairs

    def _generate_pair_pairs(self, M: int, ndocc: int, delta: int) -> List[Tuple[int, int]]:
        # Pair hopping only between occupied and virtual spatial orbitals (screened by distance)
        pairs: List[Tuple[int, int]] = []
        for o in range(0, min(ndocc, M)):
            for d in range(1, delta + 1):
                v = o + d
                if v < M and v >= ndocc:
                    pairs.append((o, v))
        return pairs

    def _apply_orbital_rotation(self, angle: float, p: int, q: int) -> None:
        pa, pb = self._spatial_to_spin(p)
        qa, qb = self._spatial_to_spin(q)
        qml.OrbitalRotation(phi=angle, wires=[pa, pb, qa, qb])

    def _apply_pair_double_excitation(self, angle: float, p: int, q: int) -> None:
        # Pair transfer between spatial orbitals p and q (spin-locked)
        pa, pb = self._spatial_to_spin(p)
        qa, qb = self._spatial_to_spin(q)
        # Use PennyLane 0.39 signature: wires1 and wires2
        qml.FermionicDoubleExcitation(weight=angle, wires1=[pa, pb], wires2=[qa, qb])

    def _apply_jastrow_distance_bin(self, angle: float, d: int) -> None:
        # exp(-i angle * (n_p-1)(n_q-1)) for all |p-q|=d
        # Using (n_p-1)(n_q-1) = 1/4 * sum_{s,t in {a,b}} Z_{ps} Z_{qt}
        for p in range(0, self.n_spatial - d):
            q = p + d
            pa, pb = self._spatial_to_spin(p)
            qa, qb = self._spatial_to_spin(q)
            # Each term e^{-i (angle/4) Z_i Z_j} -> IsingZZ(angle/2)
            qml.IsingZZ(phi=angle / 2.0, wires=[pa, qa])
            qml.IsingZZ(phi=angle / 2.0, wires=[pa, qb])
            qml.IsingZZ(phi=angle / 2.0, wires=[pb, qa])
            qml.IsingZZ(phi=angle / 2.0, wires=[pb, qb])

    def _prepare_hf(self) -> None:
        # Build HF bitstring in interleaved ordering
        state = pnp.zeros((self.n_qubits,), dtype=int)
        k = self.n_docc
        # fill doubly occupied spatial orbitals
        for i in range(k):
            a, b = self._spatial_to_spin(i)
            if a < self.n_qubits:
                state[a] = 1
            if b < self.n_qubits:
                state[b] = 1
        # If odd electron, place extra alpha in next spatial orbital
        if self.nelec % 2 == 1 and 2 * k < self.n_qubits:
            a_extra, _ = self._spatial_to_spin(k)
            state[a_extra] = 1
        qml.BasisState(state=state, wires=range(self.n_qubits))

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the PAXY-Fiber-Irrep ansatz.

        Args:
            params (qml.numpy.ndarray): flattened parameter vector of length self.n_params.
                Layout:
                    [ fiber | XY (all layers) | ZZ (all layers) | pair | circulant ]
        """
        # 1) Prepare HF reference
        self._prepare_hf()

        # Parameter slices
        f0, f1 = self._sl_fiber
        x0, x1 = self._sl_xy
        z0, z1 = self._sl_zz
        p0, p1 = self._sl_pair
        c0, c1 = self._sl_circ

        # 2) Optional short Givens fiber (spin-locked nearest-neighbor OrbitalRotation)
        if self.use_fiber and self._n_fiber > 0:
            idx = f0
            for _ in range(self.fiber_depth):
                for p in range(0, self.n_spatial - 1):
                    angle = params[idx]
                    self._apply_orbital_rotation(angle=angle, p=p, q=p + 1)
                    idx += 1

        # Convenience counts
        K_xy = len(self.xy_pairs)
        # XY effective per-layer params (tied by distance when requested)
        # When tied by distance, parameters are ordered by d=1..delta_XY

        # 3) Main stacked layers
        xy_idx = x0
        zz_idx = z0
        # Pair parameters (shared across layers, possibly repeated L_pair but tied per repetition)
        pair_angles = []
        if self._n_pair > 0:
            if self.L_pair <= 1:
                pair_angles = [params[p0 + j] for j in range(self._K_pair)]
            else:
                # take the average of tied copies at construction; in circuit we use first copy
                pair_angles = [params[p0 + j] for j in range(self._K_pair)]
        for l in range(self.L):
            # U_ZZ^(l): distance-binned Jastrow
            for d in range(1, self.delta_ZZ + 1):
                phi_ld = params[zz_idx]
                self._apply_jastrow_distance_bin(angle=phi_ld, d=d)
                zz_idx += 1

            # U_pair: shared across layers
            for (po, pv), angle in zip(self.pair_pairs, pair_angles):
                self._apply_pair_double_excitation(angle=angle, p=po, q=pv)

            # U_XY^(l): either per-edge or tied-by-distance
            if not self.tie_irrep_XY:
                # per-edge parameters follow xy_pairs order
                for j in range(K_xy):
                    theta = params[xy_idx]
                    p, q = self.xy_pairs[j]
                    self._apply_orbital_rotation(angle=theta, p=p, q=q)
                    xy_idx += 1
            else:
                # tied by distance bins: parameters ordered by d=1..delta_XY
                for d in range(1, self.delta_XY + 1):
                    theta_d = params[xy_idx]
                    for p in range(0, self.n_spatial - d):
                        q = p + d
                        self._apply_orbital_rotation(angle=theta_d, p=p, q=q)
                    xy_idx += 1

        # 4) Final circulant XY booster U_circ
        if self.use_circ and self._n_circ > 0:
            for d in range(1, self.D_max + 1):
                lam_d = params[c0 + (d - 1)]
                for p in range(0, self.n_spatial - d):
                    q = p + d
                    self._apply_orbital_rotation(angle=lam_d, p=p, q=q)
        # No measurements here
