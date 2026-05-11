from typing import cast, List, Tuple

import math
import numpy as np
import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import warnings

# Silence NumPy 2.0 deprecation warnings originating from external array wrappers
warnings.filterwarnings(
    "ignore",
    message="__array_wrap__ must accept context and return_scalar arguments",
    category=DeprecationWarning,
)


class LRJAXYAPEX(BaseVQEAnsatz):
    """LR-JAXY-APEX: Low-Rank Jastrow + Untied Screened XY with Adaptive Pair-Exchange Depth
    and Interleaved Circulant Boosters.

    Design:
    - Prepare HF reference in interleaved spin ordering (alpha,beta per spatial orbital).
    - Optional fiber: spin-locked nearest-neighbor Givens (qml.OrbitalRotation) depth-"fiber_depth".
    - L main layers, each applying:
        U_J,LR^(l)(chi_l) -> low-rank Jastrow via exp(-i chi_k Q_k^2), with Q_k = sum_p u_{k,p} (n_p-1)
        U_pair^{(L_pair)}(varphi) -> L_pair repetitions of pair-exchange (qml.FermionicDoubleExcitation)
        U_circ^(l)(lambda_l) -> circulant XY booster by distance bins (qml.OrbitalRotation)
        U_XY^(l)(theta_l) -> untied screened XY edges (qml.OrbitalRotation)

    Hyperparameters are auto-set from system size for accuracy while keeping O(N)–O(N log N) typical parameters.

    Args:
        device: wrapped device
        hamiltonian: molecular Hamiltonian (use only get_* methods)
        L: number of main layers (default 2; escalated to 3 if XY graph is very sparse)
        L_pair: number of pair-exchange sublayers reused across all main layers (default auto)
        r_J: low-rank Jastrow factor count per layer (default auto ~ 0.3*N capped by c_J*N)
        c_J: cap multiplier for r_J (r_J <= c_J * N)
        epsilon_u: sparsity threshold for low-rank vectors (relative to max |u|), default 1e-3
        delta_XY: XY distance window for candidate edges (default 3)
        xy_degree_max: per-orbital degree cap in XY graph (default 4)
        delta_pair: pair-exchange screening window between occupied and virtual (default 2)
        D_max: circulant booster max distance per layer (default min(2, ceil(log2 N)))
        fiber_depth: number of pre-rotation fiber layers (default 1)
        use_fiber: enable fiber (default True)
        use_circ: enable circulant boosters (default True)
        orbital_mapping: mapping hint (not used internally, for bookkeeping)
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        L: int | None = None,
        L_pair: int | None = None,
        r_J: int | None = None,
        c_J: float = 2.0,
        epsilon_u: float = 1e-3,
        delta_XY: int = 3,
        xy_degree_max: int = 4,
        delta_pair: int = 2,
        D_max: int | None = None,
        fiber_depth: int = 1,
        use_fiber: bool = True,
        use_circ: bool = True,
        orbital_mapping: str = "parity",
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # System sizes (ALLOWED METHODS ONLY)
        self.n_qubits: int = int(self.hamiltonian.get_n_qubits())
        n_spin_orb: int = (
            int(self.hamiltonian.get_spin_orbitals())
            if hasattr(self.hamiltonian, "get_spin_orbitals")
            else self.n_qubits
        )
        if n_spin_orb <= 0:
            n_spin_orb = self.n_qubits
        # Ensure spin-orbital count does not exceed available qubits to avoid invalid wire indices
        n_spin_orb = min(n_spin_orb, self.n_qubits)
        self.n_spatial: int = max(1, n_spin_orb // 2)

        # Electron numbers
        nelec_active = 0
        if hasattr(self.hamiltonian, "get_active_electrons"):
            nelec_active = int(self.hamiltonian.get_active_electrons())
        nelec_total = int(self.hamiltonian.get_electrons())
        self.nelec: int = nelec_active if nelec_active > 0 else nelec_total
        self.n_alpha: int = (self.nelec + 1) // 2
        self.n_beta: int = self.nelec // 2
        self.n_docc: int = min(self.n_spatial, min(self.n_alpha, self.n_beta))

        # Default hyperparameters
        N = self.n_spatial
        if L is None:
            L = 2
        # escalate L when XY graph expected sparse (small degree cap and small window on larger N)
        if N >= 6 and xy_degree_max <= 4 and delta_XY <= 2:
            L = max(L, 3)
        if L_pair is None:
            # escalate to 2 near half-filling (rough proxy without 1RDM)
            half_fill_ratio = self.nelec / max(1, 2 * N)
            L_pair = 2 if 0.3 <= half_fill_ratio <= 0.7 else 1
        if r_J is None:
            # target ~0.3N low-rank factors, capped
            rJ_target = max(2, int(math.ceil(0.3 * N)))
            r_J = min(int(math.ceil(c_J * N)), rJ_target)
        if D_max is None:
            D_max = min(2, int(math.ceil(math.log2(max(2, N)))))

        # Store hyperparameters
        self.L: int = int(max(1, L))
        self.L_pair: int = int(max(1, L_pair))
        self.r_J: int = int(max(1, min(r_J, int(math.ceil(c_J * N)))))
        self.c_J: float = float(max(0.1, c_J))
        self.epsilon_u: float = float(max(0.0, epsilon_u))
        self.delta_XY: int = int(max(1, min(delta_XY, max(1, N - 1))))
        self.xy_degree_max: int = int(max(1, xy_degree_max))
        self.delta_pair: int = int(max(1, min(delta_pair, max(1, N - 1))))
        self.D_max: int = int(max(1, min(D_max, max(1, N - 1))))
        self.fiber_depth: int = int(max(0, fiber_depth))
        self.use_fiber: bool = bool(use_fiber)
        self.use_circ: bool = bool(use_circ)
        self.orbital_mapping: str = str(orbital_mapping)

        # Derived structures
        self.xy_edges: List[Tuple[int, int]] = self._build_xy_edges(N, self.delta_XY, self.xy_degree_max)
        self.pair_edges: List[Tuple[int, int]] = self._build_pair_edges(N, self.n_docc, self.delta_pair)
        self.u_factors: np.ndarray = self._build_low_rank_vectors(N, self.r_J)

        # Parameter accounting
        self._n_fiber = self.fiber_depth * max(0, N - 1) if self.use_fiber else 0
        self._K_XY = len(self.xy_edges)
        self._K_pair = len(self.pair_edges)
        self._n_xy = self.L * self._K_XY
        self._n_circ = self.L * self.D_max if self.use_circ else 0
        self._n_jastrow = self.L * self.r_J
        self._n_pair = self.L_pair * self._K_pair  # shared across main layers

        # Slices
        off = 0
        self._sl_fiber = (off, off + self._n_fiber)
        off = self._sl_fiber[1]
        self._sl_jastrow = (off, off + self._n_jastrow)
        off = self._sl_jastrow[1]
        self._sl_pair = (off, off + self._n_pair)
        off = self._sl_pair[1]
        self._sl_circ = (off, off + self._n_circ)
        off = self._sl_circ[1]
        self._sl_xy = (off, off + self._n_xy)
        off = self._sl_xy[1]

        self.n_params = off

    # -------------------- helpers --------------------
    def _spatial_to_spin(self, p: int) -> Tuple[int, int]:
        return 2 * p, 2 * p + 1

    def _prepare_hf(self) -> None:
        # Build HF Bitstring |HF> (doubly occupied first n_docc orbitals, interleaved spin)
        state = np.zeros((self.n_qubits,), dtype=int)
        for i in range(self.n_docc):
            a, b = self._spatial_to_spin(i)
            if a < self.n_qubits:
                state[a] = 1
            if b < self.n_qubits:
                state[b] = 1
        # if odd electron, put extra alpha in next orbital if available
        if self.nelec % 2 == 1 and 2 * self.n_docc < self.n_qubits:
            a_extra, _ = self._spatial_to_spin(self.n_docc)
            state[a_extra] = 1
        qml.BasisState(state=state, wires=range(self.n_qubits))

    def _build_xy_edges(self, N: int, delta: int, dmax: int) -> List[Tuple[int, int]]:
        # Greedy degree-capped, distance-bounded XY pool
        deg = [0] * N
        edges: List[Tuple[int, int]] = []
        for d in range(1, delta + 1):
            for p in range(0, N - d):
                q = p + d
                if deg[p] < dmax and deg[q] < dmax:
                    edges.append((p, q))
                    deg[p] += 1
                    deg[q] += 1
        return edges

    def _build_pair_edges(self, N: int, ndocc: int, delta: int) -> List[Tuple[int, int]]:
        # Pair exchanges between occupied (0..ndocc-1) and virtual (ndocc..N-1)
        # Window by |v - o| <= delta and cap total to M_max = min(2N, max(N, 1))
        pairs: List[Tuple[int, int]] = []
        M_max = max(1, min(2 * N, N))
        for o in range(0, min(ndocc, N)):
            for d in range(1, delta + 1):
                v = o + d
                if v < N and v >= ndocc:
                    pairs.append((o, v))
                    if len(pairs) >= M_max:
                        return pairs
        return pairs

    def _build_low_rank_vectors(self, N: int, rJ: int) -> np.ndarray:
        # Deterministic, well-conditioned low-frequency DCT-II basis (orthonormal) as proxy for DF/Cholesky factors
        r = min(N, rJ)
        U = np.zeros((r, N), dtype=float)
        for k in range(r):
            for p in range(N):
                U[k, p] = math.cos(math.pi * (p + 0.5) * k / N)
        # Orthonormalize columns by standard DCT normalization
        # k=0 has norm sqrt(N), others sqrt(N/2)
        for k in range(r):
            norm = math.sqrt(N) if k == 0 else math.sqrt(N / 2.0)
            U[k, :] = U[k, :] / norm
        return U

    def _apply_orbital_rotation(self, angle: float, p: int, q: int) -> None:
        pa, pb = self._spatial_to_spin(p)
        qa, qb = self._spatial_to_spin(q)
        qml.OrbitalRotation(phi=angle, wires=[pa, pb, qa, qb])

    def _apply_pair_exchange(self, angle: float, p: int, q: int) -> None:
        pa, pb = self._spatial_to_spin(p)
        qa, qb = self._spatial_to_spin(q)
        qml.FermionicDoubleExcitation(weight=angle, wires1=[pa, pb], wires2=[qa, qb])

    def _apply_lr_jastrow(self, chi_k: float, u_k: np.ndarray) -> None:
        # Q_k = sum_p u_p (n_p - 1) = -0.5 * sum_p u_p (Z_pa + Z_pb)
        # exp(-i chi_k Q_k^2). Decompose into ZZ terms; constants drop (global phase).
        N = self.n_spatial
        # Threshold entries by epsilon_u * max|u|
        umax = float(np.max(np.abs(u_k))) if N > 0 else 0.0
        thr = self.epsilon_u * umax
        supp = [p for p in range(N) if abs(u_k[p]) >= thr]
        # Intra-spatial ZZ: coeff = 0.5 * chi_k * u_p^2 on (pa,pb)
        for p in supp:
            coeff = 0.5 * chi_k * (u_k[p] ** 2)
            if abs(coeff) > 0.0:
                pa, pb = self._spatial_to_spin(p)
                if pb < self.n_qubits:
                    qml.IsingZZ(phi=2.0 * coeff, wires=[pa, pb])
        # Inter-spatial ZZ across all spin combinations: coeff = 0.5 * chi_k * u_p u_q
        Ls = len(supp)
        for i in range(Ls):
            p = supp[i]
            pa, pb = self._spatial_to_spin(p)
            for j in range(i + 1, Ls):
                q = supp[j]
                coeff = 0.5 * chi_k * (u_k[p] * u_k[q])
                if abs(coeff) > 0.0:
                    qa, qb = self._spatial_to_spin(q)
                    # Guard against any residual index issues
                    if max(pa, pb, qa, qb) < self.n_qubits:
                        qml.IsingZZ(phi=2.0 * coeff, wires=[pa, qa])
                        qml.IsingZZ(phi=2.0 * coeff, wires=[pa, qb])
                        qml.IsingZZ(phi=2.0 * coeff, wires=[pb, qa])
                        qml.IsingZZ(phi=2.0 * coeff, wires=[pb, qb])

    # -------------------- circuit --------------------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Apply LR-JAXY-APEX ansatz.

        params layout:
        [ fiber | (jastrow per-layer) | (pair shared) | (circ per-layer) | (XY per-layer) ]
        - fiber: fiber_depth * (N-1)
        - jastrow: L * r_J
        - pair: L_pair * K_pair (reused across main layers)
        - circ: L * D_max
        - xy: L * K_XY
        """
        N = self.n_spatial
        # 0) HF
        self._prepare_hf()

        # Extract slices
        f0, f1 = self._sl_fiber
        j0, j1 = self._sl_jastrow
        pr0, pr1 = self._sl_pair
        c0, c1 = self._sl_circ
        x0, x1 = self._sl_xy

        # 1) Fiber
        if self.use_fiber and self._n_fiber > 0:
            idx = f0
            for _ in range(self.fiber_depth):
                for p in range(0, N - 1):
                    ang = params[idx]
                    self._apply_orbital_rotation(angle=ang, p=p, q=p + 1)
                    idx += 1

        # Preload pair angles (shared across layers)
        pair_angles: List[float] = []
        if self._n_pair > 0:
            pair_angles = [params[pr0 + k] for k in range(self._n_pair)]

        # 2) Main layers
        j_idx = j0
        c_idx = c0
        x_idx = x0
        for l in range(self.L):
            # Low-rank Jastrow factors for this layer
            for k in range(self.r_J):
                chi = params[j_idx]
                self._apply_lr_jastrow(chi_k=chi, u_k=self.u_factors[k])
                j_idx += 1

            # Pair-exchange sublayers (shared params across main layers)
            if self._n_pair > 0:
                off = 0
                for _ in range(self.L_pair):
                    for e in range(self._K_pair):
                        ang = pair_angles[off + e]
                        p, q = self.pair_edges[e]
                        self._apply_pair_exchange(angle=ang, p=p, q=q)
                    off += self._K_pair

            # Circulant boosters by distance (per-layer)
            if self.use_circ and self._n_circ > 0:
                for d in range(1, self.D_max + 1):
                    lam = params[c_idx]
                    for p in range(0, N - d):
                        q = p + d
                        self._apply_orbital_rotation(angle=lam, p=p, q=q)
                    c_idx += 1

            # Untied screened XY edges (per-layer)
            for e in range(self._K_XY):
                theta = params[x_idx]
                p, q = self.xy_edges[e]
                self._apply_orbital_rotation(angle=theta, p=p, q=q)
                x_idx += 1
        # no measurements here
