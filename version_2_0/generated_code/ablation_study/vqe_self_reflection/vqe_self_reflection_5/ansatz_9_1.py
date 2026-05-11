from typing import Optional, List, Tuple, Dict, cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import numpy as _np
import warnings as _warnings

# Suppress specific NumPy deprecation warning about __array_wrap__ signature
_warnings.filterwarnings(
    "ignore",
    message=".*__array_wrap__ must accept context and return_scalar.*",
    category=DeprecationWarning,
)

# Local helper to emulate ISWAP to an arbitrary real power in PennyLane v0.39.0
# (qml.ISWAPPow is not available in this version)
# Implement using commuting IsingXX/IsingYY rotations: 
#   XY(phi) = exp(-i phi/2 (X⊗X + Y⊗Y)) = IsingXX(phi) · IsingYY(phi)
# and XY(pi/2) ≡ ISWAP up to a global phase, so ISWAP**exponent ≈ XY(exponent * pi/2).
def ISWAPPow(*, exponent, wires):
    angle = (_np.pi / 2.0) * exponent
    qml.IsingXX(phi=angle, wires=wires)
    qml.IsingYY(phi=angle, wires=wires)


class SPJ_GC_fSim_ovv_SeedPX_FinalRefined(BaseVQEAnsatz):
    """SPJ-GC-fSim-ovv-Seed+PX (final-refined)

    A symmetry-aware, number-preserving-inspired ansatz tailored for chemistry VQE.
    Structure per layer (L layers):
        1) Low-rank fSim-like XY across occ–virt matches (ISWAPPow + ControlledPhaseShift)
        2) Thin oo/vv Givens-like patches (ISWAPPow on disjoint neighbors in occ and virt)
        3) Pair channel on spin-paired qubits (ISWAPPow on (2m,2m+1)) with low-rank + δκ overlay
        4) Low-rank ZZ Jastrow (IsingZZ across all pairs)
        5) Live GC seeds (small fixed XY on ov matches)
        6) Seeded GC micro-layer (small fixed XY on top seed modes + small ZZ seeds)
        7) Pair XY seeds (small fixed XY on all spin pairs)

    Notes:
    - Initializes Hartree–Fock reference by flipping the first N_e spin-orbital qubits.
    - Low-rank factors are compiled from deterministic sinusoidal modes (symmetry-friendly,
      independent of system size and integrals). Ranks auto-set with robust defaults.
    - Trainable parameters are only the shared low-rank coefficients and minimal overlays;
      seed amplitudes are small fixed scalars to open early gradients.

    Args:
        device: QXMT device wrapper
        hamiltonian: MolecularHamiltonian (only get_* methods are used)
        layers (int): number of layers L. Default 2.
        retention (float): nominal Frobenius retention target for low-rank (heuristic). Default 0.999.
        rank_boost (int): integer rank boost applied to all low-rank blocks. Default 0.
        R_ov (Optional[int]): explicit rank for occ–virt XY; if None, auto. Default None.
        R_pair (Optional[int]): explicit rank for pair channel; if None, auto. Default None.
        R_J (Optional[int]): explicit rank for Jastrow ZZ; if None, auto. Default None.
        seed_modes (int): number of top ov seed modes for the seeded GC micro-layer. Default 1.
        epsilon_live (float): amplitude for live GC XY seeds. Default 0.20.
        epsilon_seed (float): amplitude for seeded GC micro-layer. Default 0.15.
        epsilon_pxy (float): amplitude for pair XY seeds on spin pairs. Default 0.10.
        c_XY_gc (float): XY scaling inside seeded GC micro-layer. Default 1.0.
        c_ZZ_gc (float): ZZ scaling inside seeded GC micro-layer. Default 1.0.
        symmetry_projection (bool): if True, uses spin-only blocks (already enforced here). Default False.
        # Controller/optimizer guidance (stored; not executed here):
        epsilon_target (float): trainability target epsilon. Default 0.08.
        Ns0 (int): initial shots for variance estimation. Default 200.
        M (int): cadence for variance controller. Default 5.
        gradient_strategy (str): 'parameter-shift' | 'SPSB' | 'hybrid'. Default 'parameter-shift'.
        spsb_eps (float): SPSB step size. Default 1e-2.
        spsb_repeats (int): SPSB averaging repeats. Default 4.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        layers: int = 2,
        retention: float = 0.999,
        rank_boost: int = 0,
        R_ov: Optional[int] = None,
        R_pair: Optional[int] = None,
        R_J: Optional[int] = None,
        seed_modes: int = 1,
        epsilon_live: float = 0.20,
        epsilon_seed: float = 0.15,
        epsilon_pxy: float = 0.10,
        c_XY_gc: float = 1.0,
        c_ZZ_gc: float = 1.0,
        symmetry_projection: bool = False,
        epsilon_target: float = 0.08,
        Ns0: int = 200,
        M: int = 5,
        gradient_strategy: str = "parameter-shift",
        spsb_eps: float = 1e-2,
        spsb_repeats: int = 4,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # System sizes
        self.n_qubits: int = self.hamiltonian.get_n_qubits()
        self.n_electrons: int = min(max(0, self.hamiltonian.get_electrons()), self.n_qubits)

        # Hyperparameters
        self.layers: int = max(1, int(layers))
        self.retention: float = float(retention)
        self.rank_boost: int = int(max(0, rank_boost))
        self.symmetry_projection: bool = bool(symmetry_projection)

        # Seeded amplitudes (fixed, non-trainable)
        self.epsilon_live: float = float(epsilon_live)
        self.epsilon_seed: float = float(epsilon_seed)
        self.epsilon_pxy: float = float(epsilon_pxy)
        self.c_XY_gc: float = float(c_XY_gc)
        self.c_ZZ_gc: float = float(c_ZZ_gc)

        # Controller/optimizer guidance (stored only)
        self.epsilon_target: float = float(epsilon_target)
        self.Ns0: int = int(max(0, Ns0))
        self.M: int = int(max(1, M))
        self.gradient_strategy: str = str(gradient_strategy)
        self.spsb_eps: float = float(spsb_eps)
        self.spsb_repeats: int = int(max(1, spsb_repeats))

        # Reference state partition: first N_e spin orbitals occupied (JW ordering)
        self.occ: List[int] = list(range(self.n_electrons))
        self.virt: List[int] = list(range(self.n_electrons, self.n_qubits))
        self.n_occ: int = len(self.occ)
        self.n_virt: int = len(self.virt)
        self.n_spatial: int = self.n_qubits // 2  # assume even-odd (alpha-beta) pairing

        # Bipartite matching between occ and virt (greedy by index)
        msize = min(self.n_occ, self.n_virt)
        self.match_ov: List[Tuple[int, int]] = [(self.occ[i], self.virt[i]) for i in range(msize)]

        # Spin-paired wires per spatial orbital: (2m, 2m+1)
        self.alpha_beta_pairs: List[Tuple[int, int]] = []
        for m in range(self.n_spatial):
            a, b = 2 * m, 2 * m + 1
            if b < self.n_qubits:
                self.alpha_beta_pairs.append((a, b))

        # δκ overlay T_min: choose every-other spatial orbital to ensure |T_min| ≈ ceil(N_sp/2)
        self.T_min_indices: List[int] = list(range(0, self.n_spatial, 2))
        self.T_min_pairs: List[Tuple[int, int]] = []
        for m in self.T_min_indices:
            a, b = 2 * m, 2 * m + 1
            if b < self.n_qubits:
                self.T_min_pairs.append((a, b))

        # Auto ranks with robust defaults independent of integrals
        base_R_ov = 0 if msize == 0 else min(2 + self.rank_boost, msize)
        base_R_pair = 0 if self.n_spatial == 0 else min(2 + self.rank_boost, self.n_spatial)
        base_R_J = 0 if self.n_qubits < 2 else min(2 + self.rank_boost, self.n_qubits)

        self.R_ov: int = int(base_R_ov if R_ov is None else max(0, min(int(R_ov), msize)))
        self.R_pair: int = int(base_R_pair if R_pair is None else max(0, min(int(R_pair), self.n_spatial)))
        self.R_J: int = int(base_R_J if R_J is None else max(0, min(int(R_J), self.n_qubits)))

        # Seed modes
        self.seed_modes: int = int(max(0, min(seed_modes, len(self.match_ov))))

        # Basis generators (sinusoidal modes; orthonormal-like, deterministic)
        def _sin_basis(n: int, r: int) -> _np.ndarray:
            if n <= 0 or r <= 0:
                return _np.zeros((max(0, n), max(0, r)))
            M = _np.zeros((n, r))
            for i in range(n):
                for k in range(r):
                    M[i, k] = _np.sin((k + 1) * (i + 1) * _np.pi / (n + 1))
            # Normalize columns to unit norm for stability
            for k in range(r):
                col = M[:, k]
                norm = _np.linalg.norm(col) + 1e-12
                M[:, k] = col / norm
            return M

        # Low-rank factors
        self.U_occ = _sin_basis(self.n_occ, self.R_ov)  # [n_occ, R_ov]
        self.V_virt = _sin_basis(self.n_virt, self.R_ov)  # [n_virt, R_ov]
        self.S_pair = _sin_basis(self.n_spatial, self.R_pair)  # [n_spatial, R_pair]
        self.L_ZZ = _sin_basis(self.n_qubits, self.R_J)  # [n_qubits, R_J]

        # Index maps for ov factors
        self.occ_pos: Dict[int, int] = {q: i for i, q in enumerate(self.occ)}
        self.virt_pos: Dict[int, int] = {q: i for i, q in enumerate(self.virt)}

        # Flags for patches
        self.has_oo: bool = self.n_occ >= 2
        self.has_vv: bool = self.n_virt >= 2
        self.has_ov: bool = (self.R_ov > 0) and (len(self.match_ov) > 0)
        self.has_pair: bool = (self.R_pair > 0) or (len(self.T_min_pairs) > 0)
        self.has_jastrow: bool = self.R_J > 0

        # Parameter layout per layer
        self.param_layout: List[Dict[str, Optional[slice]]] = []
        idx = 0
        for _layer in range(self.layers):
            layout: Dict[str, Optional[slice]] = {
                "a": None,  # length R_ov
                "f": None,  # length R_ov
                "g_oo": None,  # scalar if has_oo
                "g_vv": None,  # scalar if has_vv
                "c": None,  # length R_pair
                "dk": None,  # length |T_min_pairs|
                "b": None,  # length R_J
            }
            if self.has_ov and self.R_ov > 0:
                layout["a"] = slice(idx, idx + self.R_ov)
                idx += self.R_ov
                layout["f"] = slice(idx, idx + self.R_ov)
                idx += self.R_ov
            if self.has_oo:
                layout["g_oo"] = slice(idx, idx + 1)
                idx += 1
            if self.has_vv:
                layout["g_vv"] = slice(idx, idx + 1)
                idx += 1
            if self.R_pair > 0:
                layout["c"] = slice(idx, idx + self.R_pair)
                idx += self.R_pair
            if len(self.T_min_pairs) > 0:
                layout["dk"] = slice(idx, idx + len(self.T_min_pairs))
                idx += len(self.T_min_pairs)
            if self.has_jastrow and self.R_J > 0:
                layout["b"] = slice(idx, idx + self.R_J)
                idx += self.R_J
            self.param_layout.append(layout)

        self.n_params = idx  # total number of trainable parameters

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the SPJ-GC-fSim-ovv-Seed+PX (final-refined) ansatz circuit.

        Args:
            params (qml.numpy.ndarray): trainable parameters shaped (n_params,).
            Access by indexing only; do not reassign this array.
        """
        # Prepare Hartree–Fock reference |11..100..0>
        for q in range(self.n_electrons):
            qml.X(wires=q)

        # Helper closures: compute low-rank weights from shared coefficients
        def ov_weight_theta(p: int, q: int, a_vec) -> qml.numpy.ndarray:
            if (self.R_ov == 0) or (p not in self.occ_pos) or (q not in self.virt_pos):
                return 0.0
            i = self.occ_pos[p]
            j = self.virt_pos[q]
            acc = 0.0
            # sum_r a_r U_occ[i,r] V_virt[j,r]
            for r in range(self.R_ov):
                acc = acc + a_vec[r] * self.U_occ[i, r] * self.V_virt[j, r]
            return acc

        def ov_weight_phi(p: int, q: int, f_vec) -> qml.numpy.ndarray:
            if (self.R_ov == 0) or (p not in self.occ_pos) or (q not in self.virt_pos):
                return 0.0
            i = self.occ_pos[p]
            j = self.virt_pos[q]
            acc = 0.0
            for r in range(self.R_ov):
                acc = acc + f_vec[r] * self.U_occ[i, r] * self.V_virt[j, r]
            return acc

        def pair_kappa(m: int, c_vec, dk_vec_map: Dict[int, qml.numpy.ndarray]) -> qml.numpy.ndarray:
            # κ(m) = sum_k c_k s_k(m)^2 + δκ(m) if in overlay
            acc = 0.0
            if self.R_pair > 0:
                for k in range(self.R_pair):
                    acc = acc + c_vec[k] * (self.S_pair[m, k] * self.S_pair[m, k])
            if m in dk_vec_map:
                acc = acc + dk_vec_map[m]
            return acc

        def zz_gamma(p: int, q: int, b_vec) -> qml.numpy.ndarray:
            if self.R_J == 0:
                return 0.0
            acc = 0.0
            for t in range(self.R_J):
                acc = acc + b_vec[t] * self.L_ZZ[p, t] * self.L_ZZ[q, t]
            return acc

        # Iterate layers
        p_offset = 0
        for l in range(self.layers):
            layout = self.param_layout[l]

            # Extract layer parameter views
            a_vec = None
            f_vec = None
            g_oo = 0.0
            g_vv = 0.0
            c_vec = None
            dk_vec = None
            b_vec = None

            if layout["a"] is not None:
                a_vec = params[layout["a"]]
            if layout["f"] is not None:
                f_vec = params[layout["f"]]
            if layout["g_oo"] is not None:
                g_oo = params[layout["g_oo"]][0]
            if layout["g_vv"] is not None:
                g_vv = params[layout["g_vv"]][0]
            if layout["c"] is not None:
                c_vec = params[layout["c"]]
            if layout["dk"] is not None:
                dk_vec = params[layout["dk"]]
            if layout["b"] is not None:
                b_vec = params[layout["b"]]

            # Map δκ overlay params to spatial index m for quick access
            dk_map: Dict[int, qml.numpy.ndarray] = {}
            if dk_vec is not None and len(self.T_min_indices) > 0:
                for idx_m, m in enumerate(self.T_min_indices):
                    if idx_m < dk_vec.shape[0]:
                        dk_map[m] = dk_vec[idx_m]

            # 1) Low-rank fSim-like XY across matched occ–virt pairs
            if self.has_ov and a_vec is not None and f_vec is not None:
                for (p, q) in self.match_ov:
                    theta_exponent = ov_weight_theta(p, q, a_vec)
                    phi_phase = ov_weight_phi(p, q, f_vec)
                    # ISWAPPow is used as a matchgate-like XY entangler; ControlledPhaseShift adds the fSim phase
                    ISWAPPow(exponent=theta_exponent, wires=[p, q])
                    qml.ControlledPhaseShift(phi=phi_phase, wires=[p, q])

            # 2) Thin oo/vv Givens-like patches (disjoint neighbors, single pass)
            if self.has_oo and self.n_occ >= 2:
                for i in range(0, self.n_occ - 1, 2):
                    p, q = self.occ[i], self.occ[i + 1]
                    ISWAPPow(exponent=g_oo, wires=[p, q])
            if self.has_vv and self.n_virt >= 2:
                for i in range(0, self.n_virt - 1, 2):
                    p, q = self.virt[i], self.virt[i + 1]
                    ISWAPPow(exponent=g_vv, wires=[p, q])

            # 3) Pair channel on spin-paired qubits with low-rank + δκ overlay
            if self.has_pair:
                for m, (a_w, b_w) in enumerate(self.alpha_beta_pairs):
                    kappa = pair_kappa(m, c_vec if c_vec is not None else [], dk_map)
                    ISWAPPow(exponent=kappa, wires=[a_w, b_w])

            # 4) Low-rank ZZ Jastrow across all pairs
            if self.has_jastrow and b_vec is not None:
                for p in range(self.n_qubits):
                    for q in range(p + 1, self.n_qubits):
                        phi = zz_gamma(p, q, b_vec)
                        qml.IsingZZ(phi=phi, wires=[p, q])

            # 5) Live GC seeds on ov matches (small fixed XY)
            if len(self.match_ov) > 0 and self.epsilon_live != 0.0:
                for (p, q) in self.match_ov:
                    ISWAPPow(exponent=self.epsilon_live, wires=[p, q])

            # 6) Seeded GC micro-layer: small XY on top seed modes + small ZZ seeds
            if self.seed_modes > 0 and self.epsilon_seed != 0.0:
                # XY seeds on top seed_modes ov pairs
                for s in range(min(self.seed_modes, len(self.match_ov))):
                    p, q = self.match_ov[s]
                    ISWAPPow(exponent=self.c_XY_gc * self.epsilon_seed, wires=[p, q])
                # ZZ seeds on first seed_modes spin pairs (if available)
                for s in range(min(self.seed_modes, len(self.alpha_beta_pairs))):
                    p, q = self.alpha_beta_pairs[s]
                    qml.IsingZZ(phi=self.c_ZZ_gc * self.epsilon_seed, wires=[p, q])

            # 7) Pair XY seeds on all spin pairs (small, uniform)
            if len(self.alpha_beta_pairs) > 0 and self.epsilon_pxy != 0.0:
                for (p, q) in self.alpha_beta_pairs:
                    ISWAPPow(exponent=self.epsilon_pxy, wires=[p, q])
