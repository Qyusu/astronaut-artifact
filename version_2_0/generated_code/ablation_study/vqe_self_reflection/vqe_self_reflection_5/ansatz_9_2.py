from typing import Optional, List, Tuple, Dict, cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import numpy as _np


class SPJ_GC_fSim_ovv_SeedMin_FinalRefined(BaseVQEAnsatz):
    """SPJ-GC-fSim-ovv-SeedMin (final refined)

    Lean, symmetry-aware chemistry ansatz with:
      - Low-rank occ–virt SingleExcitation (XY) plus paired ZZ phases (fSim-like)
      - Thin oo/vv Givens-style patches (single scalar each per layer)
      - Pair channel on alpha–beta wires with low-rank + minimal per-orbital overlay
      - Low-rank ZZ Jastrow (two-body diagonal)
      - Live XY–ZZ commutator (small amplitude) and a minimal seeded micro-commutator

    Initialization defaults are size-agnostic and tuned for chemically relevant accuracy.
    All parameters are real scalars; no measurements occur in this circuit.

    Args:
        device: QXMT device wrapper
        hamiltonian: MolecularHamiltonian (only get_* methods are used)
        layers: number of repetition layers (L). If None, a conservative auto choice is used. Default None.
        retention: target Frobenius retention for low-rank heuristics (affects auto ranks). Default 0.999.
        alpha_rank_cap: cap factor for automatic ranks R <= ceil(alpha_rank_cap * N_sp). Default 0.5.
        R_ov: explicit rank for occ–virt low-rank XY/ZZ if provided; else auto. Default None.
        R_pair: explicit rank for pair channel if provided; else auto. Default None.
        R_J: explicit rank for ZZ Jastrow if provided; else auto. Default None.
        seed_modes: minimal number of ov seed pairs used in micro-commutator. Default 1.
        epsilon_live_base: base magnitude for live commutator scaling. Default 0.20.
        epsilon_seed_base: base magnitude for seeded micro-commutator scaling. Default 0.12.
        kappa_C: scaling factor applied to correlation proxy in seed magnitudes. Default 2.0.
        eps_min: lower clamp for seed magnitudes. Default 0.02.
        eps_max: upper clamp for seed magnitudes. Default 0.45.
        jw_optimized: flag for JW-string-aware scheduling (advisory; baseline remains device-agnostic). Default True.
        parity_seed_compile: optional parity/FST-style seed compilation (simulator-only advisory; not altering baseline). Default False.
        simulator_mode: hints simulator-optimized behavior (advisory only here). Default True.
        reg_lambda: L2 regularization weight suggestion (stored; not used inside the circuit). Default 1e-6.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        layers: Optional[int] = None,
        retention: float = 0.999,
        alpha_rank_cap: float = 0.5,
        R_ov: Optional[int] = None,
        R_pair: Optional[int] = None,
        R_J: Optional[int] = None,
        seed_modes: int = 1,
        epsilon_live_base: float = 0.20,
        epsilon_seed_base: float = 0.12,
        kappa_C: float = 2.0,
        eps_min: float = 0.02,
        eps_max: float = 0.45,
        jw_optimized: bool = True,
        parity_seed_compile: bool = False,
        simulator_mode: bool = True,
        reg_lambda: float = 1e-6,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # System sizes
        self.n_qubits: int = self.hamiltonian.get_n_qubits()
        self.n_electrons: int = min(max(0, self.hamiltonian.get_electrons()), self.n_qubits)
        self.n_spatial: int = self.n_qubits // 2

        # Hyperparameters
        self.retention: float = float(retention)
        self.alpha_rank_cap: float = float(max(0.0, min(1.0, alpha_rank_cap)))
        self.jw_optimized: bool = bool(jw_optimized)
        self.parity_seed_compile: bool = bool(parity_seed_compile)
        self.simulator_mode: bool = bool(simulator_mode)
        self.reg_lambda: float = float(reg_lambda)

        # Partition spin orbitals into occ/virt by HF-like filling in JW order
        self.occ: List[int] = list(range(self.n_electrons))
        self.virt: List[int] = list(range(self.n_electrons, self.n_qubits))
        self.n_occ: int = len(self.occ)
        self.n_virt: int = len(self.virt)

        # Spin-conserving occ–virt matching (even-even and odd-odd only)
        occ_even = [q for q in self.occ if q % 2 == 0]
        virt_even = [q for q in self.virt if q % 2 == 0]
        occ_odd = [q for q in self.occ if q % 2 == 1]
        virt_odd = [q for q in self.virt if q % 2 == 1]
        m_even = min(len(occ_even), len(virt_even))
        m_odd = min(len(occ_odd), len(virt_odd))
        self.match_ov: List[Tuple[int, int]] = (
            [(occ_even[i], virt_even[i]) for i in range(m_even)]
            + [(occ_odd[i], virt_odd[i]) for i in range(m_odd)]
        )

        # Spin pairs per spatial orbital (alpha=2m, beta=2m+1)
        self.alpha_beta_pairs: List[Tuple[int, int]] = []
        for m in range(self.n_spatial):
            a, b = 2 * m, 2 * m + 1
            if b < self.n_qubits:
                self.alpha_beta_pairs.append((a, b))

        # Minimal δκ overlay: choose about half the spatial orbitals, JW-local (even indices)
        self.T_min_indices: List[int] = list(range(0, self.n_spatial, 2))
        self.T_min_pairs: List[Tuple[int, int]] = []
        for m in self.T_min_indices:
            a, b = 2 * m, 2 * m + 1
            if b < self.n_qubits:
                self.T_min_pairs.append((a, b))

        # Auto ranks with caps (independent of integrals; robust defaults)
        R_cap_ov = int(_np.ceil(self.alpha_rank_cap * max(1, self.n_spatial)))
        R_cap_pair = int(_np.ceil(self.alpha_rank_cap * max(1, self.n_spatial)))
        R_cap_J = int(_np.ceil(self.alpha_rank_cap * max(1, self.n_qubits)))

        base_R_ov = 0 if len(self.match_ov) == 0 else min(2, len(self.match_ov), R_cap_ov)
        base_R_pair = 0 if self.n_spatial == 0 else min(2, self.n_spatial, R_cap_pair)
        base_R_J = 0 if self.n_qubits < 2 else min(2, self.n_qubits, R_cap_J)

        self.R_ov: int = int(base_R_ov if R_ov is None else max(0, min(int(R_ov), len(self.match_ov))))
        self.R_pair: int = int(base_R_pair if R_pair is None else max(0, min(int(R_pair), self.n_spatial)))
        self.R_J: int = int(base_R_J if R_J is None else max(0, min(int(R_J), self.n_qubits)))

        # Conservative auto layers if not specified
        if layers is None:
            if self.n_occ <= 1 or self.n_virt <= 1:
                self.layers = 1
            else:
                # moderate default; raises expressivity slightly if system sizeable
                self.layers = 2
        else:
            self.layers = max(1, int(layers))

        # Minimal seeding amplitudes (clamped, scaled by a simple correlation proxy)
        # Proxy increases with availability of both occ and virt spaces and with system size
        C_proxy = 1e-4
        if self.n_occ > 0 and self.n_virt > 0:
            C_proxy = min(5e-2, 1e-3 + 2e-3 * min(self.n_spatial, 6) + 2e-3 * (1 if len(self.match_ov) > 0 else 0))
        self.eps_min = float(eps_min)
        self.eps_max = float(eps_max)
        self.epsilon_live = float(_np.clip(epsilon_live_base * kappa_C * C_proxy, self.eps_min, self.eps_max))
        self.epsilon_seed = float(_np.clip(epsilon_seed_base * kappa_C * C_proxy, self.eps_min, self.eps_max))
        self.seed_modes: int = int(max(0, min(seed_modes, len(self.match_ov))))

        # Low-rank basis (deterministic, orthonormal-like columns via sinusoidal modes)
        def _sin_basis(n: int, r: int) -> _np.ndarray:
            if n <= 0 or r <= 0:
                return _np.zeros((max(0, n), max(0, r)))
            M = _np.zeros((n, r))
            for i in range(n):
                for k in range(r):
                    M[i, k] = _np.sin((k + 1) * (i + 1) * _np.pi / (n + 1))
            # Normalize columns
            for k in range(r):
                col = M[:, k]
                norm = _np.linalg.norm(col) + 1e-12
                M[:, k] = col / norm
            return M

        # Indexing helpers for occ/virt positions
        self.occ_pos: Dict[int, int] = {q: i for i, q in enumerate(self.occ)}
        self.virt_pos: Dict[int, int] = {q: i for i, q in enumerate(self.virt)}

        # Assemble basis matrices
        self.U_occ = _sin_basis(self.n_occ, self.R_ov)      # [n_occ, R_ov]
        self.V_virt = _sin_basis(self.n_virt, self.R_ov)    # [n_virt, R_ov]
        self.S_pair = _sin_basis(self.n_spatial, self.R_pair)  # [n_spatial, R_pair]
        self.L_ZZ = _sin_basis(self.n_qubits, self.R_J)     # [n_qubits, R_J]

        # Flags
        self.has_oo: bool = self.n_occ >= 2
        self.has_vv: bool = self.n_virt >= 2
        self.has_ov: bool = (self.R_ov > 0) and (len(self.match_ov) > 0)
        self.has_pair: bool = (self.R_pair > 0) or (len(self.T_min_pairs) > 0)
        self.has_jastrow: bool = self.R_J > 0

        # Parameter layout and total count
        self.param_layout: List[Dict[str, Optional[slice]]] = []
        idx = 0
        for _ in range(self.layers):
            layout: Dict[str, Optional[slice]] = {
                "a": None,   # R_ov
                "f": None,   # R_ov
                "g_oo": None,  # scalar
                "g_vv": None,  # scalar
                "c": None,   # R_pair
                "dk": None,  # |T_min_pairs|
                "b": None,   # R_J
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

        self.n_params = idx

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Build the SPJ-GC-fSim-ovv-SeedMin (final refined) circuit.

        Args:
            params (qml.numpy.ndarray): flat parameter vector of shape (n_params,).
        """
        # Hartree–Fock reference: fill first N_e spin orbitals
        for q in range(self.n_electrons):
            qml.X(wires=q)

        # Helper: weights from low-rank factors
        def ov_theta(p: int, q: int, a_vec) -> qml.numpy.ndarray:
            if self.R_ov == 0 or p not in self.occ_pos or q not in self.virt_pos:
                return 0.0
            i = self.occ_pos[p]
            j = self.virt_pos[q]
            acc = 0.0
            for r in range(self.R_ov):
                acc = acc + a_vec[r] * self.U_occ[i, r] * self.V_virt[j, r]
            return acc

        def ov_phi(p: int, q: int, f_vec) -> qml.numpy.ndarray:
            if self.R_ov == 0 or p not in self.occ_pos or q not in self.virt_pos:
                return 0.0
            i = self.occ_pos[p]
            j = self.virt_pos[q]
            acc = 0.0
            for r in range(self.R_ov):
                acc = acc + f_vec[r] * self.U_occ[i, r] * self.V_virt[j, r]
            return acc

        def pair_kappa(m: int, c_vec, dk_map: Dict[int, qml.numpy.ndarray]) -> qml.numpy.ndarray:
            acc = 0.0
            if self.R_pair > 0 and c_vec is not None:
                for k in range(self.R_pair):
                    acc = acc + c_vec[k] * (self.S_pair[m, k] * self.S_pair[m, k])
            if m in dk_map:
                acc = acc + dk_map[m]
            return acc

        def zz_gamma(p: int, q: int, b_vec) -> qml.numpy.ndarray:
            if self.R_J == 0 or b_vec is None:
                return 0.0
            acc = 0.0
            for t in range(self.R_J):
                acc = acc + b_vec[t] * self.L_ZZ[p, t] * self.L_ZZ[q, t]
            return acc

        # Layered structure
        for l in range(self.layers):
            layout = self.param_layout[l]

            # Slice layer parameters
            a_vec = params[layout["a"]] if layout["a"] is not None else None
            f_vec = params[layout["f"]] if layout["f"] is not None else None
            g_oo = params[layout["g_oo"]][0] if layout["g_oo"] is not None else 0.0
            g_vv = params[layout["g_vv"]][0] if layout["g_vv"] is not None else 0.0
            c_vec = params[layout["c"]] if layout["c"] is not None else None
            dk_vec = params[layout["dk"]] if layout["dk"] is not None else None
            b_vec = params[layout["b"]] if layout["b"] is not None else None

            # Map δκ overlay params to spatial indices
            dk_map: Dict[int, qml.numpy.ndarray] = {}
            if dk_vec is not None and len(self.T_min_indices) > 0:
                for idx_m, m in enumerate(self.T_min_indices):
                    if idx_m < dk_vec.shape[0]:
                        dk_map[m] = dk_vec[idx_m]

            # 1) Low-rank fSim-like occ–virt: SingleExcitation (XY) + ZZ on matched pairs
            if self.has_ov and a_vec is not None and f_vec is not None:
                for (p, q) in self.match_ov:
                    theta = ov_theta(p, q, a_vec)
                    phi = ov_phi(p, q, f_vec)
                    qml.SingleExcitation(phi=theta, wires=[p, q])
                    qml.IsingZZ(phi=phi, wires=[p, q])

            # 2) Thin oo/vv patches: disjoint neighbors inside occ and virt sets
            if self.has_oo:
                for i in range(0, self.n_occ - 1, 2):
                    p, q = self.occ[i], self.occ[i + 1]
                    qml.SingleExcitation(phi=g_oo, wires=[p, q])
            if self.has_vv:
                for i in range(0, self.n_virt - 1, 2):
                    p, q = self.virt[i], self.virt[i + 1]
                    qml.SingleExcitation(phi=g_vv, wires=[p, q])

            # 3) Pair channel on alpha–beta pairs with low-rank + δκ overlay
            if self.has_pair:
                for m, (pa, pb) in enumerate(self.alpha_beta_pairs):
                    kappa = pair_kappa(m, c_vec, dk_map)
                    # XY-like entangler; lean and hardware-friendly
                    theta_xy = _np.pi * 0.5 * kappa
                    qml.IsingXX(phi=theta_xy, wires=[pa, pb])
                    qml.IsingYY(phi=theta_xy, wires=[pa, pb])

            # 4) Low-rank ZZ Jastrow across all distinct pairs
            if self.has_jastrow and b_vec is not None:
                for p in range(self.n_qubits):
                    for q in range(p + 1, self.n_qubits):
                        phi = zz_gamma(p, q, b_vec)
                        qml.IsingZZ(phi=phi, wires=[p, q])

            # 5) Live XY–ZZ commutator: scaled reapplication (+eps, then -eps)
            if self.epsilon_live != 0.0 and self.has_ov and a_vec is not None and f_vec is not None:
                # +epsilon pass
                for (p, q) in self.match_ov:
                    theta = self.epsilon_live * ov_theta(p, q, a_vec)
                    phi = self.epsilon_live * ov_phi(p, q, f_vec)
                    qml.SingleExcitation(phi=theta, wires=[p, q])
                    qml.IsingZZ(phi=phi, wires=[p, q])
                # -epsilon undo pass
                for (p, q) in self.match_ov:
                    theta = -self.epsilon_live * ov_theta(p, q, a_vec)
                    phi = -self.epsilon_live * ov_phi(p, q, f_vec)
                    qml.SingleExcitation(phi=theta, wires=[p, q])
                    qml.IsingZZ(phi=phi, wires=[p, q])

            # 6) Minimal seeded micro-commutator on top seed ov pair(s)
            if self.epsilon_seed != 0.0 and self.seed_modes > 0 and len(self.match_ov) > 0:
                S = min(self.seed_modes, len(self.match_ov))
                for s in range(S):
                    p, q = self.match_ov[s]
                    # +seed pass (XY then ZZ)
                    qml.SingleExcitation(phi=self.epsilon_seed, wires=[p, q])
                    qml.IsingZZ(phi=self.epsilon_seed, wires=[p, q])
                    # -seed pass (undo order)
                    qml.SingleExcitation(phi=-self.epsilon_seed, wires=[p, q])
                    qml.IsingZZ(phi=-self.epsilon_seed, wires=[p, q])
