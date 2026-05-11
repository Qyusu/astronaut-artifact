from typing import Dict, List, Optional, Tuple, cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class SPJGCovvFuseV2(BaseVQEAnsatz):
    """SPJ-GC-ovvFuse (refined v2) ansatz.

    Hardware-efficient SPJ-GC core with thin oo/vv patch, fused pair/exchange, spin-free Jastrow, and
    gate-reuse commutator. The construction is symmetry-aware (particle number and S_z conserved via
    same-angle tying on alpha/beta) and independent of the device qubit count.

    Notes/assumptions for wire layout:
    - Spin-orbitals are mapped as (2*p -> alpha, 2*p+1 -> beta) for spatial orbital p.
    - A closed-shell HF reference is prepared by occupying the lowest n_occ spatial orbitals in both spins.

    Args:
        device: quantum device wrapper
        hamiltonian: molecular Hamiltonian (only get_* methods are used)
        L: number of layers
        enable_exchange: enable the exchange component in the fused pair⊕ex block (per-layer scalar r_ell)
        symmetry_tying: tie alpha/beta angles to conserve S_z
        eta_retention: target Frobenius-energy retention for low-rank structures (heuristic here)
        delta_thresh: gap threshold used for optional rank boosting heuristics (placeholder)
        R_caps: dictionary of rank caps; keys: 'R_ov','R_oo','R_vv','R_pair','R_J'. Defaults chosen conservatively
        epsilon_schedule: optional list/tuple of per-layer epsilon values for the gate-reuse commutator.
                          If provided, epsilons are fixed and not included in trainable params.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        L: int = 2,
        enable_exchange: bool = True,
        symmetry_tying: bool = True,
        eta_retention: float = 0.999,
        delta_thresh: float = 0.20,
        R_caps: Optional[Dict[str, int]] = None,
        epsilon_schedule: Optional[List[float]] = None,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # Problem sizes from allowed methods only
        self.n_qubits: int = self.hamiltonian.get_n_qubits()
        self.n_spin_orbitals: int = self.hamiltonian.get_active_spin_orbitals()
        if self.n_spin_orbitals is None or self.n_spin_orbitals == 0:
            # Fallback to total spin orbitals if active not provided by backend
            self.n_spin_orbitals = self.hamiltonian.get_spin_orbitals()
        self.n_spatial: int = max(1, self.n_spin_orbitals // 2)
        self.n_electrons: int = self.hamiltonian.get_active_electrons()
        if self.n_electrons is None or self.n_electrons == 0:
            self.n_electrons = self.hamiltonian.get_electrons()
        self.n_alpha: int = max(0, self.n_electrons // 2)
        self.n_beta: int = max(0, self.n_electrons - self.n_alpha)
        # Use closed-shell convention when possible
        self.n_occ: int = min(self.n_spatial, min(self.n_alpha, self.n_beta))
        self.n_virt: int = max(0, self.n_spatial - self.n_occ)

        # Hyperparameters
        self.L: int = max(1, int(L))
        self.enable_exchange: bool = bool(enable_exchange)
        self.symmetry_tying: bool = bool(symmetry_tying)
        self.eta_retention: float = float(eta_retention)
        self.delta_thresh: float = float(delta_thresh)
        self.epsilon_schedule: Optional[List[float]] = list(epsilon_schedule) if epsilon_schedule is not None else None

        # Default rank caps (conservative but accurate starts)
        default_caps = {
            "R_ov": min(6, max(0, min(self.n_occ, self.n_virt))),
            "R_oo": min(2, self.n_occ),
            "R_vv": min(2, self.n_virt),
            "R_pair": min(self.n_spatial, 8),
            "R_J": min(self.n_spatial, 6),
        }
        if R_caps is None:
            self.R_caps = default_caps
        else:
            self.R_caps = {**default_caps, **R_caps}

        # Choose working ranks (heuristics: at least 0, at most caps)
        self.R_ov: int = max(0, min(self.R_caps.get("R_ov", 0), min(self.n_occ, self.n_virt)))
        self.R_oo: int = max(0, min(self.R_caps.get("R_oo", 0), self.n_occ))
        self.R_vv: int = max(0, min(self.R_caps.get("R_vv", 0), self.n_virt))
        self.R_pair: int = max(0, min(self.R_caps.get("R_pair", 0), self.n_spatial))
        self.R_J: int = max(0, min(self.R_caps.get("R_J", 0), self.n_spatial))

        # Build low-rank basis factors deterministically (DCT-like columns) for reproducibility
        self.U_ov_occ, self.V_ov_virt = self._make_orthobases_ov(self.n_occ, self.n_virt, self.R_ov)
        self.B_oo = self._make_dct_basis(self.n_occ, self.R_oo)
        self.B_vv = self._make_dct_basis(self.n_virt, self.R_vv)
        self.S_pair = self._make_dct_basis(self.n_spatial, self.R_pair)
        self.L_J = self._make_dct_basis(self.n_spatial, self.R_J)

        # Index partitions for parameters per layer
        self.has_r: bool = self.enable_exchange  # include r_ell per layer if exchange enabled
        self.has_eps: bool = self.epsilon_schedule is None  # include epsilon per layer if not scheduled

        # Total parameters per layer
        self.params_per_layer: int = (
            self.R_ov + self.R_oo + self.R_vv + self.R_pair + self.R_J + (1 if self.has_r else 0) + (1 if self.has_eps else 0)
        )

        # Total number of trainable parameters
        self.n_params: int = self.L * self.params_per_layer

    # ------------------------- Helper constructions -------------------------
    def _make_dct_basis(self, n: int, r: int):
        """Return an n x r DCT-II like orthonormal basis (first r columns)."""
        import numpy as _np
        r = int(max(0, min(r, n)))
        if r == 0 or n == 0:
            return qml.numpy.zeros((n, 0))
        p = _np.arange(n) + 0.5
        cols = []
        for k in range(r):
            vec = _np.cos((k + 1) * _np.pi * p / n)
            # Orthonormalize scaling
            vec = vec / _np.linalg.norm(vec)
            cols.append(vec)
        mat = _np.stack(cols, axis=1)
        return qml.numpy.array(mat)

    def _make_orthobases_ov(self, n_occ: int, n_virt: int, r: int):
        """Return (U_occ[n_occ x r], V_virt[n_virt x r]) low-rank bases for ov block."""
        U = self._make_dct_basis(n_occ, r)
        V = self._make_dct_basis(n_virt, r)
        return U, V

    def _spatial_to_wires(self, p: int) -> Tuple[int, int]:
        """Map spatial orbital index p to (alpha_wire, beta_wire)."""
        return 2 * p, 2 * p + 1

    def _theta_ov(self, p: int, q: int, a_vec):
        # theta_ov(p,q) = sum_r a_r * U_{pr} * V_{qr}
        if self.R_ov == 0:
            return 0.0
        return qml.numpy.dot(a_vec, self.U_ov_occ[p, :] * self.V_ov_virt[q, :])

    def _eta_oo(self, i: int, j: int, d_vec):
        if self.R_oo == 0:
            return 0.0
        return qml.numpy.dot(d_vec, self.B_oo[i, :] * self.B_oo[j, :])

    def _eta_vv(self, a: int, b: int, e_vec):
        if self.R_vv == 0:
            return 0.0
        return qml.numpy.dot(e_vec, self.B_vv[a, :] * self.B_vv[b, :])

    def _kappa_pair(self, p: int, q: int, c_vec):
        if self.R_pair == 0:
            return 0.0
        return qml.numpy.dot(c_vec, self.S_pair[p, :] * self.S_pair[q, :])

    def _gamma_jastrow(self, p: int, q: int, b_vec):
        if self.R_J == 0:
            return 0.0
        return qml.numpy.dot(b_vec, self.L_J[p, :] * self.L_J[q, :])

    def _pair_round(self, indices: List[int]) -> List[Tuple[int, int]]:
        """One disjoint matching: pair consecutive indices [(0,1),(2,3),...]."""
        pairs: List[Tuple[int, int]] = []
        for k in range(0, len(indices) - 1, 2):
            pairs.append((indices[k], indices[k + 1]))
        return pairs

    def _slice_layer_params(self, params: qml.numpy.ndarray, layer: int):
        """Return per-layer parameter views without modifying the input array."""
        base = layer * self.params_per_layer
        idx = base
        # Order: a[R_ov], d[R_oo], e[R_vv], c[R_pair], b[R_J], r (opt), eps (opt)
        a = params[idx : idx + self.R_ov]
        idx += self.R_ov
        d = params[idx : idx + self.R_oo]
        idx += self.R_oo
        e = params[idx : idx + self.R_vv]
        idx += self.R_vv
        c = params[idx : idx + self.R_pair]
        idx += self.R_pair
        b = params[idx : idx + self.R_J]
        idx += self.R_J
        r = None
        if self.has_r:
            r = params[idx]
            idx += 1
        eps = None
        if self.has_eps:
            eps = params[idx]
            idx += 1
        return a, d, e, c, b, r, eps

    # ------------------------------ Circuit ---------------------------------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the SPJ-GC-ovvFuse v2 ansatz.

        Args:
            params (qml.numpy.ndarray): trainable parameters with shape (n_params,).
                Order per layer: [a_r (R_ov), d_s (R_oo), e_t (R_vv), c_k (R_pair), b_t (R_J), r_ell (if enabled), eps_ell (if schedule not provided)].
        """
        # Hartree-Fock like reference (closed shell on lowest n_occ spatial orbitals)
        occ_bits = qml.numpy.zeros(self.n_qubits, dtype=int)
        for p in range(self.n_occ):
            a, b = self._spatial_to_wires(p)
            if a < self.n_qubits:
                occ_bits[a] = 1
            if b < self.n_qubits:
                occ_bits[b] = 1
        qml.BasisState(state=occ_bits, wires=range(self.n_qubits))

        occ_idx = list(range(self.n_occ))
        virt_idx = list(range(self.n_occ, self.n_spatial))

        for layer in range(self.L):
            a_vec, d_vec, e_vec, c_vec, b_vec, r_scalar, eps_scalar = self._slice_layer_params(params, layer)
            # Resolve epsilon for BCH commutator reuse
            if self.epsilon_schedule is not None:
                eps_val = self.epsilon_schedule[layer % len(self.epsilon_schedule)]
            else:
                eps_val = eps_scalar if eps_scalar is not None else 0.0
            r_val = r_scalar if (self.has_r and r_scalar is not None) else 0.0

            # 1) U_XY,ov (same-spin, occ-virt)
            if self.R_ov > 0 and self.n_occ > 0 and self.n_virt > 0:
                for p in occ_idx:
                    for q in virt_idx:
                        theta = self._theta_ov(p=p, q=(q - self.n_occ), a_vec=a_vec)
                        aw, bw = self._spatial_to_wires(p)
                        cw, dw = self._spatial_to_wires(q)
                        # alpha-alpha
                        if aw < self.n_qubits and cw < self.n_qubits:
                            qml.IsingXY(phi=theta, wires=[aw, cw])
                        # beta-beta
                        if bw < self.n_qubits and dw < self.n_qubits:
                            qml.IsingXY(phi=theta, wires=[bw, dw])

            # 2) U_XY,ovv_patch (thin oo and vv one-round matchings)
            if self.R_oo > 0 and len(occ_idx) >= 2:
                for i, j in self._pair_round(occ_idx):
                    eta = self._eta_oo(i=i, j=j, d_vec=d_vec)
                    ai, bi = self._spatial_to_wires(i)
                    aj, bj = self._spatial_to_wires(j)
                    if ai < self.n_qubits and aj < self.n_qubits:
                        qml.IsingXY(phi=eta, wires=[ai, aj])
                    if bi < self.n_qubits and bj < self.n_qubits:
                        qml.IsingXY(phi=eta, wires=[bi, bj])
            if self.R_vv > 0 and len(virt_idx) >= 2:
                for a_idx, b_idx in self._pair_round(virt_idx):
                    eta_v = self._eta_vv(a=(a_idx - self.n_occ), b=(b_idx - self.n_occ), e_vec=e_vec)
                    aa, ab = self._spatial_to_wires(a_idx)
                    ba, bb = self._spatial_to_wires(b_idx)
                    if aa < self.n_qubits and ba < self.n_qubits:
                        qml.IsingXY(phi=eta_v, wires=[aa, ba])
                    if ab < self.n_qubits and bb < self.n_qubits:
                        qml.IsingXY(phi=eta_v, wires=[ab, bb])

            # 3) U_pair⊕ex (fused)
            if self.R_pair > 0 and self.n_spatial >= 2:
                for p in range(self.n_spatial - 1):
                    for q in range(p + 1, self.n_spatial):
                        kap = self._kappa_pair(p=p, q=q, c_vec=c_vec)
                        pa, pb = self._spatial_to_wires(p)
                        qa, qb = self._spatial_to_wires(q)
                        # Pair-hopping approximation: mirrored same-spin XY
                        if pa < self.n_qubits and qa < self.n_qubits:
                            qml.IsingXY(phi=kap, wires=[pa, qa])
                        if pb < self.n_qubits and qb < self.n_qubits:
                            qml.IsingXY(phi=kap, wires=[pb, qb])
                        # Exchange S·S ~ (XX+YY+ZZ)/4 on same-spin pairs (SU(2)-aware, tied)
                        if self.enable_exchange and (not qml.math.allclose(r_val, 0.0)):
                            ex_phi = r_val * kap * 0.5  # split across α and β
                            if pa < self.n_qubits and qa < self.n_qubits:
                                qml.IsingXX(phi=ex_phi, wires=[pa, qa])
                                qml.IsingYY(phi=ex_phi, wires=[pa, qa])
                                qml.IsingZZ(phi=ex_phi, wires=[pa, qa])
                            if pb < self.n_qubits and qb < self.n_qubits:
                                qml.IsingXX(phi=ex_phi, wires=[pb, qb])
                                qml.IsingYY(phi=ex_phi, wires=[pb, qb])
                                qml.IsingZZ(phi=ex_phi, wires=[pb, qb])

            # 4) U_ZZ (spin-free Jastrow)
            if self.R_J > 0 and self.n_spatial >= 2:
                for p in range(self.n_spatial - 1):
                    for q in range(p + 1, self.n_spatial):
                        gam = self._gamma_jastrow(p=p, q=q, b_vec=b_vec)
                        pa, pb = self._spatial_to_wires(p)
                        qa, qb = self._spatial_to_wires(q)
                        # Apply on all spin combinations to emulate (n_pα+n_pβ-1)(n_qα+n_qβ-1)
                        if pa < self.n_qubits and qa < self.n_qubits:
                            qml.IsingZZ(phi=gam, wires=[pa, qa])
                        if pa < self.n_qubits and qb < self.n_qubits:
                            qml.IsingZZ(phi=gam, wires=[pa, qb])
                        if pb < self.n_qubits and qa < self.n_qubits:
                            qml.IsingZZ(phi=gam, wires=[pb, qa])
                        if pb < self.n_qubits and qb < self.n_qubits:
                            qml.IsingZZ(phi=gam, wires=[pb, qb])

            # 5) Gate-reuse commutator U_gc = U_XY,ov(+eps) · U_ZZ(+eps) · U_XY,ov(-eps) · U_ZZ(-eps)
            if (not qml.math.allclose(eps_val, 0.0)) and self.R_ov > 0 and self.R_J > 0 and self.n_occ > 0 and self.n_virt > 0:
                # U_XY,ov(+eps)
                for p in occ_idx:
                    for q in virt_idx:
                        theta = self._theta_ov(p=p, q=(q - self.n_occ), a_vec=a_vec) * eps_val
                        pa, pb = self._spatial_to_wires(p)
                        qa, qb = self._spatial_to_wires(q)
                        if pa < self.n_qubits and qa < self.n_qubits:
                            qml.IsingXY(phi=theta, wires=[pa, qa])
                        if pb < self.n_qubits and qb < self.n_qubits:
                            qml.IsingXY(phi=theta, wires=[pb, qb])
                # U_ZZ(+eps)
                for p in range(self.n_spatial - 1):
                    for q in range(p + 1, self.n_spatial):
                        gam = self._gamma_jastrow(p=p, q=q, b_vec=b_vec) * eps_val
                        pa, pb = self._spatial_to_wires(p)
                        qa, qb = self._spatial_to_wires(q)
                        if pa < self.n_qubits and qa < self.n_qubits:
                            qml.IsingZZ(phi=gam, wires=[pa, qa])
                        if pa < self.n_qubits and qb < self.n_qubits:
                            qml.IsingZZ(phi=gam, wires=[pa, qb])
                        if pb < self.n_qubits and qa < self.n_qubits:
                            qml.IsingZZ(phi=gam, wires=[pb, qa])
                        if pb < self.n_qubits and qb < self.n_qubits:
                            qml.IsingZZ(phi=gam, wires=[pb, qb])
                # U_XY,ov(-eps)
                for p in occ_idx:
                    for q in virt_idx:
                        theta = self._theta_ov(p=p, q=(q - self.n_occ), a_vec=a_vec) * (-eps_val)
                        pa, pb = self._spatial_to_wires(p)
                        qa, qb = self._spatial_to_wires(q)
                        if pa < self.n_qubits and qa < self.n_qubits:
                            qml.IsingXY(phi=theta, wires=[pa, qa])
                        if pb < self.n_qubits and qb < self.n_qubits:
                            qml.IsingXY(phi=theta, wires=[pb, qb])
                # U_ZZ(-eps)
                for p in range(self.n_spatial - 1):
                    for q in range(p + 1, self.n_spatial):
                        gam = self._gamma_jastrow(p=p, q=q, b_vec=b_vec) * (-eps_val)
                        pa, pb = self._spatial_to_wires(p)
                        qa, qb = self._spatial_to_wires(q)
                        if pa < self.n_qubits and qa < self.n_qubits:
                            qml.IsingZZ(phi=gam, wires=[pa, qa])
                        if pa < self.n_qubits and qb < self.n_qubits:
                            qml.IsingZZ(phi=gam, wires=[pa, qb])
                        if pb < self.n_qubits and qa < self.n_qubits:
                            qml.IsingZZ(phi=gam, wires=[pb, qa])
                        if pb < self.n_qubits and qb < self.n_qubits:
                            qml.IsingZZ(phi=gam, wires=[pb, qb])
        # End of circuit; measurements are defined by the VQE driver outside this ansatz.
