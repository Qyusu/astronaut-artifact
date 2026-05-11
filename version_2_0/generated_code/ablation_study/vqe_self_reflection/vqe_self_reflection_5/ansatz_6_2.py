from typing import Dict, List, Optional, Tuple, cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class SPJGCovvLean(BaseVQEAnsatz):
    """SPJ-GC-ovvLean: Dense XY–ZZ commutator + thin oo/vv patch with gradient-safe scaling.

    Layer structure per ℓ:
      1) U_XY,ov(s_xy[ℓ])
      2) U_XY,ovv_patch
      3) U_pair(s_pair[ℓ])
      4) U_ZZ
      5) U_gc(ε_ℓ) = U_XY,ov(ε_ℓ) · U_ZZ(ε_ℓ) · U_XY,ov(−ε_ℓ) · U_ZZ(−ε_ℓ)

    Conventions:
      - Spatial orbital p maps to wires (2p -> alpha, 2p+1 -> beta).
      - Closed-shell HF reference prepared by occupying lowest n_occ spatial orbitals in both spins.
      - Low-rank factorizations use deterministic DCT-like bases; ranks are capped conservatively.

    Args:
        device: QXMT device wrapper
        hamiltonian: MolecularHamiltonian (only allowed get_* methods are used)
        L: number of layers (default 2)
        eta_retention: target retention for low-rank heuristics (placeholder, default 0.999)
        R_caps: dict with caps for ranks {'R_ov','R_oo','R_vv','R_pair','R_J'}
        s_xy: per-layer scale for U_XY,ov angles (list length L) or None → [0.9]*L
        s_pair: per-layer scale for U_pair angles (list length L) or None → [0.9]*L
        epsilon_schedule: per-layer ε for commutator (if None, ε_ℓ are trainable parameters)
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        L: int = 2,
        eta_retention: float = 0.999,
        R_caps: Optional[Dict[str, int]] = None,
        s_xy: Optional[List[float]] = None,
        s_pair: Optional[List[float]] = None,
        epsilon_schedule: Optional[List[float]] = None,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # Sizes via allowed methods only
        self.n_qubits: int = self.hamiltonian.get_n_qubits()
        n_so = self.hamiltonian.get_active_spin_orbitals()
        if not n_so:
            n_so = self.hamiltonian.get_spin_orbitals()
        self.n_spin_orbitals: int = int(n_so)
        self.n_spatial: int = max(1, self.n_spin_orbitals // 2)
        nelec = self.hamiltonian.get_active_electrons()
        if not nelec:
            nelec = self.hamiltonian.get_electrons()
        self.n_electrons: int = int(nelec)
        self.n_alpha: int = max(0, self.n_electrons // 2)
        self.n_beta: int = max(0, self.n_electrons - self.n_alpha)
        self.n_occ: int = min(self.n_spatial, min(self.n_alpha, self.n_beta))
        self.n_virt: int = max(0, self.n_spatial - self.n_occ)

        # Hyperparameters
        self.L: int = max(1, int(L))
        self.eta_retention: float = float(eta_retention)
        self.epsilon_schedule: Optional[List[float]] = list(epsilon_schedule) if epsilon_schedule is not None else None

        # Default rank caps, conservative but accurate
        default_caps = {
            "R_ov": min(6, max(0, min(self.n_occ, self.n_virt))),  # occ-virt low-rank
            "R_oo": min(2, self.n_occ),
            "R_vv": min(2, self.n_virt),
            "R_pair": min(self.n_spatial, 6),
            "R_J": min(self.n_spatial, 6),
        }
        if R_caps is None:
            self.R_caps = default_caps
        else:
            self.R_caps = {**default_caps, **R_caps}

        # Selected working ranks
        self.R_ov: int = max(0, min(self.R_caps.get("R_ov", 0), min(self.n_occ, self.n_virt)))
        self.R_oo: int = max(0, min(self.R_caps.get("R_oo", 0), self.n_occ))
        self.R_vv: int = max(0, min(self.R_caps.get("R_vv", 0), self.n_virt))
        self.R_pair: int = max(0, min(self.R_caps.get("R_pair", 0), self.n_spatial))
        self.R_J: int = max(0, min(self.R_caps.get("R_J", 0), self.n_spatial))

        # Deterministic DCT-like bases (orthonormal columns)
        self.U_ov_occ, self.V_ov_virt = self._make_orthobases_ov(self.n_occ, self.n_virt, self.R_ov)
        self.B_oo = self._make_dct_basis(self.n_occ, self.R_oo)
        self.B_vv = self._make_dct_basis(self.n_virt, self.R_vv)
        self.S_pair = self._make_dct_basis(self.n_spatial, self.R_pair)
        self.L_J = self._make_dct_basis(self.n_spatial, self.R_J)

        # Gradient-safe scalars (fixed hyperparameters, not trainable)
        if s_xy is None:
            self.s_xy = [0.9 for _ in range(self.L)]
        else:
            self.s_xy = list(s_xy) if len(s_xy) >= self.L else list(s_xy) + [s_xy[-1]] * (self.L - len(s_xy))
        if s_pair is None:
            self.s_pair = [0.9 for _ in range(self.L)]
        else:
            self.s_pair = list(s_pair) if len(s_pair) >= self.L else list(s_pair) + [s_pair[-1]] * (self.L - len(s_pair))

        # Whether epsilon is trainable
        self.has_eps: bool = self.epsilon_schedule is None

        # Parameter count per layer: a[R_ov], d[R_oo], e[R_vv], c[R_pair], b[R_J], (eps if trainable)
        self.params_per_layer: int = self.R_ov + self.R_oo + self.R_vv + self.R_pair + self.R_J + (1 if self.has_eps else 0)
        self.n_params: int = self.L * self.params_per_layer

    # ------------------------- Helper constructions -------------------------
    def _make_dct_basis(self, n: int, r: int):
        r = int(max(0, min(r, n)))
        if r == 0 or n == 0:
            return qml.numpy.zeros((n, 0))
        p = qml.numpy.arange(n) + 0.5
        cols = []
        for k in range(r):
            v = qml.numpy.cos((k + 1) * qml.numpy.pi * p / n)
            v = v / qml.numpy.linalg.norm(v)
            cols.append(v)
        mat = qml.numpy.stack(cols, axis=1)
        return qml.numpy.array(mat)

    def _make_orthobases_ov(self, n_occ: int, n_virt: int, r: int):
        U = self._make_dct_basis(n_occ, r)
        V = self._make_dct_basis(n_virt, r)
        return U, V

    def _spatial_to_wires(self, p: int) -> Tuple[int, int]:
        return 2 * p, 2 * p + 1

    def _theta_ov(self, p: int, q_rel: int, a_vec):
        if self.R_ov == 0:
            return 0.0
        return qml.numpy.dot(a_vec, self.U_ov_occ[p, :] * self.V_ov_virt[q_rel, :])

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
        pairs: List[Tuple[int, int]] = []
        for k in range(0, len(indices) - 1, 2):
            pairs.append((indices[k], indices[k + 1]))
        return pairs

    def _slice_layer_params(self, params: qml.numpy.ndarray, layer: int):
        base = layer * self.params_per_layer
        idx = base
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
        eps = None
        if self.has_eps:
            eps = params[idx]
            idx += 1
        return a, d, e, c, b, eps

    # ------------------------------ Circuit ---------------------------------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the SPJ-GC-ovvLean ansatz.

        Parameter order per layer: [a_r (R_ov), d_s (R_oo), e_t (R_vv), c_k (R_pair), b_t (R_J), eps (if trainable)].
        """
        # HF reference (closed-shell)
        occ_bits = qml.numpy.zeros(self.n_qubits, dtype=int)
        for p in range(self.n_occ):
            aw, bw = self._spatial_to_wires(p)
            if aw < self.n_qubits:
                occ_bits[aw] = 1
            if bw < self.n_qubits:
                occ_bits[bw] = 1
        qml.BasisState(state=occ_bits, wires=range(self.n_qubits))

        occ_idx = list(range(self.n_occ))
        virt_idx = list(range(self.n_occ, self.n_spatial))

        for layer in range(self.L):
            a_vec, d_vec, e_vec, c_vec, b_vec, eps_scalar = self._slice_layer_params(params, layer)
            sxy = float(self.s_xy[layer]) if len(self.s_xy) > 0 else 1.0
            spair = float(self.s_pair[layer]) if len(self.s_pair) > 0 else 1.0
            if self.epsilon_schedule is not None:
                eps_val = float(self.epsilon_schedule[layer % len(self.epsilon_schedule)])
            else:
                eps_val = eps_scalar if eps_scalar is not None else 0.0

            # 1) U_XY,ov with gradient-safe scaling s_xy
            if self.R_ov > 0 and self.n_occ > 0 and self.n_virt > 0:
                for p in occ_idx:
                    for q in virt_idx:
                        theta = sxy * self._theta_ov(p=p, q_rel=(q - self.n_occ), a_vec=a_vec)
                        pa, pb = self._spatial_to_wires(p)
                        qa, qb = self._spatial_to_wires(q)
                        if pa < self.n_qubits and qa < self.n_qubits:
                            qml.IsingXY(phi=theta, wires=[pa, qa])
                        if pb < self.n_qubits and qb < self.n_qubits:
                            qml.IsingXY(phi=theta, wires=[pb, qb])

            # 2) Thin oo/vv patch (one matching each)
            if self.R_oo > 0 and len(occ_idx) >= 2:
                for i, j in self._pair_round(occ_idx):
                    eta = self._eta_oo(i=i, j=j, d_vec=d_vec)
                    ia, ib = self._spatial_to_wires(i)
                    ja, jb = self._spatial_to_wires(j)
                    if ia < self.n_qubits and ja < self.n_qubits:
                        qml.IsingXY(phi=eta, wires=[ia, ja])
                    if ib < self.n_qubits and jb < self.n_qubits:
                        qml.IsingXY(phi=eta, wires=[ib, jb])
            if self.R_vv > 0 and len(virt_idx) >= 2:
                for a_i, b_i in self._pair_round(virt_idx):
                    eta_v = self._eta_vv(a=(a_i - self.n_occ), b=(b_i - self.n_occ), e_vec=e_vec)
                    aa, ab = self._spatial_to_wires(a_i)
                    ba, bb = self._spatial_to_wires(b_i)
                    if aa < self.n_qubits and ba < self.n_qubits:
                        qml.IsingXY(phi=eta_v, wires=[aa, ba])
                    if ab < self.n_qubits and bb < self.n_qubits:
                        qml.IsingXY(phi=eta_v, wires=[ab, bb])

            # 3) U_pair with scaling s_pair (mirrored same-spin XY as a proxy for singlet pair-hopping)
            if self.R_pair > 0 and self.n_spatial >= 2:
                for p in range(self.n_spatial - 1):
                    for q in range(p + 1, self.n_spatial):
                        kap = spair * self._kappa_pair(p=p, q=q, c_vec=c_vec)
                        pa, pb = self._spatial_to_wires(p)
                        qa, qb = self._spatial_to_wires(q)
                        if pa < self.n_qubits and qa < self.n_qubits:
                            qml.IsingXY(phi=kap, wires=[pa, qa])
                        if pb < self.n_qubits and qb < self.n_qubits:
                            qml.IsingXY(phi=kap, wires=[pb, qb])

            # 4) U_ZZ (spin-free Jastrow via ZZ on all spin combinations)
            if self.R_J > 0 and self.n_spatial >= 2:
                for p in range(self.n_spatial - 1):
                    for q in range(p + 1, self.n_spatial):
                        gam = self._gamma_jastrow(p=p, q=q, b_vec=b_vec)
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

            # 5) Dense gate-reuse commutator with unscaled XY/ZZ fields
            if eps_val != 0.0 and self.R_ov > 0 and self.R_J > 0 and self.n_occ > 0 and self.n_virt > 0:
                # U_XY,ov(+eps)
                for p in occ_idx:
                    for q in virt_idx:
                        theta = eps_val * self._theta_ov(p=p, q_rel=(q - self.n_occ), a_vec=a_vec)
                        pa, pb = self._spatial_to_wires(p)
                        qa, qb = self._spatial_to_wires(q)
                        if pa < self.n_qubits and qa < self.n_qubits:
                            qml.IsingXY(phi=theta, wires=[pa, qa])
                        if pb < self.n_qubits and qb < self.n_qubits:
                            qml.IsingXY(phi=theta, wires=[pb, qb])
                # U_ZZ(+eps)
                for p in range(self.n_spatial - 1):
                    for q in range(p + 1, self.n_spatial):
                        gam = eps_val * self._gamma_jastrow(p=p, q=q, b_vec=b_vec)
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
                        theta = (-eps_val) * self._theta_ov(p=p, q_rel=(q - self.n_occ), a_vec=a_vec)
                        pa, pb = self._spatial_to_wires(p)
                        qa, qb = self._spatial_to_wires(q)
                        if pa < self.n_qubits and qa < self.n_qubits:
                            qml.IsingXY(phi=theta, wires=[pa, qa])
                        if pb < self.n_qubits and qb < self.n_qubits:
                            qml.IsingXY(phi=theta, wires=[pb, qb])
                # U_ZZ(-eps)
                for p in range(self.n_spatial - 1):
                    for q in range(p + 1, self.n_spatial):
                        gam = (-eps_val) * self._gamma_jastrow(p=p, q=q, b_vec=b_vec)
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
        # End of circuit; measurements are handled by the VQE driver.
