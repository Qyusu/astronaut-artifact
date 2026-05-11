from typing import Dict, List, Tuple, Optional, cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.

import math


class SPJCorePureGCDBphiOSMMRefined(BaseVQEAnsatz):
    """SPJ-Core-PureGC-DBφ-OS-MM (refined)

    Hardware-efficient, number-conserving layered ansatz with:
      - Dual low-rank occ–virt XY channels (A/B)
      - Thin oo/vv Givens patch
      - Seniority-zero pair channel with low-rank backbone + maximal-matching overlay
      - Commuting global ZZ Jastrow (low-rank) and onsite singlet
      - Single pure gate-reuse XY–ZZ commutator per layer

    Design is device/topology agnostic and independent of the number of qubits; it derives all
    structures from the Hamiltonian sizes and user-set hyperparameters.

    Args:
        device: logical device
        hamiltonian: MolecularHamiltonian (only allowed get_* methods are used)
        L (int): number of layers (default 2)
        eta_ov (float): occ–virt Frobenius retention target (used only to select conservative ranks; default 0.999)
        eta_pair (float): pair Frobenius retention target (default 0.999)
        tau_J (float): Cholesky tolerance proxy for ZZ rank (default 1e-6)
        rank_cap_factor (int): soft cap helper for ranks; effective caps are enforced per manifold (default 4)
        enable_noization (bool): placeholder knob for NOization preprocessing (classical; no-op here). Default False.
        r_oo (Optional[int]): override rank for oo patch (default None -> auto)
        r_vv (Optional[int]): override rank for vv patch (default None -> auto)
        r_A (Optional[int]): override rank for XY A (default None -> auto)
        r_B (Optional[int]): override rank for XY B (default None -> auto)
        r_pair (Optional[int]): override rank for pair channel (default None -> auto)
        r_J (Optional[int]): override rank for ZZ Jastrow (default None -> auto)
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        L: int = 2,
        eta_ov: float = 0.999,
        eta_pair: float = 0.999,
        tau_J: float = 1e-6,
        rank_cap_factor: int = 4,
        enable_noization: bool = False,
        r_oo: Optional[int] = None,
        r_vv: Optional[int] = None,
        r_A: Optional[int] = None,
        r_B: Optional[int] = None,
        r_pair: Optional[int] = None,
        r_J: Optional[int] = None,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # Core sizes (allowed methods only)
        self.n_qubits: int = self.hamiltonian.get_n_qubits()
        self.electrons: int = self.hamiltonian.get_electrons()
        # Assume spin-orbital mapping with alpha first, then beta
        self.n_spatial: int = max(1, self.n_qubits // 2)

        # Layer count
        self.L: int = max(1, int(L))

        # Occ/virt partition (closed-shell default; robust fallback for odd e-)
        self.n_occ_pairs: int = min(self.n_spatial, self.electrons // 2)
        self.n_virt_pairs: int = max(0, self.n_spatial - self.n_occ_pairs)
        self.has_virt: bool = self.n_virt_pairs > 0

        # Wire mapping helpers
        self.alpha_wires: List[int] = list(range(self.n_spatial))
        self.beta_wires: List[int] = list(range(self.n_spatial, 2 * self.n_spatial))

        # Hyperparameters (stored for reference)
        self.eta_ov: float = float(eta_ov)
        self.eta_pair: float = float(eta_pair)
        self.tau_J: float = float(tau_J)
        self.rank_cap_factor: int = int(rank_cap_factor)
        self.enable_noization: bool = bool(enable_noization)

        # Rank caps and auto heuristics
        cap_xy = min(
            self.rank_cap_factor,
            max(1, math.ceil(self.n_spatial / 8)),
            max(1, self.n_occ_pairs),
            max(1, self.n_virt_pairs) if self.has_virt else 1,
        )
        cap_pair = max(1, self.n_spatial)
        cap_J = max(1, self.n_spatial)

        # Auto ranks with conservative defaults
        self.R_oo: int = max(1, min(2, self.n_occ_pairs)) if self.n_occ_pairs > 1 else 0
        self.R_vv: int = max(1, min(2, self.n_virt_pairs)) if self.n_virt_pairs > 1 else 0
        self.R_A: int = (min(2, cap_xy) if self.has_virt and self.n_occ_pairs > 0 else 0)
        self.R_B: int = (min(2, cap_xy) if self.has_virt and self.n_occ_pairs > 0 else 0)
        self.R_pair: int = min(max(1, int(math.ceil(min(2, self.n_spatial)))) , cap_pair)
        # Practical ZZ rank: ~sqrt(N) capped by N
        self.R_J: int = min(max(1, int(math.ceil(self.n_spatial ** 0.5))), cap_J)

        # Apply overrides if provided (clamped to valid ranges)
        if r_oo is not None:
            self.R_oo = max(0, min(int(r_oo), self.n_occ_pairs))
        if r_vv is not None:
            self.R_vv = max(0, min(int(r_vv), self.n_virt_pairs))
        if r_A is not None:
            self.R_A = max(0, min(int(r_A), cap_xy))
        if r_B is not None:
            self.R_B = max(0, min(int(r_B), cap_xy))
        if r_pair is not None:
            self.R_pair = max(1, min(int(r_pair), cap_pair))
        if r_J is not None:
            self.R_J = max(1, min(int(r_J), cap_J))

        # Precompute deterministic orthonormal bases (DCT-like) for low-rank fields
        # Shapes noted in comments
        self.UA_occ = self._dct_basis(self.n_occ_pairs, self.R_A)  # (n_occ, R_A)
        self.VA_virt = self._dct_basis(self.n_virt_pairs, self.R_A)  # (n_virt, R_A)
        self.UB_occ = self._sine_basis(self.n_occ_pairs, self.R_B)  # (n_occ, R_B) (orthogonal flavor)
        self.VB_virt = self._sine_basis(self.n_virt_pairs, self.R_B)  # (n_virt, R_B)
        # oo/vv patch bases
        self.OO_basis = self._dct_basis(self.n_occ_pairs, self.R_oo)
        self.VV_basis = self._dct_basis(self.n_virt_pairs, self.R_vv)
        # Pair backbone factors on spatial orbitals
        self.S_pair = self._dct_basis(self.n_spatial, self.R_pair)  # (n_spatial, R_pair)
        # Jastrow Cholesky-like factors on spatial orbitals
        self.L_J = self._dct_basis(self.n_spatial, self.R_J)  # (n_spatial, R_J)

        # Maximal matching edges on spatial orbitals: (0,1),(2,3),...
        self.matching_edges: List[Tuple[int, int]] = []
        for p in range(0, self.n_spatial - 1, 2):
            self.matching_edges.append((p, p + 1))
        self.mm_count: int = len(self.matching_edges)

        # Per-layer parameter accounting
        # XY A,B: 2*R + phi0 per channel
        xy_params = (2 * self.R_A + 1) + (2 * self.R_B + 1) if self.has_virt and self.n_occ_pairs > 0 else 0
        patch_params = (self.R_oo + self.R_vv)
        pair_params = (self.R_pair + self.mm_count + 1)  # c_k, delta_kappa on matching, phi_pair
        zz_params = self.R_J  # global ZZ low-rank weights
        onsite_params = 1  # single tied onsite strength per layer
        gc_params = 1  # epsilon per layer

        self.params_per_layer: int = xy_params + patch_params + pair_params + zz_params + onsite_params + gc_params
        self.n_params: int = self.L * self.params_per_layer

    # --------------------------
    # Basis helpers (deterministic orthonormal columns)
    # --------------------------
    def _dct_basis(self, n: int, r: int) -> qml.numpy.ndarray:
        if n <= 0 or r <= 0:
            return qml.numpy.zeros((max(n, 0), 0))
        R = min(r, n)
        B = qml.numpy.zeros((n, R))
        for k in range(R):
            for i in range(n):
                # use math.cos to avoid numpy subclass wrap warnings
                val = math.cos(math.pi * (i + 0.5) * k / n)
                B[i, k] = val
        # Orthonormalize columns
        for k in range(R):
            col = B[:, k]
            norm = qml.numpy.sqrt(qml.numpy.sum(col * col))
            if norm > 1e-12:
                B[:, k] = col / norm
        return B

    def _sine_basis(self, n: int, r: int) -> qml.numpy.ndarray:
        if n <= 0 or r <= 0:
            return qml.numpy.zeros((max(n, 0), 0))
        R = min(r, n)
        B = qml.numpy.zeros((n, R))
        for k in range(R):
            for i in range(n):
                # use math.sin to avoid numpy subclass wrap warnings
                val = math.sin(math.pi * (i + 1) * (k + 1) / (n + 1))
                B[i, k] = val
        # Orthonormalize columns
        for k in range(R):
            col = B[:, k]
            norm = qml.numpy.sqrt(qml.numpy.sum(col * col))
            if norm > 1e-12:
                B[:, k] = col / norm
        return B

    # --------------------------
    # Parameter unpacking per layer
    # --------------------------
    def _unpack_layer_params(self, params: qml.numpy.ndarray, layer: int) -> Dict[str, qml.numpy.ndarray]:
        base = layer * self.params_per_layer
        idx = base

        out: Dict[str, qml.numpy.ndarray] = {}

        # XY channels
        if self.has_virt and self.n_occ_pairs > 0 and (self.R_A + self.R_B) > 0:
            # A
            out["aA"] = params[idx : idx + self.R_A]
            idx += self.R_A
            out["fA"] = params[idx : idx + self.R_A]
            idx += self.R_A
            out["phi0A"] = params[idx : idx + 1]
            idx += 1
            # B
            out["aB"] = params[idx : idx + self.R_B]
            idx += self.R_B
            out["fB"] = params[idx : idx + self.R_B]
            idx += self.R_B
            out["phi0B"] = params[idx : idx + 1]
            idx += 1
        else:
            out["aA"] = qml.numpy.zeros((0,))
            out["fA"] = qml.numpy.zeros((0,))
            out["phi0A"] = qml.numpy.zeros((1,))
            out["aB"] = qml.numpy.zeros((0,))
            out["fB"] = qml.numpy.zeros((0,))
            out["phi0B"] = qml.numpy.zeros((1,))

        # oo/vv patch
        out["dOO"] = params[idx : idx + self.R_oo]
        idx += self.R_oo
        out["dVV"] = params[idx : idx + self.R_vv]
        idx += self.R_vv

        # Pair
        out["c_pair"] = params[idx : idx + self.R_pair]
        idx += self.R_pair
        out["phi_pair"] = params[idx : idx + 1]
        idx += 1
        out["delta_kappa"] = params[idx : idx + self.mm_count]
        idx += self.mm_count

        # ZZ Jastrow
        out["bJ"] = params[idx : idx + self.R_J]
        idx += self.R_J

        # Onsite
        out["zeta"] = params[idx : idx + 1]
        idx += 1

        # GC epsilon
        out["eps"] = params[idx : idx + 1]
        idx += 1

        return out

    # --------------------------
    # Gate blocks
    # --------------------------
    def _apply_xy_channels(self, P: Dict[str, qml.numpy.ndarray], scale: float = 1.0) -> None:
        if not (self.has_virt and self.n_occ_pairs > 0 and (self.R_A + self.R_B) > 0):
            return
        occ_idx = list(range(self.n_occ_pairs))
        virt_idx = list(range(self.n_occ_pairs, self.n_spatial))

        def apply_channel(a_vec, f_vec, phi0_scalar, U_occ, V_virt):
            if a_vec.size == 0:
                return
            # spin-conserving: apply within alpha and beta manifolds
            for s in (0, 1):  # 0->alpha,1->beta
                wires_s = self.alpha_wires if s == 0 else self.beta_wires
                for p in occ_idx:
                    for q in virt_idx:
                        # Low-rank field value for this pair
                        theta = 0.0
                        ph = phi0_scalar[0]
                        for r in range(a_vec.size):
                            u = U_occ[p, r]
                            v = V_virt[q - self.n_occ_pairs, r]
                            theta = theta + a_vec[r] * u * v
                            ph = ph + f_vec[r] * u * v
                        # Apply local Z phase skew then XY (always apply; zeros are no-ops)
                        i = wires_s[p]
                        j = wires_s[q]
                        qml.RZ(phi=scale * ph, wires=i)
                        qml.RZ(phi=-scale * ph, wires=j)
                        qml.IsingXY(phi=scale * theta, wires=[i, j])

        apply_channel(P["aA"], P["fA"], P["phi0A"], self.UA_occ, self.VA_virt)
        apply_channel(P["aB"], P["fB"], P["phi0B"], self.UB_occ, self.VB_virt)

    def _apply_oo_vv_patches(self, P: Dict[str, qml.numpy.ndarray], scale: float = 1.0) -> None:
        # oo patch among occupied orbitals (neighbors) in each spin manifold
        if self.R_oo > 0 and self.n_occ_pairs > 1:
            for s in (0, 1):
                wires_s = self.alpha_wires if s == 0 else self.beta_wires
                for p in range(self.n_occ_pairs - 1):
                    q = p + 1
                    angle = 0.0
                    for r in range(self.R_oo):
                        angle = angle + P["dOO"][r] * self.OO_basis[p, r] * self.OO_basis[q, r]
                    qml.IsingXY(phi=scale * angle, wires=[wires_s[p], wires_s[q]])
        # vv patch among virtual orbitals (neighbors)
        if self.R_vv > 0 and self.n_virt_pairs > 1:
            for s in (0, 1):
                wires_s = self.alpha_wires if s == 0 else self.beta_wires
                base = self.n_occ_pairs
                for p in range(self.n_virt_pairs - 1):
                    i = base + p
                    j = base + p + 1
                    angle = 0.0
                    for r in range(self.R_vv):
                        angle = angle + P["dVV"][r] * self.VV_basis[p, r] * self.VV_basis[p + 1, r]
                    qml.IsingXY(phi=scale * angle, wires=[wires_s[i], wires_s[j]])

    def _apply_pair_channel(self, P: Dict[str, qml.numpy.ndarray], scale: float = 1.0) -> None:
        # Seniority-zero pair exchange approximated by synchronized alpha/beta XY along spatial pairs
        phi_pair = P["phi_pair"][0] if P["phi_pair"].size > 0 else 0.0

        # Overlay map for maximal matching edges
        delta_map: Dict[Tuple[int, int], float] = {}
        for t, e in enumerate(self.matching_edges):
            delta_map[e] = P["delta_kappa"][t] if P["delta_kappa"].size > t else 0.0

        # Low-rank backbone contribution
        def kappa(p: int, q: int):
            val = 0.0
            for k in range(self.R_pair):
                val = val + P["c_pair"][k] * self.S_pair[p, k] * self.S_pair[q, k]
            if (p, q) in delta_map:
                val = val + delta_map[(p, q)]
            return val

        # Apply over all unordered spatial pairs (p<q)
        for p in range(self.n_spatial):
            for q in range(p + 1, self.n_spatial):
                kpq = kappa(p, q)
                a_i, a_j = self.alpha_wires[p], self.alpha_wires[q]
                b_i, b_j = self.beta_wires[p], self.beta_wires[q]
                # local number-phase echo (simple RZ skew)
                qml.RZ(phi=scale * phi_pair, wires=a_i)
                qml.RZ(phi=scale * phi_pair, wires=b_i)
                qml.RZ(phi=-scale * phi_pair, wires=a_j)
                qml.RZ(phi=-scale * phi_pair, wires=b_j)
                # synchronized alpha/beta XY as pair-exchange surrogate
                qml.IsingXY(phi=scale * kpq, wires=[a_i, a_j])
                qml.IsingXY(phi=scale * kpq, wires=[b_i, b_j])

    def _apply_global_zz(self, P: Dict[str, qml.numpy.ndarray], scale: float = 1.0) -> None:
        # Commuting global ZZ using low-rank factors on spatial indices
        def gamma(sp_i: int, sp_j: int):
            val = 0.0
            for t in range(self.R_J):
                val = val + P["bJ"][t] * self.L_J[sp_i, t] * self.L_J[sp_j, t]
            return val

        all_wires = self.alpha_wires + self.beta_wires
        # map wire -> spatial index
        def sp(w: int) -> int:
            return w if w < self.n_spatial else (w - self.n_spatial)

        nW = len(all_wires)
        for u in range(nW):
            for v in range(u + 1, nW):
                guv = gamma(sp(all_wires[u]), sp(all_wires[v]))
                qml.IsingZZ(phi=scale * guv, wires=[all_wires[u], all_wires[v]])

    def _apply_onsite(self, P: Dict[str, qml.numpy.ndarray], scale: float = 1.0) -> None:
        zeta = P["zeta"][0] if P["zeta"].size > 0 else 0.0
        for p in range(self.n_spatial):
            qml.IsingZZ(phi=scale * zeta, wires=[self.alpha_wires[p], self.beta_wires[p]])

    # --------------------------
    # Circuit
    # --------------------------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the SPJ-Core-PureGC-DBφ-OS-MM (refined) ansatz circuit.

        Args:
            params (qml.numpy.ndarray): flat parameter vector of shape (n_params,).
                Do not reassign or modify 'params' itself. Access by index only.
        """
        # Prepare Hartree-Fock reference (closed-shell default)
        # Fill alpha/beta pairs first; if odd electron, place extra alpha
        for p in range(self.n_occ_pairs):
            qml.PauliX(wires=self.alpha_wires[p])
            qml.PauliX(wires=self.beta_wires[p])
        if self.electrons % 2 == 1 and self.n_occ_pairs < self.n_spatial:
            qml.PauliX(wires=self.alpha_wires[self.n_occ_pairs])

        # Optional NOization is classical preprocessing; circuit remains unchanged here

        # Layered architecture
        for ell in range(self.L):
            P = self._unpack_layer_params(params=params, layer=ell)

            # Base unitaries
            self._apply_xy_channels(P=P, scale=1.0)
            self._apply_oo_vv_patches(P=P, scale=1.0)
            self._apply_pair_channel(P=P, scale=1.0)
            self._apply_global_zz(P=P, scale=1.0)
            self._apply_onsite(P=P, scale=1.0)

            # Gate-reuse XY–ZZ commutator
            eps = P["eps"][0] if P["eps"].size > 0 else 0.0
            if not (isinstance(eps, float) and eps == 0.0):
                # U_XY,total(+eps)
                self._apply_xy_channels(P=P, scale=eps)
                # U_ZZ(+eps) (global ZZ only)
                self._apply_global_zz(P=P, scale=eps)
                # U_XY,total(-eps)
                self._apply_xy_channels(P=P, scale=(-1) * eps)
                # U_ZZ(-eps)
                self._apply_global_zz(P=P, scale=(-1) * eps)

        # No measurements here (handled by the VQE wrapper)
