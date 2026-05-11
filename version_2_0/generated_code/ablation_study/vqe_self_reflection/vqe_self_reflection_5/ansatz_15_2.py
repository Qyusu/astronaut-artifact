from typing import Dict, List, Tuple, Optional, cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.

import math
import warnings

# Suppress deprecation warnings originating from third-party array wrappers (NumPy 2.x)
warnings.filterwarnings(
    "ignore",
    message="__array_wrap__ must accept context and return_scalar arguments",
    category=DeprecationWarning,
)


class SPJCorePureGCDBphiOSMMNormGuardV2(BaseVQEAnsatz):
    """SPJ-Core-PureGC-DBφ-OS-MM (NormGuard Init) — refined v2

    Dual low-rank occ–virt XY (A,B), thin oo/vv Givens patch, pair channel with
    low-rank + degree-1 maximal-matching overlay, commuting global ZZ Jastrow and onsite ZZ,
    and a single gate-reuse commutator U_gc per layer. Symmetry-preserving (N,Sz), O(N^2) scaling,
    device/topology agnostic. Includes deterministic NormGuard initialization vector.

    Args:
        device: logical device
        hamiltonian: MolecularHamiltonian
        L: number of layers (default 2)
        eta_ov: retained fraction for occ–virt rank auto selection (default 0.999)
        eta_pair: retained fraction for pair rank auto selection (default 0.999)
        tau_J: tolerance proxy for ZZ rank selection (default 1e-6)
        rank_cap_factor: cap helper for occ–virt ranks (default 4)
        enable_noization: placeholder flag for classical NOization preprocessing (no-op in circuit)
        r_oo, r_vv, r_A, r_B, r_pair, r_J: optional rank overrides (default None -> auto)
        p_min: participation pruning threshold (default 1e-3; placeholder without classical data)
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
        p_min: float = 1e-3,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # Sizes via allowed API only
        self.n_qubits: int = self.hamiltonian.get_n_qubits()
        self.electrons: int = self.hamiltonian.get_electrons()
        self.n_spatial: int = max(1, self.n_qubits // 2)

        # Layer count
        self.L: int = max(1, int(L))

        # Closed-shell default partition
        self.n_occ_pairs: int = min(self.n_spatial, self.electrons // 2)
        self.n_virt_pairs: int = max(0, self.n_spatial - self.n_occ_pairs)
        self.has_virt: bool = self.n_virt_pairs > 0 and self.n_occ_pairs > 0

        # Wire maps (JW-style logical ordering: alpha [0..n-1], beta [n..2n-1])
        self.alpha_wires: List[int] = list(range(self.n_spatial))
        self.beta_wires: List[int] = list(range(self.n_spatial, 2 * self.n_spatial))

        # Hyperparameters
        self.eta_ov: float = float(eta_ov)
        self.eta_pair: float = float(eta_pair)
        self.tau_J: float = float(tau_J)
        self.rank_cap_factor: int = int(rank_cap_factor)
        self.enable_noization: bool = bool(enable_noization)
        self.p_min: float = float(p_min)

        # Auto rank caps
        cap_xy = min(
            self.rank_cap_factor,
            max(1, math.ceil(self.n_spatial / 8)),
            max(1, self.n_occ_pairs),
            max(1, self.n_virt_pairs) if self.has_virt else 1,
        )
        cap_pair = max(1, self.n_spatial)
        cap_J = max(1, self.n_spatial)

        # Default auto ranks (conservative, ACA-style placeholders without classical integrals)
        self.R_oo: int = max(0, min(2, self.n_occ_pairs - 1))
        self.R_vv: int = max(0, min(2, self.n_virt_pairs - 1))
        self.R_A: int = (min(2, cap_xy) if self.has_virt else 0)
        self.R_B: int = (min(2, cap_xy) if self.has_virt else 0)
        self.R_pair: int = max(1, min(2, cap_pair))
        self.R_J: int = max(1, min(int(math.ceil(self.n_spatial ** 0.5)), cap_J))

        # Apply overrides
        if r_oo is not None:
            self.R_oo = max(0, min(int(r_oo), max(0, self.n_occ_pairs - 1)))
        if r_vv is not None:
            self.R_vv = max(0, min(int(r_vv), max(0, self.n_virt_pairs - 1)))
        if r_A is not None:
            self.R_A = max(0, min(int(r_A), cap_xy))
        if r_B is not None:
            self.R_B = max(0, min(int(r_B), cap_xy))
        if r_pair is not None:
            self.R_pair = max(1, min(int(r_pair), cap_pair))
        if r_J is not None:
            self.R_J = max(1, min(int(r_J), cap_J))

        # Deterministic orthonormal mode bases (DCT/sine proxies)
        self.UA_occ = self._dct_basis(self.n_occ_pairs, self.R_A)
        self.VA_virt = self._dct_basis(self.n_virt_pairs, self.R_A)
        self.UB_occ = self._sine_basis(self.n_occ_pairs, self.R_B)
        self.VB_virt = self._sine_basis(self.n_virt_pairs, self.R_B)
        self.OO_basis = self._dct_basis(self.n_occ_pairs, self.R_oo)
        self.VV_basis = self._dct_basis(self.n_virt_pairs, self.R_vv)
        self.S_pair = self._dct_basis(self.n_spatial, self.R_pair)
        self.L_J = self._dct_basis(self.n_spatial, self.R_J)

        # Maximal matching on spatial orbitals: (0,1),(2,3),...
        self.matching_edges: List[Tuple[int, int]] = [(p, p + 1) for p in range(0, self.n_spatial - 1, 2)]
        self.mm_count: int = len(self.matching_edges)

        # Parameter accounting per layer
        xy_params = 0
        if self.has_virt and (self.R_A + self.R_B) > 0:
            xy_params = (2 * self.R_A + 1) + (2 * self.R_B + 1)  # a,f + phi0 per channel
        patch_params = self.R_oo + self.R_vv
        pair_params = self.R_pair + 1 + self.mm_count  # c_pair + phi_pair + deltas
        zz_params = self.R_J
        onsite_params = 1
        gc_params = 1  # epsilon
        self.params_per_layer: int = xy_params + patch_params + pair_params + zz_params + onsite_params + gc_params
        self.n_params: int = self.L * self.params_per_layer

        # NormGuard default initialization vector (deterministic)
        self.default_params: qml.numpy.ndarray = self._build_default_params()

    # --------------------------
    # Bases
    # --------------------------
    def _dct_basis(self, n: int, r: int) -> qml.numpy.ndarray:
        if n <= 0 or r <= 0:
            return qml.numpy.zeros((max(n, 0), 0))
        R = min(r, n)
        B = qml.numpy.zeros((n, R))
        for k in range(R):
            for i in range(n):
                B[i, k] = qml.numpy.cos(qml.numpy.pi * (i + 0.5) * k / n)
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
                B[i, k] = qml.numpy.sin(qml.numpy.pi * (i + 1) * (k + 1) / (n + 1))
        # Orthonormalize columns
        for k in range(R):
            col = B[:, k]
            norm = qml.numpy.sqrt(qml.numpy.sum(col * col))
            if norm > 1e-12:
                B[:, k] = col / norm
        return B

    # --------------------------
    # Param unpacking and bounded maps
    # --------------------------
    @staticmethod
    def _sigmoid(x):
        return 1.0 / (1.0 + qml.numpy.exp(-x))

    @staticmethod
    def _logit_from_value(x: float, lo: float, hi: float) -> float:
        # Inverse of y = lo + (hi-lo)*sigmoid(z)
        y = max(lo + 1e-12, min(hi - 1e-12, x))
        s = (y - lo) / (hi - lo)
        return math.log(s / (1.0 - s))

    def _phi0_from_raw(self, raw):
        # Clamp to [0.02, 0.12]
        return 0.02 + 0.10 * self._sigmoid(raw)

    def _eps_from_raw(self, raw):
        # Clamp to [0.18, 0.25]
        return 0.18 + 0.07 * self._sigmoid(raw)

    def _unpack_layer_params(self, params: qml.numpy.ndarray, layer: int) -> Dict[str, qml.numpy.ndarray]:
        base = layer * self.params_per_layer
        idx = base
        out: Dict[str, qml.numpy.ndarray] = {}

        if self.has_virt and (self.R_A + self.R_B) > 0:
            out["aA"] = params[idx : idx + self.R_A]
            idx += self.R_A
            out["fA"] = params[idx : idx + self.R_A]
            idx += self.R_A
            out["phi0A_raw"] = params[idx : idx + 1]
            idx += 1
            out["aB"] = params[idx : idx + self.R_B]
            idx += self.R_B
            out["fB"] = params[idx : idx + self.R_B]
            idx += self.R_B
            out["phi0B_raw"] = params[idx : idx + 1]
            idx += 1
        else:
            out["aA"] = qml.numpy.zeros((0,))
            out["fA"] = qml.numpy.zeros((0,))
            out["phi0A_raw"] = qml.numpy.zeros((1,))
            out["aB"] = qml.numpy.zeros((0,))
            out["fB"] = qml.numpy.zeros((0,))
            out["phi0B_raw"] = qml.numpy.zeros((1,))

        out["dOO"] = params[idx : idx + self.R_oo]
        idx += self.R_oo
        out["dVV"] = params[idx : idx + self.R_vv]
        idx += self.R_vv

        out["c_pair"] = params[idx : idx + self.R_pair]
        idx += self.R_pair
        out["phi_pair"] = params[idx : idx + 1]
        idx += 1
        out["delta_kappa"] = params[idx : idx + self.mm_count]
        idx += self.mm_count

        out["bJ"] = params[idx : idx + self.R_J]
        idx += self.R_J

        out["zeta"] = params[idx : idx + 1]
        idx += 1

        out["eps_raw"] = params[idx : idx + 1]
        idx += 1

        return out

    # --------------------------
    # Gate primitives
    # --------------------------
    def _apply_xy_channels(self, P: Dict[str, qml.numpy.ndarray], scale: float = 1.0) -> None:
        if not (self.has_virt and (self.R_A + self.R_B) > 0):
            return
        occ_idx = list(range(self.n_occ_pairs))
        virt_idx = list(range(self.n_occ_pairs, self.n_spatial))

        def apply_channel(a_vec, f_vec, phi0_raw, U_occ, V_virt):
            if a_vec.size == 0:
                return
            phi0 = self._phi0_from_raw(phi0_raw[0])
            for s in (0, 1):
                wires_s = self.alpha_wires if s == 0 else self.beta_wires
                for p in occ_idx:
                    for q in virt_idx:
                        theta = 0.0
                        phase = phi0
                        for r in range(a_vec.size):
                            u = float(U_occ[p, r]) if U_occ.shape[1] > 0 else 0.0
                            v = float(V_virt[q - self.n_occ_pairs, r]) if V_virt.shape[1] > 0 else 0.0
                            theta = theta + a_vec[r] * u * v
                            phase = phase + f_vec[r] * u * v
                        i = wires_s[p]
                        j = wires_s[q]
                        qml.RZ(phi=scale * phase, wires=i)
                        qml.RZ(phi=-scale * phase, wires=j)
                        qml.IsingXY(phi=scale * theta, wires=[i, j])

        apply_channel(P["aA"], P["fA"], P["phi0A_raw"], self.UA_occ, self.VA_virt)
        apply_channel(P["aB"], P["fB"], P["phi0B_raw"], self.UB_occ, self.VB_virt)

    def _apply_oo_vv_patches(self, P: Dict[str, qml.numpy.ndarray], scale: float = 1.0) -> None:
        if self.R_oo > 0 and self.n_occ_pairs > 1:
            for s in (0, 1):
                wires_s = self.alpha_wires if s == 0 else self.beta_wires
                for p in range(self.n_occ_pairs - 1):
                    q = p + 1
                    ang = 0.0
                    for r in range(self.R_oo):
                        ang = ang + P["dOO"][r] * float(self.OO_basis[p, r]) * float(self.OO_basis[q, r])
                    qml.IsingXY(phi=scale * ang, wires=[wires_s[p], wires_s[q]])
        if self.R_vv > 0 and self.n_virt_pairs > 1:
            base = self.n_occ_pairs
            for s in (0, 1):
                wires_s = self.alpha_wires if s == 0 else self.beta_wires
                for p in range(self.n_virt_pairs - 1):
                    i = base + p
                    j = base + p + 1
                    ang = 0.0
                    for r in range(self.R_vv):
                        ang = ang + P["dVV"][r] * float(self.VV_basis[p, r]) * float(self.VV_basis[p + 1, r])
                    qml.IsingXY(phi=scale * ang, wires=[wires_s[i], wires_s[j]])

    def _apply_pair_channel(self, P: Dict[str, qml.numpy.ndarray], scale: float = 1.0) -> None:
        phi_pair = P["phi_pair"][0] if P["phi_pair"].size > 0 else 0.0
        delta_map: Dict[Tuple[int, int], object] = {}
        for t, e in enumerate(self.matching_edges):
            delta_map[e] = P["delta_kappa"][t] if P["delta_kappa"].size > t else 0.0

        def kappa(p: int, q: int) -> object:
            val = 0.0
            for k in range(self.R_pair):
                val = val + P["c_pair"][k] * float(self.S_pair[p, k]) * float(self.S_pair[q, k])
            if (p, q) in delta_map:
                val = val + delta_map[(p, q)]
            return val

        for p in range(self.n_spatial):
            for q in range(p + 1, self.n_spatial):
                kpq = kappa(p, q)
                a_i, a_j = self.alpha_wires[p], self.alpha_wires[q]
                b_i, b_j = self.beta_wires[p], self.beta_wires[q]
                qml.RZ(phi=scale * phi_pair, wires=a_i)
                qml.RZ(phi=scale * phi_pair, wires=b_i)
                qml.RZ(phi=-scale * phi_pair, wires=a_j)
                qml.RZ(phi=-scale * phi_pair, wires=b_j)
                qml.IsingXY(phi=scale * kpq, wires=[a_i, a_j])
                qml.IsingXY(phi=scale * kpq, wires=[b_i, b_j])

    def _apply_global_zz(self, P: Dict[str, qml.numpy.ndarray], scale: float = 1.0) -> None:
        def gamma(sp_i: int, sp_j: int):
            val = 0.0
            for t in range(self.R_J):
                val = val + P["bJ"][t] * float(self.L_J[sp_i, t]) * float(self.L_J[sp_j, t])
            return val

        all_wires = self.alpha_wires + self.beta_wires
        def sp(w: int) -> int:
            return w if w < self.n_spatial else (w - self.n_spatial)

        for u in range(len(all_wires)):
            for v in range(u + 1, len(all_wires)):
                g = gamma(sp(all_wires[u]), sp(all_wires[v]))
                qml.IsingZZ(phi=scale * g, wires=[all_wires[u], all_wires[v]])

    def _apply_onsite(self, P: Dict[str, qml.numpy.ndarray], scale: float = 1.0) -> None:
        zeta = P["zeta"][0] if P["zeta"].size > 0 else 0.0
        for p in range(self.n_spatial):
            qml.IsingZZ(phi=scale * zeta, wires=[self.alpha_wires[p], self.beta_wires[p]])

    # --------------------------
    # Default parameter vector (NormGuard)
    # --------------------------
    def _build_default_params(self) -> qml.numpy.ndarray:
        vec = qml.numpy.zeros((self.n_params,))
        idx = 0
        # Target defaults per layer
        # a_min/a_max windows and recommended seeds
        a_seed = 0.03
        f_seed = 0.00
        phi0A_target = 0.085
        phi0B_target = 0.075
        phi_pair_target = 0.05
        zeta_target = 0.05
        eps_target = 0.20
        bJ_scale = 0.03 / max(1.0, math.sqrt(self.n_spatial))

        for _ in range(self.L):
            # XY A/B
            if self.has_virt and (self.R_A + self.R_B) > 0:
                # A channel
                for r in range(self.R_A):
                    vec[idx] = a_seed if r == 0 else 0.0
                    idx += 1
                for r in range(self.R_A):
                    vec[idx] = f_seed
                    idx += 1
                vec[idx] = self._logit_from_value(phi0A_target, 0.02, 0.12)
                idx += 1
                # B channel
                for r in range(self.R_B):
                    vec[idx] = a_seed if r == 0 else 0.0
                    idx += 1
                for r in range(self.R_B):
                    vec[idx] = f_seed
                    idx += 1
                vec[idx] = self._logit_from_value(phi0B_target, 0.02, 0.12)
                idx += 1
            # oo/vv patch
            for r in range(self.R_oo):
                vec[idx] = 0.02 if r == 0 else 0.0
                idx += 1
            for r in range(self.R_vv):
                vec[idx] = 0.02 if r == 0 else 0.0
                idx += 1
            # Pair
            for r in range(self.R_pair):
                vec[idx] = 0.03 if r == 0 else 0.0
                idx += 1
            vec[idx] = phi_pair_target
            idx += 1
            for _t in range(self.mm_count):
                vec[idx] = 0.0
                idx += 1
            # ZZ Jastrow
            for r in range(self.R_J):
                vec[idx] = bJ_scale
                idx += 1
            # Onsite
            vec[idx] = zeta_target
            idx += 1
            # GC epsilon (bounded via logistic)
            vec[idx] = self._logit_from_value(eps_target, 0.18, 0.25)
            idx += 1
        return vec

    # --------------------------
    # Circuit
    # --------------------------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Defines the SPJ-Core-PureGC-DBφ-OS-MM (NormGuard Init) — refined v2 ansatz.

        Args:
            params (qml.numpy.ndarray): flat vector of shape (n_params,).
                Access by index only; do not modify or reassign.
        """
        # Hartree–Fock reference preparation
        for p in range(self.n_occ_pairs):
            qml.PauliX(wires=self.alpha_wires[p])
            qml.PauliX(wires=self.beta_wires[p])
        if self.electrons % 2 == 1 and self.n_occ_pairs < self.n_spatial:
            qml.PauliX(wires=self.alpha_wires[self.n_occ_pairs])

        # Layered structure
        for ell in range(self.L):
            P = self._unpack_layer_params(params=params, layer=ell)

            # Base unitaries
            self._apply_xy_channels(P=P, scale=1.0)
            self._apply_oo_vv_patches(P=P, scale=1.0)
            self._apply_pair_channel(P=P, scale=1.0)
            self._apply_global_zz(P=P, scale=1.0)
            self._apply_onsite(P=P, scale=1.0)

            # Gate-reuse commutator: XY_total(+eps)·ZZ(+eps)·XY_total(-eps)·ZZ(-eps)
            eps = self._eps_from_raw(P["eps_raw"][0]) if P["eps_raw"].size > 0 else 0.0
            if eps != 0.0:
                self._apply_xy_channels(P=P, scale=eps)
                self._apply_global_zz(P=P, scale=eps)
                self._apply_xy_channels(P=P, scale=-eps)
                self._apply_global_zz(P=P, scale=-eps)

        # No measurements here; handled externally
