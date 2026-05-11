from typing import cast, Dict, Tuple, List

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.

import math
from typing import Optional
import warnings

# Suppress DeprecationWarning from NumPy about __array_wrap__ in upstream autograd types
warnings.filterwarnings(
    "ignore",
    category=DeprecationWarning,
    message="__array_wrap__ must accept context and return_scalar arguments",
)


class SPJCoreDBphiOSMMLeanInitRefinedV2(BaseVQEAnsatz):
    """SPJ-Core-DBφ-OS-MM (LeanInit) — Refined v2 ansatz.

    Number- and Sz-conserving layered ansatz with dual-basis occ–virt fSim blocks,
    thin oo/vv Givens patch, phase-shifted seniority-zero pair hopping + maximal matching overlay,
    global ZZ Jastrow, on-site Jastrow, and a single XY–ZZ commutator macro-step per layer.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        L: int = 2,
        eta_ov: float = 0.999,
        eta_pair: float = 0.999,
        tau_J: float = 1e-6,
        phi0_A: float = 0.08,
        phi0_B: float = 0.06,
        pair_phase_default: float = 0.25,
        epsilon0: float = 0.20,
        rank_cap: Optional[int] = None,
        use_su2_enhancement: bool = False,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # System sizes via allowed getters
        self.n_qubits: int = int(self.hamiltonian.get_n_qubits())
        self.n_elec: int = int(self.hamiltonian.get_electrons())
        self.n_spatial: int = max(1, self.n_qubits // 2)
        self.n_alpha: int = (self.n_elec + 1) // 2
        self.n_beta: int = self.n_elec // 2

        # Hyperparameters (independent of number of qubits)
        self.L: int = max(1, int(L))
        self.eta_ov: float = float(eta_ov)
        self.eta_pair: float = float(eta_pair)
        self.tau_J: float = float(tau_J)
        self.phi0_A: float = float(phi0_A)
        self.phi0_B: float = float(phi0_B)
        self.pair_phase_default: float = float(pair_phase_default)
        self.epsilon0: float = float(epsilon0)
        self.use_su2_enhancement: bool = bool(use_su2_enhancement)

        # Rank caps with safe defaults
        default_rank_cap = max(1, min(4, self.n_spatial))
        self.rank_cap: int = default_rank_cap if rank_cap is None else max(1, int(rank_cap))

        # Occupied/virtual counts per spin (spatial partition)
        self.n_occ_a: int = min(self.n_alpha, self.n_spatial)
        self.n_occ_b: int = min(self.n_beta, self.n_spatial)
        self.n_virt_a: int = max(0, self.n_spatial - self.n_occ_a)
        self.n_virt_b: int = max(0, self.n_spatial - self.n_occ_b)

        # Heuristic low-rank dimensions (size-aware, LeanInit profile)
        def _rank_ov(n_occ: int, n_virt: int) -> int:
            if min(n_occ, n_virt) <= 0:
                return 0
            return min(self.rank_cap, min(3, max(1, min(n_occ, n_virt))))

        self.RA: int = max(_rank_ov(self.n_occ_a, self.n_virt_a), _rank_ov(self.n_occ_b, self.n_virt_b))
        self.RB: int = max(0, min(self.rank_cap, max(0, self.RA - 1)))
        self.R_pair: int = 0 if self.n_spatial < 2 else min(self.rank_cap, 3, self.n_spatial)
        self.R_J: int = 0 if self.n_qubits < 2 else min(self.rank_cap, 3, self.n_qubits)

        # Maximal-matching edges on spatial graph (degree-1 overlay)
        self.match_edges: List[Tuple[int, int]] = [(p, p + 1) for p in range(0, self.n_spatial - 1, 2)]
        self.n_match: int = len(self.match_edges)
        self.match_index: Dict[Tuple[int, int], int] = {e: i for i, e in enumerate(self.match_edges)}

        # Deterministic orthonormal-like bases (sine/cosine) to emulate low-rank factors
        def sine_basis(m: int, r: int):
            if r <= 0 or m <= 0:
                return qml.numpy.zeros((m, 0))
            i = qml.numpy.arange(1, m + 1)[:, None]
            k = qml.numpy.arange(1, r + 1)[None, :]
            norm = qml.numpy.sqrt(2.0 / (m + 1.0))
            return norm * qml.numpy.sin(math.pi * i * k / (m + 1.0))

        def dct2_basis(m: int, r: int):
            if r <= 0 or m <= 0:
                return qml.numpy.zeros((m, 0))
            i = qml.numpy.arange(0, m)[:, None]
            k = qml.numpy.arange(1, r + 1)[None, :]
            norm = qml.numpy.sqrt(2.0 / m)
            return norm * qml.numpy.cos(math.pi * (i + 0.5) * k / m)

        # Dual bases for A (sine) and B (cosine), spin channels tied
        self.UA_occ_a = sine_basis(self.n_occ_a, self.RA)
        self.VA_virt_a = sine_basis(self.n_virt_a, self.RA)
        self.UB_occ_a = dct2_basis(self.n_occ_a, self.RB)
        self.VB_virt_a = dct2_basis(self.n_virt_a, self.RB)
        self.UA_occ_b = sine_basis(self.n_occ_b, self.RA)
        self.VA_virt_b = sine_basis(self.n_virt_b, self.RA)
        self.UB_occ_b = dct2_basis(self.n_occ_b, self.RB)
        self.VB_virt_b = dct2_basis(self.n_virt_b, self.RB)

        # Pair-hopping spatial basis and Jastrow basis
        self.S_pair = sine_basis(self.n_spatial, self.R_pair)
        self.L_jast = sine_basis(self.n_qubits, self.R_J)

        # Wire maps (interleaved JW: alpha=2p, beta=2p+1)
        self.occ_a_wires = [2 * p for p in range(self.n_occ_a)]
        self.virt_a_wires = [2 * p for p in range(self.n_occ_a, self.n_spatial)]
        self.occ_b_wires = [2 * p + 1 for p in range(self.n_occ_b)]
        self.virt_b_wires = [2 * p + 1 for p in range(self.n_occ_b, self.n_spatial)]

        # Neighbor pairs for oo/vv patches
        self.oo_a_pairs = [(self.occ_a_wires[i], self.occ_a_wires[i + 1]) for i in range(max(0, self.n_occ_a - 1))]
        self.vv_a_pairs = [(self.virt_a_wires[i], self.virt_a_wires[i + 1]) for i in range(max(0, self.n_virt_a - 1))]
        self.oo_b_pairs = [(self.occ_b_wires[i], self.occ_b_wires[i + 1]) for i in range(max(0, self.n_occ_b - 1))]
        self.vv_b_pairs = [(self.virt_b_wires[i], self.virt_b_wires[i + 1]) for i in range(max(0, self.n_virt_b - 1))]

        # Ov connectivity lists with coefficient indices
        self.ov_a_pairs: List[Tuple[int, int, int, int]] = []  # (wire_occ, wire_virt, i_occ, j_virt)
        for i_occ, wo in enumerate(self.occ_a_wires):
            for j_virt, wv in enumerate(self.virt_a_wires):
                self.ov_a_pairs.append((wo, wv, i_occ, j_virt))
        self.ov_b_pairs: List[Tuple[int, int, int, int]] = []
        for i_occ, wo in enumerate(self.occ_b_wires):
            for j_virt, wv in enumerate(self.virt_b_wires):
                self.ov_b_pairs.append((wo, wv, i_occ, j_virt))

        # All spatial pairs for pair-hopping block
        self.spatial_pairs: List[Tuple[int, int]] = [(p, q) for p in range(self.n_spatial) for q in range(p + 1, self.n_spatial)]

        # Parameter bookkeeping per layer
        self._per_layer_slices = self._build_layer_slices()
        self.n_params = self.L * self._per_layer_slices["total"]

    def _build_layer_slices(self) -> Dict[str, int]:
        idx = 0
        # Low-rank coefficients for A
        self.slice_aA = (idx, idx + self.RA); idx += self.RA
        self.slice_fA = (idx, idx + self.RA); idx += self.RA
        # Low-rank coefficients for B
        self.slice_aB = (idx, idx + self.RB); idx += self.RB
        self.slice_fB = (idx, idx + self.RB); idx += self.RB
        # Thin oo/vv patch (one scalar each)
        self.slice_theta_oo = (idx, idx + 1); idx += 1
        self.slice_theta_vv = (idx, idx + 1); idx += 1
        # Pair-hopping LR + MM overlay + layer phase
        self.slice_c_pair = (idx, idx + self.R_pair); idx += self.R_pair
        self.slice_dkappa = (idx, idx + self.n_match); idx += self.n_match
        self.slice_phi_pair = (idx, idx + 1); idx += 1
        # Global Jastrow LR
        self.slice_bJ = (idx, idx + self.R_J); idx += self.R_J
        # On-site Jastrow (scalar)
        self.slice_zeta = (idx, idx + 1); idx += 1
        # Commutator amplitude per layer
        self.slice_eps = (idx, idx + 1); idx += 1
        # Optional SU(2) enhancement scalar
        if self.use_su2_enhancement:
            self.slice_su2 = (idx, idx + 1); idx += 1
        else:
            self.slice_su2 = (idx, idx)
        return {"total": idx}

    def _layer_param_view(self, params: qml.numpy.ndarray, ell: int) -> Dict[str, qml.numpy.ndarray]:
        base = ell * self._per_layer_slices["total"]
        def s(pair: Tuple[int, int]):
            return slice(base + pair[0], base + pair[1])
        view: Dict[str, qml.numpy.ndarray] = {
            "aA": params[s(self.slice_aA)],
            "fA": params[s(self.slice_fA)],
            "aB": params[s(self.slice_aB)],
            "fB": params[s(self.slice_fB)],
            "theta_oo": params[s(self.slice_theta_oo)][0] if self.slice_theta_oo[1] > self.slice_theta_oo[0] else 0.0,
            "theta_vv": params[s(self.slice_theta_vv)][0] if self.slice_theta_vv[1] > self.slice_theta_vv[0] else 0.0,
            "c_pair": params[s(self.slice_c_pair)],
            "dkappa": params[s(self.slice_dkappa)],
            "phi_pair": params[s(self.slice_phi_pair)][0] if self.slice_phi_pair[1] > self.slice_phi_pair[0] else self.pair_phase_default,
            "bJ": params[s(self.slice_bJ)],
            "zeta": params[s(self.slice_zeta)][0] if self.slice_zeta[1] > self.slice_zeta[0] else 0.0,
            "eps": params[s(self.slice_eps)][0] if self.slice_eps[1] > self.slice_eps[0] else self.epsilon0,
            "su2": params[s(self.slice_su2)][0] if self.slice_su2[1] > self.slice_su2[0] else 0.0,
        }
        return view

    def _apply_reference_hf(self) -> None:
        # Hartree–Fock reference in JW: fill lowest n_elec spin orbitals
        for w in range(min(self.n_elec, self.n_qubits)):
            qml.PauliX(wires=w)

    def _apply_ov_block(self, which: str, coefs_rot: qml.numpy.ndarray, coefs_phase: qml.numpy.ndarray, scale: float = 1.0) -> None:
        # fSim-like occ–virt: XY entanglers + ZZ phases
        if which == "A":
            U_occ_a, V_virt_a = self.UA_occ_a, self.VA_virt_a
            U_occ_b, V_virt_b = self.UA_occ_b, self.VA_virt_b
            phi0 = self.phi0_A
        else:
            U_occ_a, V_virt_a = self.UB_occ_a, self.VB_virt_a
            U_occ_b, V_virt_b = self.UB_occ_b, self.VB_virt_b
            phi0 = self.phi0_B

        R = coefs_rot.shape[0] if hasattr(coefs_rot, "shape") and len(coefs_rot.shape) > 0 else 0
        if R == 0:
            return

        # Alpha channel (tied parameters)
        for (wo, wv, i_occ, j_virt) in self.ov_a_pairs:
            u = U_occ_a[i_occ, :R]
            v = V_virt_a[j_virt, :R]
            theta = scale * qml.numpy.sum(coefs_rot[:R] * u * v)
            phi = scale * (phi0 + qml.numpy.sum(coefs_phase[:R] * u * v))
            if not qml.math.allclose(theta, 0.0):
                qml.IsingXY(phi=theta, wires=[wo, wv])
            if not qml.math.allclose(phi, 0.0):
                qml.IsingZZ(phi=phi, wires=[wo, wv])

        # Beta channel
        for (wo, wv, i_occ, j_virt) in self.ov_b_pairs:
            u = U_occ_b[i_occ, :R]
            v = V_virt_b[j_virt, :R]
            theta = scale * qml.numpy.sum(coefs_rot[:R] * u * v)
            phi = scale * (phi0 + qml.numpy.sum(coefs_phase[:R] * u * v))
            if not qml.math.allclose(theta, 0.0):
                qml.IsingXY(phi=theta, wires=[wo, wv])
            if not qml.math.allclose(phi, 0.0):
                qml.IsingZZ(phi=phi, wires=[wo, wv])

    def _apply_ov_total(self, aA: qml.numpy.ndarray, fA: qml.numpy.ndarray, aB: qml.numpy.ndarray, fB: qml.numpy.ndarray, scale: float = 1.0) -> None:
        if self.RA > 0:
            self._apply_ov_block("A", aA, fA, scale=scale)
        if self.RB > 0:
            self._apply_ov_block("B", aB, fB, scale=scale)

    def _apply_oo_vv_patch(self, theta_oo: float, theta_vv: float) -> None:
        # Thin Givens patch in oo and vv sectors, alpha/beta tied
        if not qml.math.allclose(theta_oo, 0.0):
            for (wa, wb) in self.oo_a_pairs:
                qml.IsingXY(phi=theta_oo, wires=[wa, wb])
            for (wa, wb) in self.oo_b_pairs:
                qml.IsingXY(phi=theta_oo, wires=[wa, wb])
        if not qml.math.allclose(theta_vv, 0.0):
            for (wa, wb) in self.vv_a_pairs:
                qml.IsingXY(phi=theta_vv, wires=[wa, wb])
            for (wa, wb) in self.vv_b_pairs:
                qml.IsingXY(phi=theta_vv, wires=[wa, wb])

    def _pair_kappa(self, c_pair: qml.numpy.ndarray, dkappa: qml.numpy.ndarray, p: int, q: int) -> float:
        R = c_pair.shape[0] if hasattr(c_pair, "shape") and len(c_pair.shape) > 0 else 0
        if R == 0 and self.n_match == 0:
            return 0.0
        val = 0.0
        if R > 0:
            s_p = self.S_pair[p, :R]
            s_q = self.S_pair[q, :R]
            val = qml.numpy.sum(c_pair[:R] * s_p * s_q)
        e = (p, q)
        if e in self.match_index:
            val = val + dkappa[self.match_index[e]]
        return val

    def _apply_pair_block(self, c_pair: qml.numpy.ndarray, dkappa: qml.numpy.ndarray, phi_layer: float) -> None:
        # Echoed, number- and Sz-conserving pair exchange across spatial pairs
        if (self.R_pair == 0) and (self.n_match == 0):
            return
        for (p, q) in self.spatial_pairs:
            wa_a, wb_a = 2 * p, 2 * q
            wa_b, wb_b = 2 * p + 1, 2 * q + 1
            kappa = self._pair_kappa(c_pair, dkappa, p, q)
            if qml.math.allclose(kappa, 0.0) and qml.math.allclose(phi_layer, 0.0):
                continue
            if not qml.math.allclose(kappa, 0.0):
                qml.IsingXY(phi=kappa, wires=[wa_a, wb_a])
                qml.IsingXY(phi=kappa, wires=[wa_b, wb_b])
            if not qml.math.allclose(phi_layer, 0.0):
                qml.IsingZZ(phi=phi_layer, wires=[wa_a, wb_a])
                qml.IsingZZ(phi=phi_layer, wires=[wa_b, wb_b])
            if not qml.math.allclose(kappa, 0.0):
                qml.IsingXY(phi=-kappa, wires=[wa_a, wb_a])
                qml.IsingXY(phi=-kappa, wires=[wa_b, wb_b])
            if not qml.math.allclose(phi_layer, 0.0):
                qml.IsingZZ(phi=-phi_layer, wires=[wa_a, wb_a])
                qml.IsingZZ(phi=-phi_layer, wires=[wa_b, wb_b])

    def _apply_global_jastrow(self, bJ: qml.numpy.ndarray, scale: float = 1.0) -> None:
        R = bJ.shape[0] if hasattr(bJ, "shape") and len(bJ.shape) > 0 else 0
        if R == 0 or self.n_qubits < 2:
            return
        for i in range(self.n_qubits):
            Li = self.L_jast[i, :R]
            for j in range(i + 1, self.n_qubits):
                Lj = self.L_jast[j, :R]
                phi = scale * qml.numpy.sum(bJ[:R] * Li * Lj)
                if not qml.math.allclose(phi, 0.0):
                    qml.IsingZZ(phi=phi, wires=[i, j])

    def _apply_onsite_jastrow(self, zeta: float) -> None:
        if self.n_qubits < 2 or qml.math.allclose(zeta, 0.0):
            return
        for p in range(self.n_spatial):
            a, b = 2 * p, 2 * p + 1
            if a < self.n_qubits and b < self.n_qubits:
                qml.IsingZZ(phi=zeta, wires=[a, b])

    def _apply_su2_enhancement(self, theta_su2: float) -> None:
        if not self.use_su2_enhancement or qml.math.allclose(theta_su2, 0.0):
            return
        for p in range(self.n_spatial - 2):
            a1, a2 = 2 * p, 2 * (p + 2)
            b1, b2 = 2 * p + 1, 2 * (p + 2) + 1
            if a2 < self.n_qubits:
                qml.IsingXY(phi=theta_su2, wires=[a1, a2])
            if b2 < self.n_qubits:
                qml.IsingXY(phi=theta_su2, wires=[b1, b2])

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the SPJ-Core-DBφ-OS-MM (LeanInit) — Refined v2 ansatz.

        Args:
            params (qml.numpy.ndarray): parameters to be optimized. Shape (n_params,).
                Note: params is updated externally; do not reassign.
        """
        # Prepare HF reference
        self._apply_reference_hf()

        # Layered structure
        for ell in range(self.L):
            p = self._layer_param_view(params, ell)

            # U_XY,ov^A and U_XY,ov^B
            self._apply_ov_total(p["aA"], p["fA"], p["aB"], p["fB"], scale=1.0)

            # U_XY,ovv_patch
            self._apply_oo_vv_patch(theta_oo=p["theta_oo"], theta_vv=p["theta_vv"]) 

            # U_pair^φ with MM overlay
            phi_layer = p["phi_pair"] if not qml.math.allclose(p["phi_pair"], 0.0) else self.pair_phase_default
            self._apply_pair_block(c_pair=p["c_pair"], dkappa=p["dkappa"], phi_layer=phi_layer)

            # U_ZZ (global Jastrow)
            self._apply_global_jastrow(bJ=p["bJ"], scale=1.0)

            # U_onsite (singlet Jastrow)
            self._apply_onsite_jastrow(zeta=p["zeta"]) 

            # Optional SU(2) enhancement (lean off by default)
            if self.use_su2_enhancement:
                self._apply_su2_enhancement(theta_su2=p["su2"]) 

            # U_gc(ε): single live XY–ZZ commutator macro-step
            eps = p["eps"] if not qml.math.allclose(p["eps"], 0.0) else self.epsilon0
            self._apply_ov_total(p["aA"], p["fA"], p["aB"], p["fB"], scale=eps)
            self._apply_global_jastrow(bJ=p["bJ"], scale=eps)
            self._apply_ov_total(p["aA"], p["fA"], p["aB"], p["fB"], scale=-eps)
            self._apply_global_jastrow(bJ=p["bJ"], scale=-eps)
