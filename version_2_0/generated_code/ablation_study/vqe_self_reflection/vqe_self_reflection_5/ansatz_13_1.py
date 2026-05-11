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

# Suppress known NumPy 2.0 deprecation warning from third-party ArrayBox wrappers
warnings.filterwarnings(
    "ignore",
    message="__array_wrap__ must accept context and return_scalar arguments",
    category=DeprecationWarning,
)


class SPJCoreDBphiOSMM(BaseVQEAnsatz):
    """SPJ-Core-DBφ-OS-MM ansatz.

    A hardware-efficient, low-rank, number- and Sz-conserving ansatz with
    dual-basis occ–virt fSim layers, phase-shifted pair hopping with maximal-matching
    overlay, global and on-site Jastrow factors, and a single live XY–ZZ commutator step.

    Hyperparameters have conservative defaults chosen to provide good trainability
    across a range of systems; all are independent of the number of qubits.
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
        epsilon0: float = 0.20,
        use_su2_enhancement: bool = False,
        rank_cap: Optional[int] = None,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # System sizes
        self.n_qubits: int = self.hamiltonian.get_n_qubits()
        self.n_elec: int = int(self.hamiltonian.get_electrons())
        self.n_spatial: int = max(1, self.n_qubits // 2)
        self.n_alpha: int = (self.n_elec + 1) // 2
        self.n_beta: int = self.n_elec // 2

        # Hyperparameters
        self.L: int = max(1, int(L))
        self.eta_ov: float = float(eta_ov)
        self.eta_pair: float = float(eta_pair)
        self.tau_J: float = float(tau_J)
        self.phi0_A: float = float(phi0_A)
        self.phi0_B: float = float(phi0_B)
        self.epsilon0: float = float(epsilon0)
        self.use_su2_enhancement: bool = bool(use_su2_enhancement)

        # Rank caps (automatic, independent of problem-specific matrices)
        default_rank_cap = max(1, min(4, self.n_spatial))
        if rank_cap is None:
            self.rank_cap: int = default_rank_cap
        else:
            self.rank_cap = max(1, int(rank_cap))

        # Occupied/virtual counts per spin channel (spatial decomposition)
        self.n_occ_a: int = min(self.n_alpha, self.n_spatial)
        self.n_occ_b: int = min(self.n_beta, self.n_spatial)
        self.n_virt_a: int = max(0, self.n_spatial - self.n_occ_a)
        self.n_virt_b: int = max(0, self.n_spatial - self.n_occ_b)

        # Low-rank dimensions derived from simple, size-aware heuristics
        def _rank_ov(n_occ: int, n_virt: int) -> int:
            if min(n_occ, n_virt) <= 0:
                return 0
            return min(self.rank_cap, min(3, max(1, min(n_occ, n_virt))))

        self.RA: int = max(_rank_ov(self.n_occ_a, self.n_virt_a), _rank_ov(self.n_occ_b, self.n_virt_b))
        self.RB: int = max(0, min(self.rank_cap, max(0, self.RA - 1)))

        # Pair-hopping low-rank
        self.R_pair: int = 0 if self.n_spatial < 2 else min(self.rank_cap, 3, self.n_spatial)

        # Global ZZ Jastrow rank
        self.R_J: int = 0 if self.n_qubits < 2 else min(self.rank_cap, 3, self.n_qubits)

        # Maximal matching size (spatial graph)
        self.match_edges: List[Tuple[int, int]] = [(p, p + 1) for p in range(0, self.n_spatial - 1, 2)]
        self.n_match: int = len(self.match_edges)
        self.match_index: Dict[Tuple[int, int], int] = {e: i for i, e in enumerate(self.match_edges)}

        # Precompute deterministic, orthonormal basis functions (sine/cosine)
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
            # Type-II DCT-like, columns orthonormal-ish for small r
            norm = qml.numpy.sqrt(2.0 / m)
            return norm * qml.numpy.cos(math.pi * (i + 0.5) * k / m)

        # Dual-basis for A (sine) and B (cosine) — occ/virt per spin
        self.UA_occ_a = sine_basis(self.n_occ_a, self.RA)
        self.VA_virt_a = sine_basis(self.n_virt_a, self.RA)
        self.UB_occ_a = dct2_basis(self.n_occ_a, self.RB)
        self.VB_virt_a = dct2_basis(self.n_virt_a, self.RB)

        self.UA_occ_b = sine_basis(self.n_occ_b, self.RA)
        self.VA_virt_b = sine_basis(self.n_virt_b, self.RA)
        self.UB_occ_b = dct2_basis(self.n_occ_b, self.RB)
        self.VB_virt_b = dct2_basis(self.n_virt_b, self.RB)

        # Pair-hopping spatial low-rank basis
        self.S_pair = sine_basis(self.n_spatial, self.R_pair)

        # Global Jastrow basis over all spin-orbitals (tied construction)
        self.L_jast = sine_basis(self.n_qubits, self.R_J)

        # Precompute index lists for wires (alpha: 2p, beta: 2p+1)
        self.occ_a_wires = [2 * p for p in range(self.n_occ_a)]
        self.virt_a_wires = [2 * p for p in range(self.n_occ_a, self.n_spatial)]
        self.occ_b_wires = [2 * p + 1 for p in range(self.n_occ_b)]
        self.virt_b_wires = [2 * p + 1 for p in range(self.n_occ_b, self.n_spatial)]

        # Oo/Vv neighbor lists per spin
        self.oo_a_pairs = [(self.occ_a_wires[i], self.occ_a_wires[i + 1]) for i in range(max(0, self.n_occ_a - 1))]
        self.vv_a_pairs = [(self.virt_a_wires[i], self.virt_a_wires[i + 1]) for i in range(max(0, self.n_virt_a - 1))]
        self.oo_b_pairs = [(self.occ_b_wires[i], self.occ_b_wires[i + 1]) for i in range(max(0, self.n_occ_b - 1))]
        self.vv_b_pairs = [(self.virt_b_wires[i], self.virt_b_wires[i + 1]) for i in range(max(0, self.n_virt_b - 1))]

        # Ov pair lists with indices for coefficient lookup
        self.ov_a_pairs: List[Tuple[int, int, int, int]] = []  # (wire_occ, wire_virt, i_occ, j_virt)
        for i_occ, wo in enumerate(self.occ_a_wires):
            for j_virt, wv in enumerate(self.virt_a_wires):
                self.ov_a_pairs.append((wo, wv, i_occ, j_virt))
        self.ov_b_pairs: List[Tuple[int, int, int, int]] = []
        for i_occ, wo in enumerate(self.occ_b_wires):
            for j_virt, wv in enumerate(self.virt_b_wires):
                self.ov_b_pairs.append((wo, wv, i_occ, j_virt))

        # Spatial pair list for pair hopping (all p<q)
        self.spatial_pairs: List[Tuple[int, int]] = [(p, q) for p in range(self.n_spatial) for q in range(p + 1, self.n_spatial)]

        # Parameter bookkeeping per layer
        self._per_layer_slices = self._build_layer_slices()
        self.n_params = self.L * self._per_layer_slices["total"]

    def _build_layer_slices(self) -> Dict[str, int]:
        idx = 0
        self.slice_aA = (idx, idx + self.RA); idx += self.RA
        self.slice_fA = (idx, idx + self.RA); idx += self.RA
        self.slice_aB = (idx, idx + self.RB); idx += self.RB
        self.slice_fB = (idx, idx + self.RB); idx += self.RB
        self.slice_theta_oo = (idx, idx + 1); idx += 1
        self.slice_theta_vv = (idx, idx + 1); idx += 1
        self.slice_c_pair = (idx, idx + self.R_pair); idx += self.R_pair
        self.slice_dkappa = (idx, idx + self.n_match); idx += self.n_match
        self.slice_phi_pair = (idx, idx + 1); idx += 1
        self.slice_bJ = (idx, idx + self.R_J); idx += self.R_J
        self.slice_zeta = (idx, idx + 1); idx += 1
        self.slice_eps = (idx, idx + 1); idx += 1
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
            "phi_pair": params[s(self.slice_phi_pair)][0] if self.slice_phi_pair[1] > self.slice_phi_pair[0] else 0.0,
            "bJ": params[s(self.slice_bJ)],
            "zeta": params[s(self.slice_zeta)][0] if self.slice_zeta[1] > self.slice_zeta[0] else 0.0,
            "eps": params[s(self.slice_eps)][0] if self.slice_eps[1] > self.slice_eps[0] else self.epsilon0,
            "su2": params[s(self.slice_su2)][0] if self.slice_su2[1] > self.slice_su2[0] else 0.0,
        }
        return view

    def _apply_reference_hf(self) -> None:
        # Jordan–Wigner HF filling: flip the first n_elec spin orbitals
        for w in range(min(self.n_elec, self.n_qubits)):
            qml.PauliX(wires=w)

    def _apply_ov_block(self, which: str, coefs_rot: qml.numpy.ndarray, coefs_phase: qml.numpy.ndarray, scale: float = 1.0) -> None:
        # which in {"A","B"}
        if which == "A":
            UA_occ_a, VA_virt_a = self.UA_occ_a, self.VA_virt_a
            UA_occ_b, VA_virt_b = self.UA_occ_b, self.VA_virt_b
            phi0 = self.phi0_A
        else:
            UA_occ_a, VA_virt_a = self.UB_occ_a, self.VB_virt_a
            UA_occ_b, VA_virt_b = self.UB_occ_b, self.VB_virt_b
            phi0 = self.phi0_B

        R = coefs_rot.shape[0] if hasattr(coefs_rot, "shape") and len(coefs_rot.shape) > 0 else 0
        if R == 0:
            return

        # Alpha channel
        for (wo, wv, i_occ, j_virt) in self.ov_a_pairs:
            u = UA_occ_a[i_occ, :R]
            v = VA_virt_a[j_virt, :R]
            theta = scale * qml.numpy.sum(coefs_rot[:R] * u * v)
            phi = scale * (phi0 + qml.numpy.sum(coefs_phase[:R] * u * v))
            if abs(theta) != 0.0:
                qml.IsingXY(phi=theta, wires=[wo, wv])
            if abs(phi) != 0.0:
                qml.IsingZZ(phi=phi, wires=[wo, wv])

        # Beta channel (tied parameters)
        for (wo, wv, i_occ, j_virt) in self.ov_b_pairs:
            u = UA_occ_b[i_occ, :R]
            v = VA_virt_b[j_virt, :R]
            theta = scale * qml.numpy.sum(coefs_rot[:R] * u * v)
            phi = scale * (phi0 + qml.numpy.sum(coefs_phase[:R] * u * v))
            if abs(theta) != 0.0:
                qml.IsingXY(phi=theta, wires=[wo, wv])
            if abs(phi) != 0.0:
                qml.IsingZZ(phi=phi, wires=[wo, wv])

    def _apply_oo_vv_patch(self, theta_oo: float, theta_vv: float) -> None:
        # One FSN-like round each for oo and vv, alpha/beta tied
        if abs(theta_oo) != 0.0:
            for (wa, wb) in self.oo_a_pairs:
                qml.IsingXY(phi=theta_oo, wires=[wa, wb])
            for (wa, wb) in self.oo_b_pairs:
                qml.IsingXY(phi=theta_oo, wires=[wa, wb])
        if abs(theta_vv) != 0.0:
            for (wa, wb) in self.vv_a_pairs:
                qml.IsingXY(phi=theta_vv, wires=[wa, wb])
            for (wa, wb) in self.vv_b_pairs:
                qml.IsingXY(phi=theta_vv, wires=[wa, wb])

    def _pair_kappa(self, c_pair: qml.numpy.ndarray, dkappa: qml.numpy.ndarray, p: int, q: int) -> float:
        R = c_pair.shape[0] if hasattr(c_pair, "shape") and len(c_pair.shape) > 0 else 0
        if R == 0 and self.n_match == 0:
            return 0.0
        s_p = self.S_pair[p, :R] if R > 0 else qml.numpy.zeros((0,))
        s_q = self.S_pair[q, :R] if R > 0 else qml.numpy.zeros((0,))
        val = qml.numpy.sum(c_pair[:R] * s_p * s_q) if R > 0 else 0.0
        # Maximal matching overlay (untied per matched edge)
        key = (p, q)
        if key in self.match_index:
            val = val + dkappa[self.match_index[key]]
        return val

    def _apply_pair_block(self, c_pair: qml.numpy.ndarray, dkappa: qml.numpy.ndarray, phi_layer: float) -> None:
        # Echoed, number-conserving pair exchange across spatial pairs
        if (self.R_pair == 0) and (self.n_match == 0):
            return
        for (p, q) in self.spatial_pairs:
            # Alpha-alpha and beta-beta pairs
            wa_a, wb_a = 2 * p, 2 * q
            wa_b, wb_b = 2 * p + 1, 2 * q + 1
            kappa = self._pair_kappa(c_pair, dkappa, p, q)
            if kappa == 0.0 and phi_layer == 0.0:
                continue
            # Echoed sequence
            if kappa != 0.0:
                qml.IsingXY(phi=kappa, wires=[wa_a, wb_a])
                qml.IsingXY(phi=kappa, wires=[wa_b, wb_b])
            if phi_layer != 0.0:
                qml.IsingZZ(phi=phi_layer, wires=[wa_a, wb_a])
                qml.IsingZZ(phi=phi_layer, wires=[wa_b, wb_b])
            if kappa != 0.0:
                qml.IsingXY(phi=-kappa, wires=[wa_a, wb_a])
                qml.IsingXY(phi=-kappa, wires=[wa_b, wb_b])
            if phi_layer != 0.0:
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
                if abs(phi) != 0.0:
                    qml.IsingZZ(phi=phi, wires=[i, j])

    def _apply_onsite_jastrow(self, zeta: float) -> None:
        if self.n_qubits < 2 or zeta == 0.0:
            return
        for p in range(self.n_spatial):
            a, b = 2 * p, 2 * p + 1
            if a < self.n_qubits and b < self.n_qubits:
                qml.IsingZZ(phi=zeta, wires=[a, b])

    def _apply_su2_enhancement(self, theta_su2: float) -> None:
        if not self.use_su2_enhancement or theta_su2 == 0.0:
            return
        # SU(2)-friendly, Sz-conserving neighbor mixing for both spins
        for p in range(self.n_spatial - 2):
            a1, a2 = 2 * p, 2 * (p + 2)
            b1, b2 = 2 * p + 1, 2 * (p + 2) + 1
            if a2 < self.n_qubits:
                qml.IsingXY(phi=theta_su2, wires=[a1, a2])
            if b2 < self.n_qubits:
                qml.IsingXY(phi=theta_su2, wires=[b1, b2])

    def _apply_ov_total(self, aA: qml.numpy.ndarray, fA: qml.numpy.ndarray, aB: qml.numpy.ndarray, fB: qml.numpy.ndarray, scale: float = 1.0) -> None:
        if self.RA > 0:
            self._apply_ov_block("A", aA, fA, scale=scale)
        if self.RB > 0:
            self._apply_ov_block("B", aB, fB, scale=scale)

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the SPJ-Core-DBφ-OS-MM ansatz circuit.

        Args:
            params (qml.numpy.ndarray): flattened trainable parameters, shape (n_params,).
        """
        # Reference state
        self._apply_reference_hf()

        # Layers
        for ell in range(self.L):
            p = self._layer_param_view(params, ell)

            # Dual-basis occ–virt blocks (A, B)
            self._apply_ov_total(p["aA"], p["fA"], p["aB"], p["fB"], scale=1.0)

            # Thin oo/vv Givens patch
            self._apply_oo_vv_patch(theta_oo=p["theta_oo"], theta_vv=p["theta_vv"]) 

            # Phase-shifted pair-hopping with MM overlay
            self._apply_pair_block(c_pair=p["c_pair"], dkappa=p["dkappa"], phi_layer=p["phi_pair"]) 

            # Global ZZ Jastrow
            self._apply_global_jastrow(bJ=p["bJ"], scale=1.0)

            # On-site singlet Jastrow
            self._apply_onsite_jastrow(zeta=p["zeta"]) 

            # Optional symmetry enhancement
            if self.use_su2_enhancement:
                self._apply_su2_enhancement(theta_su2=p["su2"]) 

            # Single live XY–ZZ commutator macro-step
            eps = p["eps"] if p["eps"] != 0.0 else self.epsilon0
            self._apply_ov_total(p["aA"], p["fA"], p["aB"], p["fB"], scale=eps)
            self._apply_global_jastrow(bJ=p["bJ"], scale=eps)
            self._apply_ov_total(p["aA"], p["fA"], p["aB"], p["fB"], scale=-eps)
            self._apply_global_jastrow(bJ=p["bJ"], scale=-eps)
