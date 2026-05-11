from typing import Dict, List, Tuple, cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.

import math
import numpy as _np
import pennylane.numpy as np


class SAGALRP2K2PalUT(BaseVQEAnsatz):
    """SAGA-LRP2-K2-Pal-UT ansatz (shot-aware, budgeted, palindromic K=2 backbone, spin-adapted matchgates).

    The circuit is number-of-qubits agnostic and derives all structural counts from the MolecularHamiltonian.

    Design highlights implemented:
    - Spin-adapted Givens rotations via qml.SingleExcitation on alpha/beta wires.
    - Palindromic layer structure with K=2 backbone per occupied orbital.
    - Deterministic global two-qubit edge budget per layer and greedy selection.
    - Low-rank pair entanglers using a fixed Stiefel factor S from a stable polar-like mapping (deterministic default).

    Args:
        device: quantum device wrapper
        hamiltonian: MolecularHamiltonian (active-space aware)
        layers (int, optional): number of palindromic layers L. Default 3.
        r (int, optional): low-rank columns for pair entanglers (<=4). Default 2.
        b_factor (int, optional): per-layer two-qubit budget factor; budget = max(2*N_occ_sp, b_factor*N_sp). Default 3.
        c_max (int, optional): max candidate virtuals per occupied during greedy selection. Default 10.
        near_threshold (int or None, optional): spatial distance threshold for near edges. Default: max(1, N_sp//8).
        edges_per_p_near (int, optional): max near edges per occupied p in near/far mixers. Default 2.
        edges_per_p_far (int, optional): max far edges per occupied p in near/far mixers. Default 2.
        use_polar (bool, optional): use polar/SVD-like stable mapping for S; QR fallback if unavailable. Default True.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        layers: int = 3,
        r: int = 2,
        b_factor: int = 3,
        c_max: int = 10,
        near_threshold: int | None = None,
        edges_per_p_near: int = 2,
        edges_per_p_far: int = 2,
        use_polar: bool = True,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)
        self.n_qubits: int = self.hamiltonian.get_n_qubits()

        # counts derived from Hamiltonian (active-space if available)
        n_spin_orb_active = self.hamiltonian.get_active_spin_orbitals()
        if n_spin_orb_active is None or int(n_spin_orb_active) == 0:
            n_spin_orb_active = self.hamiltonian.get_spin_orbitals()
        self.N_sp: int = int(n_spin_orb_active) // 2  # spatial orbitals

        # electrons: prefer active electrons if provided
        n_elec_active = self.hamiltonian.get_active_electrons()
        if n_elec_active is None or int(n_elec_active) == 0:
            n_elec_active = self.hamiltonian.get_electrons()
        self.n_elec: int = int(n_elec_active)

        # occupied/virtual counts in spatial orbital partition (restricted spin)
        self.N_occ_sp: int = max(0, min(self.N_sp, self.n_elec // 2))
        self.N_vir_sp: int = max(0, self.N_sp - self.N_occ_sp)

        # wire mapping (spin-adapted: [p_alpha, p_beta] contiguous per spatial orbital)
        # We use [2*p, 2*p+1] for alpha/beta.
        self.alpha = [2 * i for i in range(self.N_sp)]
        self.beta = [2 * i + 1 for i in range(self.N_sp)]

        # hyperparameters
        self.layers: int = int(max(1, layers))
        self.r: int = int(max(1, min(4, r)))
        self.b_factor: int = int(max(1, b_factor))
        self.c_max: int = int(max(1, c_max))
        self.edges_per_p_near: int = int(max(0, edges_per_p_near))
        self.edges_per_p_far: int = int(max(0, edges_per_p_far))
        self.use_polar: bool = bool(use_polar)
        self.near_threshold: int = (
            int(near_threshold)
            if near_threshold is not None
            else max(1, self.N_sp // 8)
        )

        # deterministic, resource-bounded pairing graph per layer
        self.B_edges: int = max(2 * self.N_occ_sp, self.b_factor * self.N_sp)
        (
            self.q_star,
            self.E_near,
            self.E_far,
            self.G_edges,
        ) = self._precompute_edges()

        # fixed Stiefel factors S^(ell) from deterministic A (high-stability defaults)
        # Column 0 ~ occupied indicator; column 1 ~ virtual indicator; more columns via smooth ramps
        self.S_layers: List[np.ndarray] = [
            self._default_stiefel(self.N_sp, self.r, seed=777 + ell) for ell in range(self.layers)
        ]

        # parameter bookkeeping: per-layer scalar/vector counts
        # Per layer params: 3*N_sp (phase sweeps) + 3*N_occ_sp (gains + two backbone sets)
        # + r (pair gammas) + 8 (global scalars: gamma_occ, gamma_vir, near_fwd, far_fwd,
        #   pair_scale_fwd, near_bwd, far_bwd, pair_scale_bwd)
        self.n_params_layer: int = 3 * self.N_sp + 3 * self.N_occ_sp + self.r + 8
        self.n_params: int = self.layers * self.n_params_layer

        # build index slices for each layer
        self.param_slices: List[Dict[str, slice]] = []
        start = 0
        for _ in range(self.layers):
            sl: Dict[str, slice] = {}
            # order: phi1 [N_sp]
            sl["phi1"] = slice(start, start + self.N_sp)
            start = sl["phi1"].stop
            # gamma_occ, gamma_vir [1 each]
            sl["gamma_occ"] = slice(start, start + 1)
            start = sl["gamma_occ"].stop
            sl["gamma_vir"] = slice(start, start + 1)
            start = sl["gamma_vir"].stop
            # backbone theta1 [N_occ], theta2 [N_occ]
            sl["theta1"] = slice(start, start + self.N_occ_sp)
            start = sl["theta1"].stop
            sl["theta2"] = slice(start, start + self.N_occ_sp)
            start = sl["theta2"].stop
            # gains g_p [N_occ]
            sl["gains"] = slice(start, start + self.N_occ_sp)
            start = sl["gains"].stop
            # near/far fwd [1 each]
            sl["gamma_near_fwd"] = slice(start, start + 1)
            start = sl["gamma_near_fwd"].stop
            sl["gamma_far_fwd"] = slice(start, start + 1)
            start = sl["gamma_far_fwd"].stop
            # phi2 [N_sp]
            sl["phi2"] = slice(start, start + self.N_sp)
            start = sl["phi2"].stop
            # pair gammas [r]
            sl["pair_gammas"] = slice(start, start + self.r)
            start = sl["pair_gammas"].stop
            # pair scale fwd [1]
            sl["pair_scale_fwd"] = slice(start, start + 1)
            start = sl["pair_scale_fwd"].stop
            # phi3 [N_sp]
            sl["phi3"] = slice(start, start + self.N_sp)
            start = sl["phi3"].stop
            # near/far bwd [1 each]
            sl["gamma_near_bwd"] = slice(start, start + 1)
            start = sl["gamma_near_bwd"].stop
            sl["gamma_far_bwd"] = slice(start, start + 1)
            start = sl["gamma_far_bwd"].stop
            # pair scale bwd [1]
            sl["pair_scale_bwd"] = slice(start, start + 1)
            start = sl["pair_scale_bwd"].stop

            self.param_slices.append(sl)

    # -------------------- helpers --------------------
    def _weight(self, p: int, q: int) -> float:
        # deterministic local score ~ 1/(|p-q|+1)
        d = abs(q - p)
        return 1.0 / float(d + 1)

    def _precompute_edges(
        self,
    ) -> Tuple[List[int], List[List[int]], List[List[int]], List[Tuple[int, int]]]:
        # Build candidate lists and greedy-select global set under budget.
        occ = list(range(self.N_occ_sp))
        vir = list(range(self.N_occ_sp, self.N_sp))

        # q_star mapping: best virtual per occupied by weight
        q_star: List[int] = []
        for p in occ:
            cands = sorted(vir, key=lambda q: (-self._weight(p, q), q))
            q_star.append(cands[0] if cands else (self.N_occ_sp if self.N_vir_sp > 0 else max(0, self.N_sp - 1)))

        # candidate edges with weights (cap per occupied by c_max)
        all_cands: List[Tuple[int, int, float]] = []
        for p in occ:
            cands = sorted(vir, key=lambda q: (-self._weight(p, q), q))[: self.c_max]
            all_cands.extend([(p, q, self._weight(p, q)) for q in cands])

        # Greedy deterministic selection by weight with tie-breaking (q then p)
        all_cands_sorted = sorted(all_cands, key=lambda e: (-e[2], e[1], e[0]))
        G: List[Tuple[int, int]] = []
        used = set()
        for p, q, _w in all_cands_sorted:
            if len(G) >= self.B_edges:
                break
            key = (p, q)
            if key in used:
                continue
            used.add(key)
            G.append((p, q))

        # near/far sets for mixers per occupied
        E_near: List[List[int]] = [[] for _ in occ]
        E_far: List[List[int]] = [[] for _ in occ]
        for p in occ:
            near_list = [q for q in vir if abs(q - p) <= self.near_threshold]
            far_list = [q for q in vir if abs(q - p) > self.near_threshold]
            # sort by weight desc
            near_list = sorted(near_list, key=lambda q: (-self._weight(p, q), q))[: self.edges_per_p_near]
            far_list = sorted(far_list, key=lambda q: (-self._weight(p, q), q))[: self.edges_per_p_far]
            E_near[p] = near_list
            E_far[p] = far_list

        return q_star, E_near, E_far, G

    def _default_stiefel(self, n: int, r: int, seed: int = 777) -> np.ndarray:
        # Deterministic, well-conditioned S in St(n,r): columns are smooth, localized ramps
        rng = _np.random.RandomState(seed)
        A = _np.zeros((n, r), dtype=float)
        if r >= 1:
            # occupied indicator (soft)
            if n > 0:
                occ_len = max(1, self.N_occ_sp)
                col0 = _np.zeros(n)
                col0[:occ_len] = 1.0
                A[:, 0] = col0 / (_np.linalg.norm(col0) + 1e-12)
        if r >= 2:
            if n > 0:
                vir_len = max(1, self.N_vir_sp)
                col1 = _np.zeros(n)
                col1[self.N_occ_sp : self.N_occ_sp + vir_len] = 1.0
                A[:, 1] = col1 / (_np.linalg.norm(col1) + 1e-12)
        for k in range(2, r):
            v = rng.uniform(low=-1.0, high=1.0, size=(n,))
            A[:, k] = v / (_np.linalg.norm(v) + 1e-12)

        # Orthonormalize via QR (deterministic sign fix)
        Q, _ = _np.linalg.qr(A, mode="reduced")
        S_np = Q[:, :r].copy()
        # canonicalize signs: make entry with max abs positive
        for j in range(r):
            col = S_np[:, j]
            idx = int(_np.argmax(_np.abs(col))) if col.size > 0 else 0
            sgn = 1.0 if float(col[idx]) >= 0.0 else -1.0
            S_np[:, j] = sgn * col
        return np.array(S_np)

    def _rz_sweep(self, phases: np.ndarray) -> None:
        for r in range(self.N_sp):
            ang = phases[r]
            qml.RZ(phi=ang, wires=int(self.alpha[r]))
            qml.RZ(phi=ang, wires=int(self.beta[r]))

    def _apply_excitation(self, p: int, q: int, theta: float) -> None:
        # spin-adapted pair of Givens rotations
        qml.SingleExcitation(phi=theta, wires=[int(self.alpha[p]), int(self.alpha[q])])
        qml.SingleExcitation(phi=theta, wires=[int(self.beta[p]), int(self.beta[q])])

    def _mixer_ring(self, idxs: List[int], gamma: float) -> None:
        if len(idxs) < 2:
            return
        for i in range(len(idxs)):
            a = idxs[i]
            b = idxs[(i + 1) % len(idxs)]
            self._apply_excitation(a, b, gamma)

    def _occ_vir_mixers(self, gamma_occ: float, gamma_vir: float) -> None:
        occ = list(range(self.N_occ_sp))
        vir = list(range(self.N_occ_sp, self.N_sp))
        self._mixer_ring(occ, gamma_occ)
        self._mixer_ring(vir, gamma_vir)

    def _backbone_k2(self, theta1: np.ndarray, theta2: np.ndarray) -> None:
        # K=2 backbone: for each occupied, excite to q_star twice (two angles)
        for p in range(self.N_occ_sp):
            q = self.q_star[p]
            self._apply_excitation(p, q, theta1[p])
        for p in range(self.N_occ_sp):
            q = self.q_star[p]
            self._apply_excitation(p, q, theta2[p])

    def _near_far_mixers(self, gains: np.ndarray, g_near: float, g_far: float) -> None:
        for p in range(self.N_occ_sp):
            gp = gains[p]
            for q in self.E_near[p]:
                w = self._weight(p, q)
                self._apply_excitation(p, q, gp * g_near * w)
            for q in self.E_far[p]:
                w = self._weight(p, q)
                self._apply_excitation(p, q, gp * g_far * w)

    def _pair_entanglers(self, S: np.ndarray, gammas: np.ndarray, scale: float) -> None:
        # angle = scale * sum_k gamma_k s_p^k s_q^k
        for (p, q) in self.G_edges:
            amp = np.array(0.0)
            for k in range(self.r):
                amp = amp + gammas[k] * S[p, k] * S[q, k]
            self._apply_excitation(p, q, scale * amp)

    def _prepare_hf(self) -> None:
        # Hartree-Fock reference determinant |1...1 0...0> in spin-orbital order
        occ_spin = int(min(self.n_elec, self.n_qubits))
        bits = np.zeros((self.n_qubits,), dtype=int)
        if occ_spin > 0:
            bits[:occ_spin] = 1
        qml.BasisState(state=bits, wires=list(range(self.n_qubits)))

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the SAGA-LRP2-K2-Pal-UT ansatz circuit.

        Args:
            params (qml.numpy.ndarray): Optimized parameters, shape (n_params,).
        """
        # Initial HF state
        self._prepare_hf()

        # safety: early exit if no spatial orbitals
        if self.N_sp <= 0:
            return

        offset = 0
        for ell in range(self.layers):
            sl = self.param_slices[ell]

            # unpack layer parameters
            phi1 = params[sl["phi1"]]
            gamma_occ = params[sl["gamma_occ"]][0]
            gamma_vir = params[sl["gamma_vir"]][0]
            theta1 = params[sl["theta1"]]
            theta2 = params[sl["theta2"]]
            gains = params[sl["gains"]]
            g_near_fwd = params[sl["gamma_near_fwd"]][0]
            g_far_fwd = params[sl["gamma_far_fwd"]][0]
            phi2 = params[sl["phi2"]]
            pair_gammas = params[sl["pair_gammas"]]
            pair_scale_fwd = params[sl["pair_scale_fwd"]][0]
            phi3 = params[sl["phi3"]]
            g_near_bwd = params[sl["gamma_near_bwd"]][0]
            g_far_bwd = params[sl["gamma_far_bwd"]][0]
            pair_scale_bwd = params[sl["pair_scale_bwd"]][0]

            # fetch fixed S for this layer
            S = self.S_layers[ell]

            # Forward half (palindromic):
            self._rz_sweep(phi1)
            self._occ_vir_mixers(gamma_occ, gamma_vir)
            self._backbone_k2(theta1, theta2)
            self._near_far_mixers(gains, g_near_fwd, g_far_fwd)
            self._pair_entanglers(S, pair_gammas, pair_scale_fwd)
            self._rz_sweep(phi2)

            # Backward half (mirror):
            self._pair_entanglers(S, pair_gammas, pair_scale_bwd)
            self._near_far_mixers(gains, g_near_bwd, g_far_bwd)
            # reverse backbone application order for strict palindrome
            # (parameters reused to preserve symmetry)
            for p in reversed(range(self.N_occ_sp)):
                q = self.q_star[p]
                self._apply_excitation(p, q, theta2[p])
            for p in reversed(range(self.N_occ_sp)):
                q = self.q_star[p]
                self._apply_excitation(p, q, theta1[p])
            self._occ_vir_mixers(gamma_occ, gamma_vir)
            self._rz_sweep(phi3)
