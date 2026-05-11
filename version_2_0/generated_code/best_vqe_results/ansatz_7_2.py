from typing import Dict, List, Tuple, cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.

import pennylane.numpy as np
import warnings

# Suppress NumPy 2.0 deprecation warning from array subclasses
warnings.filterwarnings(
    "ignore",
    message=".*__array_wrap__ must accept context and return_scalar arguments.*",
    category=DeprecationWarning,
)


class SAGALRP2K2PalGF(BaseVQEAnsatz):
    """SAGA-LRP2-K2-Pal-GF ansatz (Cayley-stable low-rank pairs, H-inspired seeding surrogate).

    - Spin-adapted SingleExcitation matchgates
    - Palindromic layers with K=2 backbone
    - Deterministic global two-qubit edge budget with greedy selection
    - Cayley transform mapping for low-rank pairing vectors with stable scaling and learnable alpha0

    Args:
        device: backend device wrapper
        hamiltonian: MolecularHamiltonian
        layers (int): number of palindromic layers L. Default 3.
        r (int): low-rank columns (<=4). Default 2.
        b_factor (int): budget factor; per-layer edge budget B = max(2*N_occ_sp, b_factor*N_sp). Default 3.
        c_max (int): max candidate virtuals per occupied for greedy selection. Default 10.
        near_threshold (int | None): index-distance threshold for near edges. Default max(1, N_sp//8).
        edges_per_p_near (int): max near edges per occupied in mixer. Default 2.
        edges_per_p_far (int): max far edges per occupied in mixer. Default 2.
        # Cayley stability controls (cheap, differentiable):
        cayley_theta (float): target spectral cap for ||S|| operator. Default 0.95.
        cayley_delta (float): small epsilon to avoid division by zero. Default 1e-12.
        lam_min (float): Tikhonov minimum for linear solve. Default 1e-12.
        lam_rel (float): relative Tikhonov coefficient vs ||A||_F. Default 1e-6.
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
        cayley_theta: float = 0.95,
        cayley_delta: float = 1e-12,
        lam_min: float = 1e-12,
        lam_rel: float = 1e-6,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # qubits / orbitals
        self.n_qubits: int = int(self.hamiltonian.get_n_qubits())
        n_spin_orb = self.hamiltonian.get_active_spin_orbitals()
        if n_spin_orb is None or int(n_spin_orb) == 0:
            n_spin_orb = self.hamiltonian.get_spin_orbitals()
        self.N_sp: int = int(n_spin_orb) // 2

        n_elec = self.hamiltonian.get_active_electrons()
        if n_elec is None or int(n_elec) == 0:
            n_elec = self.hamiltonian.get_electrons()
        self.n_elec: int = int(n_elec)

        # partition counts
        self.N_occ_sp: int = max(0, min(self.N_sp, self.n_elec // 2))
        self.N_vir_sp: int = max(0, self.N_sp - self.N_occ_sp)

        # spin wires mapping (alpha, beta per spatial orbital)
        self.alpha = [2 * i for i in range(self.N_sp)]
        self.beta = [2 * i + 1 for i in range(self.N_sp)]

        # hyperparameters
        self.layers: int = int(max(1, layers))
        self.r: int = int(max(1, min(4, r)))
        self.b_factor: int = int(max(1, b_factor))
        self.c_max: int = int(max(1, c_max))
        self.edges_per_p_near: int = int(max(0, edges_per_p_near))
        self.edges_per_p_far: int = int(max(0, edges_per_p_far))
        self.near_threshold: int = (
            int(near_threshold) if near_threshold is not None else max(1, self.N_sp // 8)
        )
        self.cayley_theta: float = float(cayley_theta)
        self.cayley_delta: float = float(cayley_delta)
        self.lam_min: float = float(lam_min)
        self.lam_rel: float = float(lam_rel)

        # edge budget and deterministic selections
        self.B_edges: int = max(2 * self.N_occ_sp, self.b_factor * self.N_sp)
        self.q_star, self.E_near, self.E_far, self.G_edges = self._precompute_edges()

        # build per-layer surrogate H-inspired seed matrices M (antisymmetrized later)
        self.M_layers: List[np.ndarray] = [
            self._build_seed_M(seed=101 + ell) for ell in range(self.layers)
        ]

        # parameter layout per layer
        # counts: 9 + 3*N_sp + 4*N_occ + r
        self.n_params_layer: int = 9 + 3 * self.N_sp + 4 * self.N_occ_sp + self.r
        self.n_params: int = self.layers * self.n_params_layer

        # slices per layer in a deterministic order
        self.param_slices: List[Dict[str, slice]] = []
        start = 0
        for _ in range(self.layers):
            sl: Dict[str, slice] = {}
            sl["alpha0"] = slice(start, start + 1)
            start = sl["alpha0"].stop
            sl["phi1"] = slice(start, start + self.N_sp)
            start = sl["phi1"].stop
            sl["gamma_occ"] = slice(start, start + 1)
            start = sl["gamma_occ"].stop
            sl["gamma_vir"] = slice(start, start + 1)
            start = sl["gamma_vir"].stop
            sl["theta1"] = slice(start, start + self.N_occ_sp)
            start = sl["theta1"].stop
            sl["theta2"] = slice(start, start + self.N_occ_sp)
            start = sl["theta2"].stop
            sl["g_near"] = slice(start, start + self.N_occ_sp)
            start = sl["g_near"].stop
            sl["g_far"] = slice(start, start + self.N_occ_sp)
            start = sl["g_far"].stop
            sl["gamma_near_fwd"] = slice(start, start + 1)
            start = sl["gamma_near_fwd"].stop
            sl["gamma_far_fwd"] = slice(start, start + 1)
            start = sl["gamma_far_fwd"].stop
            sl["phi2"] = slice(start, start + self.N_sp)
            start = sl["phi2"].stop
            sl["pair_gammas"] = slice(start, start + self.r)
            start = sl["pair_gammas"].stop
            sl["pair_scale_fwd"] = slice(start, start + 1)
            start = sl["pair_scale_fwd"].stop
            sl["phi3"] = slice(start, start + self.N_sp)
            start = sl["phi3"].stop
            sl["gamma_near_bwd"] = slice(start, start + 1)
            start = sl["gamma_near_bwd"].stop
            sl["gamma_far_bwd"] = slice(start, start + 1)
            start = sl["gamma_far_bwd"].stop
            sl["pair_scale_bwd"] = slice(start, start + 1)
            start = sl["pair_scale_bwd"].stop
            self.param_slices.append(sl)

    # -------------------- deterministic selections & seeding --------------------
    def _weight(self, p: int, q: int) -> float:
        d = abs(q - p)
        return 1.0 / float(d + 1)

    def _precompute_edges(
        self,
    ) -> Tuple[List[int], List[List[int]], List[List[int]], List[Tuple[int, int]]]:
        occ = list(range(self.N_occ_sp))
        vir = list(range(self.N_occ_sp, self.N_sp))

        # best virtual for each occupied
        q_star: List[int] = []
        for p in occ:
            if not vir:
                q_star.append(min(self.N_sp - 1, p))
            else:
                cands = sorted(vir, key=lambda q: (-self._weight(p, q), q))
                q_star.append(cands[0])

        # global greedy under budget
        cands: List[Tuple[int, int, float]] = []
        for p in occ:
            ranked = sorted(vir, key=lambda q: (-self._weight(p, q), q))[: self.c_max]
            for q in ranked:
                cands.append((p, q, self._weight(p, q)))
        cands_sorted = sorted(cands, key=lambda x: (-x[2], x[1], x[0]))
        G: List[Tuple[int, int]] = []
        seen = set()
        for p, q, _ in cands_sorted:
            if len(G) >= self.B_edges:
                break
            if (p, q) in seen:
                continue
            seen.add((p, q))
            G.append((p, q))

        # near/far sets per occupied
        E_near: List[List[int]] = [[] for _ in occ]
        E_far: List[List[int]] = [[] for _ in occ]
        for p in occ:
            near_list = [q for q in vir if abs(q - p) <= self.near_threshold]
            far_list = [q for q in vir if abs(q - p) > self.near_threshold]
            near_list = sorted(near_list, key=lambda q: (-self._weight(p, q), q))[: self.edges_per_p_near]
            far_list = sorted(far_list, key=lambda q: (-self._weight(p, q), q))[: self.edges_per_p_far]
            E_near[p] = near_list
            E_far[p] = far_list

        return q_star, E_near, E_far, G

    def _build_seed_M(self, seed: int = 123) -> np.ndarray:
        # Surrogate H-inspired dense coupling: strong occ-vir, weaker within subspaces, antisymmetrized later
        n = self.N_sp
        if n == 0:
            return np.zeros((0, 0))
        M = np.zeros((n, n), dtype=float)
        # occ-vir couplings with distance weights
        for p in range(self.N_occ_sp):
            for q in range(self.N_occ_sp, n):
                w = self._weight(p, q)
                M[p, q] = 0.8 * w
                M[q, p] = 0.2 * w
        # gentle rings inside occ and vir
        for s in range(self.N_occ_sp - 1):
            M[s, s + 1] += 0.1
        for s in range(self.N_occ_sp, n - 1):
            M[s, s + 1] += 0.05
        # small bias to break symmetry deterministically
        diag_bias = 1e-3 * (1 + (seed % 7))
        for i in range(n - 1):
            M[i, i + 1] += diag_bias
        return M

    # -------------------- circuit building blocks --------------------
    def _prepare_hf(self) -> None:
        occ_spin = int(min(self.n_elec, self.n_qubits))
        if occ_spin <= 0:
            return
        bits = np.zeros((self.n_qubits,), dtype=int)
        bits[:occ_spin] = 1
        qml.BasisState(state=bits, wires=list(range(self.n_qubits)))

    def _rz_sweep(self, phases: np.ndarray) -> None:
        for r in range(self.N_sp):
            ang = phases[r]
            qml.RZ(phi=ang, wires=int(self.alpha[r]))
            qml.RZ(phi=ang, wires=int(self.beta[r]))

    def _apply_excitation(self, p: int, q: int, theta) -> None:
        if p == q:
            return
        a_p, a_q = int(self.alpha[p]), int(self.alpha[q])
        b_p, b_q = int(self.beta[p]), int(self.beta[q])
        qml.SingleExcitation(phi=theta, wires=[a_p, a_q])
        qml.SingleExcitation(phi=theta, wires=[b_p, b_q])

    def _mixer_ring(self, idxs: List[int], gamma) -> None:
        if len(idxs) < 2:
            return
        for i in range(len(idxs)):
            a = idxs[i]
            b = idxs[(i + 1) % len(idxs)]
            self._apply_excitation(a, b, gamma)

    def _occ_vir_mixers(self, gamma_occ, gamma_vir) -> None:
        occ = list(range(self.N_occ_sp))
        vir = list(range(self.N_occ_sp, self.N_sp))
        self._mixer_ring(occ, gamma_occ)
        self._mixer_ring(vir, gamma_vir)

    def _backbone_k2(self, theta1: np.ndarray, theta2: np.ndarray) -> None:
        for p in range(self.N_occ_sp):
            q = self.q_star[p]
            self._apply_excitation(p, q, theta1[p])
        for p in range(self.N_occ_sp):
            q = self.q_star[p]
            self._apply_excitation(p, q, theta2[p])

    def _near_far_mixers(
        self, g_near: np.ndarray, g_far: np.ndarray, gamma_near, gamma_far
    ) -> None:
        for p in range(self.N_occ_sp):
            gn = g_near[p]
            gf = g_far[p]
            for q in self.E_near[p]:
                w = self._weight(p, q)
                self._apply_excitation(p, q, gn * gamma_near * w)
            for q in self.E_far[p]:
                w = self._weight(p, q)
                self._apply_excitation(p, q, gf * gamma_far * w)

    def _pair_entanglers(self, S_cols: np.ndarray, gammas: np.ndarray, scale) -> None:
        # angle = scale * sum_k gamma_k s_p^k s_q^k
        for (p, q) in self.G_edges:
            amp = 0.0
            for k in range(min(self.r, S_cols.shape[1])):
                amp = amp + gammas[k] * S_cols[p, k] * S_cols[q, k]
            self._apply_excitation(p, q, scale * amp)

    # -------------------- Cayley mapping (differentiable) --------------------
    def _cayley_columns(self, alpha0, M: np.ndarray) -> np.ndarray:
        # Build skew and safe A scale, then compute Q = (I-A)(I+A)^{-1}
        n = self.N_sp
        if n == 0:
            return np.zeros((0, self.r))
        S = 0.5 * (M - M.T)
        nf = np.linalg.norm(S)
        s_scale = np.minimum(1.0, self.cayley_theta / (nf + self.cayley_delta))
        a_eff = np.clip(alpha0, 1e-6, 1.0)
        A = a_eff * s_scale * S
        I = np.eye(n)
        lam = self.lam_min + self.lam_rel * np.linalg.norm(A)
        # Solve (I + A + lam I) X = (I - A)
        X = np.linalg.solve(I + A + lam * I, I - A)
        # take first r columns of X as S columns
        cols = min(self.r, n)
        return X[:, :cols]

    # -------------------- main circuit --------------------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the ansatz circuit.

        Args:
            params (qml.numpy.ndarray): parameters to be optimized, shape (n_params,)
        """
        # Prepare RHF reference
        self._prepare_hf()
        if self.N_sp <= 0:
            return

        for ell in range(self.layers):
            sl = self.param_slices[ell]
            # unpack layer params
            alpha0 = params[sl["alpha0"]][0]
            phi1 = params[sl["phi1"]]
            gamma_occ = params[sl["gamma_occ"]][0]
            gamma_vir = params[sl["gamma_vir"]][0]
            theta1 = params[sl["theta1"]]
            theta2 = params[sl["theta2"]]
            g_near = params[sl["g_near"]]
            g_far = params[sl["g_far"]]
            gamma_near_fwd = params[sl["gamma_near_fwd"]][0]
            gamma_far_fwd = params[sl["gamma_far_fwd"]][0]
            phi2 = params[sl["phi2"]]
            pair_gammas = params[sl["pair_gammas"]]
            pair_scale_fwd = params[sl["pair_scale_fwd"]][0]
            phi3 = params[sl["phi3"]]
            gamma_near_bwd = params[sl["gamma_near_bwd"]][0]
            gamma_far_bwd = params[sl["gamma_far_bwd"]][0]
            pair_scale_bwd = params[sl["pair_scale_bwd"]][0]

            # Cayley columns for pair entanglers (rank r)
            M = self.M_layers[ell]
            S_cols = self._cayley_columns(alpha0=alpha0, M=M)

            # Forward half (palindromic)
            self._rz_sweep(phi1)
            self._occ_vir_mixers(gamma_occ, gamma_vir)
            self._backbone_k2(theta1, theta2)
            self._near_far_mixers(g_near, g_far, gamma_near_fwd, gamma_far_fwd)
            self._pair_entanglers(S_cols, pair_gammas, pair_scale_fwd)
            self._rz_sweep(phi2)

            # Backward mirror
            self._pair_entanglers(S_cols, pair_gammas, pair_scale_bwd)
            self._near_far_mixers(g_near, g_far, gamma_near_bwd, gamma_far_bwd)
            for p in reversed(range(self.N_occ_sp)):
                q = self.q_star[p]
                self._apply_excitation(p, q, theta2[p])
            for p in reversed(range(self.N_occ_sp)):
                q = self.q_star[p]
                self._apply_excitation(p, q, theta1[p])
            self._occ_vir_mixers(gamma_occ, gamma_vir)
            self._rz_sweep(phi3)
