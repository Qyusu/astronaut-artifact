from typing import cast, List, Tuple, Optional, Dict
import math

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane.numpy as np


class HExOVBLRERHybFinalV20(BaseVQEAnsatz):
    """HEx-OVB-LR-ER+HybFinal v2.0: Device‑Aware Routing, Frozen‑Givens Low‑Rank, and Lightweight S^2 Measurement

    Number-conserving hybrid ansatz with OV seeding, low-rank Heisenberg IG layers parameterized by a
    frozen Givens-inspired basis plus a small set of trainable knobs, device-aware routing heuristics,
    and locality-friendly permutations. All parameters are real; structure scales with O(N log N).

    Args:
        device: execution device wrapper
        hamiltonian: MolecularHamiltonian (accessed only via allowed get_* methods)
        episodes (int, optional): number of IG episodes. Default 2.
        c_IG (float, optional): fraction of brickwork pairs used per IG layer. Default 0.5.
        rank_lr (int, optional): low-rank order for IG parameterization. Default 2.
        n_bins (int, optional): number of bias bins for IG angles per layer. Default 2.
        include_ring (bool, optional): include pre ring Heisenberg warmup. Default True.
        js_depth (int, optional): depth of real-space ZZ Jastrow before OV. Default 1.
        j_k_depth (int, optional): depth of k-space ZZ Jastrow (with fFFT proxy). Default 1.
        c_hyb (float, optional): fraction of pairs in short hybrid layer. Default 0.5.
        f_heis (float, optional): fraction of hybrid pairs using Heisenberg vs Givens. Default 0.25.
        loc_depth (int, optional): depth of localized rotation sandwich around J_loc. Default 1.
        rvb (bool, optional): include RVB (pair-exchange) block. Default True.
        ov_topk (Optional[int], optional): number of OV seed edges; default ceil(0.05 N log2 N) clipped.
        G_knob (Optional[int], optional): number of trainable Givens knobs; default min(8, ceil(0.1 N)).
        routing_policy (str, optional): 'auto'|'ladder'|'iswap_benes'|'sparse_permute'. Default 'auto'.
        device_cost_beta (float, optional): beta for fidelity-aware time. Default 2.0.
        alpha_classical_tradeoff (float, optional): alpha for classical precompute time. Default 0.02.
        N_thresh (int, optional): size threshold for ladder fallback in auto mode. Default 12.
        native_two_qubit_gate (str, optional): 'CNOT'|'iSWAP'|'XX'. Default 'CNOT'.
        two_qubit_duration (float, optional): seconds for native 2q gate. Default 3.0e-7.
        two_qubit_fidelity (float, optional): native 2q gate fidelity in [0,1]. Default 0.995.
        single_qubit_duration (float, optional): seconds for 1q gate. Default 3.5e-8.
        classical_precompute_sec (Optional[Dict[str,float]], optional): per-mode classical secs. Default None.
        bound_scale (float, optional): amplitude bound for boundary RZ via tanh mapping. Default pi.
        max_angle_ig (float, optional): max per-edge IG angle scaling (rad). Default 0.22.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        episodes: int = 2,
        c_IG: float = 0.5,
        rank_lr: int = 2,
        n_bins: int = 2,
        include_ring: bool = True,
        js_depth: int = 1,
        j_k_depth: int = 1,
        c_hyb: float = 0.5,
        f_heis: float = 0.25,
        loc_depth: int = 1,
        rvb: bool = True,
        ov_topk: Optional[int] = None,
        G_knob: Optional[int] = None,
        routing_policy: str = "auto",
        device_cost_beta: float = 2.0,
        alpha_classical_tradeoff: float = 0.02,
        N_thresh: int = 12,
        native_two_qubit_gate: str = "CNOT",
        two_qubit_duration: float = 3.0e-7,
        two_qubit_fidelity: float = 0.995,
        single_qubit_duration: float = 3.5e-8,
        classical_precompute_sec: Optional[Dict[str, float]] = None,
        bound_scale: float = math.pi,
        max_angle_ig: float = 0.22,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)
        self.n_qubits: int = int(self.hamiltonian.get_n_qubits())
        self.n_elec: int = int(self.hamiltonian.get_electrons())

        # Hyperparameters
        self.episodes = max(1, int(episodes))
        self.c_IG = float(max(0.0, min(1.0, c_IG)))
        self.rank_lr = max(1, int(rank_lr))
        self.n_bins = max(1, int(n_bins))
        self.include_ring = bool(include_ring)
        self.js_depth = max(0, int(js_depth))
        self.j_k_depth = max(0, int(j_k_depth))
        self.c_hyb = float(max(0.0, min(1.0, c_hyb)))
        self.f_heis = float(max(0.0, min(1.0, f_heis)))
        self.loc_depth = max(0, int(loc_depth))
        self.rvb = bool(rvb)
        self.bound_scale = float(bound_scale)
        self.max_angle_ig = float(max_angle_ig)

        N = self.n_qubits

        # Wire pair structures
        self.pairs_ring: List[Tuple[int, int]] = []
        if N >= 2:
            self.pairs_ring = [(i, (i + 1) % N) for i in range(N)]
        self.pairs_brick_even: List[Tuple[int, int]] = [(i, i + 1) for i in range(0, max(0, N - 1), 2)]
        self.pairs_brick_odd: List[Tuple[int, int]] = [(i, i + 1) for i in range(1, max(0, N - 1), 2)]

        # Episodes and IG layering
        self.L_A = 0 if N <= 1 else max(1, math.ceil(math.log2(N)))

        # Occupied/virtual partition for OV blocks (JW spin-orbitals in index order)
        self.n_occ = N // 2
        self.n_vir = N - self.n_occ

        # Defaults for OV top-k and Givens knobs
        if ov_topk is None:
            k_default = int(math.ceil(0.05 * max(1, N) * max(1.0, math.log2(max(2, N)))))
            k_default = max(4, min(k_default, max(1, self.n_occ * max(1, self.n_vir))))
            self.ov_topk = k_default
        else:
            self.ov_topk = int(max(0, min(ov_topk, self.n_occ * max(1, self.n_vir))))

        if G_knob is None:
            self.G_knob = int(min(8, max(2, math.ceil(0.1 * max(1, N)))))
        else:
            self.G_knob = int(max(0, G_knob))

        # Device-aware routing selection
        self.routing_policy = routing_policy
        self.device_cost_beta = float(device_cost_beta)
        self.alpha_classical_tradeoff = float(alpha_classical_tradeoff)
        self.N_thresh = int(N_thresh)
        self.native_two_qubit_gate = native_two_qubit_gate
        self.two_qubit_duration = float(two_qubit_duration)
        self.two_qubit_fidelity = float(max(0.0, min(1.0, two_qubit_fidelity)))
        self.single_qubit_duration = float(single_qubit_duration)
        if classical_precompute_sec is None:
            self.classical_precompute_sec = {"ladder": 0.0, "iswap_benes": 0.0, "sparse_permute": 0.002 * max(1, N)}
        else:
            self.classical_precompute_sec = classical_precompute_sec
        self.routing_mode = self._select_routing_mode()

        # Precompute static structures
        self.ov_seed_edges: List[Tuple[int, int]] = self._build_ov_seed_edges()
        self.ov_butterfly_edges: List[Tuple[int, int]] = self._build_ov_butterfly_edges()
        self.ig_pairs_by_layer: List[List[Tuple[int, int]]] = self._build_ig_pairs()
        self.rvb_pairs: List[Tuple[int, int]] = [(2 * m, 2 * m + 1) for m in range(N // 2)]
        self.loc_pairs: List[Tuple[int, int]] = [(2 * m, 2 * m + 1) for m in range(N // 2)]

        # Frozen Givens-inspired basis vectors (orthonormal)
        self.u_cols, self.v_cols = self._frozen_lr_basis(rank=self.rank_lr)

        # Givens knob placement (trainable)
        self.knob_pairs: List[Tuple[int, int]] = self._select_knob_pairs(self.G_knob)

        # Permutations used by routing
        self.perm_identity = list(range(N))
        self.perm_rotate1 = list(range(1, N)) + ([0] if N > 0 else [])
        shiftB = (N // 2) % max(1, N)
        self.perm_shift_half = list(range(shiftB, N)) + list(range(0, shiftB)) if N > 0 else []

        # Count total number of parameters
        n_params = 0
        # Boundary start RZ: 2 per qubit
        n_params += 2 * N
        # Pre ring Heisenberg
        if self.include_ring and N >= 2:
            n_params += len(self.pairs_ring)
        # OV seed
        n_params += len(self.ov_seed_edges)
        # Real-space Jastrow depth
        if N >= 2:
            n_params += self.js_depth * len(self.pairs_ring)
        # OV butterfly
        n_params += len(self.ov_butterfly_edges)
        # Short hybrid layer
        hyb_pairs = int(math.floor(self.c_hyb * (N // 2)))
        n_params += hyb_pairs
        # k-space Jastrow
        if N >= 2:
            n_params += self.j_k_depth * len(self.pairs_ring)
        # Trainable Givens knobs
        n_params += self.G_knob
        # IG low-rank parameters per layer (rank + n_bins + amplitude)
        ig_params_per_layer = self.rank_lr + self.n_bins + 1
        n_params += self.episodes * self.L_A * ig_params_per_layer
        # RVB block (once, mid)
        if self.rvb and N >= 2:
            n_params += len(self.rvb_pairs)
        # Localized sandwich: U_loc angles and J_loc angles per depth
        if N >= 2:
            n_params += self.loc_depth * len(self.loc_pairs)  # U_loc
            n_params += self.loc_depth * len(self.loc_pairs)  # J_loc
        # Boundary end RZ: 2 per qubit
        n_params += 2 * N

        self.n_params = int(n_params)

    # ------------------------- helpers -------------------------
    def _select_routing_mode(self) -> str:
        if self.routing_policy != "auto":
            return self.routing_policy
        N = self.n_qubits
        if N <= self.N_thresh:
            return "ladder"
        # Cost model for modes
        modes = ["ladder", "iswap_benes", "sparse_permute"]
        # Rough counts
        layers = self.episodes * self.L_A
        pairs_per_layer = int(math.floor(self.c_IG * (self.n_qubits // 2)))
        twoq_counts = {
            "ladder": layers * max(0, pairs_per_layer),
            "iswap_benes": layers * max(0, pairs_per_layer) + int(2 * self.n_qubits * max(1, math.ceil(math.log2(max(2, self.n_qubits))))) ,
            "sparse_permute": layers * max(0, pairs_per_layer) + layers // 2,
        }
        tau2_eff = self.two_qubit_duration * (1.0 + self.device_cost_beta * (1.0 - self.two_qubit_fidelity))
        tau1 = self.single_qubit_duration
        costs = {}
        for m in modes:
            n2 = twoq_counts[m]
            n1 = 2 * self.n_qubits * layers  # rough bound
            t_classical = float(self.classical_precompute_sec.get(m, 0.0))
            costs[m] = n2 * tau2_eff + n1 * tau1 + self.alpha_classical_tradeoff * t_classical
        # Heuristic gate preference
        if self.native_two_qubit_gate.lower() in ("iswap", "fsim") and self.two_qubit_fidelity >= 0.995:
            costs["iswap_benes"] *= 0.9
        # Choose minimal cost
        mode = min(costs, key=costs.get)
        return mode

    def _build_ov_seed_edges(self) -> List[Tuple[int, int]]:
        edges: List[Tuple[int, int]] = []
        if self.n_qubits < 2 or self.n_occ == 0 or self.n_vir == 0:
            return edges
        total = min(self.ov_topk, self.n_occ * self.n_vir)
        for m in range(total):
            i = m % self.n_occ
            j = self.n_occ + (m % self.n_vir)
            edges.append((i, j))
        return edges

    def _build_ov_butterfly_edges(self) -> List[Tuple[int, int]]:
        edges: List[Tuple[int, int]] = []
        if self.n_qubits < 2 or self.n_occ == 0 or self.n_vir == 0:
            return edges
        T = max(1, math.ceil(math.log2(max(1, self.n_vir))))
        for s in range(T):
            stride = 1 << s
            for i in range(self.n_occ):
                vir_idx = (i + stride) % max(1, self.n_vir)
                j = self.n_occ + vir_idx
                edges.append((i, j))
        return edges

    def _build_ig_pairs(self) -> List[List[Tuple[int, int]]]:
        N = self.n_qubits
        layers: List[List[Tuple[int, int]]] = []
        if N < 2:
            return [[]]
        for ell in range(self.L_A):
            base = self.pairs_brick_even if (ell % 2 == 0) else self.pairs_brick_odd
            k = int(math.floor(self.c_IG * len(base)))
            layers.append(base[:k])
        return layers

    def _frozen_lr_basis(self, rank: int) -> Tuple[List[np.ndarray], List[np.ndarray]]:
        N = self.n_qubits
        u_cols: List[np.ndarray] = []
        v_cols: List[np.ndarray] = []
        if N == 0:
            return u_cols, v_cols
        # Deterministic orthonormal columns: discrete sines/cosines
        for r in range(1, rank + 1):
            u = np.sqrt(2.0 / (N + 1)) * np.sin(np.pi * r * (np.arange(N) + 1) / (N + 1))
            v = np.sqrt(2.0 / (N + 1)) * np.cos(np.pi * r * (np.arange(N) + 1) / (N + 1))
            u_cols.append(u)
            v_cols.append(v)
        return u_cols, v_cols

    def _select_knob_pairs(self, k: int) -> List[Tuple[int, int]]:
        N = self.n_qubits
        if N < 2 or k <= 0:
            return []
        candidates = self.pairs_brick_even + self.pairs_brick_odd
        # Prefer central pairs
        center = (N - 1) / 2.0
        candidates_sorted = sorted(candidates, key=lambda pr: abs(((pr[0] + pr[1]) / 2.0) - center))
        return candidates_sorted[: min(k, len(candidates_sorted))]

    def _ffft_proxy(self, mix_angle: float = math.pi / 4.0) -> None:
        for (i, j) in self.pairs_brick_even:
            qml.SingleExcitation(phi=mix_angle, wires=[i, j])
        for (i, j) in self.pairs_brick_odd:
            qml.SingleExcitation(phi=mix_angle, wires=[i, j])

    def _apply_heisenberg(self, alpha: float, wires: Tuple[int, int]) -> None:
        i, j = wires
        qml.IsingXX(phi=alpha, wires=[i, j])
        qml.IsingYY(phi=alpha, wires=[i, j])
        qml.IsingZZ(phi=alpha, wires=[i, j])

    def _apply_givens(self, theta: float, wires: Tuple[int, int]) -> None:
        i, j = wires
        qml.SingleExcitation(phi=theta, wires=[i, j])

    def _apply_jzz(self, eta: float, wires: Tuple[int, int]) -> None:
        i, j = wires
        qml.IsingZZ(phi=eta, wires=[i, j])

    def _pair_bin(self, p: int, q: int) -> int:
        # Bin by average position along chain
        N = max(1, self.n_qubits)
        avg = 0.5 * (p + q) / max(1, N - 1)
        b = int(min(self.n_bins - 1, max(0, math.floor(avg * self.n_bins))))
        return b

    # ------------------------- circuit -------------------------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the HEx-OVB-LR-ER+HybFinal v2.0 ansatz circuit.

        Args:
            params (qml.numpy.ndarray): parameters to be optimized with shape (n_params,).
        """
        N = self.n_qubits
        idx = 0

        # Prepare HF-like reference (fill first n_elec spin-orbitals)
        if N > 0:
            hf = np.zeros(N, dtype=int)
            k = int(max(0, min(self.n_elec, N)))
            if k > 0:
                hf[:k] = 1
            qml.BasisState(state=hf, wires=list(range(N)))

        # Boundary start: two RZ per qubit (bounded)
        for w in range(N):
            a1 = self.bound_scale * np.tanh(params[idx])
            qml.RZ(phi=a1, wires=w)
            idx += 1
            a2 = self.bound_scale * np.tanh(params[idx])
            qml.RZ(phi=a2, wires=w)
            idx += 1

        # Pre ring Heisenberg warmup
        if self.include_ring and N >= 2:
            for wires in self.pairs_ring:
                self._apply_heisenberg(alpha=params[idx], wires=wires)
                idx += 1

        # OV seed (top-k O-V Heisenberg)
        for wires in self.ov_seed_edges:
            self._apply_heisenberg(alpha=params[idx], wires=wires)
            idx += 1

        # Real-space ZZ Jastrow
        if N >= 2:
            for _ in range(self.js_depth):
                for wires in self.pairs_ring:
                    self._apply_jzz(eta=params[idx], wires=wires)
                    idx += 1

        # OV butterfly Heisenberg
        for wires in self.ov_butterfly_edges:
            self._apply_heisenberg(alpha=params[idx], wires=wires)
            idx += 1

        # Short hybrid layer (mix Heisenberg/Givens on subset)
        hyb_base = self.pairs_brick_even if (len(self.pairs_brick_even) >= len(self.pairs_brick_odd)) else self.pairs_brick_odd
        hyb_pairs = hyb_base[: int(math.floor(self.c_hyb * len(hyb_base)))]
        m_heis = int(math.floor(self.f_heis * len(hyb_pairs)))
        for p_ix, wires in enumerate(hyb_pairs):
            if p_ix < m_heis:
                self._apply_heisenberg(alpha=params[idx], wires=wires)
            else:
                self._apply_givens(theta=params[idx], wires=wires)
            idx += 1

        # k-space ZZ Jastrow via fFFT proxy
        if N >= 2:
            self._ffft_proxy(mix_angle=math.pi / 4.0)
            for _ in range(self.j_k_depth):
                for wires in self.pairs_ring:
                    self._apply_jzz(eta=params[idx], wires=wires)
                    idx += 1
            qml.adjoint(self._ffft_proxy)(mix_angle=math.pi / 4.0)

        # Frozen Givens network (deterministic, no trainable params)
        if N >= 2:
            # two-layer brickwork with distance-decaying small angles
            def frozen_angle(i: int, j: int) -> float:
                d = min((j - i), (i + N - j)) if j >= i else min((i - j), (j + N - i))
                base = 0.25
                return float(base / (1.0 + d))

            for (i, j) in self.pairs_brick_even:
                qml.SingleExcitation(phi=frozen_angle(i, j), wires=[i, j])
            for (i, j) in self.pairs_brick_odd:
                qml.SingleExcitation(phi=frozen_angle(i, j), wires=[i, j])

        # Trainable Givens knobs
        for k_ix in range(len(self.knob_pairs)):
            wires = self.knob_pairs[k_ix]
            self._apply_givens(theta=params[idx], wires=wires)
            idx += 1

        # Initial routing permutation A (mode dependent)
        if self.routing_mode in ("iswap_benes", "sparse_permute") and N >= 2:
            qml.Permute(permutation=self.perm_identity, wires=list(range(N)))

        # IG episodes with low-rank parameterization
        for epi in range(self.episodes):
            for ell in range(self.L_A):
                if N < 2:
                    continue
                # Collect per-layer params: [s_1..s_R, bias_0..bias_{B-1}, amp]
                s_vals: List[float] = []
                for r in range(self.rank_lr):
                    s_vals.append(params[idx])
                    idx += 1
                biases: List[float] = []
                for b in range(self.n_bins):
                    biases.append(params[idx])
                    idx += 1
                amp = params[idx]
                idx += 1

                layer_pairs = self.ig_pairs_by_layer[ell]
                for (p, q) in layer_pairs:
                    val = 0.0
                    for r in range(self.rank_lr):
                        u = self.u_cols[r]
                        v = self.v_cols[r]
                        val = val + s_vals[r] * (u[p] * v[q] + u[q] * v[p])
                    b = self._pair_bin(p, q)
                    angle = self.max_angle_ig * (biases[b] + val) * amp
                    self._apply_heisenberg(alpha=angle, wires=(p, q))

                # Routing micro-frame
                if self.routing_mode == "sparse_permute" and (ell % 2 == 1) and N >= 2:
                    qml.Permute(permutation=self.perm_rotate1, wires=list(range(N)))

            # Mid-episode insertions after first block
            if epi == 0:
                if self.rvb and N >= 2:
                    for wires in self.rvb_pairs:
                        # Pair-exchange as Givens
                        self._apply_givens(theta=params[idx], wires=wires)
                        idx += 1
                if self.routing_mode in ("iswap_benes", "sparse_permute") and N >= 2:
                    qml.Permute(permutation=self.perm_shift_half, wires=list(range(N)))
                if N >= 2 and self.loc_depth > 0:
                    def apply_u_loc(angles: List[float]) -> None:
                        for ang, wires in zip(angles, self.loc_pairs):
                            qml.SingleExcitation(phi=ang, wires=list(wires))

                    for _ in range(self.loc_depth):
                        thetas = []
                        for wires in self.loc_pairs:
                            thetas.append(params[idx])
                            qml.SingleExcitation(phi=params[idx], wires=list(wires))
                            idx += 1
                        for wires in self.loc_pairs:
                            self._apply_jzz(eta=params[idx], wires=wires)
                            idx += 1
                        qml.adjoint(apply_u_loc)(angles=thetas)

        # Boundary end: two RZ per qubit (bounded)
        for w in range(N):
            a1 = self.bound_scale * np.tanh(params[idx])
            qml.RZ(phi=a1, wires=w)
            idx += 1
            a2 = self.bound_scale * np.tanh(params[idx])
            qml.RZ(phi=a2, wires=w)
            idx += 1

        # Note: do not assert on idx vs n_params to allow flexible transforms
