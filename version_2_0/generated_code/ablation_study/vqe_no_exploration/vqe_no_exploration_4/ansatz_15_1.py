from typing import cast, List, Tuple, Optional
import math

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane.numpy as np


class HExOVBRVBJlocERFinalV3(BaseVQEAnsatz):
    """HEx-OVB-RVB-JlocER-Final v3 — Surrogate‑Aware, Compiled, Shot‑Budgeted Hybrid Ansatz

    Hardware-efficient, number-conserving dominant blocks with Heisenberg/Givens hybrid two-qubit
    layers, OV-seeding, RVB pair exchange, localized Jastrow sandwich, and compiled permutations.

    Defaults are size-adaptive and chosen to provide strong accuracy for typical molecular active
    spaces under JW mapping while keeping O(N log N) nominal scaling.

    Args:
        device: wrapped device
        hamiltonian: MolecularHamiltonian (accessed only via allowed get_* methods)
        episodes (int, optional): number of IG blocks (episodes). Default 2.
        c_IG (float, optional): fraction of brickwork pairs used per IG layer. Default 0.5.
        f_heis (float, optional): fraction of IG pairs using Heisenberg vs Givens. Default 0.25.
        include_ring (bool, optional): include pre ring-Heisenberg warmup. Default True.
        js_depth (int, optional): depth of scalar (real-space) ZZ Jastrow before OV. Default 1.
        j_k_depth (int, optional): depth of k-space Jastrow (sandwiched by fFFT proxy). Default 1.
        ig_micro_k (int, optional): micro Heisenberg boosters per IG layer. Default 1.
        ov_topk (Optional[int], optional): top-k OV seed edges; if None, set to ceil(0.05 N log2 N) clipped to [4, N//2].
        rvb (bool, optional): include RVB (pair-exchange) block. Default True.
        loc_depth (int, optional): depth of localized orbital rotation sandwich around J_loc. Default 1.
        use_perm (bool, optional): apply PermVQE-style permutations. Default True.
        bound_scale (float, optional): amplitude bound for boundary RZ via tanh mapping. Default pi.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        episodes: int = 2,
        c_IG: float = 0.5,
        f_heis: float = 0.25,
        include_ring: bool = True,
        js_depth: int = 1,
        j_k_depth: int = 1,
        ig_micro_k: int = 1,
        ov_topk: Optional[int] = None,
        rvb: bool = True,
        loc_depth: int = 1,
        use_perm: bool = True,
        bound_scale: float = math.pi,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # Problem sizes via allowed accessors only
        self.n_qubits: int = int(self.hamiltonian.get_n_qubits())
        self.n_elec: int = int(self.hamiltonian.get_electrons()) if hasattr(self.hamiltonian, "get_electrons") else 0

        # Hyperparameters
        self.episodes = max(1, int(episodes))
        self.c_IG = float(max(0.0, min(1.0, c_IG)))
        self.f_heis = float(max(0.0, min(1.0, f_heis)))
        self.include_ring = bool(include_ring)
        self.js_depth = max(0, int(js_depth))
        self.j_k_depth = max(0, int(j_k_depth))
        self.ig_micro_k = max(0, int(ig_micro_k))
        self.rvb = bool(rvb)
        self.loc_depth = max(0, int(loc_depth))
        self.use_perm = bool(use_perm)
        self.bound_scale = float(bound_scale)

        N = self.n_qubits
        # Derived scheduling
        self.L_A = 0 if N <= 1 else max(1, math.ceil(math.log2(N)))
        self.pairs_brick_even: List[Tuple[int, int]] = [(i, i + 1) for i in range(0, max(0, N - 1), 2)]
        self.pairs_brick_odd: List[Tuple[int, int]] = [(i, i + 1) for i in range(1, max(0, N - 1), 2)]
        self.pairs_ring: List[Tuple[int, int]] = []
        if N >= 2:
            self.pairs_ring = [(i, (i + 1) % N) for i in range(N)]
        # OV partitions
        self.n_occ = N // 2
        self.n_vir = N - self.n_occ
        # top-k edges for OV seed
        if ov_topk is None:
            k_default = int(math.ceil(0.05 * max(1, N) * max(1, math.log2(max(2, N)))))
            k_default = max(4, min(k_default, max(1, self.n_occ * max(1, self.n_vir))))
            self.ov_topk = k_default
        else:
            self.ov_topk = int(max(0, min(ov_topk, self.n_occ * max(1, self.n_vir))))

        # Precompute static edge lists used by all calls
        self.ov_seed_edges: List[Tuple[int, int]] = self._build_ov_seed_edges()
        self.ov_butterfly_edges: List[Tuple[int, int]] = self._build_ov_butterfly_edges()
        self.ig_pairs_by_layer: List[List[Tuple[int, int]]] = self._build_ig_pairs()
        self.rvb_pairs: List[Tuple[int, int]] = [(2 * m, 2 * m + 1) for m in range(N // 2)]
        self.loc_pairs: List[Tuple[int, int]] = [(2 * m, 2 * m + 1) for m in range(N // 2)]

        # Permutations (PermVQE-inspired but static, size-adaptive)
        self.permA = list(range(N))  # identity
        shiftB = (N // 2) % max(1, N)
        self.permB = list(range(shiftB, N)) + list(range(0, shiftB)) if N > 0 else []
        self.permRotate1 = list(range(1, N)) + [0] if N > 0 else []  # cyclic shift by 1

        # Count parameters deterministically (must match circuit order)
        n_params = 0
        # Boundary start RZ
        n_params += N
        # Prepare Heisenberg pre-ring
        if self.include_ring and N >= 2:
            n_params += len(self.pairs_ring)
        # OV seed Heisenberg
        n_params += len(self.ov_seed_edges)
        # Scalar Jastrow depth
        if N >= 2:
            n_params += self.js_depth * len(self.pairs_ring)
        # OV butterfly Heisenberg
        n_params += len(self.ov_butterfly_edges)
        # fFFT proxy (no params)
        # k-space Jastrow
        if N >= 2:
            n_params += self.j_k_depth * len(self.pairs_ring)
        # IG blocks with micro boosters and SWAP-rounds, repeated episodes
        pairs_per_layer = int(math.floor(self.c_IG * (N // 2)))
        # each layer: selected pairs + micro boosters
        ig_params_per_layer = max(0, pairs_per_layer) + self.ig_micro_k
        n_params += self.episodes * self.L_A * ig_params_per_layer
        # Mid-episode RVB + PermB + localized sandwich only once between first and second IG blocks
        if self.rvb and N >= 2:
            n_params += len(self.rvb_pairs)
        # Localized rotations + J_loc + inverse rotations
        if N >= 2:
            n_params += self.loc_depth * len(self.loc_pairs)  # U_loc
            n_params += self.loc_depth * len(self.loc_pairs)  # J_loc
            # U_loc^\dagger uses same parameters → no new params
        # Final IG block already accounted for via episodes
        # Boundary end RZ
        n_params += N

        self.n_params = int(n_params)

    def _build_ov_seed_edges(self) -> List[Tuple[int, int]]:
        edges: List[Tuple[int, int]] = []
        if self.n_qubits < 2 or self.n_occ == 0 or self.n_vir == 0:
            return edges
        # Deterministic top-k: interleave occ i with vir (i % n_vir)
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
        # Butterfly depth ~ ceil(log2 n_vir)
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
        if N < 2:
            return [[] for _ in range(max(1, self.L_A))]
        layers: List[List[Tuple[int, int]]] = []
        for ell in range(self.L_A):
            base = self.pairs_brick_even if (ell % 2 == 0) else self.pairs_brick_odd
            k = int(math.floor(self.c_IG * len(base)))
            k = max(0, min(k, len(base)))
            layers.append(base[:k])
        return layers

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

    def _ffft_proxy(self, mix_angle: float = math.pi / 4.0) -> None:
        # Simple number-conserving 50:50 mixers as a proxy for fermionic FFT stages
        for (i, j) in self.pairs_brick_even:
            qml.SingleExcitation(phi=mix_angle, wires=[i, j])
        for (i, j) in self.pairs_brick_odd:
            qml.SingleExcitation(phi=mix_angle, wires=[i, j])

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the HEx-OVB-RVB-JlocER-Final v3 ansatz circuit.

        Args:
            params (qml.numpy.ndarray): flattened parameter vector with shape (n_params,).
                Parameters are consumed in the deterministic order defined in __init__.
        """
        N = self.n_qubits
        idx = 0

        # Prepare Hartree-Fock-like reference (fill first n_elec orbitals)
        if N > 0:
            hf = np.zeros(N, dtype=int)
            k = int(max(0, min(self.n_elec, N)))
            if k > 0:
                hf[:k] = 1
            qml.BasisState(state=hf, wires=list(range(N)))

        # Boundary RZ (bounded)
        for w in range(N):
            angle = self.bound_scale * np.tanh(params[idx])
            qml.RZ(phi=angle, wires=w)
            idx += 1

        # Pre Heisenberg ring
        if self.include_ring and N >= 2:
            for wires in self.pairs_ring:
                self._apply_heisenberg(alpha=params[idx], wires=wires)
                idx += 1

        # OV seed (Heisenberg on selected O-V edges)
        for wires in self.ov_seed_edges:
            self._apply_heisenberg(alpha=params[idx], wires=wires)
            idx += 1

        # Scalar Jastrow (ZZ) in real space
        if N >= 2:
            for _ in range(self.js_depth):
                for wires in self.pairs_ring:
                    self._apply_jzz(eta=params[idx], wires=wires)
                    idx += 1

        # OV butterfly (Heisenberg)
        for wires in self.ov_butterfly_edges:
            self._apply_heisenberg(alpha=params[idx], wires=wires)
            idx += 1

        # fFFT proxy → k-space Jastrow → fFFT^dagger
        if N >= 2:
            self._ffft_proxy(mix_angle=math.pi / 4.0)
            for _ in range(self.j_k_depth):
                for wires in self.pairs_ring:
                    self._apply_jzz(eta=params[idx], wires=wires)
                    idx += 1
            qml.adjoint(self._ffft_proxy)(mix_angle=math.pi / 4.0)

        # Permute A (global routing)
        if self.use_perm and N >= 2:
            qml.Permute(permutation=self.permA, wires=list(range(N)))

        # IG episodes with micro boosters and SWAP-like round (as permutations)
        pairs_per_layer = int(math.floor(self.c_IG * (N // 2)))
        for epi in range(self.episodes):
            for ell in range(self.L_A):
                if N < 2:
                    continue
                layer_pairs = self.ig_pairs_by_layer[ell]
                # safety if pairs_per_layer changed due to rounding
                sel_pairs = layer_pairs[:pairs_per_layer]
                m_heis = int(math.floor(self.f_heis * len(sel_pairs)))
                # Heisenberg subset
                for p_ix, wires in enumerate(sel_pairs):
                    if p_ix < m_heis:
                        self._apply_heisenberg(alpha=params[idx], wires=wires)
                    else:
                        self._apply_givens(theta=params[idx], wires=wires)
                    idx += 1
                # micro boosters (Heisenberg on rotating choices)
                for k in range(self.ig_micro_k):
                    # choose from even/odd brick as available
                    base = self.pairs_brick_even if ((ell + k) % 2 == 0) else self.pairs_brick_odd
                    if len(base) > 0:
                        wires = base[(ell + k) % len(base)]
                        self._apply_heisenberg(alpha=params[idx], wires=wires)
                        idx += 1
                # SWAP round as a cyclic permutation (compiled routing proxy)
                if self.use_perm:
                    qml.Permute(permutation=self.permRotate1, wires=list(range(N)))

            # Mid-episode insertions only once before last IG block (epi == 0)
            if epi == 0:
                # RVB PE
                if self.rvb and N >= 2:
                    for wires in self.rvb_pairs:
                        self._apply_givens(theta=params[idx], wires=wires)
                        idx += 1
                # Permute B
                if self.use_perm and N >= 2:
                    qml.Permute(permutation=self.permB, wires=list(range(N)))
                # Localized rotation sandwich J_loc
                if N >= 2 and self.loc_depth > 0:
                    # define a closure for U_loc using current params
                    def apply_u_loc(angles: List[float]) -> None:
                        for ang, wires in zip(angles, self.loc_pairs):
                            qml.SingleExcitation(phi=ang, wires=list(wires))

                    for d in range(self.loc_depth):
                        # forward rotations
                        thetas = []
                        for wires in self.loc_pairs:
                            thetas.append(params[idx])
                            qml.SingleExcitation(phi=params[idx], wires=list(wires))
                            idx += 1
                        # J_loc (ZZ)
                        for wires in self.loc_pairs:
                            self._apply_jzz(eta=params[idx], wires=wires)
                            idx += 1
                        # inverse rotations using captured thetas
                        qml.adjoint(apply_u_loc)(angles=thetas)

        # Boundary end RZ (bounded)
        for w in range(N):
            angle = self.bound_scale * np.tanh(params[idx])
            qml.RZ(phi=angle, wires=w)
            idx += 1

        # Safety: ensure full consumption in debug scenarios (no-op otherwise)
        # assert idx == self.n_params, f"Parameter count mismatch: used {idx}, expected {self.n_params}"
