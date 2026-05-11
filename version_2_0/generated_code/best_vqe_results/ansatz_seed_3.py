from typing import cast, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class JOIA(BaseVQEAnsatz):
    """Jastrow–Orbital Interleaved Ansatz (JOIA).

    Combines number-conserving orbital mixing between HF occupied/virtual spin-orbitals
    with a diagonal Jastrow-like ZZ layer. Orbital mixing angles share a per-layer
    rank-1 structure: theta_{pq} = a * u_p * v_q, compressing parameters to O(N).

    Only allowed MolecularHamiltonian get_* methods are used.

    Args:
        device (BaseDevice): target device wrapper
        hamiltonian (MolecularHamiltonian): molecular Hamiltonian
        layers (int, optional): number of layers L. Defaults to 3.
        K (Optional[int], optional): number of disjoint occ–vir matchings per layer.
            If None, set to 3 when N<12 else 2. Defaults to None.
        jastrow_top_pairs (Optional[int], optional): number of top ZZ pairs t to keep.
            If None, set to min(2N, N(N-1)/2). Defaults to None.
        tau (float, optional): Jastrow temperature to sharpen/flatten normalized weights
            (lower tau -> sharper). Defaults to 1.0.
        small_angle (float, optional): nominal small-angle scale for external initializers.
            Defaults to 0.05.

    Notes:
        - Parameter order per layer: [a, u[0..N_occ-1], v[0..N_vir-1], b].
        - XY couplers act only between same-spin HF occupied and virtual wires.
        - ZZ (Jastrow) acts on a sparsified set across all wires.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        layers: int = 3,
        K: Optional[int] = None,
        jastrow_top_pairs: Optional[int] = None,
        tau: float = 1.0,
        small_angle: float = 0.05,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # Sizes
        self.n_qubits: int = int(self.hamiltonian.get_n_qubits())
        N = self.n_qubits
        n_elec_active = int(self.hamiltonian.get_active_electrons())
        n_elec_full = int(self.hamiltonian.get_electrons())
        n_elec = n_elec_active if n_elec_active > 0 else n_elec_full
        n_spatial = max(1, N // 2)

        # Spin-resolved electron counts (alpha first, then beta block)
        n_alpha = min(n_spatial, (n_elec + 1) // 2)
        n_beta = min(n_spatial, n_elec - n_alpha)

        # Hyperparameters
        self.layers: int = max(1, int(layers))
        self.K: int = int((3 if N < 12 else 2) if K is None else max(1, int(K)))
        self.tau: float = float(max(1e-6, tau))
        self.small_angle: float = float(small_angle)

        # Build Hartree–Fock reference state |Phi_HF>
        self.hf_state = self._build_hf_state(N=N, n_spatial=n_spatial, n_alpha=n_alpha, n_beta=n_beta)

        # Occupied/virtual wire sets (same-spin partitions)
        alpha_occ = list(range(0, max(0, n_alpha)))
        alpha_vir = list(range(max(0, n_alpha), n_spatial))
        beta_occ = list(range(n_spatial, n_spatial + max(0, n_beta)))
        beta_vir = list(range(n_spatial + max(0, n_beta), N))

        self.occ_wires: List[int] = alpha_occ + beta_occ
        self.vir_wires: List[int] = alpha_vir + beta_vir
        self.n_occ: int = len(self.occ_wires)
        self.n_vir: int = len(self.vir_wires)

        # Maps from wire -> local index within u or v vectors
        self.occ_index: Dict[int, int] = {w: i for i, w in enumerate(self.occ_wires)}
        self.vir_index: Dict[int, int] = {w: i for i, w in enumerate(self.vir_wires)}

        # Greedy construction of K disjoint matchings using a heuristic ordering
        self.matchings: List[List[Tuple[int, int]]] = self._build_matchings(
            N=N,
            n_spatial=n_spatial,
            alpha_occ=alpha_occ,
            alpha_vir=alpha_vir,
            beta_occ=beta_occ,
            beta_vir=beta_vir,
            K=self.K,
        )

        # Build Jastrow pair list S with normalized, temperature-controlled weights
        default_t = min(2 * N, (N * (N - 1)) // 2) if N >= 2 else 0
        t_keep = default_t if jastrow_top_pairs is None else max(0, int(jastrow_top_pairs))
        self.jastrow_pairs: List[Tuple[int, int, float]] = self._build_jastrow_pairs(
            N=N, n_spatial=n_spatial, t_keep=t_keep, tau=self.tau, occ_set=set(self.occ_wires)
        )

        # Parameter count per layer = 1 (a) + N_occ + N_vir + 1 (b)
        per_layer = 1 + self.n_occ + self.n_vir + 1
        self.n_params = int(self.layers * per_layer)

    def _build_hf_state(self, N: int, n_spatial: int, n_alpha: int, n_beta: int):
        bits = [0] * N
        for i in range(min(n_alpha, n_spatial)):
            bits[i] = 1
        for j in range(min(n_beta, n_spatial)):
            w = n_spatial + j
            if w < N:
                bits[w] = 1
        return qml.numpy.array(bits, dtype=int)

    def _pair_weight_xy(self, p: int, q: int, n_spatial: int) -> float:
        # Distance- and spin-aware heuristic proxy for |h_pq| between occ-vir same-spin pairs
        sp_p = p if p < n_spatial else p - n_spatial
        sp_q = q if q < n_spatial else q - n_spatial
        dist = abs(sp_p - sp_q)
        sigma = max(1.0, n_spatial / 4.0)
        base = np.exp(-dist / sigma)
        nn_boost = 1.3 if dist == 1 else 1.0
        edge_boost = 1.1 if (sp_p == 0 or sp_q == 0 or sp_p == n_spatial - 1 or sp_q == n_spatial - 1) else 1.0
        return float(base * nn_boost * edge_boost)

    def _build_matchings(
        self,
        N: int,
        n_spatial: int,
        alpha_occ: Sequence[int],
        alpha_vir: Sequence[int],
        beta_occ: Sequence[int],
        beta_vir: Sequence[int],
        K: int,
    ) -> List[List[Tuple[int, int]]]:
        # Build candidate occ-vir pairs per spin with heuristic weights
        candidates: List[Tuple[float, int, int]] = []  # (weight, p, q)
        for p in alpha_occ:
            for q in alpha_vir:
                w = self._pair_weight_xy(p, q, n_spatial)
                candidates.append((w, p, q))
        for p in beta_occ:
            for q in beta_vir:
                w = self._pair_weight_xy(p, q, n_spatial)
                candidates.append((w, p, q))
        # Sort descending by weight
        candidates.sort(key=lambda x: x[0], reverse=True)
        # Initialize K disjoint matchings
        matchings: List[List[Tuple[int, int]]] = [[] for _ in range(K)]
        used_occ: List[set] = [set() for _ in range(K)]
        used_vir: List[set] = [set() for _ in range(K)]
        for _, p, q in candidates:
            for k in range(K):
                if (p not in used_occ[k]) and (q not in used_vir[k]):
                    matchings[k].append((p, q))
                    used_occ[k].add(p)
                    used_vir[k].add(q)
                    break
        return matchings

    def _build_jastrow_pairs(
        self, N: int, n_spatial: int, t_keep: int, tau: float, occ_set: set
    ) -> List[Tuple[int, int, float]]:
        # Coulomb-like proxy s_{pq}: distance-decaying, with boosts for occ-occ and same-spin pairs
        if N < 2:
            return []
        s_list: List[Tuple[int, int, float]] = []
        sigma = max(1.0, n_spatial / 4.0)
        for p in range(N - 1):
            sp_p = p if p < n_spatial else p - n_spatial
            spin_p = 0 if p < n_spatial else 1
            for q in range(p + 1, N):
                sp_q = q if q < n_spatial else q - n_spatial
                spin_q = 0 if q < n_spatial else 1
                dist = abs(sp_p - sp_q)
                base = np.exp(-dist / sigma)
                same_spin = 1.05 if spin_p == spin_q else 1.0
                both_occ = (p in occ_set) and (q in occ_set)
                both_vir = (p not in occ_set) and (q not in occ_set)
                occ_boost = 1.2 if both_occ else (0.95 if both_vir else 1.0)
                nn_boost = 1.15 if dist == 0 else (1.1 if dist == 1 else 1.0)
                s = float(base * same_spin * occ_boost * nn_boost)
                if s > 0.0:
                    s_list.append((p, q, s))
        # Select top t_keep pairs
        s_list.sort(key=lambda t: t[2], reverse=True)
        selected = s_list[: t_keep] if t_keep > 0 else s_list
        if not selected:
            return []
        # Temperature sharpening and normalization
        sharpened = [(p, q, (s ** (1.0 / tau))) for (p, q, s) in selected]
        ssum = float(sum(s for _, _, s in sharpened))
        if ssum <= 0.0:
            norm = 1.0 / float(len(sharpened))
            return [(p, q, norm) for (p, q, _) in sharpened]
        return [(p, q, s / ssum) for (p, q, s) in sharpened]

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the JOIA ansatz.

        Parameter layout per layer: [a, u[0..N_occ-1], v[0..N_vir-1], b].
        """
        N = self.n_qubits
        qml.BasisState(state=self.hf_state, wires=list(range(N)))

        idx = 0
        for _layer in range(self.layers):
            a = params[idx]
            idx += 1
            # u over occupied wires
            u_vals = params[idx : idx + self.n_occ]
            idx += self.n_occ
            # v over virtual wires
            v_vals = params[idx : idx + self.n_vir]
            idx += self.n_vir
            b = params[idx]
            idx += 1

            # Orbital-rotation matchings (XY) with rank-1 shared angles
            for matching in self.matchings:
                for (p, q) in matching:
                    up = u_vals[self.occ_index[p]] if p in self.occ_index else 0.0
                    vq = v_vals[self.vir_index[q]] if q in self.vir_index else 0.0
                    theta = a * up * vq
                    # IsingXY(phi) = exp(i * phi/4 (XX+YY)); set phi = -2 * theta
                    qml.IsingXY(phi=-2.0 * theta, wires=[p, q])

            # Jastrow ZZ layer
            for (p, q, s_hat) in self.jastrow_pairs:
                # IsingZZ(phi) = exp(i * phi/2 ZZ); set phi = -2 * b * s_hat
                qml.IsingZZ(phi=-2.0 * b * s_hat, wires=[p, q])
