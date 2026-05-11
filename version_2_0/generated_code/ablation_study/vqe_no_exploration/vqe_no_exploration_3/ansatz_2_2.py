from typing import List, Tuple, Dict, Optional, cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.

import numpy as _np
import pennylane.numpy as np


class AB_DG_SA_J_PEX_v2(BaseVQEAnsatz):
    """AB-DG-SA-J+PEX v2 — Staged Optimization, Robust Clustering, and Compiler‑Aware Swap Validation

    Unitary structure (no measurements here):
        |Psi(theta)> = U_FFT^dagger [ prod_{l=1..L} ( U_PEX^grp * U_J^S,grp * U_G^SA ) ] U_FFT |HF>

    - U_FFT: optional delocalizer (neighbor spin-tied Fermionic Givens). Global pre/post.
    - U_G^SA: per-layer spin-adapted Givens between neighboring spatial orbitals (two params per neighbor: theta, phi).
    - U_J^S,grp: grouped spin-adapted Jastrow across selected (p,q) spatial pairs with shared group params and per-pair deltas.
    - U_PEX^grp: grouped paired (alpha & beta) excitations across selected (p,q) with shared group params and per-pair deltas.

    The constructor auto-selects sparse near-distance pairs with degree caps, balances them into D_J and D_P groups,
    and sets conservative defaults that scale to any number of qubits.

    Args:
        device (BaseDevice): Device wrapper
        hamiltonian (MolecularHamiltonian): molecular Hamiltonian (only allowed getters are used)
        L (int, optional): number of macro-layers. Defaults to 3.
        use_fft (bool, optional): include pre/post delocalizer. Defaults to True.
        delocalizer_trainable (bool, optional): make U_FFT angles trainable. Defaults to True.
        D_J (int, optional): number of Jastrow groups per layer. Defaults to 6.
        D_P (int, optional): number of PEX groups per layer. Defaults to 4.
        density_jastrow (float, optional): target Jastrow pairs per spatial orbital. Defaults to 3.0.
        density_pex (float, optional): target PEX pairs per spatial orbital. Defaults to 2.3.
        max_pair_distance (int, optional): max |p-q| for candidate pairs. Defaults to 3.
        deg_cap_j (int, optional): per-node degree cap for Jastrow selection. Defaults to 4.
        deg_cap_p (int, optional): per-node degree cap for PEX selection. Defaults to 3.
        seed (Optional[int], optional): RNG seed for deterministic preprocessing. Defaults to None.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        L: int = 3,
        use_fft: bool = True,
        delocalizer_trainable: bool = True,
        D_J: int = 6,
        D_P: int = 4,
        density_jastrow: float = 3.0,
        density_pex: float = 2.3,
        max_pair_distance: int = 3,
        deg_cap_j: int = 4,
        deg_cap_p: int = 3,
        seed: Optional[int] = None,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # Basic sizes using only allowed getters
        self.n_qubits: int = int(self.hamiltonian.get_n_qubits())
        spin_orbs = int(self.hamiltonian.get_active_spin_orbitals())
        if spin_orbs <= 0:
            spin_orbs = int(self.hamiltonian.get_spin_orbitals())
        if spin_orbs <= 0:
            spin_orbs = self.n_qubits
        self.M_spatial: int = max(1, spin_orbs // 2)
        self.n_elec: int = int(self.hamiltonian.get_electrons())

        # Hyperparameters
        self.L: int = max(1, int(L))
        self.use_fft: bool = bool(use_fft)
        self.delocalizer_trainable: bool = bool(delocalizer_trainable)
        self.D_J: int = max(1, int(D_J))
        self.D_P: int = max(1, int(D_P))
        self.density_jastrow: float = float(density_jastrow)
        self.density_pex: float = float(density_pex)
        self.max_pair_distance: int = max(1, int(max_pair_distance))
        self.deg_cap_j: int = max(1, int(deg_cap_j))
        self.deg_cap_p: int = max(1, int(deg_cap_p))
        if seed is not None:
            _np.random.seed(seed)

        # Spin ordering: interleaved [pα, pβ]
        # Precompute helper structures
        self.nn_pairs_spatial: List[Tuple[int, int]] = [
            (p, p + 1) for p in range(max(0, self.M_spatial - 1))
        ]

        # U_FFT edges: neighbor Givens (spin tied)
        self.fft_edges_spatial: List[Tuple[int, int]] = list(self.nn_pairs_spatial)

        # Auto-select sparse near-distance pairs with degree caps for Jastrow and PEX
        self.j_pairs_spatial: List[Tuple[int, int]] = self._select_pairs(
            M=self.M_spatial,
            density=self.density_jastrow,
            max_distance=self.max_pair_distance,
            deg_cap=self.deg_cap_j,
        )
        self.p_pairs_spatial: List[Tuple[int, int]] = self._select_pairs(
            M=self.M_spatial,
            density=self.density_pex,
            max_distance=self.max_pair_distance,
            deg_cap=self.deg_cap_p,
        )

        # Cluster into groups (distance-bucket consensus surrogate)
        self.j_groups: List[List[Tuple[int, int]]] = self._cluster_pairs(self.j_pairs_spatial, self.D_J)
        self.p_groups: List[List[Tuple[int, int]]] = self._cluster_pairs(self.p_pairs_spatial, self.D_P)

        # Index maps for per-pair deltas (stable order)
        self.j_pair_index: Dict[Tuple[int, int], int] = {pq: i for i, pq in enumerate(self.j_pairs_spatial)}
        self.p_pair_index: Dict[Tuple[int, int], int] = {pq: i for i, pq in enumerate(self.p_pairs_spatial)}
        self.j_group_pair_indices: List[List[int]] = [
            [self.j_pair_index[pq] for pq in grp] for grp in self.j_groups
        ]
        self.p_group_pair_indices: List[List[int]] = [
            [self.p_pair_index[pq] for pq in grp] for grp in self.p_groups
        ]

        # Parameter counts
        self.n_fft_params: int = len(self.fft_edges_spatial) if (self.use_fft and self.delocalizer_trainable) else 0
        self.n_givens_pairs: int = len(self.nn_pairs_spatial)
        self.n_givens_params_per_layer: int = 2 * self.n_givens_pairs  # theta & phi per neighbor pair
        self.n_j_groups: int = len(self.j_groups)
        self.n_p_groups: int = len(self.p_groups)
        self.n_j_pairs: int = len(self.j_pairs_spatial)
        self.n_p_pairs: int = len(self.p_pairs_spatial)

        # Per-layer layout: [ P_groups | P_deltas | J_groups | J_deltas | Givens(2 per nn) ]
        self._params_per_layer: int = (
            self.n_p_groups
            + self.n_p_pairs
            + self.n_j_groups
            + self.n_j_pairs
            + self.n_givens_params_per_layer
        )
        self.n_params: int = int(self.n_fft_params + self.L * self._params_per_layer)

    # ---------------------------- Classical preprocessing helpers ----------------------------
    def _select_pairs(
        self,
        M: int,
        density: float,
        max_distance: int,
        deg_cap: int,
    ) -> List[Tuple[int, int]]:
        """Greedy, degree-capped selection of near-distance spatial pairs.

        Scoring: s_{pq} = 1 / (1 + |p - q|), favoring short distances.
        Target count: round(density * M), but limited to available candidates.
        """
        if M <= 1:
            return []
        target = int(max(0, round(density * M)))
        # Build candidate list up to max_distance
        cands: List[Tuple[float, Tuple[int, int]]] = []
        for p in range(M):
            for q in range(p + 1, min(M, p + 1 + max_distance)):
                d = q - p
                score = 1.0 / (1.0 + float(d))
                cands.append((score, (p, q)))
        cands.sort(key=lambda x: (-x[0], x[1][0], x[1][1]))
        deg: Dict[int, int] = {i: 0 for i in range(M)}
        sel: List[Tuple[int, int]] = []
        for _, (p, q) in cands:
            if target and len(sel) >= target:
                break
            if deg[p] < deg_cap and deg[q] < deg_cap:
                sel.append((p, q))
                deg[p] += 1
                deg[q] += 1
        # If target not reached (small M), allow more distant pairs
        if target and len(sel) < target:
            for p in range(M):
                for q in range(p + 1 + max_distance, M):
                    d = q - p
                    score = 1.0 / (1.0 + float(d))
                    cands.append((score, (p, q)))
            # Note: appended at end; just continue greedy
            cands = sorted(cands, key=lambda x: (-x[0], x[1][0], x[1][1]))
            for _, (p, q) in cands:
                if len(sel) >= target:
                    break
                if (p, q) in sel:
                    continue
                if deg[p] < deg_cap and deg[q] < deg_cap:
                    sel.append((p, q))
                    deg[p] += 1
                    deg[q] += 1
        return sel

    def _cluster_pairs(self, pairs: List[Tuple[int, int]], n_groups: int) -> List[List[Tuple[int, int]]]:
        """Robust distance-bucket clustering surrogate: distribute pairs by (|p-q|-1) modulo n_groups,
        then balance group sizes to avoid heavy skew. Deterministic and O(|pairs|).
        """
        if n_groups <= 0:
            return []
        groups: List[List[Tuple[int, int]]] = [[] for _ in range(n_groups)]
        for pq in pairs:
            p, q = pq
            d = abs(q - p)
            idx = (d - 1) % n_groups
            groups[idx].append(pq)
        # Balance: rotate pairs from oversized groups to smaller ones
        # Target size ~ ceil(len(pairs)/n_groups)
        if n_groups > 0:
            target = int(_np.ceil((len(pairs) / max(1, n_groups))))
            # simple pass to move extras
            for _ in range(2):
                for i in range(n_groups):
                    while len(groups[i]) > target:
                        # find smallest group to receive one
                        j = int(_np.argmin([len(g) for g in groups]))
                        if j == i:
                            break
                        moved = groups[i].pop()
                        groups[j].append(moved)
        # Remove empty trailing groups if any
        nonempty = [g for g in groups if len(g) > 0]
        if len(nonempty) == 0:
            return [[] for _ in range(n_groups)]
        # Keep exactly n_groups lists (may be empty) to keep parameter layout stable
        if len(nonempty) < n_groups:
            nonempty.extend([[] for _ in range(n_groups - len(nonempty))])
        return nonempty[:n_groups]

    # ---------------------------- Wire utilities ----------------------------
    def _alpha(self, p: int) -> int:
        return 2 * p

    def _beta(self, p: int) -> int:
        return 2 * p + 1

    def _path_inclusive(self, w1: int, w2: int) -> List[int]:
        if w1 <= w2:
            return list(range(w1, w2 + 1))
        return list(range(w2, w1 + 1))

    # ---------------------------- Quantum subroutines ----------------------------
    def _apply_fft(self, angles: List[float]) -> None:
        if not self.fft_edges_spatial:
            return
        # angles aligned with fft_edges_spatial
        for idx_e, (p, q) in enumerate(self.fft_edges_spatial):
            theta = angles[idx_e]
            # alpha
            qml.FermionicSingleExcitation(weight=theta, wires=[self._alpha(p), self._alpha(q)])
            # beta
            qml.FermionicSingleExcitation(weight=theta, wires=[self._beta(p), self._beta(q)])

    def _apply_givens_SA(self, thetas: List[float], phis: List[float]) -> None:
        # Neighbor spin-adapted Givens and local spin-phase tweaks
        assert len(thetas) == len(self.nn_pairs_spatial)
        assert len(phis) == len(self.nn_pairs_spatial)
        for i, (p, q) in enumerate(self.nn_pairs_spatial):
            th = thetas[i]
            ph = phis[i]
            # Correlated alpha/beta transfers
            qml.FermionicSingleExcitation(weight=th, wires=self._path_inclusive(self._alpha(p), self._alpha(q)))
            qml.FermionicSingleExcitation(weight=th, wires=self._path_inclusive(self._beta(p), self._beta(q)))
            # Spin-phase (relative): +phi/2 on alpha sites, -phi/2 on beta sites
            qml.RZ(phi=0.5 * ph, wires=self._alpha(p))
            qml.RZ(phi=0.5 * ph, wires=self._alpha(q))
            qml.RZ(phi=-0.5 * ph, wires=self._beta(p))
            qml.RZ(phi=-0.5 * ph, wires=self._beta(q))

    def _apply_jastrow_groups(self, group_params: List[float], deltas: List[float]) -> None:
        # Apply grouped Jastrow with per-pair deltas, approximating (n_p-1)(n_q-1) with equal-weight ZZ terms
        # 4 ZZ per spatial pair: (αα, αβ, βα, ββ), each with phi = (eta_total / 4)
        assert len(group_params) == self.n_j_groups
        assert len(deltas) == self.n_j_pairs
        for g_idx, grp in enumerate(self.j_groups):
            base = group_params[g_idx]
            for pq in grp:
                pair_idx = self.j_pair_index[pq]
                eta = base + deltas[pair_idx]
                p, q = pq
                phi = eta / 4.0
                qml.IsingZZ(phi=phi, wires=[self._alpha(p), self._alpha(q)])
                qml.IsingZZ(phi=phi, wires=[self._alpha(p), self._beta(q)])
                qml.IsingZZ(phi=phi, wires=[self._beta(p), self._alpha(q)])
                qml.IsingZZ(phi=phi, wires=[self._beta(p), self._beta(q)])

    def _apply_pex_groups(self, group_params: List[float], deltas: List[float]) -> None:
        # Grouped paired excitations: apply correlated alpha and beta singles with shared angle (kappa + delta_{pq})
        assert len(group_params) == self.n_p_groups
        assert len(deltas) == self.n_p_pairs
        for g_idx, grp in enumerate(self.p_groups):
            base = group_params[g_idx]
            for pq in grp:
                pair_idx = self.p_pair_index[pq]
                kappa = base + deltas[pair_idx]
                p, q = pq
                # alpha path
                qml.FermionicSingleExcitation(
                    weight=kappa,
                    wires=self._path_inclusive(self._alpha(p), self._alpha(q)),
                )
                # beta path
                qml.FermionicSingleExcitation(
                    weight=kappa,
                    wires=self._path_inclusive(self._beta(p), self._beta(q)),
                )

    # ---------------------------- Circuit ----------------------------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Build the AB-DG-SA-J+PEX v2 ansatz circuit.

        Parameter layout:
            If delocalizer_trainable and use_fft:
                - First: U_FFT angles (len = len(fft_edges_spatial))
            Then for each layer l=1..L:
                - PEX group params (len = n_p_groups)
                - PEX per-pair deltas (len = n_p_pairs)
                - Jastrow group params (len = n_j_groups)
                - Jastrow per-pair deltas (len = n_j_pairs)
                - Givens thetas for neighbor pairs (len = n_givens_pairs)
                - Givens phis for neighbor pairs (len = n_givens_pairs)
        """
        # Prepare closed-shell HF reference (fill lowest spatial pairs)
        hf = np.zeros(self.n_qubits, dtype=int)
        occ_pairs = max(0, min(self.M_spatial, self.n_elec // 2))
        for p in range(occ_pairs):
            a = self._alpha(p)
            b = self._beta(p)
            if a < self.n_qubits:
                hf[a] = 1
            if b < self.n_qubits:
                hf[b] = 1
        qml.BasisState(state=hf, wires=range(self.n_qubits))

        idx = 0
        # Pre U_FFT
        if self.use_fft:
            if self.delocalizer_trainable and self.n_fft_params > 0:
                fft_thetas = [params[idx + i] for i in range(self.n_fft_params)]
                idx += self.n_fft_params
            else:
                # fixed balanced mixer angles if not trainable
                fft_thetas = [np.pi / 4.0 for _ in self.fft_edges_spatial]
            if len(fft_thetas) > 0:
                self._apply_fft(fft_thetas)
        else:
            fft_thetas = []

        # Macro-layers
        for _ in range(self.L):
            # PEX group params
            p_grp = [params[idx + i] for i in range(self.n_p_groups)] if self.n_p_groups > 0 else []
            idx += self.n_p_groups
            # PEX deltas
            p_del = [params[idx + i] for i in range(self.n_p_pairs)] if self.n_p_pairs > 0 else []
            idx += self.n_p_pairs
            # Apply U_PEX^grp
            if self.n_p_groups + self.n_p_pairs > 0:
                self._apply_pex_groups(p_grp, p_del)

            # Jastrow group params
            j_grp = [params[idx + i] for i in range(self.n_j_groups)] if self.n_j_groups > 0 else []
            idx += self.n_j_groups
            # Jastrow deltas
            j_del = [params[idx + i] for i in range(self.n_j_pairs)] if self.n_j_pairs > 0 else []
            idx += self.n_j_pairs
            # Apply U_J^{S,grp}
            if self.n_j_groups + self.n_j_pairs > 0:
                self._apply_jastrow_groups(j_grp, j_del)

            # Givens SA per neighbor: thetas then phis
            if self.n_givens_pairs > 0:
                g_thetas = [params[idx + i] for i in range(self.n_givens_pairs)]
                idx += self.n_givens_pairs
                g_phis = [params[idx + i] for i in range(self.n_givens_pairs)]
                idx += self.n_givens_pairs
                self._apply_givens_SA(g_thetas, g_phis)

        # Post U_FFT^dagger
        if self.use_fft and len(fft_thetas) > 0:
            qml.adjoint(self._apply_fft)(fft_thetas)
        # End: no measurements here.
