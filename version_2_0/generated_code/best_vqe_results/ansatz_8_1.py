from typing import List, Sequence, Tuple, Dict, Optional, cast

import numpy as np
import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class SAGARApiK2PalUTv3(BaseVQEAnsatz):
    """SAGA-RAπ-K2-Pal-UT-v3 ansatz.

    Implements a palindromic K=2 layer structure with signed/split spectral seeding
    for pair-mixing blocks parameterized by a low-rank orthonormal basis Q and signed amplitudes.

    Hyperparameters are dataset-independent and have defaults chosen for stability and accuracy.

    Args:
        device (BaseDevice): quantum device wrapper
        hamiltonian (MolecularHamiltonian): molecular Hamiltonian wrapper
        L (int, optional): number of palindromic layers. Defaults to 4.
        r (int, optional): low-rank factors for pair block. Defaults to 3.
        s_pair (int, optional): sparsity: top partner count per qubit for pair couplings. Defaults to 2.
        share_Q (str, optional): Q sharing policy: 'none', 'across2', or 'global'. Defaults to 'none'.
        seed (Optional[int], optional): RNG seed for reproducibility. Defaults to 13.
        magnitude_seed_fallback (bool, optional): if True, fall back to magnitude-only seeding if needed. Defaults to True.
        include_phases (bool, optional): include per-wire RZ phases. Defaults to True.
        include_occ_vir (bool, optional): include occ/vir half-block RY mixers. Defaults to True.
        include_pi_mixer (bool, optional): include global π-system XX ring mixer. Defaults to True.
        qr_correction_K (int, optional): periodic polar/SVD correction period (not used inside circuit). Defaults to 10.
        qr_tol (float, optional): orthogonality drift tolerance (not used inside circuit). Defaults to 1e-6.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        L: int = 4,
        r: int = 3,
        s_pair: int = 2,
        share_Q: str = "none",
        seed: Optional[int] = 13,
        magnitude_seed_fallback: bool = True,
        include_phases: bool = True,
        include_occ_vir: bool = True,
        include_pi_mixer: bool = True,
        qr_correction_K: int = 10,
        qr_tol: float = 1e-6,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # System sizes strictly via allowed API
        self.n_qubits: int = int(self.hamiltonian.get_n_qubits())
        # electrons for HF reference (prefer active if available)
        active_e = int(self.hamiltonian.get_active_electrons())
        total_e = int(self.hamiltonian.get_electrons())
        self.n_electrons: int = active_e if active_e > 0 else total_e
        self.n_electrons = int(max(0, min(self.n_electrons, self.n_qubits)))

        # Hyperparameters
        self.L: int = int(max(1, L))
        self.r: int = int(max(1, min(r, max(1, self.n_qubits))))
        self.s_pair: int = int(max(1, min(s_pair, max(1, self.n_qubits - 1))))
        self.share_Q: str = share_Q if share_Q in {"none", "across2", "global"} else "none"
        self.magnitude_seed_fallback: bool = bool(magnitude_seed_fallback)
        self.include_phases: bool = bool(include_phases)
        self.include_occ_vir: bool = bool(include_occ_vir)
        self.include_pi_mixer: bool = bool(include_pi_mixer)
        self.qr_correction_K: int = int(max(1, qr_correction_K))
        self.qr_tol: float = float(max(0.0, qr_tol))

        # RNG for reproducibility
        self._rng = np.random.default_rng(seed if seed is not None else 13)

        # Build signed sparse A and pairs
        self.A: np.ndarray = self._build_signed_sparse_A(
            n=self.n_qubits, s_pair=self.s_pair
        )
        self.pairs: List[Tuple[int, int]] = self._unique_pairs_from_A(self.A, self.s_pair)

        # Signed-split spectral seeding to form orthonormal Q
        Q_seed = self._signed_split_spectral_Q(self.A, self.r)

        # Build per-layer Q according to sharing policy
        self.Q_list: List[np.ndarray] = self._build_Q_list(Q_seed, self.L, self.share_Q)

        # Parameter bookkeeping: per-layer parameter blocks
        # For each layer: [phases (N if enabled)] + [gamma_occ, gamma_vir, gamma_pi if enabled] + [gamma_fwd (r)] + [gamma_bwd (r)]
        self.per_layer_phase = self.include_phases
        self.per_layer_occvir = self.include_occ_vir
        self.per_layer_pi = self.include_pi_mixer

        self._block_sizes: Dict[str, int] = {
            "phase": self.n_qubits if self.per_layer_phase else 0,
            "occvir": (2 if self.per_layer_occvir else 0),
            "pi": (1 if self.per_layer_pi else 0),
            "gamma_fwd": self.r,
            "gamma_bwd": self.r,
        }
        self._layer_param_count: int = sum(self._block_sizes.values())
        self.n_params: int = self.L * self._layer_param_count

        # Precompute index offsets for fast slicing
        self._offsets: Dict[str, int] = {}
        ofs = 0
        for key in ["phase", "occvir", "pi", "gamma_fwd", "gamma_bwd"]:
            self._offsets[key] = ofs
            ofs += self._block_sizes[key]

        # Cached HF bitstring for state preparation
        self._hf_state = self._hartree_fock_bitstring(self.n_qubits, self.n_electrons)

    def _hartree_fock_bitstring(self, n: int, ne: int) -> np.ndarray:
        bits = np.zeros(n, dtype=int)
        if ne > 0:
            bits[: min(ne, n)] = 1
        return bits

    def _build_signed_sparse_A(self, n: int, s_pair: int) -> np.ndarray:
        """Construct a reproducible signed sparse coupling matrix A (NxN), symmetric, zero diagonal.

        Heuristic: prioritize near-neighbor couplings with alternating signs and 1/|p-q| weights.
        """
        A = np.zeros((n, n), dtype=float)
        for p in range(n):
            # candidate partners sorted by distance
            candidates = [q for q in range(n) if q != p]
            candidates.sort(key=lambda q: abs(q - p))
            for q in candidates[: s_pair]:
                sign = 1.0 if ((p + q) % 2 == 0) else -1.0
                w = 1.0 / float(abs(p - q))
                A[p, q] = sign * w
                A[q, p] = sign * w
        np.fill_diagonal(A, 0.0)
        return A

    def _unique_pairs_from_A(self, A: np.ndarray, s_pair: int) -> List[Tuple[int, int]]:
        n = A.shape[0]
        pair_set = set()
        for p in range(n):
            # pick top s_pair by absolute weight
            partner_scores = [(q, abs(A[p, q])) for q in range(n) if q != p and A[p, q] != 0.0]
            partner_scores.sort(key=lambda t: t[1], reverse=True)
            for q, _ in partner_scores[: s_pair]:
                i, j = (p, q) if p < q else (q, p)
                pair_set.add((i, j))
        pairs = list(pair_set)
        pairs.sort()
        return pairs

    def _signed_split_spectral_Q(self, A: np.ndarray, r: int) -> np.ndarray:
        n = A.shape[0]
        # Split positive and negative parts
        M_pos = np.clip(A, 0.0, None)
        M_neg = np.clip(-A, 0.0, None)
        # symmetrize the split parts to ensure symmetric matrices
        M_pos = 0.5 * (M_pos + M_pos.T)
        M_neg = 0.5 * (M_neg + M_neg.T)

        # target allocation: roughly half from each split
        r_pos = r // 2 + (r % 2)
        r_neg = r - r_pos

        vecs: List[np.ndarray] = []

        def top_eigvecs(M: np.ndarray, k: int) -> List[np.ndarray]:
            if k <= 0:
                return []
            # Add a tiny diagonal shift to avoid degeneracy issues for zero matrices
            M_ = M + 1e-12 * np.eye(M.shape[0])
            try:
                w, V = np.linalg.eigh(M_)
            except np.linalg.LinAlgError:
                # fallback to SVD on M
                U, s, _ = np.linalg.svd(M, full_matrices=False)
                return [U[:, i] for i in range(min(k, U.shape[1]))]
            idx = np.argsort(w)[::-1]
            out = [V[:, i] for i in idx[: min(k, len(idx))]]
            return out

        vecs.extend(top_eigvecs(M_pos, r_pos))
        vecs.extend(top_eigvecs(M_neg, r_neg))

        # If insufficient directions, fill with randoms
        while len(vecs) < r:
            v = self._rng.normal(size=n)
            vecs.append(v)

        Q = np.stack(vecs[:r], axis=1)  # n x r
        # Orthonormalize columns with thin-QR
        Q, _ = np.linalg.qr(Q)

        # magnitude-only fallback if requested and Q is ill-conditioned
        if self.magnitude_seed_fallback:
            cond = np.linalg.cond(Q.T @ Q)
            if not np.isfinite(cond) or cond > 1e6:
                # Use |A| spectral seed
                A_abs = np.abs(A)
                A_abs = 0.5 * (A_abs + A_abs.T)
                w, V = np.linalg.eigh(A_abs + 1e-12 * np.eye(n))
                idx = np.argsort(w)[::-1]
                Q = V[:, idx[:r]]
                Q, _ = np.linalg.qr(Q)
        return Q[:, :r]

    def _build_Q_list(self, Q_seed: np.ndarray, L: int, share_Q: str) -> List[np.ndarray]:
        if share_Q == "global":
            return [Q_seed for _ in range(L)]
        elif share_Q == "across2":
            Q_list = []
            for ell in range(L):
                # same Q for pairs of consecutive layers
                Q_list.append(Q_seed)
            return Q_list
        # 'none' -> identical seed per layer by default (training can alter externally)
        return [Q_seed for _ in range(L)]

    def _layer_slices(self, layer: int) -> Dict[str, slice]:
        base = layer * self._layer_param_count
        slc: Dict[str, slice] = {}
        for key in ["phase", "occvir", "pi", "gamma_fwd", "gamma_bwd"]:
            o = self._offsets[key]
            m = self._block_sizes[key]
            slc[key] = slice(base + o, base + o + m)
        return slc

    def _apply_occvir_half(self, gamma_occ: float, gamma_vir: float) -> None:
        # Half-block mixers on occupied and virtual partitions using RY rotations
        occ = int(self.n_electrons)
        for w in range(occ):
            qml.RY(phi=gamma_occ, wires=w)
        for w in range(occ, self.n_qubits):
            qml.RY(phi=gamma_vir, wires=w)

    def _apply_pi_ring(self, gamma_pi: float) -> None:
        # Global π-system-inspired ring XX mixer
        n = self.n_qubits
        if n < 2:
            return
        for w in range(n):
            qml.IsingXX(phi=gamma_pi, wires=[w, (w + 1) % n])

    def _apply_pair_block(self, Q: np.ndarray, gammas: Sequence[float]) -> None:
        # Compute theta_pq = sum_k gamma_k * Q[p,k] * Q[q,k] and apply number-conserving two-mode rotations
        if len(self.pairs) == 0:
            return
        # Use PennyLane math to remain compatible with autodiff (avoids casting to float/ArrayBox issues)
        Q_arr = qml.math.asarray(Q)
        g = qml.math.asarray(gammas)
        for (p, q) in self.pairs:
            theta_pq = qml.math.dot(g, Q_arr[p, :] * Q_arr[q, :])
            # SingleExcitation is a fermionic Givens rotation; number-conserving mixer
            qml.SingleExcitation(phi=theta_pq, wires=[p, q])

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the SAGA-RAπ-K2-Pal-UT-v3 circuit.

        Args:
            params (qml.numpy.ndarray): flat parameter vector of shape (n_params,).
                Indexing is handled internally via precomputed offsets.
        """
        # Prepare Hartree-Fock reference state on spin-orbitals
        qml.BasisState(state=self._hf_state, wires=list(range(self.n_qubits)))

        # Layered palindromic structure (K=2)
        for ell in range(self.L):
            slc = self._layer_slices(ell)
            # Phases
            if self.per_layer_phase and self._block_sizes["phase"] > 0:
                ph = params[slc["phase"]]
                for w in range(self.n_qubits):
                    qml.RZ(phi=ph[w], wires=w)

            # First half-block mixers
            if self.per_layer_occvir and self._block_sizes["occvir"] > 0:
                gamma_occ = 0.5 * params[slc["occvir"]][0]
                gamma_vir = 0.5 * params[slc["occvir"]][1]
                self._apply_occvir_half(gamma_occ, gamma_vir)

            if self.per_layer_pi and self._block_sizes["pi"] > 0:
                gamma_pi = params[slc["pi"]][0]
                self._apply_pi_ring(gamma_pi)

            # Forward pair block
            gam_fwd = params[slc["gamma_fwd"]]
            self._apply_pair_block(self.Q_list[ell], gam_fwd)

            # Backward mixers (mirror)
            if self.per_layer_pi and self._block_sizes["pi"] > 0:
                gamma_pi = params[slc["pi"]][0]
                self._apply_pi_ring(gamma_pi)

            gam_bwd = params[slc["gamma_bwd"]]
            self._apply_pair_block(self.Q_list[ell], gam_bwd)

            if self.per_layer_occvir and self._block_sizes["occvir"] > 0:
                gamma_occ = 0.5 * params[slc["occvir"]][0]
                gamma_vir = 0.5 * params[slc["occvir"]][1]
                self._apply_occvir_half(gamma_occ, gamma_vir)
