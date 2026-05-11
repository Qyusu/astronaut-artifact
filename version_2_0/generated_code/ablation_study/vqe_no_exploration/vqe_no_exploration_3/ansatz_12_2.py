from typing import List, Optional, cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class GC_HEX_XY_CS_kFFT_LF(BaseVQEAnsatz):
    """GC-HEX/XY-CS-kFFT-LF: gate-explicit, size-independent parameter count, with k-binned FFT sandwich and low-rank diagonal J.

    Features (size-independent params):
    - HF reference from electron count.
    - Optional seed HEX/PEX with 1 parameter each (applied across all spatial neighbors).
    - kFFT sandwich: a spin-adapted orbital-rotation layer (theta_fft) around a diagonal J-bin phase (eta_bins).
    - Global diagonal low-rank J gadget(s) (R_J small, default 1), implemented exactly with Z/ZZ rotations.
    - L entangling layers; each layer uses the same 5 parameters regardless of qubit count:
        * beta2: XY on NN along alpha/beta chains
        * beta4: XY on stride-2 along alpha/beta chains
        * zeta: intra-orbital ZZ (pairZ)
        * kappa2: 4-mode double-excitation (range-1 between neighbor orbitals)
        * phi_gsa: spin-adapted single-excitation Givens on neighbors

    All parameter counts are fixed and do not depend on the number of qubits.

    Args:
        device: wrapped backend device
        hamiltonian: MolecularHamiltonian (use only get_* accessors)
        layers: number of repeating entangling blocks (default 4)
        R_J: low-rank diagonal-J ranks (default 1)
        v_rank_vectors: optional list of rank vectors v_{r,k} (length = #spatial orbitals). If None, defaults are built
            (uniform mode for r=0; cosine modes for higher r), auto-normalized.
        use_seed_hex: enable seed HEX-like XY preconditioning (default True)
        use_seed_pex: enable seed PEX (double excitations) preconditioning (default True)
        use_fft: enable kFFT sandwich around binned-J (default True)
        screen_even: if True, apply XY only on even-start edges to reduce crowding (no extra params; default True)
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        layers: int = 4,
        R_J: int = 1,
        v_rank_vectors: Optional[List[List[float]]] = None,
        use_seed_hex: bool = True,
        use_seed_pex: bool = True,
        use_fft: bool = True,
        screen_even: bool = True,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # Sizes
        self.n_qubits: int = self.hamiltonian.get_n_qubits()
        n_spin_orb = self.hamiltonian.get_spin_orbitals()
        self.M_spatial: int = max(1, int(n_spin_orb // 2))

        # Hyperparameters
        self.layers: int = max(1, int(layers))
        self.R_J: int = max(0, int(R_J))
        self.use_seed_hex: bool = bool(use_seed_hex)
        self.use_seed_pex: bool = bool(use_seed_pex)
        self.use_fft: bool = bool(use_fft)
        self.screen_even: bool = bool(screen_even)

        # Rank vectors for low-rank J; build normalized defaults if not provided
        self.v_rank_vectors: List[List[float]] = self._build_default_v_rank_vectors(
            R_J=self.R_J, M=self.M_spatial, v_rank_vectors=v_rank_vectors
        )

        # Parameter count (size-independent):
        # seeds: up to 2, FFT sandwich: 2 (theta_fft, eta_bins) if enabled, low-rank J: R_J, per layer: 5
        seeds_cnt = (1 if self.use_seed_hex else 0) + (1 if self.use_seed_pex else 0)
        fft_cnt = 2 if self.use_fft else 0
        per_layer_cnt = 5
        self.n_params: int = self.R_J + seeds_cnt + fft_cnt + self.layers * per_layer_cnt

    # ---------- helpers ----------
    def _build_default_v_rank_vectors(
        self, R_J: int, M: int, v_rank_vectors: Optional[List[List[float]]]
    ) -> List[List[float]]:
        if R_J <= 0:
            return []
        if v_rank_vectors is not None and len(v_rank_vectors) >= R_J:
            out: List[List[float]] = []
            for r in range(R_J):
                vec = list(v_rank_vectors[r][:M])
                if len(vec) < M:
                    vec += [0.0] * (M - len(vec))
                norm = (sum(x * x for x in vec)) ** 0.5
                if norm == 0.0:
                    vec = [1.0 for _ in range(M)]
                    norm = (sum(x * x for x in vec)) ** 0.5
                out.append([x / norm for x in vec])
            return out
        # Defaults: r=0 uniform; r>=1 cosine modes
        out = []
        if R_J >= 1:
            out.append([1.0 / (M ** 0.5) for _ in range(M)])
        import math

        for r in range(1, R_J):
            vec = [math.cos((r) * math.pi * (k + 0.5) / M) for k in range(M)]
            norm = (sum(x * x for x in vec)) ** 0.5
            if norm == 0.0:
                vec = [1.0 for _ in range(M)]
                norm = (sum(x * x for x in vec)) ** 0.5
            out.append([x / norm for x in vec])
        return out

    def _apply_hf(self) -> None:
        ne = int(self.hamiltonian.get_electrons())
        for w in range(min(ne, self.n_qubits)):
            qml.X(wires=w)

    def _apply_xy_edges(self, angle: float, stride_spatial: int = 1) -> None:
        # alpha chain
        for k in range(self.M_spatial - stride_spatial):
            if self.screen_even and (k % 2 == 1):
                continue
            i = 2 * k
            j = 2 * (k + stride_spatial)
            if j < self.n_qubits:
                qml.PauliRot(theta=angle, pauli_word="XX", wires=[i, j])
                qml.PauliRot(theta=angle, pauli_word="YY", wires=[i, j])
        # beta chain
        for k in range(self.M_spatial - stride_spatial):
            if self.screen_even and (k % 2 == 1):
                continue
            i = 2 * k + 1
            j = 2 * (k + stride_spatial) + 1
            if j < self.n_qubits:
                qml.PauliRot(theta=angle, pauli_word="XX", wires=[i, j])
                qml.PauliRot(theta=angle, pauli_word="YY", wires=[i, j])

    def _apply_pairz(self, angle: float) -> None:
        for k in range(self.M_spatial):
            i = 2 * k
            j = 2 * k + 1
            if j < self.n_qubits:
                qml.PauliRot(theta=angle, pauli_word="ZZ", wires=[i, j])

    def _apply_double_excitation_neighbors(self, angle: float) -> None:
        for k in range(self.M_spatial - 1):
            wires = [2 * k, 2 * k + 1, 2 * (k + 1), 2 * (k + 1) + 1]
            if wires[-1] < self.n_qubits:
                qml.DoubleExcitation(phi=angle, wires=wires)

    def _apply_single_excitation_sa(self, angle: float) -> None:
        # spin-adapted: do alpha and beta neighbor excitations
        for k in range(self.M_spatial - 1):
            ia, ja = 2 * k, 2 * (k + 1)
            ib, jb = 2 * k + 1, 2 * (k + 1) + 1
            if ja < self.n_qubits:
                qml.SingleExcitation(phi=angle, wires=[ia, ja])
            if jb < self.n_qubits:
                qml.SingleExcitation(phi=angle, wires=[ib, jb])

    def _apply_fft(self, theta_fft: float) -> None:
        # A single Clements-like layer of spin-adapted orbital rotations between neighbor orbitals
        for k in range(self.M_spatial - 1):
            wires = [2 * k, 2 * k + 1, 2 * (k + 1), 2 * (k + 1) + 1]
            if wires[-1] < self.n_qubits:
                qml.OrbitalRotation(phi=theta_fft, wires=wires)

    def _apply_lowrank_J(self, lam: float, v_vec: List[float]) -> None:
        # Exact diagonal unitary exp(i (lam/2) (sum_k v_k N_k)^2) in Z basis, spin-symmetric
        # Duplicate weights for spin-orbitals
        w_spin: List[float] = []
        for k in range(self.M_spatial):
            w = v_vec[k]
            if 2 * k < self.n_qubits:
                w_spin.append(w)
            if 2 * k + 1 < self.n_qubits:
                w_spin.append(w)
        # Single-qubit Z phases
        W0 = float(sum(v_vec))
        for q, wq in enumerate(w_spin):
            if q < self.n_qubits:
                phi = lam * W0 * wq
                qml.RZ(phi=phi, wires=q)
        # ZZ couplings across all distinct pairs
        n_spin = len(w_spin)
        for i in range(n_spin):
            for j in range(i + 1, n_spin):
                if j < self.n_qubits:
                    theta = -0.5 * lam * w_spin[i] * w_spin[j]
                    qml.PauliRot(theta=theta, pauli_word="ZZ", wires=[i, j])

    # ---------- circuit ----------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Build the GC-HEX/XY-CS-kFFT-LF ansatz with fixed-size parameter vector.

        Params layout (size-independent):
            - Low-rank J (global): [lambda_r] for r=0..R_J-1
            - Seed(s): [chi_seed] (if use_seed_hex), [kappa_seed] (if use_seed_pex)
            - kFFT sandwich (if enabled): [theta_fft, eta_bins]
            - Per-layer (for each of L): [beta2, beta4, zeta_pairZ, kappa2, phi_gsa]
        Default recommended initial values (set externally by optimizer):
            chi_seed≈0.25, kappa_seed≈0.20, theta_fft≈0.35, eta_bins≈0.05,
            lambda_0≈0.03; per-layer: beta2≈0.30, beta4≈0.15, zeta≈0.10, kappa2≈0.12, phi_gsa≈0.08
        """
        # HF reference
        self._apply_hf()

        idx = 0
        # Global low-rank J terms
        for r in range(self.R_J):
            lam_r = params[idx]
            idx += 1
            self._apply_lowrank_J(lam=lam_r, v_vec=self.v_rank_vectors[r])

        # Seeds
        if self.use_seed_hex:
            chi_seed = params[idx]
            idx += 1
            self._apply_xy_edges(angle=chi_seed, stride_spatial=1)
        if self.use_seed_pex:
            kappa_seed = params[idx]
            idx += 1
            self._apply_double_excitation_neighbors(angle=kappa_seed)

        # kFFT sandwich around binned-J
        if self.use_fft:
            theta_fft = params[idx]
            eta_bins = params[idx + 1]
            idx += 2
            self._apply_fft(theta_fft=theta_fft)
            # Use uniform v for bins by default (LF binning)
            if self.M_spatial > 0:
                v_uniform = [1.0 / (self.M_spatial ** 0.5) for _ in range(self.M_spatial)]
            else:
                v_uniform = []
            self._apply_lowrank_J(lam=eta_bins, v_vec=v_uniform)
            self._apply_fft(theta_fft=-theta_fft)

        # L entangling layers
        for _ in range(self.layers):
            beta2 = params[idx]; idx += 1
            beta4 = params[idx]; idx += 1
            zeta = params[idx]; idx += 1
            kappa2 = params[idx]; idx += 1
            phi_gsa = params[idx]; idx += 1

            self._apply_xy_edges(angle=beta2, stride_spatial=1)
            self._apply_xy_edges(angle=beta4, stride_spatial=2)
            self._apply_pairz(angle=zeta)
            self._apply_double_excitation_neighbors(angle=kappa2)
            self._apply_single_excitation_sa(angle=phi_gsa)

        # no measurements here; outer workflow defines expectations
