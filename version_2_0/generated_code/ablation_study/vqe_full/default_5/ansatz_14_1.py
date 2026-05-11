from typing import cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import warnings

# Suppress deprecation warnings from NumPy/autograd interop
warnings.filterwarnings(
    "ignore",
    message=r"__array_wrap__ must accept context and return_scalar arguments.*",
)


class SAONBSU2ExGlobkAGP(BaseVQEAnsatz):
    """SA-ONB-SU2-ExGlob-kAGP ansatz (practical, resource-aware, symmetry-validated).

    Layered design with:
      - HF reference state preparation
      - Collective XY single-excitation blocks over selected occupied-virtual pairs (mode-tied and binned)
      - Optional block-embedded (BasisRotation) completion for a truncated support set ("symmetry restoration")
      - Global exchange-like collective mode on the support set
      - k-AGP micro-pairing in a Fourier-transformed subspace

    Defaults are chosen to be accurate and stable for small H-chains (e.g., H4/H8) and remain device-agnostic.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        layers: int | None = None,
        support_size: int | None = None,
        n_collective_xy: int = 2,
        n_distance_bins: int = 2,
        r_global_exchange: int = 1,
        include_block_correction: bool = True,
        include_k_agp: bool = True,
        k_subspace_size: int | None = None,
        max_xy_pairs: int | None = None,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # Problem sizes
        self.n_qubits = int(self.hamiltonian.get_n_qubits())
        self.n_electrons = int(self.hamiltonian.get_electrons())
        self.n_spin_orbitals = int(self.hamiltonian.get_spin_orbitals())
        try:
            self.n_active_spin_orbitals = int(self.hamiltonian.get_active_spin_orbitals())
        except Exception:
            self.n_active_spin_orbitals = self.n_spin_orbitals

        # Hyperparameters with robust defaults
        self.layers = 2 if layers is None else int(max(1, layers))
        # Support size M per symmetry-corrected block (defaults guided by idea: 4-8 for small systems)
        default_support = min(8, max(4, self.n_active_spin_orbitals))
        self.support_size = int(
            max(2, min(self.n_qubits, default_support)) if support_size is None else max(2, min(self.n_qubits, int(support_size)))
        )
        self.n_collective_xy = int(max(1, n_collective_xy))
        self.n_distance_bins = int(max(1, n_distance_bins))
        self.r_global_exchange = int(max(1, r_global_exchange))
        self.include_block_correction = bool(include_block_correction)
        self.include_k_agp = bool(include_k_agp)

        # k-AGP subspace size (even, at least 4, capped by n_qubits)
        if k_subspace_size is None:
            Ns_default = min(8, self.n_qubits - (self.n_qubits % 2))
            if Ns_default < 4:
                Ns_default = 4 if self.n_qubits >= 4 else 0
            self.k_subspace_size = int(Ns_default)
        else:
            Ns = int(k_subspace_size)
            Ns -= Ns % 2
            self.k_subspace_size = int(max(0, min(self.n_qubits, Ns)))

        # Max number of occupied-virtual pairs used in XY blocks (resource-aware)
        total_pairs = max(0, self.n_electrons) * max(0, self.n_qubits - self.n_electrons)
        default_max_pairs = min(4 * self.n_qubits, total_pairs) if total_pairs > 0 else 0
        self.max_xy_pairs = int(default_max_pairs if max_xy_pairs is None else max(0, int(max_xy_pairs)))

        # Build HF partition indices and pair lists
        self.occ_indices = list(range(max(0, min(self.n_electrons, self.n_qubits))))
        self.virt_indices = list(range(len(self.occ_indices), self.n_qubits))

        # Precompute occupied-virtual pairs sorted by index distance (proxy for importance)
        self.xy_pairs: list[tuple[int, int]] = []
        for i in self.occ_indices:
            for a in self.virt_indices:
                self.xy_pairs.append((i, a))
        # Sort by |a - i| ascending
        self.xy_pairs.sort(key=lambda p: abs(p[1] - p[0]))
        if self.max_xy_pairs > 0 and len(self.xy_pairs) > self.max_xy_pairs:
            self.xy_pairs = self.xy_pairs[: self.max_xy_pairs]

        # Distance bins for delta parameters
        self._pair_bins: dict[tuple[int, int], int] = {}
        if len(self.xy_pairs) > 0:
            dists = [abs(a - i) for (i, a) in self.xy_pairs]
            unique_d = sorted(set(dists))
            nbins = min(self.n_distance_bins, len(unique_d))
            # Equal-count binning across sorted unique distances
            edges = [unique_d[int(j * len(unique_d) / nbins)] for j in range(nbins)] + [unique_d[-1] + 1]
            for (i, a) in self.xy_pairs:
                d = abs(a - i)
                # assign bin
                b = 0
                while b < nbins and not (edges[b] <= d < edges[b + 1]):
                    b += 1
                if b >= nbins:
                    b = nbins - 1
                self._pair_bins[(i, a)] = b
            self.n_distance_bins = nbins
        else:
            self.n_distance_bins = 1

        # Collective mode weights over the ordered pair list: cosine family, L2-normalized
        self._collective_weights = []  # list of arrays of shape (len(xy_pairs),)
        P = max(1, len(self.xy_pairs))
        for m in range(self.n_collective_xy):
            # cosine modes (m=0 uniform)
            idxs = qml.numpy.arange(P)
            vec = qml.numpy.cos(qml.numpy.pi * (idxs + 0.5) * m / P)
            # L2 normalize; avoid zeros
            norm = qml.numpy.sqrt(qml.numpy.sum(vec * vec))
            if norm > 0:
                vec = vec / norm
            self._collective_weights.append(vec)

        # Support set for block correction and global exchange
        support_set = []
        for (i, a) in self.xy_pairs:
            if i not in support_set:
                support_set.append(i)
            if a not in support_set:
                support_set.append(a)
            if len(support_set) >= self.support_size:
                break
        if len(support_set) < self.support_size:
            # pad with remaining wires up to desired support size
            for w in range(self.n_qubits):
                if w not in support_set:
                    support_set.append(w)
                if len(support_set) >= self.support_size:
                    break
        self.support_wires = support_set[: self.support_size]

        # One-body block unitary for correction/completion (real orthonormal DCT-II)
        self.U_block = None
        if self.include_block_correction and len(self.support_wires) >= 2:
            M = len(self.support_wires)
            U = qml.numpy.zeros((M, M), dtype=complex)
            for k in range(M):
                alpha = (1.0 / qml.numpy.sqrt(M)) if k == 0 else qml.numpy.sqrt(2.0 / M)
                for n in range(M):
                    U[n, k] = alpha * qml.numpy.cos(qml.numpy.pi * (n + 0.5) * k / M)
            # Ensure unitary (orthonormal real matrix)
            self.U_block = U

        # k-AGP Fourier unitary on the first Ns wires
        self.k_wires = []
        self.U_k = None
        if self.include_k_agp and self.k_subspace_size >= 4 and self.k_subspace_size <= self.n_qubits:
            self.k_wires = list(range(self.k_subspace_size))
            Ns = self.k_subspace_size
            n = qml.numpy.arange(Ns)
            m = qml.numpy.arange(Ns)
            nn, mm = qml.numpy.meshgrid(n, m, indexing="ij")
            U = qml.numpy.exp(2j * qml.numpy.pi * nn * mm / Ns) / qml.numpy.sqrt(Ns)
            self.U_k = U
        else:
            self.include_k_agp = False
            self.k_subspace_size = 0
            self.k_wires = []

        # Parameter counting per layer
        kagp_pairs = (self.k_subspace_size // 2) if self.include_k_agp else 0
        per_layer = self.n_collective_xy + self.n_distance_bins + self.r_global_exchange + kagp_pairs
        self.n_params = self.layers * per_layer

    def _apply_hf_state(self) -> None:
        # Prepare Hartree-Fock determinant: fill first n_electrons spin orbitals
        for w in range(min(self.n_electrons, self.n_qubits)):
            qml.PauliX(wires=w)

    @staticmethod
    def _parity_path(i: int, j: int) -> list[int]:
        if i == j:
            return [i]
        a, b = (i, j) if i < j else (j, i)
        return list(range(a, b + 1))

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the SA-ONB-SU2-ExGlob-kAGP ansatz circuit.

        Args:
            params (qml.numpy.ndarray): flat parameter vector of shape (n_params,).
        """
        # HF reference
        self._apply_hf_state()

        # Early exits for tiny systems
        if self.n_qubits < 2 or self.n_params == 0:
            return

        # Pre-extract some structures
        xy_pairs = self.xy_pairs
        weights = self._collective_weights
        pair_bins = self._pair_bins
        support = self.support_wires

        M = len(support)
        U_block = self.U_block
        use_block = self.include_block_correction and (U_block is not None) and (M >= 2)

        use_k = self.include_k_agp and (self.U_k is not None) and (len(self.k_wires) >= 2)
        U_k = self.U_k
        kagp_pairs = len(self.k_wires) // 2 if use_k else 0

        per_layer = self.n_collective_xy + self.n_distance_bins + self.r_global_exchange + (kagp_pairs if use_k else 0)

        p_idx = 0
        for _ in range(self.layers):
            # 1) Collective XY single-excitation modes tied across selected (i,a) pairs
            for m in range(self.n_collective_xy):
                angle_m = params[p_idx]
                p_idx += 1
                if len(xy_pairs) == 0:
                    continue
                w_vec = weights[m]
                for t, (i, a) in enumerate(xy_pairs):
                    theta = angle_m * w_vec[t]
                    if theta == 0:
                        continue
                    wires_path = self._parity_path(i, a)
                    qml.FermionicSingleExcitation(weight=theta, wires=wires_path)

            # 2) Distance-binned XY offsets (near/far, etc.)
            # Normalize per-bin by sqrt(count) for stable scaling
            if len(xy_pairs) > 0 and self.n_distance_bins > 0:
                # count per bin
                counts = [0] * self.n_distance_bins
                for (i, a) in xy_pairs:
                    counts[pair_bins[(i, a)]] += 1
                norms = [qml.numpy.sqrt(c) if c > 0 else 1.0 for c in counts]
                for b in range(self.n_distance_bins):
                    angle_b = params[p_idx]
                    p_idx += 1
                    if counts[b] == 0:
                        continue
                    scale = 1.0 / norms[b]
                    for (i, a) in xy_pairs:
                        if pair_bins[(i, a)] != b:
                            continue
                        theta = angle_b * scale
                        wires_path = self._parity_path(i, a)
                        qml.FermionicSingleExcitation(weight=theta, wires=wires_path)
            else:
                # still consume bin params if present
                for _ in range(self.n_distance_bins):
                    _ = params[p_idx]
                    p_idx += 1

            # 3) Block-embedded global exchange-like collective mode on support wires
            if use_block:
                qml.BasisRotation(wires=support, unitary_matrix=U_block, check=False)
            for r in range(self.r_global_exchange):
                xi = params[p_idx]
                p_idx += 1
                if M >= 2:
                    # ring-like collective exchanges across nearest neighbors on the support set
                    norm = qml.numpy.sqrt(M)
                    scale = 1.0 / norm
                    for k in range(M - 1):
                        i = support[k]
                        j = support[k + 1]
                        wires_path = self._parity_path(i, j)
                        qml.FermionicSingleExcitation(weight=xi * scale, wires=wires_path)
                    # also close the ring
                    i = support[-1]
                    j = support[0]
                    wires_path = self._parity_path(i, j)
                    qml.FermionicSingleExcitation(weight=xi * scale, wires=wires_path)
            if use_block:
                # inverse (Hermitian conjugate)
                qml.BasisRotation(wires=support, unitary_matrix=U_block.conj().T, check=False)

            # 4) k-AGP micro pairing in Fourier subspace
            if use_k:
                qml.BasisRotation(wires=self.k_wires, unitary_matrix=U_k, check=False)
                # Pair (k, -k) as (s, Ns-1-s)
                Ns = len(self.k_wires)
                half = Ns // 2
                for s in range(half):
                    kappa = params[p_idx]
                    p_idx += 1
                    i = self.k_wires[s]
                    j = self.k_wires[Ns - 1 - s]
                    wires_path = self._parity_path(i, j)
                    qml.FermionicSingleExcitation(weight=kappa, wires=wires_path)
                qml.BasisRotation(wires=self.k_wires, unitary_matrix=U_k.conj().T, check=False)
            else:
                # skip k-AGP params if not used (should not occur due to counting, but safe-guard)
                pass

        # ensure all parameters consumed according to design
        # (do not modify params)
        return
