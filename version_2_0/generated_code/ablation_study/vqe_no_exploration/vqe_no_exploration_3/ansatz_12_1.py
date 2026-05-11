from typing import List, Optional, Tuple, cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import warnings

# Suppress NumPy 2.0 __array_wrap__ deprecation warnings from underlying array libs
warnings.filterwarnings(
    "ignore",
    message=".*__array_wrap__ must accept context and return_scalar.*",
    category=DeprecationWarning,
)


class HEX_DB_kJ_LF_v3(BaseVQEAnsatz):
    """HEX-DB-kJ-LF (v3): Spin-preserving diagonal J gadget with XY/ZZ layers and HEX-selected edges.

    This implementation follows the v3 idea with a conservative, device-agnostic default.

    Design highlights:
    - HF reference state preparation from electron count.
    - Ancilla-free, spin-preserving implementation of exp(i/2 * lambda_r * (sum_k v_{r,k} N_k)^2),
      exactly realized as commuting single-qubit Z and two-qubit ZZ rotations (diagonal in Z).
      This preserves S^2 and particle number under JW.
    - Layered XY entanglers on spin-conserving chains plus intra-orbital ZZ (pairZ) terms.
    - HEX probing surrogate: a capped subset of nearest-neighbor edges per layer with dedicated angles.

    Args:
        device (BaseDevice): quantum device wrapper
        hamiltonian (MolecularHamiltonian): molecular Hamiltonian
        layers (int, optional): number of entangling blocks. Defaults to 2.
        R_J (int, optional): low-rank count for J decomposition. Defaults to 1.
        v_rank_vectors (Optional[List[List[float]]], optional): optional fixed rank vectors v_{r,k} of length M (spatial orbitals).
            If None, safe defaults are constructed: r=0 uniform; r=1 alternating sign; others low-frequency modes. Defaults to None.
        hex_fraction (float, optional): fraction (of M) to cap HEX-selected edges per layer, per idea (≈15%). Defaults to 0.15.
        use_ancilla_gadget (bool, optional): reserved flag for ancilla-based accumulation gadget. Defaults to False (fallback to diagonal exact form).

    Example:
        The number of trainable parameters n_params is computed from hyperparameters in __init__.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        layers: int = 2,
        R_J: int = 1,
        v_rank_vectors: Optional[List[List[float]]] = None,
        hex_fraction: float = 0.15,
        use_ancilla_gadget: bool = False,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # Problem sizes
        self.n_qubits: int = self.hamiltonian.get_n_qubits()
        n_spin_orb = self.hamiltonian.get_spin_orbitals()
        self.M_spatial: int = max(1, int(n_spin_orb // 2))

        # Hyperparameters
        self.layers: int = max(1, int(layers))
        self.R_J: int = max(0, int(R_J))
        self.hex_fraction: float = max(0.0, float(hex_fraction))
        self.use_ancilla_gadget: bool = bool(use_ancilla_gadget)

        # Rank vectors v_{r,k} for k in spatial orbitals. Build safe defaults if None.
        self.v_rank_vectors: List[List[float]] = self._build_default_v_rank_vectors(
            R_J=self.R_J, M=self.M_spatial, v_rank_vectors=v_rank_vectors
        )

        # Precompute HEX-selected edges (spin-preserving nearest neighbors capped by κ_HEX)
        self.hex_edges: List[Tuple[int, int]] = self._select_hex_edges()
        self.kappa_hex: int = len(self.hex_edges)

        # Parameter counting:
        # - J gadget: R_J lambdas
        # - Per layer: 1 beta_xy + 1 zeta_pairZ + kappa_hex gammas
        self.n_params: int = self.R_J + self.layers * (2 + self.kappa_hex)

    def _build_default_v_rank_vectors(
        self, R_J: int, M: int, v_rank_vectors: Optional[List[List[float]]]
    ) -> List[List[float]]:
        if R_J <= 0:
            return []
        if v_rank_vectors is not None and len(v_rank_vectors) >= R_J:
            # Truncate or use as provided; normalize each to unit L2 for numerical stability
            out: List[List[float]] = []
            for r in range(R_J):
                vr = list(v_rank_vectors[r])
                # L2 normalize
                norm = (sum(x * x for x in vr)) ** 0.5
                if norm == 0.0:
                    vr = [1.0 for _ in range(M)]
                    norm = (sum(x * x for x in vr)) ** 0.5
                vr = [x / norm for x in vr]
                out.append(vr[:M])
            return out
        # Safe defaults: orthogonal-ish low-frequency modes
        out = []
        if R_J >= 1:
            # r=0 uniform
            out.append([1.0 / (M ** 0.5) for _ in range(M)])
        if R_J >= 2:
            # r=1 alternating sign pattern
            alt = [((1 if (k % 2 == 0) else -1)) for k in range(M)]
            norm = (sum(x * x for x in alt)) ** 0.5
            out.append([x / norm for x in alt])
        # Higher ranks: cosine modes
        for r in range(2, R_J):
            import math

            vec = [math.cos((r) * math.pi * (k + 0.5) / M) for k in range(M)]
            norm = (sum(x * x for x in vec)) ** 0.5
            if norm == 0.0:
                vec = [1.0 for _ in range(M)]
                norm = (sum(x * x for x in vec)) ** 0.5
            out.append([x / norm for x in vec])
        return out

    def _select_hex_edges(self) -> List[Tuple[int, int]]:
        # Build spin-preserving nearest-neighbor chains for alpha and beta
        edges_alpha: List[Tuple[int, int]] = []
        edges_beta: List[Tuple[int, int]] = []
        for k in range(self.M_spatial - 1):
            i_a = 2 * k
            j_a = 2 * (k + 1)
            i_b = 2 * k + 1
            j_b = 2 * (k + 1) + 1
            if j_a < self.n_qubits:
                edges_alpha.append((i_a, j_a))
            if j_b < self.n_qubits:
                edges_beta.append((i_b, j_b))
        # Target cap per idea: κ_HEX_max = min(ceil(0.15 * M), M-1)
        import math

        kappa_max = max(0, min(int(math.ceil(self.hex_fraction * self.M_spatial)), self.M_spatial - 1))
        # Interleave alpha/beta edges until cap
        selected: List[Tuple[int, int]] = []
        ia = ib = 0
        while len(selected) < kappa_max and (ia < len(edges_alpha) or ib < len(edges_beta)):
            if ia < len(edges_alpha):
                selected.append(edges_alpha[ia])
                ia += 1
                if len(selected) >= kappa_max:
                    break
            if ib < len(edges_beta):
                selected.append(edges_beta[ib])
                ib += 1
        return selected

    def _apply_hf(self) -> None:
        # Hartree-Fock reference: occupy first N_e spin-orbitals
        ne = int(self.hamiltonian.get_electrons())
        for w in range(min(ne, self.n_qubits)):
            qml.X(wires=w)

    def _apply_xy_chain(self, angle: float) -> None:
        # XY(θ) implemented as commuting rotations: exp(-i θ/2 XX) exp(-i θ/2 YY)
        # Apply along alpha and beta chains separately
        for k in range(self.M_spatial - 1):
            i_a = 2 * k
            j_a = 2 * (k + 1)
            if j_a < self.n_qubits:
                qml.PauliRot(theta=angle, pauli_word="XX", wires=[i_a, j_a])
                qml.PauliRot(theta=angle, pauli_word="YY", wires=[i_a, j_a])
            i_b = 2 * k + 1
            j_b = 2 * (k + 1) + 1
            if j_b < self.n_qubits:
                qml.PauliRot(theta=angle, pauli_word="XX", wires=[i_b, j_b])
                qml.PauliRot(theta=angle, pauli_word="YY", wires=[i_b, j_b])

    def _apply_pairz(self, angle: float) -> None:
        # Intra-orbital ZZ couplings for each spatial orbital (alpha-beta pair)
        for k in range(self.M_spatial):
            i = 2 * k
            j = 2 * k + 1
            if j < self.n_qubits:
                qml.PauliRot(theta=angle, pauli_word="ZZ", wires=[i, j])

    def _apply_hex_layer(self, gammas: List[float]) -> None:
        # Apply XY(γ_e) on selected HEX edges
        for (e, (i, j)) in enumerate(self.hex_edges):
            if e >= len(gammas):
                break
            g = gammas[e]
            qml.PauliRot(theta=g, pauli_word="XX", wires=[i, j])
            qml.PauliRot(theta=g, pauli_word="YY", wires=[i, j])

    def _apply_lowrank_J(self, lam: float, v_vec: List[float]) -> None:
        """Ancilla-free exact implementation of exp(i (lam/2) (sum_k v_k N_k)^2).

        Mapping under JW: n = (I - Z)/2. The unitary reduces to commuting single-qubit Z
        and two-qubit ZZ rotations (global phases omitted).
        """
        # Map spatial-orbital weights to spin-orbital weights (duplicate per spin)
        w_spin: List[float] = []
        for k in range(self.M_spatial):
            w = v_vec[k]
            # alpha
            if 2 * k < self.n_qubits:
                w_spin.append(w)
            # beta
            if 2 * k + 1 < self.n_qubits:
                w_spin.append(w)
        # Compute W0 = sum_k v_k (note: factor 1/2*sum_q v_{orb(q)} equals sum_k v_k)
        W0 = float(sum(v_vec))
        # Single-qubit Z rotations from i * λ * W0 * L, where L = -1/2 sum_q w_q Z_q
        # exp(i α Z) = RZ(phi=-2α)
        # Here α_q = -λ W0 w_q / 2 => phi_q = λ W0 w_q
        for q, wq in enumerate(w_spin):
            phi = lam * W0 * wq
            if q < self.n_qubits:
                qml.RZ(phi=phi, wires=q)
        # Two-qubit ZZ rotations from i (λ/2) L^2 => each pair (q<q') angle α = λ/4 wq wq'
        # Implement via PauliRot(theta=-2α, 'ZZ') => theta = -(λ/2) wq wq'
        n_spin = len(w_spin)
        for q in range(n_spin):
            for qp in range(q + 1, n_spin):
                i = q
                j = qp
                if i < self.n_qubits and j < self.n_qubits:
                    theta = -0.5 * lam * w_spin[q] * w_spin[qp]
                    qml.PauliRot(theta=theta, pauli_word="ZZ", wires=[i, j])

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the HEX-DB-kJ-LF (v3) ansatz.

        Args:
            params (qml.numpy.ndarray): flat vector of shape (n_params,).
                Layout:
                    [ λ_0, ..., λ_{R_J-1},
                      for ℓ in 0..layers-1: beta_xy[ℓ], zeta_pairZ[ℓ], gamma_hex[ℓ,0..kappa_hex-1] ]
        """
        # 0) HF reference
        self._apply_hf()

        idx = 0
        # 1) Low-rank diagonal J gadget(s)
        for r in range(self.R_J):
            lam_r = params[idx]
            idx += 1
            self._apply_lowrank_J(lam=lam_r, v_vec=self.v_rank_vectors[r])

        # 2) Layered entanglers + HEX-selected augmentations
        for _layer in range(self.layers):
            # Base XY across spin-preserving chains
            beta_xy = params[idx]
            idx += 1
            self._apply_xy_chain(angle=beta_xy)

            # PairZ within spatial orbitals
            zeta = params[idx]
            idx += 1
            self._apply_pairz(angle=zeta)

            # HEX-selected edges with dedicated parameters
            if self.kappa_hex > 0:
                gammas: List[float] = []
                for _ in range(self.kappa_hex):
                    gammas.append(params[idx])
                    idx += 1
                self._apply_hex_layer(gammas=gammas)

        # No measurements here; handled by outer workflow.
