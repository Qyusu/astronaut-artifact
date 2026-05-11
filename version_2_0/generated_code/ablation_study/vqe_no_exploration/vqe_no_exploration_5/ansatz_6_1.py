from typing import List, Optional, Sequence, Tuple, cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math


class S2_BE_2J_PG_CRUtwist(BaseVQEAnsatz):
    r"""S2-BE-2J-PG-CRUtwist ansatz.

    A layered, spin-symmetric Jastrow + pair-transfer ansatz with two Jastrow banks per layer
    and a programmable twist that improves compiled robustness. The Jastrow terms
    implement exp(-i theta (\sum_p u_p n_p)^2). We implement them with number-operator
    identities using only single-qubit RZ and two-qubit IsingZZ gates (CRU-compatible
    diagonal form), avoiding measurements and extra ancillas inside the circuit.

    Design components per layer l:
      - U_mix: local single-qubit Rot gates
      - Pair-transfer entanglers via IsingXY on an even-odd chain with parameters kappa
      - First Jastrow bank (rank r)
      - Uncompute pair-transfer with scale lambda_scale (structure-preserving)
      - U_mix' : local single-qubit Rot gates
      - U_twist(s) sandwiching the second Jastrow bank

    Parameters (trainable):
      For each layer l (0..L-1):
        - U_mix: 3 * n_qubits angles (Rot per qubit)
        - Pair-transfer kappas: (n_qubits - 1) angles for nearest-neighbor pairs
        - First Jastrow thetas: r angles
        - U_mix': 3 * n_qubits angles (Rot per qubit)
        - Second Jastrow thetas: r angles

      Total per layer: 6*n_qubits + (n_qubits - 1) + 2*r

    Hyperparameters (with robust defaults):
      - L (int): number of layers (default 2)
      - r (int): Jastrow rank (default 2)
      - mapping (str): 'BK' or 'JW' used for break-even heuristics (default 'BK')
      - lnn (bool): linear-nearest-neighbor compilation heuristic (default False)
      - lambda_scale (float): 0 < lambda_scale < 1 scaling for partial-uncompute (default 0.5)
      - twist_angle (float): twist strength s (default 0.3)
      - use_hf_init (bool): prepare HF reference by flipping first Ne wires (default True)
      - use_auto_cru (bool): auto mode decision via compiled break-even heuristic (default True)
      - ancilla_bits (int): accumulator precision bits for heuristic (default 12)
      - u_vectors (Optional[List[Sequence[float]]]): custom rank vectors u^(k); if None, generated
        with physics-motivated defaults (first is uniform, others zero-sum sinusoids). Defaults to None.

    Notes:
      - No measurements are performed inside the circuit.
      - Uses only allowed MolecularHamiltonian getters.
      - The circuit scales without explicit dependence on a fixed number of qubits; it adapts to the Hamiltonian.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        L: int = 2,
        r: int = 2,
        mapping: str = "BK",
        lnn: bool = False,
        lambda_scale: float = 0.5,
        twist_angle: float = 0.3,
        use_hf_init: bool = True,
        use_auto_cru: bool = True,
        ancilla_bits: int = 12,
        u_vectors: Optional[List[Sequence[float]]] = None,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)
        self.n_qubits = self.hamiltonian.get_n_qubits()

        # Hyperparameters
        self.L: int = max(1, int(L))
        self.r: int = max(1, int(r))
        self.mapping: str = mapping.upper() if mapping is not None else "BK"
        self.lnn: bool = bool(lnn)
        self.lambda_scale: float = float(lambda_scale) if 0.0 < lambda_scale < 1.0 else 0.5
        self.twist_angle: float = float(twist_angle)
        self.use_hf_init: bool = bool(use_hf_init)
        self.use_auto_cru: bool = bool(use_auto_cru)
        self.ancilla_bits: int = int(ancilla_bits) if ancilla_bits is not None else 12

        # Heuristic mode selection (CRU vs ZZ) — used for meta decisions if needed
        self.mode: str = self._decide_mode()

        # Pair graph: chain edges (nearest neighbors), size-independent
        self.edges: List[Tuple[int, int]] = [(i, i + 1) for i in range(max(0, self.n_qubits - 1))]

        # Prepare Jastrow rank vectors u^(k): shape (r, n_qubits)
        self.u_vectors = self._prepare_u_vectors(u_vectors)

        # Parameter counting
        n_edge_params = max(0, self.n_qubits - 1)
        per_layer = 6 * self.n_qubits + n_edge_params + 2 * self.r
        self._per_layer_params = per_layer
        self.n_params = self.L * per_layer

    def _decide_mode(self) -> str:
        # Compiled break-even thresholds from microbenchmarks (b=12)
        # BK all-to-all: 48, BK LNN: 72, JW all-to-all: 72, JW LNN: 108
        n_sp = self.hamiltonian.get_active_spin_orbitals()
        if n_sp <= 0:
            n_sp = self.hamiltonian.get_spin_orbitals()
        mapping = (self.mapping or "BK").upper()
        if mapping not in ("BK", "JW"):
            mapping = "BK"
        if mapping == "BK":
            threshold = 72 if self.lnn else 48
        else:
            threshold = 108 if self.lnn else 72
        if self.use_auto_cru and self.ancilla_bits >= 11 and n_sp >= threshold:
            return "cru"
        return "zz"

    def _prepare_u_vectors(self, u_vectors: Optional[List[Sequence[float]]]) -> List[qml.numpy.ndarray]:
        nq = self.n_qubits
        r = self.r
        out: List[qml.numpy.ndarray] = []
        if u_vectors is not None:
            # Use provided and pad/truncate as necessary
            for k in range(r):
                if k < len(u_vectors):
                    vec = qml.numpy.array(list(u_vectors[k]), dtype=float)
                    if len(vec) < nq:
                        pad = qml.numpy.zeros((nq - len(vec),), dtype=float)
                        vec = qml.numpy.concatenate([vec, pad], axis=0)
                    elif len(vec) > nq:
                        vec = vec[:nq]
                else:
                    # generate zero-sum sinusoid if missing
                    idx = qml.numpy.arange(nq)
                    vec = qml.numpy.sin((k + 1) * 2.0 * qml.numpy.pi * idx / max(1, nq))
                # normalize L2 to 1, avoid zero vector
                norm = qml.numpy.linalg.norm(vec) + 1e-12
                out.append(vec / norm)
            return out

        # Defaults: u^(0) = normalized all-ones; higher ranks: zero-sum sinusoids
        for k in range(r):
            if k == 0:
                vec = qml.numpy.ones((nq,), dtype=float)
                vec = vec / (qml.numpy.linalg.norm(vec) + 1e-12)
            else:
                idx = qml.numpy.arange(nq)
                # Alternate using sine and cosine to diversify ranks
                if k % 2 == 1:
                    vec = qml.numpy.sin((k) * 2.0 * qml.numpy.pi * (idx + 0.5) / max(1, nq))
                else:
                    vec = qml.numpy.cos((k) * 2.0 * qml.numpy.pi * (idx + 0.5) / max(1, nq))
                # Enforce zero-sum to reduce single-Z overhead; re-normalize
                vec = vec - qml.numpy.mean(vec)
                norm = qml.numpy.linalg.norm(vec)
                if norm < 1e-9:
                    vec = qml.numpy.zeros((nq,), dtype=float)
                    if nq > 0:
                        vec[0] = 1.0
                    norm = 1.0
                vec = vec / norm
            out.append(vec)
        return out

    def _hf_reference(self) -> None:
        if not self.use_hf_init:
            return
        # Determine electron count from active space if available
        ne = self.hamiltonian.get_active_electrons()
        if ne <= 0:
            ne = self.hamiltonian.get_electrons()
        ne = max(0, int(ne))
        # Prepare |1> on the first ne wires (occupation representation)
        for w in range(min(ne, self.n_qubits)):
            qml.PauliX(wires=w)

    def _pair_transfer(self, kappa_slice: Sequence[float], scale: float = 1.0) -> None:
        # Even-odd pattern to improve parallelism and LNN robustness
        # kappa_slice indexed by edge i -> (i, i+1)
        # Apply on even edges first, then odd edges
        # forward: phi = +scale * kappa; uncompute: phi = -scale * kappa (handled by caller)
        # Even edges
        for i in range(0, len(self.edges), 2):
            a, b = self.edges[i]
            phi = scale * kappa_slice[i]
            qml.IsingXY(phi=phi, wires=[a, b])
        # Odd edges
        for i in range(1, len(self.edges), 2):
            a, b = self.edges[i]
            phi = scale * kappa_slice[i]
            qml.IsingXY(phi=phi, wires=[a, b])

    def _jastrow_block(self, theta: float, u_vec: Sequence[float]) -> None:
        # Implements exp(-i theta (sum_j u_j n_j)^2) using RZ and ZZ
        # n_j = (1 - Z_j)/2 yields single-Z and pairwise ZZ terms.
        nq = self.n_qubits
        if nq == 0:
            return
        # Convert to qml.numpy array for safety
        u = qml.numpy.array(u_vec, dtype=float)
        u = u[:nq]
        sum_u = qml.numpy.sum(u)
        # Single-qubit Z rotations: RZ(phi_j) with phi_j = -theta * u_j * sum_u
        for j in range(nq):
            phi_j = -theta * u[j] * sum_u
            qml.RZ(phi=phi_j, wires=j)
        # Two-qubit ZZ rotations: IsingZZ with phi_pq = theta * u_p * u_q
        for p in range(nq):
            up = u[p]
            for q in range(p + 1, nq):
                uq = u[q]
                coef = theta * up * uq
                qml.IsingZZ(phi=coef, wires=[p, q])

    def _local_rot_layer(self, angles: Sequence[float]) -> None:
        # Apply Rot(phi, theta, omega) on each qubit; angles slice length = 3*n_qubits
        assert len(angles) >= 3 * self.n_qubits
        idx = 0
        for w in range(self.n_qubits):
            phi = angles[idx]
            theta = angles[idx + 1]
            omega = angles[idx + 2]
            qml.Rot(phi=phi, theta=theta, omega=omega, wires=w)
            idx += 3

    def _twist(self, s: float, dagger: bool = False) -> None:
        # U_twist(s): alternating Z-phase pattern; its adjoint uses -s
        sign = -1.0 if dagger else 1.0
        s_eff = sign * s
        for w in range(self.n_qubits):
            # alternating sign to induce a robust, symmetry-preserving phase twist
            phase = s_eff if (w % 2 == 0) else -s_eff
            qml.RZ(phi=phase, wires=w)

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the S2-BE-2J-PG-CRUtwist ansatz circuit.

        Args:
            params (qml.numpy.ndarray): shape (n_params,). Do not reassign this array.
        """
        # 1) Prepare HF reference (occupation on first Ne wires)
        self._hf_reference()

        # Layout of params per layer:
        # [ rot1 (3*nq) | kappa (nq-1) | thetas1 (r) | rot2 (3*nq) | thetas2 (r) ] x L
        nq = self.n_qubits
        n_edge = max(0, nq - 1)
        per_layer = self._per_layer_params
        ptr = 0

        for _layer in range(self.L):
            # U_mix: Rot layer
            rot1_slice = params[ptr : ptr + 3 * nq]
            self._local_rot_layer(rot1_slice)
            ptr += 3 * nq

            # Pair-transfer entanglers (forward)
            if n_edge > 0:
                kappa_slice = params[ptr : ptr + n_edge]
                self._pair_transfer(kappa_slice=kappa_slice, scale=+1.0)
            ptr += n_edge

            # First Jastrow bank
            for k in range(self.r):
                theta1 = params[ptr + k]
                self._jastrow_block(theta=theta1, u_vec=self.u_vectors[k])
            ptr += self.r

            # Uncompute pair-transfer with scale lambda_scale
            if n_edge > 0:
                # reuse last kappa_slice indices (previous segment)
                # Need to re-index to current layer's kappa slice
                kappa_back = params[ptr - self.r - n_edge : ptr - self.r]
                self._pair_transfer(kappa_slice=kappa_back, scale=-self.lambda_scale)

            # U_mix'
            rot2_slice = params[ptr : ptr + 3 * nq]
            self._local_rot_layer(rot2_slice)
            ptr += 3 * nq

            # Twist – Jastrow bank 2 – Untwist
            self._twist(self.twist_angle, dagger=False)
            for k in range(self.r):
                theta2 = params[ptr + k]
                self._jastrow_block(theta=theta2, u_vec=self.u_vectors[k])
            ptr += self.r
            self._twist(self.twist_angle, dagger=True)

        # End of ansatz (no measurements here)
        return
