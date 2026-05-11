from typing import List, Tuple, Optional, cast
from math import floor, log2

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class CPCTN(BaseVQEAnsatz):
    """Convolutional Particle-Conserving Tensor Network (CPC-TN).

    A convolutional, dilation-scheduled ansatz using particle-number-conserving
    exchange filters with shared parameters and per-dilation phase layers.

    Circuit per block b=1..B over dilations d in {1,2,4,...,2^{D-1}}:
      - For offsets r=1..w, apply shared-parameter exchange gates U_exch(θ_{r,d}^{(b)}, φ_{r,d}^{(b)})
        across all pairs (i, i + r*d) that preserve spin partition according to `layout`.
        Gates are scheduled in two conflict-free sublayers per (r,d).
      - Apply a phase layer: RZ_i(β_d^{(b)}) on each qubit (shared per dilation), or two shared
        phases for alpha/beta groups when share_phases=False.

    Args:
        device (BaseDevice): quantum device wrapper
        hamiltonian (MolecularHamiltonian): molecular Hamiltonian wrapper
        B (int, optional): number of CPC-TN blocks. Default: 2
        w (int, optional): filter width (number of offsets per dilation). Default: 2
        D (Optional[int], optional): number of dilation scales; if None, set automatically to
            floor(log2(max_stride)) + 1 with max_stride = max(1, (N-1)//2). Default: None
        share_phases (bool, optional): if True, one shared β per dilation; if False, two shared β
            values per dilation (alpha/beta groups). Default: True
        layout (str, optional): spin-wire layout, either "interleaved" (alpha,beta alternating)
            or "grouped" (first half alpha, second half beta). Default: "interleaved"
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        B: int = 2,
        w: int = 2,
        D: Optional[int] = None,
        share_phases: bool = True,
        layout: str = "interleaved",
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # System sizes and HF reference occupancy
        self.n_qubits: int = self.hamiltonian.get_n_qubits()
        n_occ = self.hamiltonian.get_active_electrons()
        if not isinstance(n_occ, int) or n_occ <= 0:
            n_occ = self.hamiltonian.get_electrons()
            if not isinstance(n_occ, int) or n_occ <= 0:
                n_occ = min(self.n_qubits // 2, self.n_qubits)
        self.n_occ: int = max(0, min(n_occ, self.n_qubits))

        # Hyperparameters with accuracy-oriented defaults
        self.B: int = max(1, int(B))
        self.w: int = max(1, int(w))
        self.share_phases: bool = bool(share_phases)
        self.layout: str = layout.lower() if isinstance(layout, str) else "interleaved"
        if self.layout not in ("interleaved", "grouped"):
            self.layout = "interleaved"

        # Automatic dilation count if not provided
        self.D: int = self._auto_D(D)
        self.dilations: List[int] = [1 << k for k in range(self.D)]  # [1,2,4,...]

        # Parameter bookkeeping (per dilation: 2*w for (theta,phi) + phase params)
        self._n_phase_per_d: int = 1 if self.share_phases else 2
        self._n_params_per_d: int = 2 * self.w + self._n_phase_per_d
        self._n_params_per_block: int = self.D * self._n_params_per_d
        self.n_params: int = self.B * self._n_params_per_block

    def _auto_D(self, D: Optional[int]) -> int:
        if D is not None:
            return max(1, int(D))
        N = self.n_qubits
        if N <= 1:
            return 1
        max_stride = max(1, (N - 1) // 2)
        return int(floor(log2(max_stride))) + 1

    def _prepare_hf(self) -> None:
        if self.n_qubits == 0:
            return
        occ = [1 if i < self.n_occ else 0 for i in range(self.n_qubits)]
        qml.BasisState(state=qml.numpy.array(occ, dtype=int), wires=list(range(self.n_qubits)))

    def _spin_group(self, p: int) -> int:
        if self.layout == "interleaved":
            return p % 2  # 0: alpha, 1: beta
        half = self.n_qubits // 2
        return 0 if p < half else 1

    def _same_spin(self, i: int, j: int) -> bool:
        return self._spin_group(i) == self._spin_group(j)

    def _exchange_gate(self, i: int, j: int, theta: float, phi: float) -> None:
        # Particle-number-conserving exchange with additional relative Z phases
        qml.RZ(phi=phi / 2.0, wires=i)
        qml.RZ(phi=-phi / 2.0, wires=j)
        qml.SingleExcitation(phi=2.0 * theta, wires=[i, j])
        qml.RZ(phi=-phi / 2.0, wires=i)
        qml.RZ(phi=phi / 2.0, wires=j)

    def _apply_exchange_layer(self, stride: int, theta: float, phi: float) -> None:
        if self.n_qubits < 2:
            return
        s = max(1, int(stride))
        # Two conflict-free sublayers using parity of block = floor(i/s) % 2
        for parity in (0, 1):
            i = 0
            while i + s < self.n_qubits:
                j = i + s
                if (i // s) % 2 == parity and self._same_spin(i, j):
                    self._exchange_gate(i=i, j=j, theta=theta, phi=phi)
                i += 1

    def _apply_phase_layer(self, beta_shared: Optional[float], beta_alpha: Optional[float], beta_beta: Optional[float]) -> None:
        if self.share_phases:
            beta = 0.0 if beta_shared is None else beta_shared
            for p in range(self.n_qubits):
                qml.RZ(phi=beta, wires=p)
        else:
            ba = 0.0 if beta_alpha is None else beta_alpha
            bb = 0.0 if beta_beta is None else beta_beta
            for p in range(self.n_qubits):
                if self._spin_group(p) == 0:
                    qml.RZ(phi=ba, wires=p)
                else:
                    qml.RZ(phi=bb, wires=p)

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Build the CPC-TN ansatz.

        Parameter layout per block b (0-indexed), per dilation index k=0..D-1:
            - For r=1..w: [theta_{r,k}^{(b)}, phi_{r,k}^{(b)}]  (2*w values)
            - Phase(s): beta_k^{(b)} (1 value if share_phases=True) or
                        [beta_alpha_k^{(b)}, beta_beta_k^{(b)}] (2 values otherwise)
        """
        self._prepare_hf()

        if self.n_params == 0:
            return

        offset = 0
        for _b in range(self.B):
            for k, d in enumerate(self.dilations):
                # Exchange filters with shared parameters per (r,d)
                for r in range(1, self.w + 1):
                    theta = params[offset + 0]
                    phi = params[offset + 1]
                    offset += 2
                    self._apply_exchange_layer(stride=r * d, theta=theta, phi=phi)

                # Phase layer per dilation
                if self.share_phases:
                    beta = params[offset]
                    offset += 1
                    self._apply_phase_layer(beta_shared=beta, beta_alpha=None, beta_beta=None)
                else:
                    beta_alpha = params[offset + 0]
                    beta_beta = params[offset + 1]
                    offset += 2
                    self._apply_phase_layer(beta_shared=None, beta_alpha=beta_alpha, beta_beta=beta_beta)
        # No measurements here
