from typing import Optional, List, Tuple, cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import warnings

# Suppress NumPy 2.0 deprecation warning about __array_wrap__ signatures
warnings.filterwarnings(
    "ignore",
    message="__array_wrap__ must accept context and return_scalar arguments",
    category=DeprecationWarning,
)


class GC_kHEX_CS_U3_PEXLF_v2(BaseVQEAnsatz):
    """GC-kHEX-CS-U3-PEXLF (refined v2)

    Connectivity-aware, spin-symmetry-preserving ansatz with:
      - HF initialization
      - seed HEX+PEX mixers (fixed angles)
      - optional FFT-like basis toggles
      - pre-block: k-fold Heisenberg-like entanglers and number-diagonal (Jastrow-like) phases per spatial orbital
      - layered blocks: post-HEX, on-site pair-Z sandwiches, spin-tied bond mixers with sandwiched ZZ (J-like) terms,
        PEX pair-exchange doubles, and optional 3-body spin-tied MultiRZ phases on contiguous orbital triples.

    Trainable parameters are provided via `params` and indexed in a deterministic order.
    No measurements are applied in this circuit.

    Args:
        device: Backend device wrapper.
        hamiltonian: MolecularHamiltonian; only get_* methods are used.
        layers: Number of repeating correlation layers L.
        pre_hex_k: Repetitions of pre-J Heisenberg-like (HEX) chain before diagonal Jastrow.
        use_fft: Apply a global Hadamard layer before/after pre-block.
        use_triples: Enable 3-body MultiRZ blocks on contiguous orbital triples per layer.
        seed_hex_angle: Fixed small angle for seed HEX mixer (Heisenberg-like on spin pairs).
        seed_pex_angle: Fixed small angle for seed PEX mixers (nearest-neighbor pair exchange).
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        layers: int = 3,
        pre_hex_k: int = 2,
        use_fft: bool = True,
        use_triples: bool = True,
        seed_hex_angle: float = 0.06,
        seed_pex_angle: float = 0.04,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)
        self.n_qubits = self.hamiltonian.get_n_qubits()
        self.layers = int(max(1, layers))
        self.pre_hex_k = int(max(0, pre_hex_k))
        self.use_fft = bool(use_fft)
        self.use_triples = bool(use_triples)
        self.seed_hex_angle = float(seed_hex_angle)
        self.seed_pex_angle = float(seed_pex_angle)

        # System sizes
        self.M = self.n_qubits // 2  # spatial orbitals

        # Precompute HF reference bitstring (first Ne spin-orbitals occupied)
        self._hf_state = self._build_hf_state()

        # Wire structures
        self._spin_pairs: List[Tuple[int, int]] = [
            (2 * p, 2 * p + 1) for p in range(self.M) if 2 * p + 1 < self.n_qubits
        ]
        self._nn_bonds_spin0: List[Tuple[int, int]] = [(2 * p, 2 * (p + 1)) for p in range(max(0, self.M - 1))]
        self._nn_bonds_spin1: List[Tuple[int, int]] = [
            (2 * p + 1, 2 * (p + 1) + 1) for p in range(max(0, self.M - 1)) if 2 * (p + 1) + 1 < self.n_qubits
        ]
        self._spatial_bonds: List[Tuple[int, int]] = [(p, p + 1) for p in range(max(0, self.M - 1))]
        self._spatial_triples: List[Tuple[int, int, int]] = [
            (p, p + 1, p + 2) for p in range(max(0, self.M - 2))
        ]

        # Parameter layout
        NB = max(0, self.M - 1)  # number of spatial nearest-neighbor bonds
        Tn = max(0, self.M - 2) if self.use_triples else 0

        # Global (pre-block) params:
        # - pre HEX chain: pre_hex_k gammas
        # - pre Jastrow diagonal (per spatial orbital): alpha[M]
        n_global = self.pre_hex_k + self.M

        # Per-layer params:
        #   gamma2: 1
        #   pair-Z: beta (1) + zeta per spatial orbital (M)
        #   bond S/ZZ/PEX: theta[NB] + eta[NB] + kappa[NB]
        #   triples: beta3 (1) + xi[Tn]
        per_layer = 1 + (1 + self.M) + (NB + NB + NB) + (1 + Tn)

        self.n_params = n_global + self.layers * per_layer

    def _build_hf_state(self) -> qml.numpy.ndarray:
        N = self.n_qubits
        Ne = int(self.hamiltonian.get_electrons())
        Ne = max(0, min(Ne, N))
        state = qml.numpy.zeros(N, dtype=int)
        if Ne > 0:
            state[:Ne] = 1
        return state

    # ---------------------- Seed and utility blocks ----------------------
    def _seed_hex_pair(self) -> None:
        # Heisenberg-like small mixer on each spin pair (a,b) = (2p,2p+1): XX+YY+ZZ with same angle
        chi = self.seed_hex_angle
        if abs(chi) == 0.0:
            return
        for a, b in self._spin_pairs:
            qml.IsingXX(phi=chi, wires=[a, b])
            qml.IsingYY(phi=chi, wires=[a, b])
            qml.IsingZZ(phi=chi, wires=[a, b])

    def _seed_pex(self) -> None:
        kappa = self.seed_pex_angle
        if abs(kappa) == 0.0:
            return
        for p, q in self._spatial_bonds:
            a0, a1, b0, b1 = 2 * p, 2 * p + 1, 2 * q, 2 * q + 1
            if b1 < self.n_qubits:
                qml.DoubleExcitation(phi=kappa, wires=[a0, a1, b0, b1])

    def _fft_like(self) -> None:
        for w in range(self.n_qubits):
            qml.Hadamard(wires=w)

    # ---------------------- Pre-blocks ----------------------
    def _pre_hex_chain(self, gamma: qml.numpy.ndarray) -> None:
        g = gamma
        # apply Heisenberg-like terms along both spin chains
        for i, j in self._nn_bonds_spin0:
            qml.IsingXX(phi=g, wires=[i, j])
            qml.IsingYY(phi=g, wires=[i, j])
            qml.IsingZZ(phi=g, wires=[i, j])
        for i, j in self._nn_bonds_spin1:
            qml.IsingXX(phi=g, wires=[i, j])
            qml.IsingYY(phi=g, wires=[i, j])
            qml.IsingZZ(phi=g, wires=[i, j])

    def _pre_diag_jastrow(self, alpha_vec: qml.numpy.ndarray) -> None:
        # Per spatial orbital p, apply phases dependent on N_p = n_{2p} + n_{2p+1}
        for p in range(self.M):
            a = 2 * p
            b = a + 1
            if b >= self.n_qubits:
                continue
            aphi = alpha_vec[p]
            # singles phases (RZ) emulate e^{i aphi n}
            qml.RZ(phi=aphi, wires=a)
            qml.RZ(phi=aphi, wires=b)
            # pair phase on |11> occupation
            qml.ControlledPhaseShift(phi=2.0 * aphi, wires=[a, b])

    # ---------------------- Layer blocks ----------------------
    def _post_hex_chain(self, gamma2: qml.numpy.ndarray) -> None:
        self._pre_hex_chain(gamma=gamma2)

    def _pairZ_sandwich(self, beta_pair: qml.numpy.ndarray, zetas: qml.numpy.ndarray) -> None:
        bhalf = 0.5 * beta_pair
        for idx, (a, b) in enumerate(self._spin_pairs):
            # Always apply; zero angles act as identity and avoid autodiff casting issues
            qml.SingleExcitation(phi=bhalf, wires=[a, b])
            z = zetas[idx]
            # -i z (2 n_a n_b - n_a - n_b) => phases
            qml.ControlledPhaseShift(phi=-2.0 * z, wires=[a, b])
            qml.RZ(phi=z, wires=a)
            qml.RZ(phi=z, wires=b)
            qml.SingleExcitation(phi=-bhalf, wires=[a, b])

    def _bond_spin_tied_SZZPEX(
        self,
        thetas: qml.numpy.ndarray,
        etas: qml.numpy.ndarray,
        kappas: qml.numpy.ndarray,
    ) -> None:
        # For each spatial bond (p,p+1), apply spin-tied S rotation, ZZ (J-like), and PEX double excitation
        for idx, (p, q) in enumerate(self._spatial_bonds):
            a0, a1, b0, b1 = 2 * p, 2 * p + 1, 2 * q, 2 * q + 1
            # S rotation on both spin ladders (SingleExcitation as XY mixer)
            if a0 < self.n_qubits and b0 < self.n_qubits:
                qml.SingleExcitation(phi=0.5 * thetas[idx], wires=[a0, b0])
            if a1 < self.n_qubits and b1 < self.n_qubits:
                qml.SingleExcitation(phi=0.5 * thetas[idx], wires=[a1, b1])
            # J-like ZZ on both spins
            if a0 < self.n_qubits and b0 < self.n_qubits:
                qml.IsingZZ(phi=etas[idx], wires=[a0, b0])
            if a1 < self.n_qubits and b1 < self.n_qubits:
                qml.IsingZZ(phi=etas[idx], wires=[a1, b1])
            # Uncompute S rotation
            if a0 < self.n_qubits and b0 < self.n_qubits:
                qml.SingleExcitation(phi=-0.5 * thetas[idx], wires=[a0, b0])
            if a1 < self.n_qubits and b1 < self.n_qubits:
                qml.SingleExcitation(phi=-0.5 * thetas[idx], wires=[a1, b1])
            # PEX pair-exchange across four wires
            if b1 < self.n_qubits:
                qml.DoubleExcitation(phi=kappas[idx], wires=[a0, a1, b0, b1])

    def _triples_block(self, beta3: qml.numpy.ndarray, xis: qml.numpy.ndarray) -> None:
        if not self.use_triples or len(self._spatial_triples) == 0:
            return
        b3h = 0.5 * beta3
        for tidx, (p, q, r) in enumerate(self._spatial_triples):
            # XY-like mixers on contiguous bonds (p,q) and (q,r) for both spins, sandwiching 3-body Z phases
            for s in (0, 1):
                w1 = 2 * p + s
                w2 = 2 * q + s
                w3 = 2 * r + s
                if w1 < self.n_qubits and w2 < self.n_qubits:
                    qml.SingleExcitation(phi=b3h, wires=[w1, w2])
                if w2 < self.n_qubits and w3 < self.n_qubits:
                    qml.SingleExcitation(phi=b3h, wires=[w2, w3])
                # 3-body Z phase; MultiRZ(theta) implements exp(i theta/2 Z⊗Z⊗Z)
                # Use -2*xi to mimic e^{-i xi ...} up to single-qubit Z phases; same angle for both spins
                qml.MultiRZ(theta=-2.0 * xis[tidx], wires=[w1, w2, w3])
                if w2 < self.n_qubits and w3 < self.n_qubits:
                    qml.SingleExcitation(phi=-b3h, wires=[w2, w3])
                if w1 < self.n_qubits and w2 < self.n_qubits:
                    qml.SingleExcitation(phi=-b3h, wires=[w1, w2])

    # ---------------------- Circuit ----------------------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        # 0) HF init
        qml.BasisState(state=self._hf_state, wires=range(self.n_qubits))

        # 1) Seed mixers
        self._seed_hex_pair()
        self._seed_pex()

        # 2) Optional FFT-like basis
        if self.use_fft:
            self._fft_like()

        idx = 0
        # 3) Pre HEX chain(s)
        for _ in range(self.pre_hex_k):
            gamma = params[idx]
            idx += 1
            self._pre_hex_chain(gamma=gamma)

        # 4) Pre diagonal Jastrow (per spatial orbital)
        if self.M > 0:
            alpha_vec = params[idx : idx + self.M]
            idx += self.M
            self._pre_diag_jastrow(alpha_vec=alpha_vec)

        # 5) Inverse FFT-like
        if self.use_fft:
            self._fft_like()

        # 6) Layers
        NB = max(0, self.M - 1)
        Tn = max(0, self.M - 2) if self.use_triples else 0
        for _layer in range(self.layers):
            # post-HEX
            gamma2 = params[idx]
            idx += 1
            self._post_hex_chain(gamma2=gamma2)

            # pair-Z sandwich
            beta_pair = params[idx]
            idx += 1
            zetas = params[idx : idx + self.M]
            idx += self.M
            self._pairZ_sandwich(beta_pair=beta_pair, zetas=zetas)

            # bond S/ZZ/PEX
            thetas = params[idx : idx + NB]
            idx += NB
            etas = params[idx : idx + NB]
            idx += NB
            kappas = params[idx : idx + NB]
            idx += NB
            if NB > 0:
                self._bond_spin_tied_SZZPEX(thetas=thetas, etas=etas, kappas=kappas)

            # triples
            beta3 = params[idx]
            idx += 1
            if Tn > 0:
                xis = params[idx : idx + Tn]
                idx += Tn
                self._triples_block(beta3=beta3, xis=xis)

        return None
