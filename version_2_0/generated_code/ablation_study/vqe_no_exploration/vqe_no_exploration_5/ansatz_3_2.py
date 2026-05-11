from typing import cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.

from pennylane import numpy as pnp
import warnings

# Suppress deprecated NumPy __array_wrap__ warnings
warnings.filterwarnings(
    "ignore",
    category=DeprecationWarning,
    message=r"__array_wrap__ must accept context and return_scalar arguments.*",
)


class Lite2JPEX(BaseVQEAnsatz):
    """Lite-2J-PEX (S^2-aware, Pauli-expanded, Benchmarked-ready) ansatz.

    Per layer ℓ: U_A(β_ℓ) → U_PT(+κ_ℓ) → U_J1(θ_ℓ) → U_PT(−κ_ℓ) → U_B(β'_ℓ) → U_J2(θ'_ℓ),
    where mixers U_A/U_B are singlet-pair exchangers synthesized via explicit Pauli expansions
    on adjacent spatial-orbital pairs; U_PT is a small set of double-excitation (pair-exchange)
    edges with an echo; U_J are rank-1, L2-then-1/sqrt(N) normalized Jastrow banks.

    Args:
        device: wrapped device
        hamiltonian: molecular Hamiltonian (only get_* methods are used)
        layers (int, optional): number of macro layers. Default 2.
        k_pt (int, optional): number of PT occupied→virtual edges per layer (shared κ). Default 1.
        use_pair_mixers (bool, optional): if True, mixers use Pauli-expanded singlet-pair exchangers.
            If False, fall back to spin-adapted nearest-neighbor OrbitalRotation. Default True.

    Notes:
        - Weights for the two Jastrow banks are computed from simple physics-informed proxies:
          w1: occupied-vs-virtual contrast; w2: centered ramp. Each is L2-normalized then scaled by 1/sqrt(M).
        - Pair-exchange generator G_{pq}^{(pair)} is expanded into 8 Pauli strings on the four involved
          spin-orbitals (pa,pb,qa,qb) assuming interleaved spin ordering and adjacent spatial indices.
        - PT edges are implemented via qml.FermionicDoubleExcitation with shared κ per layer and echo.
        - Parameter vector per layer: [β, κ, θ, β', θ'] ⇒ total n_params = layers * 5.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        layers: int = 2,
        k_pt: int = 1,
        use_pair_mixers: bool = True,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)
        self.n_qubits = self.hamiltonian.get_n_qubits()

        # Hyperparameters
        self.layers: int = max(1, int(layers))
        self.k_pt: int = max(0, int(k_pt))
        self.use_pair_mixers: bool = bool(use_pair_mixers)

        # Derived sizes and indices
        self.n_spatial: int = self.n_qubits // 2
        self.alpha_index = lambda p: 2 * p
        self.beta_index = lambda p: 2 * p + 1

        # Electrons and HF filling (interleaved spin ordering)
        self.n_elec: int = int(self.hamiltonian.get_electrons())
        self.n_occ_spin: int = int(pnp.clip(self.n_elec, 0, self.n_qubits))
        self.n_occ_spatial: int = self.n_occ_spin // 2

        # Build small set of PT edges (occupied→virtual spatial pairs)
        self.pt_pairs = self._build_pt_pairs(self.k_pt)

        # Precompute Jastrow weights for two banks (size M = n_spatial), normalized as specified
        self.w1, self.w2 = self._build_jastrow_weights(self.n_spatial, self.n_occ_spatial)

        # Parameter count: 5 scalars per layer
        self.n_params = self.layers * 5

    # ---------------- helper builders ----------------
    def _build_pt_pairs(self, k_pt: int) -> list[tuple[int, int]]:
        pairs: list[tuple[int, int]] = []
        M = self.n_spatial
        m_occ = self.n_occ_spatial
        m_virt = max(0, M - m_occ)
        if k_pt <= 0 or m_occ == 0 or m_virt == 0:
            return pairs
        # heuristic: pair top occupied with bottom virtual, cycle if needed
        for t in range(k_pt):
            r = (m_occ - 1) - (t % m_occ)
            p = m_occ + (t % m_virt)
            if 0 <= r < m_occ and m_occ <= p < M:
                pairs.append((r, p))
        return pairs

    def _build_jastrow_weights(self, M: int, m_occ: int) -> tuple[pnp.ndarray, pnp.ndarray]:
        if M == 0:
            return pnp.zeros((0,)), pnp.zeros((0,))
        # w1: occupied vs virtual contrast
        w1 = pnp.concatenate([pnp.full((m_occ,), -1.0), pnp.full((M - m_occ,), 1.0)])
        # w2: centered linear ramp
        idx = pnp.arange(M, dtype=float)
        w2 = idx - (M - 1) / 2.0
        w2 = w2 - pnp.mean(w2)
        # Normalize L2 and scale by 1/sqrt(M)
        def _norm_and_scale(w: pnp.ndarray) -> pnp.ndarray:
            n = pnp.linalg.norm(w) + 1e-12
            w = w / n
            w = w / pnp.sqrt(max(M, 1))
            return w

        return _norm_and_scale(w1), _norm_and_scale(w2)

    def _prepare_hf(self) -> None:
        for w in range(self.n_occ_spin):
            qml.PauliX(wires=w)

    # ---------------- Pauli-expanded pair exchanger ----------------
    def _pair_terms_pauli_words(self, pa: int, pb: int, qa: int, qb: int):
        # Returns list of (sign, pauli_word, wires) with implicit 1/8 factor outside
        wires = [pa, pb, qa, qb]
        terms = []
        # Group 1
        terms.append((+1.0, "XXXX", wires))
        terms.append((-1.0, "XXYY", wires))
        terms.append((-1.0, "YYXX", wires))
        terms.append((+1.0, "YYYY", wires))
        # Group 2
        terms.append((+1.0, "XYXY", wires))
        terms.append((+1.0, "YXYX", wires))
        terms.append((-1.0, "XYYX", wires))
        terms.append((-1.0, "YXXY", wires))
        return terms

    def _apply_pair_exchange_block(self, beta: float, p: int, q: int) -> None:
        # exp(-i beta G_pair) with symmetric Trotter over the 8 Pauli terms, adjacent JW case
        if p < 0 or q < 0 or p >= self.n_spatial or q >= self.n_spatial:
            return
        pa, pb, qa, qb = self.alpha_index(p), self.beta_index(p), self.alpha_index(q), self.beta_index(q)
        base = 1.0 / 8.0
        term_list = self._pair_terms_pauli_words(pa, pb, qa, qb)
        # forward half-step
        for sgn, word, wires in term_list:
            g = beta * base * sgn
            qml.PauliRot(g, pauli_word=word, wires=wires)
        # reverse half-step
        for sgn, word, wires in reversed(term_list):
            g = beta * base * sgn
            qml.PauliRot(g, pauli_word=word, wires=wires)

    def _apply_mixer(self, beta: float, parity: int) -> None:
        # parity=0 → even matching (0,1),(2,3),... ; parity=1 → odd matching (1,2),(3,4),...
        M = self.n_spatial
        if M < 2:
            return
        if self.use_pair_mixers:
            start = parity
            for p in range(start, M - 1, 2):
                self._apply_pair_exchange_block(beta=beta, p=p, q=p + 1)
        else:
            # fallback: spin-adapted nearest-neighbor Givens rotations with shared beta on each pair
            start = parity
            for p in range(start, M - 1, 2):
                a0, b0, a1, b1 = self.alpha_index(p), self.beta_index(p), self.alpha_index(p + 1), self.beta_index(p + 1)
                qml.OrbitalRotation(phi=beta, wires=[a0, b0, a1, b1])

    # ---------------- Jastrow: exp(-i theta (sum_p w_p n_p)^2) ----------------
    def _apply_zz_rotation(self, i: int, j: int, phi: float) -> None:
        qml.CNOT(wires=[i, j])
        qml.RZ(phi=phi, wires=j)
        qml.CNOT(wires=[i, j])

    def _apply_exp_minus_i_lambda_n(self, wire: int, lam: float) -> None:
        qml.RZ(phi=-lam, wires=wire)

    def _apply_exp_minus_i_lambda_ninj(self, i: int, j: int, lam: float) -> None:
        qml.RZ(phi=-lam / 2.0, wires=i)
        qml.RZ(phi=-lam / 2.0, wires=j)
        self._apply_zz_rotation(i=i, j=j, phi=lam / 2.0)

    def _apply_jastrow(self, theta: float, w_spatial: pnp.ndarray) -> None:
        if self.n_qubits <= 0:
            return
        # duplicate spatial weights to spin-orbitals
        a = pnp.zeros((self.n_qubits,))
        for p in range(self.n_spatial):
            val = w_spatial[p]
            a = qml.math.scatter_element_add(a, (self.alpha_index(p),), val)
            a = qml.math.scatter_element_add(a, (self.beta_index(p),), val)
        # on-site phases: exp(-i theta a_i^2 n_i)
        for i in range(self.n_qubits):
            lam_i = theta * (a[i] ** 2)
            self._apply_exp_minus_i_lambda_n(wire=i, lam=lam_i)
        # pair terms: exp(-i 2 theta a_i a_j n_i n_j)
        for i in range(self.n_qubits):
            ai = a[i]
            for j in range(i + 1, self.n_qubits):
                aj = a[j]
                lam_ij = 2.0 * theta * ai * aj
                self._apply_exp_minus_i_lambda_ninj(i=i, j=j, lam=lam_ij)

    # ---------------- PT block (echoed) ----------------
    def _apply_pt_block(self, kappa: float, sign: float = 1.0) -> None:
        if self.k_pt <= 0:
            return
        for idx, (r, p) in enumerate(self.pt_pairs):
            wires1 = [self.alpha_index(r), self.beta_index(r)]
            wires2 = [self.alpha_index(p), self.beta_index(p)]
            qml.FermionicDoubleExcitation(weight=sign * kappa, wires1=wires1, wires2=wires2)

    # ---------------- circuit ----------------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the Lite-2J-PEX ansatz.

        Parameter order per layer ℓ: [β_ℓ, κ_ℓ, θ_ℓ, β'_ℓ, θ'_ℓ].
        """
        # Prepare HF reference
        self._prepare_hf()

        idx = 0
        for _ in range(self.layers):
            beta = params[idx]; idx += 1
            kappa = params[idx]; idx += 1
            theta1 = params[idx]; idx += 1
            beta_p = params[idx]; idx += 1
            theta2 = params[idx]; idx += 1

            # Mixer A (even matching)
            self._apply_mixer(beta=beta, parity=0)

            # PT(+kappa)
            self._apply_pt_block(kappa=kappa, sign=+1.0)

            # Jastrow 1
            self._apply_jastrow(theta=theta1, w_spatial=self.w1)

            # PT(-kappa) echo
            self._apply_pt_block(kappa=kappa, sign=-1.0)

            # Mixer B (odd matching)
            self._apply_mixer(beta=beta_p, parity=1)

            # Jastrow 2
            self._apply_jastrow(theta=theta2, w_spatial=self.w2)

        return None
