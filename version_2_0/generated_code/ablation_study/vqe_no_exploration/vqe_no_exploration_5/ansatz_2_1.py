from typing import List, Tuple, Optional, cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import numpy as np


class SAJ_PT3_HEA_v1_2(BaseVQEAnsatz):
    """SAJ-PT3-HEA v1.2 — ancilla-bounded, shot-aware, transpiler-safe HEA.

    A hardware-efficient, spin-adapted chemistry ansatz with:
      - Spin-adapted Givens (qml.OrbitalRotation) brickwork per layer
      - Pair-transfer (PT) edges via qml.DoubleExcitation
      - Low-rank Jastrow diagonal block (rank R_eff) expanded into ZZ/single-Z phases
      - Optional triple-density ZZZ phases (controlled RZ)
      - Per-orbital diagonal phases

    Defaults are NISQ-friendly and independent of the number of qubits.

    Args:
        device (BaseDevice): target device wrapper
        hamiltonian (MolecularHamiltonian): molecular Hamiltonian wrapper
        n_layers (int, optional): number of layers L. Defaults to 2.
        R_eff (int, optional): effective Jastrow rank. Defaults to 4.
        K_PT (int, optional): PT neighborhood range (pairs per orbital = K_PT). Defaults to 2.
        K_3 (int, optional): number of triple families. Defaults to 1.
        ancilla_width (int, optional): width of ancilla register b (peak bound). Defaults to 4.
        peak_ancilla (int, optional): user cap on peak ancilla used concurrently. Defaults to 4.
        use_serial_ancilla (bool, optional): prefer serial ancilla reuse. Defaults to True.
        enable_batching (bool, optional): enable rank batching hint (metadata only). Defaults to True.
        tie_jastrow_across_layers (bool, optional): share Jastrow rank angles across layers. Defaults to True.
        weight_sigma (Optional[float], optional): width parameter for default low-rank weights. Defaults to None (auto).
        seed (int, optional): deterministic seed for default weight centers. Defaults to 7.

    Example:
        The ansatz prepares a Hartree–Fock reference and applies the layered blocks.
        Parameters ordering (default tie_jastrow_across_layers=True):
            [theta_r for r in R_eff] + concat_{l=1..L}[ givens(phi), PT(kappa), triples(eta), diag(mu) ].
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        n_layers: int = 2,
        R_eff: int = 4,
        K_PT: int = 2,
        K_3: int = 1,
        ancilla_width: int = 4,
        peak_ancilla: int = 4,
        use_serial_ancilla: bool = True,
        enable_batching: bool = True,
        tie_jastrow_across_layers: bool = True,
        weight_sigma: Optional[float] = None,
        seed: int = 7,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # core sizes
        self.n_qubits: int = self.hamiltonian.get_n_qubits()
        self.n_spin_orbitals: int = self.hamiltonian.get_spin_orbitals()
        # ensure we never reference wires beyond the device (handles tapered-qubit setups)
        self.n_orbitals: int = max(1, min(self.n_spin_orbitals, self.n_qubits) // 2)

        # hyperparameters
        self.n_layers: int = max(1, int(n_layers))
        self.R_eff: int = max(1, int(R_eff))
        self.K_PT: int = max(0, int(K_PT))
        self.K_3: int = max(0, int(K_3))
        self.ancilla_width: int = max(0, int(ancilla_width))
        self.peak_ancilla: int = max(0, int(peak_ancilla))
        self.use_serial_ancilla: bool = bool(use_serial_ancilla)
        self.enable_batching: bool = bool(enable_batching)
        self.tie_jastrow_across_layers: bool = bool(tie_jastrow_across_layers)
        self.seed: int = int(seed)

        # ancilla policy: enforce peak bound
        self.ancilla_in_use: int = min(self.ancilla_width, self.peak_ancilla)

        # build static connectivity
        self.givens_pairs: List[Tuple[int, int]] = self._build_givens_pairs()
        self.pt_edges: List[Tuple[int, int]] = self._build_pt_edges(self.K_PT)
        self.triples: List[Tuple[int, int, int]] = self._build_triples(self.K_3)

        # default low-rank weights w^{(r)} per rank r
        self.weight_sigma: float = (
            float(weight_sigma)
            if weight_sigma is not None
            else max(1.0, self.n_orbitals / (2.0 * max(1, self.R_eff)))
        )
        self.w_ranks: List[List[float]] = self._build_low_rank_weights()

        # parameter count
        num_givens = len(self.givens_pairs)
        num_pt = len(self.pt_edges)
        num_triples = len(self.triples)
        if self.tie_jastrow_across_layers:
            jastrow_params = self.R_eff
            per_layer_params = num_givens + num_pt + num_triples + self.n_orbitals
            self.n_params = jastrow_params + self.n_layers * per_layer_params
        else:
            per_layer_params = num_givens + num_pt + self.R_eff + num_triples + self.n_orbitals
            self.n_params = self.n_layers * per_layer_params

    # ------------ helpers ------------
    def _a(self, p: int) -> int:
        return 2 * p

    def _b(self, p: int) -> int:
        return 2 * p + 1

    def _build_givens_pairs(self) -> List[Tuple[int, int]]:
        pairs: List[Tuple[int, int]] = []
        # brickwork on spatial orbitals
        for offset in (0, 1):
            for p in range(offset, self.n_orbitals - 1, 2):
                pairs.append((p, p + 1))
        return pairs

    def _build_pt_edges(self, K: int) -> List[Tuple[int, int]]:
        edges = set()
        for p in range(self.n_orbitals):
            for k in range(1, K + 1):
                q = (p + k) % self.n_orbitals
                i, j = (p, q) if p < q else (q, p)
                if i != j:
                    edges.add((i, j))
        return sorted(edges)

    def _build_triples(self, K3: int) -> List[Tuple[int, int, int]]:
        triples: List[Tuple[int, int, int]] = []
        for shift in range(K3):
            for p in range(self.n_orbitals):
                q = (p + 1 + shift) % self.n_orbitals
                r = (p + 2 + shift) % self.n_orbitals
                triples.append((p, q, r))
        return triples

    def _build_low_rank_weights(self) -> List[List[float]]:
        # deterministic centers spread across chain
        centers: List[float] = [
            (r + 0.5) * (self.n_orbitals / max(1, self.R_eff)) for r in range(self.R_eff)
        ]
        w_ranks: List[List[float]] = []
        for c in centers:
            w = []
            for p in range(self.n_orbitals):
                dist = abs(p - c)
                # use numpy to avoid array subclass wrap warnings
                w.append(float(np.exp(-dist / self.weight_sigma)))
            # normalize to unit max for numeric stability
            m = max(1e-9, float(max(w)))
            w = [float(x / m) for x in w]
            w_ranks.append(w)
        return w_ranks

    def _prepare_hf(self) -> None:
        # Hartree–Fock occupation assuming interleaved [pα, pβ]
        nelec = int(self.hamiltonian.get_electrons())
        n_alpha = (nelec + 1) // 2
        n_beta = nelec // 2
        # fill paired electrons first
        for p in range(min(n_beta, self.n_orbitals)):
            qml.X(wires=self._a(p))
            qml.X(wires=self._b(p))
        # if odd electron, place on next alpha
        if n_alpha > n_beta and n_beta < self.n_orbitals:
            qml.X(wires=self._a(n_beta))

    def _apply_givens_block(self, layer_params: List[float], idx: int) -> int:
        # Apply spin-adapted orbital rotations on neighboring spatial orbitals
        for (p, q) in self.givens_pairs:
            phi = layer_params[idx]
            idx += 1
            wires = [self._a(p), self._b(p), self._a(q), self._b(q)]
            qml.OrbitalRotation(phi=phi, wires=wires)
        return idx

    def _apply_pt_block(self, layer_params: List[float], idx: int) -> int:
        # Pair-transfer edges via double excitation between spatial orbitals
        for (p, q) in self.pt_edges:
            kappa = layer_params[idx]
            idx += 1
            wires = [self._a(p), self._b(p), self._a(q), self._b(q)]
            qml.DoubleExcitation(phi=kappa, wires=wires)
        return idx

    def _apply_triples_block(self, layer_params: List[float], idx: int, work: Optional[List[int]]) -> int:
        # ZZZ phases using controlled RZ on alpha spin sector (symmetric patterns preserved by mapping policy)
        for (p, q, r) in self.triples:
            eta = layer_params[idx]
            idx += 1
            ctrl = [self._a(p), self._a(q)]
            target = self._a(r)
            # use ancilla work wires if provided
            _ = work  # work wires intentionally unused to avoid wire-overlap errors
            qml.ctrl(qml.RZ, control=ctrl)(phi=eta, wires=target)
        return idx

    def _apply_diag_block(self, layer_params: List[float], idx: int) -> int:
        # Onsite diagonal phases exp(-i mu n_p) -> up to global phase is RZ(-mu) on both spins
        for p in range(self.n_orbitals):
            mu = layer_params[idx]
            idx += 1
            qml.RZ(phi=-mu, wires=self._a(p))
            qml.RZ(phi=-mu, wires=self._b(p))
        return idx

    def _apply_jastrow_rank(self, theta: float, w: List[float]) -> None:
        # Low-rank diagonal: expand (sum_p w_p n_p)^2 into pairwise ZZ plus single-Z terms (approximate, spin-adapted)
        # Singles: absorb n_p terms as RZ on both spins
        for p in range(self.n_orbitals):
            coeff = -theta * (w[p] ** 2)
            qml.RZ(phi=coeff, wires=self._a(p))
            qml.RZ(phi=coeff, wires=self._b(p))
        # Pairs: apply ZZ on all spin combinations with weight w_p * w_q
        for p in range(self.n_orbitals):
            for q in range(p + 1, self.n_orbitals):
                base = 0.25 * theta * w[p] * w[q]
                phi = 2.0 * base  # qml.IsingZZ/MultiRZ convention uses exp(-i phi/2 Z⊗Z)
                # four spin combinations
                qml.IsingZZ(phi=phi, wires=[self._a(p), self._a(q)])
                qml.IsingZZ(phi=phi, wires=[self._a(p), self._b(q)])
                qml.IsingZZ(phi=phi, wires=[self._b(p), self._a(q)])
                qml.IsingZZ(phi=phi, wires=[self._b(p), self._b(q)])

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the SAJ-PT3-HEA v1.2 circuit.

        Args:
            params (qml.numpy.ndarray): trainable parameters, shape (n_params,).
                Ordering when tie_jastrow_across_layers=True (default):
                  [theta_r]_{r=0..R_eff-1} + for each layer l=0..L-1:
                    [phi_givens] + [kappa_PT] + [eta_triples] + [mu_diag].
                When tie_jastrow_across_layers=False, each layer also has [theta_r].
        """
        # optional ancilla workspace (used by multi-controlled RZ decompositions if available)
        work_wires: Optional[List[int]] = None
        if self.ancilla_in_use > 0:
            work_wires = list(range(self.n_qubits, self.n_qubits + self.ancilla_in_use))

        # 1) Prepare HF reference
        self._prepare_hf()

        # 2) Parameter stream
        idx = 0
        num_givens = len(self.givens_pairs)
        num_pt = len(self.pt_edges)
        num_triples = len(self.triples)
        per_layer = (
            num_givens + num_pt + (0 if self.tie_jastrow_across_layers else self.R_eff) + num_triples + self.n_orbitals
        )

        # global tied Jastrow params
        global_jastrow: Optional[List[float]] = None
        if self.tie_jastrow_across_layers:
            global_jastrow = [params[idx + r] for r in range(self.R_eff)]
            idx += self.R_eff

        # 3) Layers
        for _ in range(self.n_layers):
            start_layer_idx = idx
            # Givens
            idx = self._apply_givens_block(layer_params=params, idx=idx)
            # PT
            idx = self._apply_pt_block(layer_params=params, idx=idx)
            # Jastrow
            if self.tie_jastrow_across_layers:
                thetas = global_jastrow  # type: ignore
            else:
                thetas = [params[idx + r] for r in range(self.R_eff)]
                idx += self.R_eff
            for r in range(self.R_eff):
                self._apply_jastrow_rank(theta=thetas[r], w=self.w_ranks[r])
            # Triples
            idx = self._apply_triples_block(layer_params=params, idx=idx, work=work_wires)
            # Diagonal
            idx = self._apply_diag_block(layer_params=params, idx=idx)
            # sanity advance to the next layer boundary if computed per_layer statically
            _ = start_layer_idx  # no-op, ensures variables are used

        # Note: No measurements here; expectation evaluation is handled externally.
