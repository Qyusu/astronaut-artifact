from typing import cast, Dict, List, Tuple

import math
import numpy as np
import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import warnings

# Suppress external deprecation warnings unrelated to this ansatz logic
warnings.filterwarnings(
    "ignore",
    message="__array_wrap__ must accept context and return_scalar arguments",
    category=DeprecationWarning,
)


class HOfSimPlusV2(BaseVQEAnsatz):
    """HOfSim+ v2 ansatz (KAK-aware design, symmetry-preserving safeguards, reproducible defaults).

    Circuit layout per layer l:
        - Even brickwork fSim blocks on bonds (0,1),(2,3),... using IsingXX+IsingYY+IsingZZ
        - Per-qubit RZ phases (diagonal dressing)
        - Symmetry-preserving breaker block (optional):
            * Paired Givens (XY exchange) on sparse, distance=span pairs
            * Additional controlled-phase (RZZ) on the same breaker pairs
            * Optional particle-number-violating RX breakers (opt-in)
        - Odd brickwork fSim blocks on bonds (1,2),(3,4),...

    Notes:
        - Uses a Hartree–Fock reference prepared with BasisState (fills first Ne orbitals).
        - All parameter counts and schedules are independent of N; values scale automatically.
        - Resource safety: if estimated per-layer CNOTs exceed a user limit, the initializer
          reduces breaker density and can fall back to shallow L.

    Args:
        device: execution device
        hamiltonian: MolecularHamiltonian (use only get_* methods)
        L: number of layers (default auto: 4 for N<=8, 3 for N<=16, else 2)
        enable_sym_breakers: enable symmetry-preserving breaker block (default True)
        breaker_density: fraction in [0,1] of candidate breaker pairs used per layer (default 0.25)
        breaker_span: integer distance for breaker pairs (default 2 => pairs (i, i+2))
        enable_pnv_breakers: enable optional particle-number-violating RX breakers (default False)
        pnv_density: fraction in [0,1] of qubits getting RX in breaker block if enabled (default 0.05)
        cnot_layer_limit: safety limit for estimated CNOTs per layer (default 50_000)
        L_quick: shallow fallback L if limits exceeded aggressively (default 1)
        verbose: print resource report
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        L: int | None = None,
        enable_sym_breakers: bool = True,
        breaker_density: float = 0.25,
        breaker_span: int = 2,
        enable_pnv_breakers: bool = False,
        pnv_density: float = 0.05,
        cnot_layer_limit: int = 50_000,
        L_quick: int = 1,
        verbose: bool = True,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # Problem sizes (methods only)
        self.n_qubits: int = int(self.hamiltonian.get_n_qubits())
        self.n_electrons: int = int(self.hamiltonian.get_electrons())

        # Hyperparameters
        if L is None:
            if self.n_qubits <= 8:
                L = 4
            elif self.n_qubits <= 16:
                L = 3
            else:
                L = 2
        self.L: int = max(1, int(L))
        self.enable_sym_breakers: bool = bool(enable_sym_breakers)
        self.breaker_density: float = float(max(0.0, min(1.0, breaker_density)))
        self.breaker_span: int = max(1, int(breaker_span))
        self.enable_pnv_breakers: bool = bool(enable_pnv_breakers)
        self.pnv_density: float = float(max(0.0, min(1.0, pnv_density)))
        self.cnot_layer_limit: int = int(max(1, cnot_layer_limit))
        self.L_quick: int = max(1, int(L_quick))
        self.verbose: bool = bool(verbose)

        # Build brickwork bonds (static across layers)
        self._even_pairs: List[Tuple[int, int]] = self._brick_pairs(offset=0)
        self._odd_pairs: List[Tuple[int, int]] = self._brick_pairs(offset=1)

        # Build candidate breaker pairs and per-layer selection (rotate deterministically)
        self._candidate_breakers: List[Tuple[int, int]] = self._span_pairs(span=self.breaker_span)
        # Determine pnv breaker qubits (evenly spaced)
        self._pnv_qubits_all: List[int] = self._sparse_qubit_subset(self.pnv_density)

        # Safety fallback pass (may adjust density and L)
        self._apply_resource_safety()

        # Per-layer selections (deterministic rotation of candidates)
        self._layer_breakers: List[List[Tuple[int, int]]] = []
        if self.enable_sym_breakers and len(self._candidate_breakers) > 0:
            k = int(round(self.breaker_density * len(self._candidate_breakers)))
            k = max(0, min(len(self._candidate_breakers), k))
            for l in range(self.L):
                if k == 0:
                    self._layer_breakers.append([])
                else:
                    shift = (l * k) % len(self._candidate_breakers)
                    sel = self._candidate_breakers[shift:] + self._candidate_breakers[:shift]
                    self._layer_breakers.append(sel[:k])
        else:
            self._layer_breakers = [[] for _ in range(self.L)]

        # Per-layer PNV qubits (stagger deterministically)
        self._layer_pnv_qubits: List[List[int]] = []
        if self.enable_pnv_breakers and len(self._pnv_qubits_all) > 0:
            for l in range(self.L):
                shift = l % max(1, len(self._pnv_qubits_all))
                sel = self._pnv_qubits_all[shift:] + self._pnv_qubits_all[:shift]
                self._layer_pnv_qubits.append(sel)
        else:
            self._layer_pnv_qubits = [[] for _ in range(self.L)]

        # Build parameter indexing and count
        self._build_indexing()
        self.n_params: int = int(self._total_params)

        if self.verbose:
            self._print_resource_report()

    # -------------------- helpers: structure --------------------
    def _brick_pairs(self, offset: int) -> List[Tuple[int, int]]:
        pairs: List[Tuple[int, int]] = []
        N = self.n_qubits
        start = offset
        while start + 1 < N:
            pairs.append((start, start + 1))
            start += 2
        return pairs

    def _span_pairs(self, span: int) -> List[Tuple[int, int]]:
        N = self.n_qubits
        pairs: List[Tuple[int, int]] = []
        if span < 1 or N < 2:
            return pairs
        for i in range(0, N - span):
            j = i + span
            # avoid duplicating brick bonds when span==1
            if not ((i, j) in self._even_pairs or (i, j) in self._odd_pairs):
                pairs.append((i, j))
        return pairs

    def _sparse_qubit_subset(self, density: float) -> List[int]:
        N = self.n_qubits
        if N == 0 or density <= 0.0:
            return []
        k = max(1, int(round(density * N)))
        step = max(1, N // k)
        sel = list(range(0, N, step))[:k]
        return sel

    # -------------------- helpers: HF state --------------------
    def _hf_state(self) -> np.ndarray:
        occ = np.zeros(self.n_qubits, dtype=int)
        ne = max(0, min(self.n_qubits, self.n_electrons))
        occ[:ne] = 1
        return occ

    # -------------------- resource safety --------------------
    def _estimate_layer_cx(self, breakers: List[Tuple[int, int]], pnv_qubits: List[int]) -> int:
        # Baseline decompositions: RXX ~2 CX, RYY ~2 CX, RZZ ~2 CX
        cx_even = 6 * len(self._even_pairs)
        cx_odd = 6 * len(self._odd_pairs)
        cx_rz = 0  # single-qubit only
        cx_br_xy = 4 * len(breakers)
        cx_br_zz = 2 * len(breakers)
        cx_pnv = 0
        return cx_even + cx_rz + cx_br_xy + cx_br_zz + cx_pnv + cx_odd

    def _apply_resource_safety(self) -> None:
        # Try reducing breaker density; if still above, reduce L and disable breakers
        # First, a tentative selection using current density
        def tentative_breakers_for_layer(l: int) -> List[Tuple[int, int]]:
            if not self.enable_sym_breakers or len(self._candidate_breakers) == 0:
                return []
            k = int(round(self.breaker_density * len(self._candidate_breakers)))
            k = max(0, min(len(self._candidate_breakers), k))
            if k == 0:
                return []
            shift = (l * k) % len(self._candidate_breakers)
            sel = self._candidate_breakers[shift:] + self._candidate_breakers[:shift]
            return sel[:k]

        # Check worst-layer estimate
        def worst_layer_cx(density_scale: float, L_val: int) -> int:
            if len(self._candidate_breakers) == 0 or not self.enable_sym_breakers:
                breakers = []
            else:
                k = int(round(density_scale * self.breaker_density * len(self._candidate_breakers)))
                k = max(0, min(len(self._candidate_breakers), k))
                shift = 0
                sel = self._candidate_breakers[shift:] + self._candidate_breakers[:shift]
                breakers = sel[:k]
            # PNV qubits independent of density
            pnv_qubits = self._pnv_qubits_all if self.enable_pnv_breakers else []
            return self._estimate_layer_cx(breakers, pnv_qubits)

        # Try to reduce breaker density via scale factors 1.0, 0.5, 0.25, ...
        scale = 1.0
        ok = False
        for _ in range(6):  # up to ~1/64
            est = worst_layer_cx(scale, self.L)
            if est <= self.cnot_layer_limit:
                ok = True
                break
            scale *= 0.5
        if ok:
            self.breaker_density *= scale
            return

        # Else, reduce L and disable breakers entirely
        self.L = min(self.L, self.L_quick)
        self.breaker_density = 0.0

    # -------------------- indexing --------------------
    def _build_indexing(self) -> None:
        self._layer_slices: List[Dict[str, slice]] = []
        self._total_params = 0

        for l in range(self.L):
            # even fSim: θ,λ per pair (interleaved)
            n_even = len(self._even_pairs)
            even_slice = slice(self._total_params, self._total_params + 2 * n_even)
            self._total_params += 2 * n_even

            # per-qubit RZ
            rz_slice = slice(self._total_params, self._total_params + self.n_qubits)
            self._total_params += self.n_qubits

            # symmetry breakers
            br_pairs = self._layer_breakers[l]
            n_br = len(br_pairs)
            br_xy_slice = slice(self._total_params, self._total_params + n_br)
            self._total_params += n_br
            br_zz_slice = slice(self._total_params, self._total_params + n_br)
            self._total_params += n_br

            # optional PNV RX
            pnv_qubits = self._layer_pnv_qubits[l]
            n_pnv = len(pnv_qubits)
            pnv_slice = slice(self._total_params, self._total_params + n_pnv)
            self._total_params += n_pnv

            # odd fSim: θ,λ per pair
            n_odd = len(self._odd_pairs)
            odd_slice = slice(self._total_params, self._total_params + 2 * n_odd)
            self._total_params += 2 * n_odd

            self._layer_slices.append(
                {
                    "even": even_slice,
                    "rz": rz_slice,
                    "br_xy": br_xy_slice,
                    "br_zz": br_zz_slice,
                    "pnv": pnv_slice,
                    "odd": odd_slice,
                }
            )

    # -------------------- reporting --------------------
    def _print_resource_report(self) -> None:
        # Estimate worst-layer CNOTs with current selections
        per_layer_cx: List[int] = []
        for l in range(self.L):
            cx = self._estimate_layer_cx(self._layer_breakers[l], self._layer_pnv_qubits[l])
            per_layer_cx.append(cx)
        worst = max(per_layer_cx) if per_layer_cx else 0
        total = sum(per_layer_cx)

        print("HOfSim+ v2 initializer report:")
        print(f"  n_qubits={self.n_qubits}, electrons={self.n_electrons}")
        print(f"  L={self.L}, even_bonds={len(self._even_pairs)}, odd_bonds={len(self._odd_pairs)}")
        print(
            f"  breakers: enabled={self.enable_sym_breakers}, span={self.breaker_span}, density={self.breaker_density:.3f}"
        )
        print(
            f"  pnv_breakers: enabled={self.enable_pnv_breakers}, density={self.pnv_density:.3f}, per-layer qubits~{len(self._pnv_qubits_all)}"
        )
        print(f"  estimated worst per-layer CNOTs={worst}, total over L={total}")
        print(f"  cnot_layer_limit={self.cnot_layer_limit}")
        print(f"  total parameters (n_params)={self._total_params}")

    # -------------------- circuit --------------------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Build the HOfSim+ v2 ansatz circuit.

        Args:
            params (qml.numpy.ndarray): flat parameter vector of length self.n_params
        """
        # HF reference
        hf = self._hf_state()
        if self.n_qubits > 0:
            qml.BasisState(state=hf, wires=list(range(self.n_qubits)))

        # Layers
        for l in range(self.L):
            sl = self._layer_slices[l]

            # Even fSim blocks
            cursor = 0
            even_vec = params[sl["even"]]
            for (i, j) in self._even_pairs:
                theta = even_vec[cursor]
                lam = even_vec[cursor + 1]
                cursor += 2
                # U_fSim(theta, lambda) = e^{-i (theta/2)(XX+YY)} e^{-i (lambda/2) ZZ}
                qml.IsingXX(phi=theta, wires=[i, j])
                qml.IsingYY(phi=theta, wires=[i, j])
                qml.IsingZZ(phi=lam, wires=[i, j])

            # Per-qubit RZ phases
            rz_vec = params[sl["rz"]]
            for w in range(self.n_qubits):
                qml.RZ(phi=rz_vec[w], wires=w)

            # Symmetry-preserving breakers (paired Givens + diagonal ZZ)
            br_xy_vec = params[sl["br_xy"]]
            br_zz_vec = params[sl["br_zz"]]
            for idx, (i, j) in enumerate(self._layer_breakers[l]):
                phi_xy = br_xy_vec[idx]
                phi_zz = br_zz_vec[idx]
                qml.IsingXX(phi=phi_xy, wires=[i, j])
                qml.IsingYY(phi=phi_xy, wires=[i, j])
                qml.IsingZZ(phi=phi_zz, wires=[i, j])

            # Optional particle-number-violating RX breakers (opt-in)
            pnv_vec = params[sl["pnv"]]
            for idx, q in enumerate(self._layer_pnv_qubits[l]):
                qml.RX(phi=pnv_vec[idx], wires=q)

            # Odd fSim blocks
            cursor = 0
            odd_vec = params[sl["odd"]]
            for (i, j) in self._odd_pairs:
                theta = odd_vec[cursor]
                lam = odd_vec[cursor + 1]
                cursor += 2
                qml.IsingXX(phi=theta, wires=[i, j])
                qml.IsingYY(phi=theta, wires=[i, j])
                qml.IsingZZ(phi=lam, wires=[i, j])
