from typing import cast, Dict, List, Tuple, Optional

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math


class SGE_BR_FinalRefined(BaseVQEAnsatz):
    """SGE-BR: Seeded Geminal Echo with Banded Exchanges and Ring-SPB (two-electron safeguarded).

    Palindromic echoed blocks with Sz-conserving XY seeds (default) or optional S^2-lean seed.
    Hardware-friendly XY/ZZ primitives with shared-spin parameters.

    Notes:
    - Tapering hooks are provided but kept non-operative by default due to limited access to the
      underlying operator in the given MolecularHamiltonian interface (only get_* methods allowed).
    - Post-processing modules (QSE/Krylov) are not part of the circuit and are intentionally omitted.

    Args:
        device: backend device wrapper
        hamiltonian: MolecularHamiltonian wrapper (only get_* methods are used)
        L (int): number of echoed H/F blocks (palindromic), default 2
        D (int): number of Jastrow distance bins, default 2
        w (int): band range for U_BG (1..w), default 2, clamped to N_orb-1
        K (int): SPB ring size (two-electron safeguard disables), default 2
        s2_mode (bool): enable S^2-compatible (lean) seed vs Sz seed, default False
        primitive_backend (str): {"generic","iswap"}, selects entangler template; default "iswap"
        mapping_labeling (str): {"spin_alternating","spin_uniform"}, default "spin_alternating"
        taper (bool): enable symmetry tapering attempts; placeholder (no-op here). Default True

    Example:
        ansatz = SGE_BR_FinalRefined(device, hamiltonian)
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        L: int = 2,
        D: int = 2,
        w: int = 2,
        K: int = 2,
        s2_mode: bool = False,
        primitive_backend: str = "iswap",
        mapping_labeling: str = "spin_alternating",
        taper: bool = True,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # Problem sizes from allowed methods only
        n_qubits_h = self.hamiltonian.get_n_qubits()
        n_so_active = self.hamiltonian.get_active_spin_orbitals()
        if n_so_active is None or int(n_so_active) == 0:
            n_so_active = self.hamiltonian.get_spin_orbitals()
        n_so = int(n_so_active)
        self.n_qubits = int(min(n_qubits_h, n_so))
        self.n_spatial = self.n_qubits // 2

        ne_act = self.hamiltonian.get_active_electrons()
        if ne_act is None or int(ne_act) == 0:
            ne_act = self.hamiltonian.get_electrons()
        self.n_electrons = int(ne_act)

        # Hyperparameters (sanitized)
        self.L = max(1, int(min(L, 4)))
        self.D = max(0, int(D))
        self.w = max(0, int(min(w, max(0, self.n_spatial - 1))))
        self.K = max(0, int(K))
        self.s2_mode = bool(s2_mode)
        self.primitive_backend = primitive_backend if primitive_backend in {"generic", "iswap"} else "iswap"
        self.mapping_labeling = mapping_labeling if mapping_labeling in {"spin_alternating", "spin_uniform"} else "spin_alternating"
        self.taper = bool(taper)

        # Occupation model (closed-shell HF reference by default)
        self.n_occ = min(self.n_spatial, self.n_electrons // 2)
        self.n_virt = max(0, self.n_spatial - self.n_occ)

        # Two-electron safeguard (simple triggers: <=2 electrons or n_occ<=1)
        self.two_electron_safeguard = (self.n_electrons <= 2) or (self.n_occ <= 1)
        if self.two_electron_safeguard:
            self.K = 0  # disable SPB
            self.w = max(self.w, max(0, self.n_spatial - 1))  # widen band within bounds

        # Wire ordering helpers
        self.wires = list(range(self.n_qubits))
        self.alpha = lambda p: (2 * p) if self.mapping_labeling == "spin_alternating" else p
        self.beta = lambda p: (2 * p + 1) if self.mapping_labeling == "spin_alternating" else (p + self.n_spatial)

        # Seed matchings over spatial orbitals
        self.matching_odd: List[Tuple[int, int]] = [(p, p + 1) for p in range(0, max(0, self.n_spatial - 1), 2)]
        self.matching_even: List[Tuple[int, int]] = [(p, p + 1) for p in range(1, max(0, self.n_spatial - 1), 2)]

        # Heuristic selections (deg_ex, k_gem) with conservative caps
        deg_ex_max = min(8, math.ceil(0.3 * max(1, self.n_spatial)))
        self.deg_ex = min(deg_ex_max, max(0, self.n_spatial - 1))
        k_gem_cap = 6
        self.k_gem = min(k_gem_cap, max(0, self.n_occ * self.n_virt))
        if self.two_electron_safeguard:
            self.k_gem = min(max(self.k_gem, min(4, self.n_occ * self.n_virt)), 8)

        # Exchange edges E_ex (short-range prioritized)
        self.ex_edges: List[Tuple[int, int]] = []
        for d in range(1, max(1, min(3, self.n_spatial))):
            for p in range(0, max(0, self.n_spatial - d)):
                if len(self.ex_edges) >= self.deg_ex:
                    break
                self.ex_edges.append((p, p + d))
            if len(self.ex_edges) >= self.deg_ex:
                break

        # Geminal pairs G: (i in occ, a in virt_spatial)
        self.gem_pairs: List[Tuple[int, int]] = []
        for i in range(self.n_occ):
            for a in range(self.n_occ, self.n_spatial):
                if len(self.gem_pairs) >= self.k_gem:
                    break
                self.gem_pairs.append((i, a))
            if len(self.gem_pairs) >= self.k_gem:
                break

        # SPB ring selection (subset from gem pool)
        self.spb_pairs: List[Tuple[int, int]] = []
        if self.K > 0 and not self.two_electron_safeguard and len(self.gem_pairs) > 0:
            self.spb_pairs = self.gem_pairs[: min(self.K, len(self.gem_pairs))]

        # Jastrow binning by distance (1..N-1) -> {0..D-1}
        self._distance_to_bin: Dict[int, int] = {}
        if self.D > 0 and self.n_spatial > 1:
            max_d = self.n_spatial - 1
            for d in range(1, max_d + 1):
                # uniform bins
                b = min(self.D - 1, (d - 1) * self.D // max(1, max_d))
                self._distance_to_bin[d] = int(b)

        # Tapering placeholders (no-op): keep identity mapping
        self.taper_applied = False
        self.taper_info: Dict[str, Optional[object]] = {
            "enabled": self.taper,
            "applied": self.taper_applied,
            "paulix_sector": None,
            "generators": None,
            "paulixops": None,
            "wire_map": {i: i for i in self.wires},
        }

        # Parameter accounting
        n_seed = 1 if self.s2_mode else 2
        n_loc = self.n_qubits  # one local angle per qubit per layer
        n_jast = self.D
        n_ex = len(self.ex_edges)
        n_band = self.w
        n_gem = len(self.gem_pairs)
        n_spb = len(self.spb_pairs)
        per_layer = n_loc + n_jast + n_ex + n_band + n_gem + n_spb
        # Each palindromic layer applies three echoed blocks that each consume the same number of parameters
        per_layer_echoed = 3 * per_layer
        self.n_params = int(n_seed + self.L * per_layer_echoed)

        # Diagnostics for reproducibility
        self.diagnostics: Dict[str, object] = {
            "n_qubits": self.n_qubits,
            "n_spatial": self.n_spatial,
            "n_electrons": self.n_electrons,
            "n_occ": self.n_occ,
            "n_virt": self.n_virt,
            "L": self.L,
            "D": self.D,
            "w": self.w,
            "K": self.K,
            "s2_mode": self.s2_mode,
            "primitive_backend": self.primitive_backend,
            "mapping_labeling": self.mapping_labeling,
            "two_electron_safeguard": self.two_electron_safeguard,
            "deg_ex": self.deg_ex,
            "k_gem": self.k_gem,
            "ex_edges": self.ex_edges,
            "gem_pairs": self.gem_pairs,
            "spb_pairs": self.spb_pairs,
            "params_per_layer": per_layer_echoed,
            "total_params": self.n_params,
            "taper_info": self.taper_info,
        }

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the SGE-BR ansatz circuit.

        Args:
            params (qml.numpy.ndarray): shape (n_params,), trainable angles.
                Access parameters by index only. Do not reassign `params`.
        """
        # Prepare HF reference state (closed shell by default)
        bits = [0] * self.n_qubits
        for i in range(self.n_occ):
            a_w = self.alpha(i)
            b_w = self.beta(i)
            if a_w < self.n_qubits:
                bits[a_w] = 1
            if b_w < self.n_qubits:
                bits[b_w] = 1
        qml.BasisState(state=qml.numpy.array(bits, dtype=int), wires=self.wires)

        # Helper: XY and ZZ parameterizations
        def XY(theta, p: int, q: int) -> None:
            # Implements exp(-i theta/2 (XX+YY)) via IsingXY(phi=-2*theta)
            if p == q:
                return
            phi_xy = qml.math.multiply(-2.0, theta)
            qml.IsingXY(phi=phi_xy, wires=[p, q])

        def ZZ(phi, p: int, q: int) -> None:
            if p == q:
                return
            qml.IsingZZ(phi=phi, wires=[p, q])

        # Seed parameters
        idx = 0
        if self.s2_mode:
            s_prime = params[idx]
            idx += 1
        else:
            s1 = params[idx]
            s2 = params[idx + 1]
            idx += 2

        # Apply seed block
        if self.s2_mode:
            # S^2-lean seed: symmetric XY seeds on perfect matchings
            for (p, q) in self.matching_odd:
                XY(s_prime, self.alpha(p), self.alpha(q))
                XY(s_prime, self.beta(p), self.beta(q))
            for (p, q) in self.matching_even:
                XY(s_prime, self.alpha(p), self.alpha(q))
                XY(s_prime, self.beta(p), self.beta(q))
        else:
            # Sz-seed default: two-match echo with s1, s2
            for (p, q) in self.matching_odd:
                XY(s1, self.alpha(p), self.alpha(q))
                XY(s1, self.beta(p), self.beta(q))
            for (p, q) in self.matching_even:
                XY(s2, self.alpha(p), self.alpha(q))
                XY(s2, self.beta(p), self.beta(q))

        # Per-layer parameter slices
        n_loc = self.n_qubits
        n_jast = self.D
        n_ex = len(self.ex_edges)
        n_band = self.w
        n_gem = len(self.gem_pairs)
        n_spb = len(self.spb_pairs)

        def apply_block(scale: float, base_idx: int) -> int:
            cur = base_idx
            # U_loc: single-qubit Y rotations (one per qubit)
            for w in self.wires:
                phi = params[cur]
                cur += 1
                qml.RY(phi=qml.math.multiply(scale, phi), wires=w)

            # U_J: Jastrow ZZ over distance-binned pairs, shared per bin
            if n_jast > 0 and self.n_spatial > 1:
                chis = [params[cur + b] for b in range(n_jast)]
                cur += n_jast
                for p in range(self.n_spatial):
                    for q in range(p + 1, self.n_spatial):
                        d = q - p
                        b = self._distance_to_bin.get(d, 0)
                        chi = qml.math.multiply(scale, chis[b])
                        ZZ(chi, self.alpha(p), self.alpha(q))
                        ZZ(chi, self.beta(p), self.beta(q))
            else:
                cur += n_jast

            # U_EX: selected exchange edges (XY), spin-shared
            for (p, q) in self.ex_edges:
                theta = qml.math.multiply(scale, params[cur])
                cur += 1
                XY(theta, self.alpha(p), self.alpha(q))
                XY(theta, self.beta(p), self.beta(q))

            # U_BG: banded XY by offsets d=1..w, angle shared per d
            for d in range(1, n_band + 1):
                gamma_d = qml.math.multiply(scale, params[cur])
                cur += 1
                for p in range(0, max(0, self.n_spatial - d)):
                    XY(gamma_d, self.alpha(p), self.alpha(p + d))
                    XY(gamma_d, self.beta(p), self.beta(p + d))

            # U_gem: pair double excitations (occ->virt)
            for (i, a) in self.gem_pairs:
                varphi = qml.math.multiply(scale, params[cur])
                cur += 1
                qml.DoubleExcitation(phi=varphi, wires=[self.alpha(i), self.beta(i), self.alpha(a), self.beta(a)])

            # U_SPB ring: selected pair-block excitations (if enabled)
            for (i, a) in self.spb_pairs:
                lam = qml.math.multiply(scale, params[cur])
                cur += 1
                qml.DoubleExcitation(phi=lam, wires=[self.alpha(i), self.beta(i), self.alpha(a), self.beta(a)])

            return cur

        # Palindromic echo per layer: H(+/−) F (+)
        for _ in range(self.L):
            idx = apply_block(scale=0.5, base_idx=idx)
            idx = apply_block(scale=1.0, base_idx=idx)
            idx = apply_block(scale=-0.5, base_idx=idx)

        # End of circuit (no measurements here)
        return None
