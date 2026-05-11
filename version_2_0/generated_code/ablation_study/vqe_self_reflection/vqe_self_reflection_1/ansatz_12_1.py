from typing import List, Tuple, Optional, cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import warnings

# Suppress NumPy 2.0 deprecation warnings related to __array_wrap__ from upstream libraries
warnings.filterwarnings(
    "ignore",
    category=DeprecationWarning,
    message=r".*__array_wrap__ must accept context and return_scalar.*",
)


class XYLockOVSeedGHNLXEchoMGJ(BaseVQEAnsatz):
    """XYLock-OVSeed-GHNL-XEcho-MGJ (Round-2 Refined)

    Hardware-efficient, particle-number conserving ansatz using locked XY (SingleExcitation)
    gates with OV seeding, geminal pre-sweep, global sparse mixers, and palindromic echo blocks.

    Notes
    - Uses only get_* API from MolecularHamiltonian.
    - Automatically adapts to the number of qubits.
    - Prepares an HF reference occupation from electron count.

    Hyperparameters default to values designed for robust accuracy on small/medium active spaces.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        L: int = 2,  # number of echo blocks
        use_butterfly: Optional[bool] = None,  # mixer type selection (auto if None)
        d_exp: int = 2,  # expander degree (controls sparsity when use_butterfly=False)
        deg_ex: int = 2,  # number of shared EX shells per block
        K_ring: int = 1,  # ring repetition inside SPB (kept as 1 in this implementation)
        K_OV_max: int = 2,  # per-occupied upper bound for OV seeding
        c_OV: int = 2,  # global OV seeding cap coefficient
        k_gem: int = 1,  # geminal pre-sweep parameters per alpha-beta pair (kept 1)
        theta0: float = 0.2,  # recommended small-angle scale for external initialization
        two_electron_safeguard: Optional[bool] = None,  # auto-rule simplified here
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)
        self.n_qubits: int = self.hamiltonian.get_n_qubits()
        self.n_electrons: int = self.hamiltonian.get_electrons()
        self.L: int = max(0, int(L))
        self.d_exp: int = max(1, int(d_exp))
        self.deg_ex: int = max(0, int(deg_ex))
        self.K_ring: int = max(0, int(K_ring))
        self.K_OV_max: int = max(0, int(K_OV_max))
        self.c_OV: int = max(1, int(c_OV))
        self.k_gem: int = max(0, int(k_gem))
        self.theta0: float = float(theta0)

        # Auto-select mixer if not provided: butterfly for very small N, expander otherwise
        if use_butterfly is None:
            self.use_butterfly: bool = self.n_qubits <= 8
        else:
            self.use_butterfly = bool(use_butterfly)

        # Two-electron safeguard (simplified trigger: disabled by default, can be forced by user)
        self.two_electron_safeguard: bool = bool(two_electron_safeguard) if two_electron_safeguard is not None else False

        # Occupied/virtual wires from electron count (clamped to available qubits)
        self.n_occ: int = max(0, min(self.n_electrons, self.n_qubits))
        self.n_virt: int = max(0, self.n_qubits - self.n_occ)
        self.occ_wires: List[int] = list(range(self.n_occ))
        self.virt_wires: List[int] = list(range(self.n_occ, self.n_qubits))

        # Precompute structural pairings
        self._even_pairs: List[Tuple[int, int]] = self._neighbor_pairs(offset=0)
        self._odd_pairs: List[Tuple[int, int]] = self._neighbor_pairs(offset=1)
        self._ring_pairs: List[Tuple[int, int]] = self._ring_step_pairs(step=1)
        self._geminal_pairs: List[Tuple[int, int]] = self._alpha_beta_pairs()

        # OV seeding pairs (physics-motivated heuristic; capped)
        self.ov_pairs: List[Tuple[int, int]] = self._build_ov_seed_pairs()

        # Pair-Z shells: split geminal pairs into 2 shells by index parity
        self.n_pairz_shells: int = 2

        # Parameter accounting
        # seed shared (s1, s2)
        seed_shared = 2
        n_ov = len(self.ov_pairs)
        # geminal pre-sweep: one parameter per geminal pair (k_gem>1 collapses to 1 here)
        n_gem_pre = len(self._geminal_pairs) if self.k_gem > 0 else 0

        per_block_mixer = 2 if self.use_butterfly else 1
        per_block_ex = self.deg_ex
        per_block_ring = 1  # lambda
        per_block_mgj = 1 + self.n_pairz_shells  # varphi + pairZ shells
        per_block_total = per_block_mixer + per_block_ex + per_block_ring + per_block_mgj

        self.n_params: int = seed_shared + n_ov + n_gem_pre + self.L * per_block_total

    # ---------------------- helper methods (structure) ----------------------
    def _neighbor_pairs(self, offset: int) -> List[Tuple[int, int]]:
        """Disjoint nearest-neighbor matchings. offset=0 -> (0,1),(2,3)...; offset=1 -> (1,2),(3,4)... with ring close."""
        n = self.n_qubits
        pairs: List[Tuple[int, int]] = []
        if n < 2:
            return pairs
        if offset % 2 == 0:
            for i in range(0, n - 1, 2):
                pairs.append((i, i + 1))
        else:
            # odd offset: start at 1, include ring close (n-1,0) if n is even; else pair up to n-2
            start = 1
            i = start
            while i + 1 < n:
                pairs.append((i, i + 1))
                i += 2
            if n % 2 == 0:
                pairs.append((n - 1, 0))
        return pairs

    def _ring_step_pairs(self, step: int) -> List[Tuple[int, int]]:
        """Unique ring pairs with given step (undirected, no duplicates)."""
        n = self.n_qubits
        pairs: List[Tuple[int, int]] = []
        if n < 2:
            return pairs
        seen = set()
        for i in range(n):
            j = (i + step) % n
            if i == j:
                continue
            a, b = (i, j) if i < j else (j, i)
            if (a, b) not in seen:
                seen.add((a, b))
                pairs.append((a, b))
        return pairs

    def _alpha_beta_pairs(self) -> List[Tuple[int, int]]:
        """Consecutive wire pairs, interpreted as alpha-beta pairs of the same spatial orbital."""
        pairs: List[Tuple[int, int]] = []
        for k in range(0, self.n_qubits - 1, 2):
            pairs.append((k, k + 1))
        return pairs

    def _build_ov_seed_pairs(self) -> List[Tuple[int, int]]:
        """Heuristic OV seeding respecting per-occupied and global caps."""
        pairs: List[Tuple[int, int]] = []
        if self.n_occ == 0 or self.n_virt == 0:
            return pairs
        # Global cap: min(c_OV * N_occ, M * N_occ), where M ~ n_qubits//2
        M = max(1, self.n_qubits // 2)
        cap_global = min(self.c_OV * self.n_occ, M * self.n_occ)
        # Per-occupied cap
        cap_per_occ = min(self.K_OV_max, self.n_virt)
        # Simple round-robin selection favoring proximity in index space
        count = 0
        for i, occ in enumerate(self.occ_wires):
            if count >= cap_global:
                break
            k_i = min(1, cap_per_occ) if not self.two_electron_safeguard else 1
            for t in range(k_i):
                v = (i + t) % self.n_virt
                virt = self.virt_wires[v]
                pairs.append((occ, virt))
                count += 1
                if count >= cap_global:
                    break
        return pairs

    # ---------------------- helper methods (ops) ----------------------
    def _apply_xy_pairs(self, angle: float, pairs: List[Tuple[int, int]]) -> None:
        for p, q in pairs:
            if p != q:
                qml.SingleExcitation(phi=angle, wires=[p, q])

    def _apply_spb_ring(self, angle: float) -> None:
        if qml.math.allclose(angle, 0.0):
            return
        # SPB ring uses two disjoint neighbor matchings to cover the ring
        for pairs in (self._even_pairs, self._odd_pairs):
            self._apply_xy_pairs(angle=angle, pairs=pairs)

    def _apply_ex_shared(self, theta_list: List[float], factor: float = 1.0) -> None:
        # Shared-parameter EX shells alternating neighbor matchings
        for d, theta in enumerate(theta_list):
            if qml.math.allclose(theta, 0.0):
                continue
            pairs = self._even_pairs if (d % 2 == 0) else self._odd_pairs
            self._apply_xy_pairs(angle=factor * theta, pairs=pairs)

    def _apply_mixer_expander(self, phi: float) -> None:
        # Sparse expander using ring step-1 and step-2 layers with shared angle
        if self.n_qubits < 2 or qml.math.allclose(phi, 0.0):
            return
        # Step-1 (two disjoint matchings) + optional step-2 (chords)
        self._apply_xy_pairs(angle=phi, pairs=self._even_pairs)
        self._apply_xy_pairs(angle=phi, pairs=self._odd_pairs)
        if self.d_exp >= 2 and self.n_qubits > 3:
            step2_pairs = self._ring_step_pairs(step=2)
            self._apply_xy_pairs(angle=phi, pairs=step2_pairs)

    def _apply_mixer_butterfly(self, psi1: float, psi2: float) -> None:
        if self.n_qubits < 2:
            return
        # Stage 1: long-range chords (approximate butterfly)
        shift1 = max(1, self.n_qubits // 2)
        stg1 = self._ring_step_pairs(step=shift1)
        self._apply_xy_pairs(angle=psi1, pairs=stg1)
        # Stage 2: medium-range chords
        shift2 = max(1, self.n_qubits // 4)
        stg2 = self._ring_step_pairs(step=shift2)
        self._apply_xy_pairs(angle=psi2, pairs=stg2)

    def _apply_geminal_all(self, angle: float) -> None:
        if qml.math.allclose(angle, 0.0):
            return
        self._apply_xy_pairs(angle=angle, pairs=self._geminal_pairs)

    def _apply_pairz_shells(self, xis: List[float], factor: float = 1.0) -> None:
        # Pair-Z per geminal pair with 2 shells by index parity
        if not xis:
            return
        n_shells = self.n_pairz_shells
        for idx, (p, q) in enumerate(self._geminal_pairs):
            shell = idx % n_shells
            xi = factor * xis[shell]
            if not qml.math.allclose(xi, 0.0):
                # PauliRot(theta, 'ZZ', ...) implements exp(-i theta/2 ZZ)
                qml.PauliRot(theta=2.0 * xi, pauli_word="ZZ", wires=[p, q])

    # ---------------------- main circuit ----------------------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the XYLock-OVSeed-GHNL-XEcho-MGJ ansatz.

        Args:
            params (qml.numpy.ndarray): shape (n_params,). Parameters are consumed in a fixed order:
                [s1, s2, OV_free..., gem_pre..., blocks...]
        """
        n = self.n_qubits
        if n == 0:
            return

        # Prepare HF reference (fill lowest spin orbitals up to n_electrons)
        for w in range(self.n_occ):
            qml.PauliX(wires=w)

        idx = 0

        # U_seed: shared odd/even matchings
        s1 = params[idx]; s2 = params[idx + 1]; idx += 2
        if n >= 2:
            self._apply_xy_pairs(angle=s1, pairs=self._odd_pairs)
            self._apply_xy_pairs(angle=s2, pairs=self._even_pairs)
        # OV seeding
        for (i, a) in self.ov_pairs:
            if i < n and a < n and i != a:
                theta_free = params[idx]; idx += 1
                qml.SingleExcitation(phi=theta_free, wires=[i, a])
        # Geminal pre-sweep U_gem^{pre}(ϑ/2)
        if self.k_gem > 0 and len(self._geminal_pairs) > 0:
            for _pair in self._geminal_pairs:
                if idx >= len(params):
                    break
                theta_g = params[idx]; idx += 1
                qml.SingleExcitation(phi=0.5 * theta_g, wires=list(_pair))

        # Blocks
        for _ in range(self.L):
            # Mixer U_NL^{hyb,glob}
            if self.use_butterfly:
                psi1 = params[idx]; psi2 = params[idx + 1]; idx += 2
                self._apply_mixer_butterfly(psi1=psi1, psi2=psi2)
            else:
                phi = params[idx]; idx += 1
                self._apply_mixer_expander(phi=phi)

            # Shared EX shells (saved to reuse in echo sequence)
            Theta_list: List[float] = []
            for _d in range(self.deg_ex):
                Theta_list.append(params[idx]); idx += 1

            # SPB ring amplitude (lambda)
            lam = params[idx]; idx += 1
            lam_eff = 0.0 if self.two_electron_safeguard else lam

            # MGJ parameters: varphi (geminal), xi shells (pair-Z)
            varphi = params[idx]; idx += 1
            xis: List[float] = []
            for _s in range(self.n_pairz_shells):
                xis.append(params[idx]); idx += 1

            # Echo half H(+Θ/2)
            if self.K_ring > 0 and n >= 2 and (not qml.math.allclose(lam_eff, 0.0)):
                self._apply_spb_ring(angle=0.5 * lam_eff)
            if self.deg_ex > 0:
                self._apply_ex_shared(theta_list=Theta_list, factor=0.5)
            if self.K_ring > 0 and n >= 2 and (not qml.math.allclose(lam_eff, 0.0)):
                self._apply_spb_ring(angle=-1.0 * lam_eff)
            if self.deg_ex > 0:
                self._apply_ex_shared(theta_list=Theta_list, factor=0.5)
            if self.K_ring > 0 and n >= 2 and (not qml.math.allclose(lam_eff, 0.0)):
                self._apply_spb_ring(angle=0.5 * lam_eff)

            # MGJ micro-echo
            if len(self._geminal_pairs) > 0:
                self._apply_geminal_all(angle=0.5 * varphi)
            if len(xis) > 0:
                self._apply_pairz_shells(xis=xis, factor=0.5)
            if len(self._geminal_pairs) > 0:
                self._apply_geminal_all(angle=-1.0 * varphi)
            if len(xis) > 0:
                self._apply_pairz_shells(xis=xis, factor=0.5)
            if len(self._geminal_pairs) > 0:
                self._apply_geminal_all(angle=0.5 * varphi)

        # No measurements here (handled by the VQE driver)
