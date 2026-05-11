from typing import List, Tuple, Dict, Optional, cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class PCXYLockOVSeedCTF12GHNLXEchoMGJ(BaseVQEAnsatz):
    """PC-XYLock-OVSeed-CTF12-GHNL-XEcho-MGJ

    Parameter-compressed, particle-number-conserving ansatz using locked XY (SingleExcitation)
    with OV-guarded seed, global hybrid nonlocal mixer, SPB↔EX cross-echo, and MGJ micro-echo.

    Defaults target high accuracy on small/medium active spaces with compressed parameters shared
    across blocks. Independent of the number of qubits.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        L: int = 2,  # number of echo blocks
        D: int = 2,  # number of shells for tying parameters (distance/locality proxy)
        use_butterfly: Optional[bool] = None,  # None -> auto: butterfly for n_qubits<=8
        deg_ex: int = 2,  # cap for exchange shells per class (used as min(D, deg_ex))
        K_OV_per_occ: int = 1,  # OV seed width per occupied orbital (default 1)
        c_OV: int = 2,  # global OV cap coefficient (total cap ~ min(c_OV*N_occ, N_virt))
        k_gem: int = 1,  # geminal pre-sweep shell parameters (<= D)
        K_ring: int = 2,  # SPB ring repetitions inside the echo mixer
        s1_default: float = 0.05,  # seed odd matching amplitude
        s2_default: float = 0.04,  # seed even matching amplitude
        two_electron_safeguard: bool = False,  # disable SPB and emphasize geminals when True
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # System sizes (allowed API only)
        self.n_qubits: int = int(self.hamiltonian.get_n_qubits())
        self.n_electrons: int = int(self.hamiltonian.get_electrons())

        # Hyperparameters
        self.L: int = max(0, int(L))
        self.D: int = max(1, int(D))
        self.deg_ex: int = max(1, int(deg_ex))
        self.K_OV_per_occ: int = max(0, int(K_OV_per_occ))
        self.c_OV: int = max(1, int(c_OV))
        self.k_gem: int = max(0, int(k_gem))
        self.K_ring: int = max(0, int(K_ring))
        self.s1_default: float = float(s1_default)
        self.s2_default: float = float(s2_default)
        self.two_electron_safeguard: bool = bool(two_electron_safeguard)

        # Mixer selection
        if use_butterfly is None:
            self.use_butterfly: bool = self.n_qubits <= 8
        else:
            self.use_butterfly = bool(use_butterfly)

        # Occupied/virtual partition from electron count (clamped)
        self.n_occ: int = max(0, min(self.n_electrons, self.n_qubits))
        self.n_virt: int = max(0, self.n_qubits - self.n_occ)
        self.occ_wires: List[int] = list(range(self.n_occ))
        self.virt_wires: List[int] = list(range(self.n_occ, self.n_qubits))

        # Shell partition of wires (contiguous groups)
        self.shell_of_wire: List[int] = self._build_shells(self.n_qubits, self.D)
        # Geminal pairs (alpha-beta per spatial orbital assumed as consecutive wires)
        self.geminal_pairs: List[Tuple[int, int]] = self._geminal_pairs()
        self.shell_of_gpair: List[int] = [self.shell_of_wire[p] for (p, _q) in self.geminal_pairs] if self.geminal_pairs else []

        # Precompute structural matchings
        self.even_pairs: List[Tuple[int, int]] = self._neighbor_pairs(list(range(self.n_qubits)), offset=0)
        self.odd_pairs: List[Tuple[int, int]] = self._neighbor_pairs(list(range(self.n_qubits)), offset=1)
        self.occ_even_pairs: List[Tuple[int, int]] = self._neighbor_pairs(self.occ_wires, offset=0)
        self.occ_odd_pairs: List[Tuple[int, int]] = self._neighbor_pairs(self.occ_wires, offset=1)

        # OV seed pairs (guarded, compressed)
        self.ov_pairs: List[Tuple[int, int]] = self._build_ov_seed_pairs()

        # Parameter counting (compressed, shared across blocks where specified)
        # Seed shared s1,s2 + OV-specific free angles
        seed_params = 2 + len(self.ov_pairs)
        # Geminal pre-sweep: up to min(k_gem, D) shell parameters
        n_gem_pre = min(self.k_gem, self.D)
        # Mixer: butterfly has 2 globals; expander has 1 global (shared across blocks)
        mixer_params = 2 if self.use_butterfly else 1
        # U_loc: D shell angles; U_BG: D shell angles (both shared across blocks)
        u_loc_params = self.D
        u_bg_params = self.D
        # U_EX^{shared}: per class (OO, OV, VV) × shells (min(D, deg_ex)) shared across blocks
        ex_shells = min(self.D, self.deg_ex)
        ex_params = 3 * ex_shells
        # SPB ring λ (shared); MGJ varphi (D shells) + chi (D shells) shared; global pairZ xi (1)
        spb_params = 1
        mgj_params = self.D + self.D
        pairz_global = 1

        self.n_params: int = (
            seed_params
            + n_gem_pre
            + mixer_params
            + u_loc_params
            + u_bg_params
            + ex_params
            + spb_params
            + mgj_params
            + pairz_global
        )

    # ---------- helpers: structural ----------
    def _build_shells(self, n: int, D: int) -> List[int]:
        if n == 0:
            return []
        sizes = [n // D] * D
        for i in range(n % D):
            sizes[i] += 1
        shells = []
        s_idx = 0
        for d, sz in enumerate(sizes):
            for _ in range(sz):
                shells.append(d)
                s_idx += 1
        return shells

    def _neighbor_pairs(self, wires: List[int], offset: int) -> List[Tuple[int, int]]:
        pairs: List[Tuple[int, int]] = []
        m = len(wires)
        if m < 2:
            return pairs
        if offset % 2 == 0:
            for k in range(0, m - 1, 2):
                pairs.append((wires[k], wires[k + 1]))
        else:
            for k in range(1, m - 1, 2):
                pairs.append((wires[k], wires[k + 1]))
            if m % 2 == 0:
                pairs.append((wires[-1], wires[0]))
        return pairs

    def _ring_step_pairs_on(self, wires: List[int], step: int) -> List[Tuple[int, int]]:
        pairs: List[Tuple[int, int]] = []
        m = len(wires)
        if m < 2:
            return pairs
        seen = set()
        for idx, i in enumerate(wires):
            j = wires[(idx + step) % m]
            a, b = (i, j) if i < j else (j, i)
            if a != b and (a, b) not in seen:
                seen.add((a, b))
                pairs.append((a, b))
        return pairs

    def _geminal_pairs(self) -> List[Tuple[int, int]]:
        pairs: List[Tuple[int, int]] = []
        for k in range(0, self.n_qubits - 1, 2):
            pairs.append((k, k + 1))
        return pairs

    def _build_ov_seed_pairs(self) -> List[Tuple[int, int]]:
        pairs: List[Tuple[int, int]] = []
        if self.n_occ == 0 or self.n_virt == 0 or self.K_OV_per_occ == 0:
            return pairs
        total_cap = min(self.c_OV * self.n_occ, self.n_virt)
        count = 0
        for i, oi in enumerate(self.occ_wires):
            if count >= total_cap:
                break
            k_i = min(self.K_OV_per_occ, self.n_virt)
            for t in range(k_i):
                vi = self.virt_wires[(i + t) % self.n_virt]
                if oi != vi:
                    pairs.append((oi, vi))
                    count += 1
                    if count >= total_cap:
                        break
        return pairs

    # ---------- helpers: operations ----------
    def _xy_pairs(self, angle: float, pairs: List[Tuple[int, int]]) -> None:
        if qml.math.allclose(angle, 0.0):
            return
        for p, q in pairs:
            if p != q:
                qml.SingleExcitation(phi=angle, wires=[p, q])

    def _u_loc_shells(self, phis: List[float], factor: float = 1.0) -> None:
        for w in range(self.n_qubits):
            d = self.shell_of_wire[w]
            phi = factor * phis[d if d < len(phis) else 0]
            if not qml.math.allclose(phi, 0.0):
                qml.RY(phi=phi, wires=w)

    def _u_bg_shells(self, gammas: List[float], factor: float = 1.0) -> None:
        D = len(gammas)
        for d in range(D):
            shell_wires = [w for w in range(self.n_qubits) if self.shell_of_wire[w] == d]
            if not shell_wires:
                continue
            g = factor * gammas[d]
            if qml.math.allclose(g, 0.0):
                continue
            self._xy_pairs(g, self._neighbor_pairs(shell_wires, offset=0))
            self._xy_pairs(g, self._neighbor_pairs(shell_wires, offset=1))

    def _u_ex_shared(self, thetas_oo: List[float], thetas_ov: List[float], thetas_vv: List[float], factor: float = 1.0) -> None:
        ex_shells = min(len(thetas_oo), len(thetas_ov), len(thetas_vv), self.D)
        # OO within occupied
        if self.n_occ >= 2:
            for d in range(ex_shells):
                th = factor * thetas_oo[d]
                if qml.math.allclose(th, 0.0):
                    continue
                step = d + 1
                pairs = self._ring_step_pairs_on(self.occ_wires, step=step)
                self._xy_pairs(th, pairs)
        # VV within virtual
        if self.n_virt >= 2:
            for d in range(ex_shells):
                th = factor * thetas_vv[d]
                if qml.math.allclose(th, 0.0):
                    continue
                step = d + 1
                pairs = self._ring_step_pairs_on(self.virt_wires, step=step)
                self._xy_pairs(th, pairs)
        # OV between occupied and virtual
        m = min(self.n_occ, self.n_virt)
        if m > 0:
            for d in range(ex_shells):
                th = factor * thetas_ov[d]
                if qml.math.allclose(th, 0.0):
                    continue
                pairs: List[Tuple[int, int]] = []
                for i in range(m):
                    o = self.occ_wires[i]
                    v = self.virt_wires[(i + d) % self.n_virt]
                    if o != v:
                        pairs.append((o, v))
                self._xy_pairs(th, pairs)

    def _u_spb_ring_occ(self, lam: float) -> None:
        if qml.math.allclose(lam, 0.0) or self.n_occ < 2:
            return
        for _ in range(self.K_ring):
            self._xy_pairs(lam, self.occ_even_pairs)
            self._xy_pairs(lam, self.occ_odd_pairs)

    def _u_mixer_expander(self, phi: float) -> None:
        if qml.math.allclose(phi, 0.0) or self.n_qubits < 2:
            return
        # nearest ring
        self._xy_pairs(phi, self.even_pairs)
        self._xy_pairs(phi, self.odd_pairs)
        # medium range chords
        if self.n_qubits > 3:
            step2 = 2
            pairs2 = self._ring_step_pairs_on(list(range(self.n_qubits)), step=step2)
            self._xy_pairs(phi, pairs2)

    def _u_mixer_butterfly(self, psi1: float, psi2: float) -> None:
        if self.n_qubits < 2:
            return
        shift1 = max(1, self.n_qubits // 2)
        shift2 = max(1, self.n_qubits // 4)
        pairs1 = self._ring_step_pairs_on(list(range(self.n_qubits)), step=shift1)
        pairs2 = self._ring_step_pairs_on(list(range(self.n_qubits)), step=shift2)
        if not qml.math.allclose(psi1, 0.0):
            self._xy_pairs(psi1, pairs1)
        if not qml.math.allclose(psi2, 0.0):
            self._xy_pairs(psi2, pairs2)

    def _u_mgj_echo(self, varphi_shells: List[float], chi_shells: List[float]) -> None:
        # Palindromic micro-echo on geminal pairs per shell
        if not self.geminal_pairs:
            return
        D = self.D
        # +varphi/2
        for idx, (p, q) in enumerate(self.geminal_pairs):
            d = self.shell_of_gpair[idx] if idx < len(self.shell_of_gpair) else 0
            angle = 0.5 * (varphi_shells[d % D] if d < len(varphi_shells) else 0.0)
            if not qml.math.allclose(angle, 0.0):
                qml.SingleExcitation(phi=angle, wires=[p, q])
        # +chi/2 (as ZZ)
        for idx, (p, q) in enumerate(self.geminal_pairs):
            d = self.shell_of_gpair[idx] if idx < len(self.shell_of_gpair) else 0
            chi = 0.5 * (chi_shells[d % D] if d < len(chi_shells) else 0.0)
            if not qml.math.allclose(chi, 0.0):
                qml.PauliRot(theta=2.0 * chi, pauli_word="ZZ", wires=[p, q])
        # -varphi
        for idx, (p, q) in enumerate(self.geminal_pairs):
            d = self.shell_of_gpair[idx] if idx < len(self.shell_of_gpair) else 0
            angle = -(varphi_shells[d % D] if d < len(varphi_shells) else 0.0)
            if not qml.math.allclose(angle, 0.0):
                qml.SingleExcitation(phi=angle, wires=[p, q])
        # +chi/2
        for idx, (p, q) in enumerate(self.geminal_pairs):
            d = self.shell_of_gpair[idx] if idx < len(self.shell_of_gpair) else 0
            chi = 0.5 * (chi_shells[d % D] if d < len(chi_shells) else 0.0)
            if not qml.math.allclose(chi, 0.0):
                qml.PauliRot(theta=2.0 * chi, pauli_word="ZZ", wires=[p, q])
        # +varphi/2
        for idx, (p, q) in enumerate(self.geminal_pairs):
            d = self.shell_of_gpair[idx] if idx < len(self.shell_of_gpair) else 0
            angle = 0.5 * (varphi_shells[d % D] if d < len(varphi_shells) else 0.0)
            if not qml.math.allclose(angle, 0.0):
                qml.SingleExcitation(phi=angle, wires=[p, q])

    # ---------- circuit ----------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        # Hartree–Fock reference
        for w in range(self.n_occ):
            qml.PauliX(wires=w)
        if self.n_qubits < 2:
            return

        # Parameter cursor
        t = 0

        # Seed shared s1, s2
        s1 = params[t] if t < len(params) else self.s1_default
        s2 = params[t + 1] if (t + 1) < len(params) else self.s2_default
        t += 2
        # Apply base XY layers (odd/even)
        self._xy_pairs(s1, self.odd_pairs)
        self._xy_pairs(s2, self.even_pairs)
        # OV free angles (non-echoed)
        for (i, a) in self.ov_pairs:
            if t >= len(params):
                break
            theta_ia = params[t]; t += 1
            if i < self.n_qubits and a < self.n_qubits and i != a:
                qml.SingleExcitation(phi=theta_ia, wires=[i, a])

        # Geminal pre-sweep (shell-compressed)
        n_gem_pre = min(self.k_gem, self.D)
        gem_pre: List[float] = []
        for _ in range(n_gem_pre):
            if t >= len(params):
                gem_pre.append(0.0)
            else:
                gem_pre.append(params[t]); t += 1
        if n_gem_pre > 0 and self.geminal_pairs:
            for idx, (p, q) in enumerate(self.geminal_pairs):
                d = self.shell_of_gpair[idx] if idx < len(self.shell_of_gpair) else 0
                sel = d % n_gem_pre
                angle = 0.5 * gem_pre[sel]
                if not qml.math.allclose(angle, 0.0):
                    qml.SingleExcitation(phi=angle, wires=[p, q])

        # Shared (global across blocks) parameters
        # Mixer
        if self.use_butterfly:
            psi1 = params[t]; psi2 = params[t + 1]; t += 2
        else:
            phi_exp = params[t]; t += 1
        # U_loc shells
        u_loc_phis: List[float] = []
        for _ in range(self.D):
            u_loc_phis.append(params[t] if t < len(params) else 0.0); t += 1
        # U_BG shells
        u_bg_gammas: List[float] = []
        for _ in range(self.D):
            u_bg_gammas.append(params[t] if t < len(params) else 0.0); t += 1
        # U_EX^{shared} per class × shells (ex_shells)
        ex_shells = min(self.D, self.deg_ex)
        thetas_oo: List[float] = []
        thetas_ov: List[float] = []
        thetas_vv: List[float] = []
        for _ in range(ex_shells):
            thetas_oo.append(params[t] if t < len(params) else 0.0); t += 1
        for _ in range(ex_shells):
            thetas_ov.append(params[t] if t < len(params) else 0.0); t += 1
        for _ in range(ex_shells):
            thetas_vv.append(params[t] if t < len(params) else 0.0); t += 1
        # SPB ring lambda (shared)
        lam = params[t] if t < len(params) else 0.0; t += 1
        lam_eff = 0.0 if self.two_electron_safeguard else lam
        # MGJ shells: varphi_d, chi_d (shared)
        varphi_shells: List[float] = []
        for _ in range(self.D):
            varphi_shells.append(params[t] if t < len(params) else 0.0); t += 1
        chi_shells: List[float] = []
        for _ in range(self.D):
            chi_shells.append(params[t] if t < len(params) else 0.0); t += 1
        # Global pairZ xi
        xi = params[t] if t < len(params) else 0.0; t += 1

        # Repeat L echo blocks (parameters are shared)
        for _ in range(self.L):
            # Global nonlocal mixer
            if self.use_butterfly:
                self._u_mixer_butterfly(psi1=psi1, psi2=psi2)
            else:
                self._u_mixer_expander(phi=phi_exp)

            # Local movers (half) – light pre-rotation and banded Givens
            self._u_loc_shells(phis=u_loc_phis, factor=0.5)
            self._u_bg_shells(gammas=u_bg_gammas, factor=0.5)

            # SPB↔EX cross-echo
            if not qml.math.allclose(lam_eff, 0.0):
                self._u_spb_ring_occ(lam=0.5 * lam_eff)
            if ex_shells > 0:
                self._u_ex_shared(thetas_oo=thetas_oo, thetas_ov=thetas_ov, thetas_vv=thetas_vv, factor=0.5)
            if not qml.math.allclose(lam_eff, 0.0):
                self._u_spb_ring_occ(lam=-1.0 * lam_eff)
            if ex_shells > 0:
                self._u_ex_shared(thetas_oo=thetas_oo, thetas_ov=thetas_ov, thetas_vv=thetas_vv, factor=0.5)
            if not qml.math.allclose(lam_eff, 0.0):
                self._u_spb_ring_occ(lam=0.5 * lam_eff)

            # MGJ micro-echo
            self._u_mgj_echo(varphi_shells=varphi_shells, chi_shells=chi_shells)

            # Local movers (half, reversed sign on XY preserved by structure)
            self._u_loc_shells(phis=u_loc_phis, factor=-0.5)
            self._u_bg_shells(gammas=u_bg_gammas, factor=0.5)

        # Global pair-Z across geminal pairs (density coupling)
        if not qml.math.allclose(xi, 0.0):
            for (p, q) in self.geminal_pairs:
                qml.PauliRot(theta=2.0 * xi, pauli_word="ZZ", wires=[p, q])

        # No measurements here
