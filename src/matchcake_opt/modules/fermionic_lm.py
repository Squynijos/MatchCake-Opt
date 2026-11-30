"""
Minimal fermionic language-model backbone built with MatchCake (reference example, optional).

The pipeline (:class:`~matchcake_opt.modules.LanguageModel`) does not depend on this module: it is one backbone
among others, plugged in through the standard contract ``ids (B, T) -> logits (B, T, V)`` and the optional
``generate_step`` hook.
"""

from typing import List, Optional, Sequence, Tuple

import numpy as np
import pennylane as qml
import torch
from matchcake import NonInteractingFermionicDevice
from matchcake.operations import (
    SingleParticleTransitionMatrixOperation,
    SptmAngleEmbedding,
)
from matchcake.utils.math import fermionic_operator_matmul


class FermionicLM(torch.nn.Module):
    r"""
    Fermionic recurrent circuit: a non-interacting fermion (matchgate) circuit on ``n_modes`` modes, read token by
    token from left to right.

    Each token ``x`` is one *step* of the circuit, made of ``n_layers`` blocks::

        S(x) = E_1(x) W_1  E_2(x) W_2  ...  E_L(x) W_L        (in application order)

    - ``E_l(x)``: token-dependent angle embedding (MatchCake ``SptmAngleEmbedding``, ``CompRxRx`` rotations on the
      mode pairs ``(0, 1), (2, 3), ...``). The angles come from a learned table ``vocab_size -> n_layers * n_modes``
      (the token is re-uploaded in every block, ``2 * (n_modes // 2)`` angles per block).
    - ``W_l = exp(h_l - h_l^T)``: trainable single-particle transition matrix (SPTM) mixing all the modes, shared by
      all positions.

    The state at position ``t`` is the circuit ``S(x_1) ... S(x_t)`` applied to the vacuum ``|0...0>``: all the
    context processing happens in the fermionic circuit, and position ``t`` only sees the tokens ``x_1 .. x_t``
    (causal by construction). The prefix circuits are composed as SPTMs (``fermionic_operator_matmul``, as the
    MatchCake device does), then measured on a ``NonInteractingFermionicDevice`` in one batched execution. The
    readout is the mode occupation probabilities (``readout="modes"``, ``n_modes`` features) or, in addition, the
    joint probabilities of every pair of modes (``readout="pairs"``, default, ``n_modes + 4 * n_modes (n_modes - 1)
    / 2`` features). A linear head maps the features to the ``vocab_size`` logits.

    The only classical parts are the token -> angles table and the features -> logits head.

    Optional hook: :meth:`generate_step` keeps the prefix SPTM as cache, so generation costs one step per token.

    :param vocab_size: Size of the vocabulary (filled from the tokenizer by the run config).
    :param n_modes: Number of fermionic modes (qubits / wires), at least 2.
    :param n_layers: Number of embedding + mixing blocks per token.
    :param readout: ``"pairs"`` (single-mode and mode-pair probabilities) or ``"modes"`` (single-mode only).
    :param init_std: Standard deviation of the initial mixing generators ``h_l``.
    """

    READOUTS = ("modes", "pairs")

    def __init__(
        self,
        vocab_size: int,
        n_modes: int = 8,
        n_layers: int = 2,
        readout: str = "pairs",
        init_std: float = 0.1,
    ):
        super().__init__()
        if vocab_size < 1:
            raise ValueError(f"vocab_size must be >= 1, got {vocab_size}.")
        if n_modes < 2:
            raise ValueError(f"n_modes must be >= 2 (a matchgate acts on two modes), got {n_modes}.")
        if n_layers < 1:
            raise ValueError(f"n_layers must be >= 1, got {n_layers}.")
        if readout not in self.READOUTS:
            raise ValueError(f"readout must be one of {self.READOUTS}, got {readout!r}.")
        self.vocab_size = vocab_size
        self.n_modes = n_modes
        self.n_layers = n_layers
        self.readout = readout

        self.q_device = NonInteractingFermionicDevice(
            wires=n_modes, r_dtype=torch.float32, c_dtype=torch.cfloat, show_progress=False
        )
        self._triu = np.triu_indices(2 * n_modes, k=1)
        self._mode_wires: List[List[int]] = [[i] for i in range(n_modes)]
        self._pair_wires: List[List[int]] = [[int(i), int(j)] for i, j in zip(*np.triu_indices(n_modes, k=1))]

        # One angle per mode of the pairs (0, 1), (2, 3), ...: the last mode of an odd n_modes has no pair.
        self.n_angles = 2 * (n_modes // 2)
        self.token_angles = torch.nn.Embedding(vocab_size, n_layers * self.n_angles)
        self.mixing_generators = torch.nn.Parameter(init_std * torch.randn(n_layers, self._triu[0].size))
        self.head = torch.nn.Linear(self.n_features, vocab_size)

    @property
    def wires(self):
        return self.q_device.wires

    @property
    def n_features(self) -> int:
        """Number of measured features given to the linear head."""
        n_pairs = self.n_modes * (self.n_modes - 1) // 2
        return self.n_modes + (4 * n_pairs if self.readout == "pairs" else 0)

    # ------------------------------------------------------------------ circuit

    def mixing_sptms(self) -> torch.Tensor:
        """Trainable mixing SPTMs ``W_l = exp(h_l - h_l^T)``, shape ``(n_layers, 2 n_modes, 2 n_modes)``."""
        size = 2 * self.n_modes
        h = self.mixing_generators.new_zeros(self.n_layers, size, size)
        h[:, self._triu[0], self._triu[1]] = self.mixing_generators
        return torch.matrix_exp(h - h.mT)

    def step_sptms(self, idx: torch.Tensor) -> torch.Tensor:
        """SPTM of one circuit step ``S(x)`` per token: ids ``(...)`` -> ``(..., 2 n_modes, 2 n_modes)``."""
        angles = self.token_angles(idx.reshape(-1)).view(-1, self.n_layers, self.n_angles)
        mixing = self.mixing_sptms()
        sptm: Optional[torch.Tensor] = None
        for layer in range(self.n_layers):
            ops = SptmAngleEmbedding(angles[:, layer], wires=self.wires).decomposition()
            for op in ops:
                sptm = self._compose(sptm, op.pad(self.wires).matrix())
            sptm = self._compose(sptm, mixing[layer])
        assert sptm is not None
        sptm = sptm.expand(angles.shape[0], -1, -1)
        return sptm.reshape(*idx.shape, *sptm.shape[-2:])

    @staticmethod
    def _compose(previous: Optional[torch.Tensor], new: torch.Tensor) -> torch.Tensor:
        """SPTM of ``previous`` followed by ``new``, with MatchCake's composition convention."""
        # Matchgate SPTMs are real orthogonal matrices; MatchCake may hand them over as complex tensors.
        new = new.real if torch.is_complex(new) else new
        if previous is None:
            return new
        return fermionic_operator_matmul(previous, new.to(previous.dtype), operator="einsum")

    def prefix_sptms(self, idx: torch.Tensor, cache: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        SPTMs of the circuits ``S(x_1) ... S(x_t)`` for every position: ids ``(B, T)`` -> ``(B, T, 2N, 2N)``.

        :param cache: SPTM ``(B, 2N, 2N)`` of the tokens before ``idx`` (the circuit continues from it).
        """
        steps = self.step_sptms(idx)
        prefixes = []
        current = cache
        for t in range(idx.shape[1]):
            current = self._compose(current, steps[:, t])
            prefixes.append(current)
        return torch.stack(prefixes, dim=1)

    def measure(self, sptms: torch.Tensor) -> torch.Tensor:
        """Readout features of the circuits ``sptms`` ``(..., 2N, 2N)`` applied to the vacuum -> ``(..., F)``."""
        batch_shape = sptms.shape[:-2]
        flat = sptms.reshape(-1, *sptms.shape[-2:])

        def circuit():
            yield qml.BasisState(np.zeros(self.n_modes, dtype=int), wires=self.wires)
            yield SingleParticleTransitionMatrixOperation(flat, wires=self.wires)

        self.q_device.execute_generator(circuit(), reset=True)
        features = [self._batched_probs(self._mode_wires, flat.shape[0])[..., 1]]  # occupation of each mode
        if self.readout == "pairs":
            features.append(self._batched_probs(self._pair_wires, flat.shape[0]).flatten(start_dim=1))
        out = torch.cat(features, dim=-1).to(dtype=self.head.weight.dtype)
        return out.reshape(*batch_shape, out.shape[-1])

    def _batched_probs(self, wires: Sequence[Sequence[int]], batch_size: int) -> torch.Tensor:
        probs = self.q_device.probability(wires=wires)
        return probs.reshape(batch_size, len(wires), -1)

    # ------------------------------------------------------------------ contract

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        """Logits ``(B, T, vocab_size)`` for token ids ``idx`` ``(B, T)``."""
        if idx.ndim != 2:
            raise ValueError(f"idx must have shape (B, T), got {tuple(idx.shape)}.")
        return self.head(self.measure(self.prefix_sptms(idx)))

    def generate_step(self, idx: torch.Tensor, cache: Optional[torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Incremental decoding (optional ``LanguageModel`` hook): the cache is the prefix SPTM ``(B, 2N, 2N)``.

        :return: Logits ``(B, vocab_size)`` of the last position and the new cache.
        """
        last = self.prefix_sptms(idx, cache)[:, -1]
        return self.head(self.measure(last)), last
