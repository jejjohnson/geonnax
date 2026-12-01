"""Linear-chain conditional random field: forward algorithm and Viterbi decoding.

`LinearChainCRF` holds the pairwise potentials of a linear-chain CRF
(Sutton & McCallum, 2012) and computes its log-partition function and MAP
label sequence. The unary potentials are supplied per call, so the module
does not depend on the backbone that produces them.
"""

from __future__ import annotations

import einx
import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
from jaxtyping import Array, Float, Int, PRNGKeyArray


class LinearChainCRF(eqx.Module):
    """Deterministic linear-chain CRF: forward algorithm plus Viterbi decoding.

    With unary potentials φₜ(yₜ), supplied per call, and a learnable pairwise
    matrix ψ(yₜ, yₜ₊₁), the model is

        p(y₁:T | h₁:T) = exp(∑ₜ φₜ(yₜ) + ∑ₜ ψ(yₜ, yₜ₊₁)) / Z,

    with Z the sum of the numerator over all label sequences. There are no
    separate start or stop potentials: fold any such bias into the unary
    potentials of the first and last steps.

    The forward recursion

        αₜ₊₁(j) = φₜ₊₁(j) + logsumexpᵢ [αₜ(i) + ψ(i, j)]

    gives log Z = logsumexpⱼ αₜ(j) at t = T. Replacing the log-sum-exp with a max
    and recording the argmax gives Viterbi. Both recursions run in O(T K²) under
    `jax.lax.scan`, so they are `jit`-, `vmap`- and `grad`-friendly. The Bayesian
    variant, with priors on the pairwise potentials, lives downstream.

    Args:
        pairwise: Transition potentials ψ ∈ ℝ^(K×K), indexed
            `[from_label, to_label]`.
        num_labels: Label-alphabet size K.

    Examples:
        >>> import jax.numpy as jnp, jax.random as jr
        >>> from geonnax.uncertainty import LinearChainCRF
        >>> crf = LinearChainCRF.init(num_labels=4, key=jr.PRNGKey(0))
        >>> unary = jr.normal(jr.PRNGKey(1), (6, 4))
        >>> path = crf.viterbi(unary)
        >>> path.shape
        (6,)
        >>> # A log-probability is never positive.
        >>> bool(crf.log_prob(unary, path) <= 0.0)
        True

        A single step has no transitions, so its path is the unary argmax:

        >>> crf.viterbi(unary[:1]).shape
        (1,)

        Composition with `vmap` over a batch of sequences of equal length:

        >>> import jax
        >>> paths = jax.vmap(crf.viterbi)(jr.normal(jr.PRNGKey(2), (5, 6, 4)))
        >>> paths.shape
        (5, 6)
    """

    pairwise: Float[Array, "K K"]
    num_labels: int = eqx.field(static=True)

    @classmethod
    def init(
        cls,
        num_labels: int,
        *,
        key: PRNGKeyArray,
        scale: float = 0.01,
    ) -> LinearChainCRF:
        """Build a CRF with small random transition potentials.

        Args:
            num_labels: Label-alphabet size K; must be > 0.
            key: PRNG key for the pairwise matrix.
            scale: Standard deviation σ of the initial pairwise potentials. The
                default keeps the chain close to independent at init.

        Returns:
            The initialised CRF.

        Raises:
            ValueError: If `num_labels <= 0` or `scale < 0`.

        Examples:
            >>> import jax.random as jr
            >>> from geonnax.uncertainty import LinearChainCRF
            >>> crf = LinearChainCRF.init(num_labels=10, key=jr.PRNGKey(0))
            >>> crf.pairwise.shape
            (10, 10)
        """
        if num_labels <= 0:
            raise ValueError(f"num_labels must be > 0, got {num_labels}.")
        if scale < 0:
            raise ValueError(f"scale must be >= 0, got {scale}.")
        # ψ = σ ε,  ε ~ 𝒩(0, I)
        pairwise = scale * jr.normal(key, (num_labels, num_labels))
        return cls(pairwise=pairwise, num_labels=num_labels)

    def _score(
        self,
        unary: Float[Array, "T K"],
        y: Int[Array, " T"],
    ) -> Float[Array, ""]:
        """Unnormalised score ∑ₜ φₜ(yₜ) + ∑ₜ ψ(yₜ, yₜ₊₁) of a label sequence."""
        # ∑ₜ φₜ(yₜ)
        unary_score = unary[jnp.arange(unary.shape[0]), y].sum()
        # ∑ₜ ψ(yₜ, yₜ₊₁)
        # With T == 1 the slices are empty and sum to zero, the no-edge case.
        pair_score = self.pairwise[y[:-1], y[1:]].sum()
        return unary_score + pair_score

    def log_partition(self, unary: Float[Array, "T K"]) -> Float[Array, ""]:
        """Log-partition function log Z via the forward recursion.

        Args:
            unary: Unary potentials φ ∈ ℝ^(T×K), with T ≥ 1.

        Returns:
            The scalar log Z.

        Examples:
            >>> import jax, jax.numpy as jnp, jax.random as jr
            >>> from geonnax.uncertainty import LinearChainCRF
            >>> crf = LinearChainCRF.init(num_labels=3, key=jr.PRNGKey(0))
            >>> # A single step has no transitions: log Z = logsumexp of the unary.
            >>> unary = jnp.array([[0.0, 1.0, 2.0]])
            >>> bool(jnp.allclose(
            ...     crf.log_partition(unary), jax.nn.logsumexp(unary[0])
            ... ))
            True
        """

        def step(
            alpha: Float[Array, " K"], phi: Float[Array, " K"]
        ) -> tuple[Float[Array, " K"], None]:
            # αₜ₊₁(j) = φₜ₊₁(j) + logsumexpᵢ [αₜ(i) + ψ(i, j)]
            scores = einx.add("i, i j -> i j", alpha, self.pairwise)
            return phi + einx.logsumexp("[i] j -> j", scores), None

        alpha, _ = jax.lax.scan(step, unary[0], unary[1:])
        # log Z = logsumexpⱼ α_T(j)
        return jax.nn.logsumexp(alpha)

    def log_prob(
        self,
        unary: Float[Array, "T K"],
        y: Int[Array, " T"],
    ) -> Float[Array, ""]:
        """Log-likelihood log p(y₁:T | h₁:T) of a label sequence.

        Negate it for the usual training loss.

        Args:
            unary: Unary potentials φ ∈ ℝ^(T×K), with T ≥ 1.
            y: Label sequence y ∈ {0, …, K-1}^T.

        Returns:
            The scalar log-probability, score(y) − log Z.

        Examples:
            >>> import jax.numpy as jnp, jax.random as jr
            >>> from geonnax.uncertainty import LinearChainCRF
            >>> crf = LinearChainCRF.init(num_labels=3, key=jr.PRNGKey(0))
            >>> unary = jr.normal(jr.PRNGKey(1), (4, 3))
            >>> # Log-probabilities over all sequences sum to 1.
            >>> import itertools
            >>> total = sum(
            ...     float(jnp.exp(crf.log_prob(unary, jnp.array(y))))
            ...     for y in itertools.product(range(3), repeat=4)
            ... )
            >>> bool(abs(total - 1.0) < 1e-5)
            True

            Batch of label sequences with `vmap` over `y`:

            >>> import jax
            >>> ys = jnp.array([[0, 1, 2, 0], [2, 2, 2, 2]])
            >>> lp = jax.vmap(crf.log_prob, in_axes=(None, 0))(unary, ys)
            >>> lp.shape
            (2,)
        """
        return self._score(unary, y) - self.log_partition(unary)

    def viterbi(self, unary: Float[Array, "T K"]) -> Int[Array, " T"]:
        """MAP label sequence argmax_y p(y₁:T | h₁:T).

        Args:
            unary: Unary potentials φ ∈ ℝ^(T×K), with T ≥ 1.

        Returns:
            The integer label sequence y ∈ {0, …, K-1}^T.

        Examples:
            >>> import jax.numpy as jnp, jax.random as jr
            >>> from geonnax.uncertainty import LinearChainCRF
            >>> # With zero transitions the MAP path is the per-step argmax.
            >>> crf = LinearChainCRF.init(num_labels=3, key=jr.PRNGKey(0), scale=0.0)
            >>> unary = jnp.array([[0.0, 2.0, 1.0], [3.0, 0.0, 1.0]])
            >>> crf.viterbi(unary).tolist()
            [1, 0]
            >>> # A single step returns its own argmax.
            >>> crf.viterbi(jnp.array([[0.0, 0.0, 5.0]])).tolist()
            [2]
        """

        def step(
            delta: Float[Array, " K"], phi: Float[Array, " K"]
        ) -> tuple[Float[Array, " K"], Int[Array, " K"]]:
            # δₜ₊₁(j) = φₜ₊₁(j) + maxᵢ [δₜ(i) + ψ(i, j)]; keep the argmax.
            scores = einx.add("i, i j -> i j", delta, self.pairwise)
            best = einx.max("[i] j -> j", scores)
            backptr = einx.argmax("[i] j -> j", scores)
            return phi + best, backptr

        delta, backptrs = jax.lax.scan(step, unary[0], unary[1:])
        # y_{T-1} = argmaxⱼ δ_{T-1}(j)
        last = jnp.argmax(delta)

        def backtrace(
            nxt: Int[Array, ""], bp: Int[Array, " K"]
        ) -> tuple[Int[Array, ""], Int[Array, ""]]:
            # yₜ = bpₜ₊₁[yₜ₊₁]
            prev = bp[nxt]
            return prev, prev

        # The reverse scan walks the pointers back from step T-1, so `prevs`
        # holds labels 0 … T-2.
        _, prevs = jax.lax.scan(backtrace, last, backptrs, reverse=True)
        # y = (y₀, …, y_{T-2}, y_{T-1})
        return jnp.concatenate([prevs, einx.id("-> 1", last)])
