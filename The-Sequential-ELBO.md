# 5. The sequential ELBO

## Starting point

The ELBO for a whole sequence has the same definition as for one data point (page 2):

```math
\mathcal{L}(\theta, \phi; \mathbf{x}_{1:T}) = \mathbb{E}_{q_\phi(\mathbf{z}_{1:T} \mid \mathbf{x}_{1:T})}\left[\log \frac{p_\theta(\mathbf{x}_{1:T}, \mathbf{z}_{1:T})}{q_\phi(\mathbf{z}_{1:T} \mid \mathbf{x}_{1:T})}\right] \;\leq\; \log p_\theta(\mathbf{x}_{1:T}).
```

As written, it involves a distribution over **whole trajectories**. The goal of this page is to turn it into a sum of simple per-time-step terms.

## Step 1: substitute the two factorisations

Both the model and the inference network are products over time (pages 3 and 4), so the logarithm of their ratio is a sum:

```math
\log \frac{p_\theta(\mathbf{x}_{1:T}, \mathbf{z}_{1:T})}{q_\phi(\mathbf{z}_{1:T} \mid \mathbf{x}_{1:T})}
= \sum_{t=1}^{T} \log p_\theta(\mathbf{x}_t \mid \mathbf{z}_t)
\;-\; \sum_{t=1}^{T} \underbrace{\log \frac{q_\phi(\mathbf{z}_t \mid \mathbf{z}_{t-1}, \mathbf{x}_{t:T})}{p_\theta(\mathbf{z}_t \mid \mathbf{z}_{t-1})}}_{r_t(\mathbf{z}_{t-1},\, \mathbf{z}_t)}.
```

By linearity, the ELBO is the sum of the expectations of these terms under $`q_\phi(\mathbf{z}_{1:T} \mid \mathbf{x}_{1:T})`$.

## Step 2: integrate out what each term does not depend on

The $`t`$-th reconstruction term depends on $`\mathbf{z}_t`$ only; the $`t`$-th log-ratio on $`(\mathbf{z}_{t-1}, \mathbf{z}_t)`$ only. Two facts let us drop all the other states:

* **Future states integrate to one.** $`\mathbf{z}_T`$ appears only in the last factor of $`q_\phi`$, which is a density in $`\mathbf{z}_T`$, so integrating over $`\mathbf{z}_T`$ gives 1. Repeat for $`\mathbf{z}_{T-1}, \dots`$ down to $`\mathbf{z}_{t+1}`$.
* **Past states combine into a marginal.** What is left, integrated over $`\mathbf{z}_{1:t-2}`$, is by definition the marginal $`q_\phi(\mathbf{z}_{t-1} \mid \mathbf{x}_{1:T})`$.

So

```math
\mathbb{E}_{q_\phi(\mathbf{z}_{1:T})}\big[r_t\big]
= \mathbb{E}_{q_\phi(\mathbf{z}_{t-1} \mid \mathbf{x}_{1:T})}\Big[\underbrace{\mathbb{E}_{q_\phi(\mathbf{z}_t \mid \mathbf{z}_{t-1}, \mathbf{x}_{t:T})}\big[r_t\big]}_{=\ \mathrm{KL}\left(q_\phi(\mathbf{z}_t \mid \mathbf{z}_{t-1}, \mathbf{x}_{t:T}) \,\|\, p_\theta(\mathbf{z}_t \mid \mathbf{z}_{t-1})\right)}\Big].
```

The inner expectation of a log-ratio under the numerator's distribution is, by definition, a KL divergence.

## The result

```math
\boxed{\;
\mathcal{L} = \sum_{t=1}^{T} \mathbb{E}_{q_\phi(\mathbf{z}_t \mid \mathbf{x}_{1:T})}\big[\log p_\theta(\mathbf{x}_t \mid \mathbf{z}_t)\big]
\;-\; \sum_{t=1}^{T} \mathbb{E}_{q_\phi(\mathbf{z}_{t-1} \mid \mathbf{x}_{1:T})}\Big[\mathrm{KL}\big(q_\phi(\mathbf{z}_t \mid \mathbf{z}_{t-1}, \mathbf{x}_{t:T}) \,\|\, p_\theta(\mathbf{z}_t \mid \mathbf{z}_{t-1})\big)\Big]
\;}
```

For $`t = 1`$, $`\mathbf{z}_0`$ is a fixed or learned constant, so the outer expectation is trivial and the term is the KL to the prior on $`\mathbf{z}_1`$.

The second sum is the **chain rule of the KL divergence**: for two Markov chains, the KL between the trajectory distributions equals the sum over time of the expected KL between their transitions.

> **In words.** A divergence between two distributions over whole trajectories breaks into one divergence per time step, each comparing "where the inference network puts $`\mathbf{z}_t`$" with "where the dynamics would put it", both *given* the same previous state. Because both are diagonal Gaussians given $`\mathbf{z}_{t-1}`$, each KL has a closed form, however complicated the networks that produce their parameters. The price is the outer expectation over $`\mathbf{z}_{t-1}`$, under a marginal that has no closed form. The next page shows that this price is easy to pay.

## The closed-form KL

For diagonal Gaussians $`q = \mathcal{N}(\boldsymbol{\mu}_q, \mathrm{diag}\,\boldsymbol{\sigma}_q^2)`$ and $`p = \mathcal{N}(\boldsymbol{\mu}_p, \mathrm{diag}\,\boldsymbol{\sigma}_p^2)`$ in dimension $`d`$:

```math
\mathrm{KL}(q \,\|\, p) = \frac{1}{2} \sum_{i=1}^{d} \left[\frac{\sigma_{q,i}^2 + (\mu_{q,i} - \mu_{p,i})^2}{\sigma_{p,i}^2} - 1 + \log \frac{\sigma_{p,i}^2}{\sigma_{q,i}^2}\right].
```

## Check your understanding

<details>
<summary>1. Where exactly does the proof use that the inference network is Markov?</summary>

When it identifies the inner integral over $`\mathbf{z}_t`$: the factor of $`q_\phi`$ for $`\mathbf{z}_t`$ given all earlier states is $`q_\phi(\mathbf{z}_t \mid \mathbf{z}_{t-1}, \mathbf{x}_{t:T})`$, by construction of the network. If $`q_\phi`$ depended on $`\mathbf{z}_{t-2}`$ too, the inner expectation would be a KL conditioned on two previous states.
</details>

<details>
<summary>2. Is the factorised ELBO an approximation of the original one?</summary>

No. It is the same quantity, rewritten exactly. Only the *estimation* of the expectations (next page) involves sampling.
</details>

---
Previous: [The posterior and the inference network](The-Posterior-and-the-Inference-Network) · Next: [Estimating the ELBO](Estimating-the-ELBO)
