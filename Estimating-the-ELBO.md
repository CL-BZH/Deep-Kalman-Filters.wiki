# 6. Estimating the ELBO: hierarchical, not nested

This is the point the 2015 paper leaves unexplained, and the one that is most often misunderstood.

## The difficulty

Both sums of the sequential ELBO (page 5) are expectations under **marginals** of the inference network, $`q_\phi(\mathbf{z}_t \mid \mathbf{x}_{1:T})`$ and $`q_\phi(\mathbf{z}_{t-1} \mid \mathbf{x}_{1:T})`$. With neural networks, these marginals are integrals over all earlier states:

```math
q_\phi(\mathbf{z}_t \mid \mathbf{x}_{1:T}) = \int q_\phi(\mathbf{z}_t \mid \mathbf{z}_{t-1}, \mathbf{x}_{t:T})\, q_\phi(\mathbf{z}_{t-1} \mid \mathbf{x}_{1:T})\, d\mathbf{z}_{t-1},
```

and they have no closed form. They can even be multimodal although every conditional factor is Gaussian. How can we take expectations under them?

## Ancestral sampling

We never need their *densities*, only *samples*. Draw one trajectory, one step at a time:

```math
\dot{\mathbf{z}}_1 \sim q_\phi(\mathbf{z}_1 \mid \mathbf{z}_0, \mathbf{x}_{1:T}),\quad
\dot{\mathbf{z}}_2 \sim q_\phi(\mathbf{z}_2 \mid \dot{\mathbf{z}}_1, \mathbf{x}_{2:T}),\quad \dots,\quad
\dot{\mathbf{z}}_T \sim q_\phi(\mathbf{z}_T \mid \dot{\mathbf{z}}_{T-1}, \mathbf{x}_T).
```

Because $`q_\phi`$ is the product of these conditionals, the trajectory $`\dot{\mathbf{z}}_{1:T}`$ is an exact sample from the joint. Therefore **each $`\dot{\mathbf{z}}_t`$ is an exact sample from its marginal**, and each pair $`(\dot{\mathbf{z}}_{t-1}, \dot{\mathbf{z}}_t)`$ from the pair marginal. One trajectory feeds every term of the ELBO.

## The estimator, and why it is unbiased

Evaluate the ELBO along the sampled trajectory:

```math
\hat{\mathcal{L}} = \sum_{t=1}^{T} \log p_\theta(\mathbf{x}_t \mid \dot{\mathbf{z}}_t)
\;-\; \sum_{t=1}^{T} \mathrm{KL}\big(q_\phi(\mathbf{z}_t \mid \dot{\mathbf{z}}_{t-1}, \mathbf{x}_{t:T}) \,\|\, p_\theta(\mathbf{z}_t \mid \dot{\mathbf{z}}_{t-1})\big).
```

**Claim:** $`\mathbb{E}[\hat{\mathcal{L}}] = \mathcal{L}`$.

**Proof.** By linearity, take the terms one by one. Since $`\dot{\mathbf{z}}_t`$ is distributed according to $`q_\phi(\mathbf{z}_t \mid \mathbf{x}_{1:T})`$, the expectation of $`\log p_\theta(\mathbf{x}_t \mid \dot{\mathbf{z}}_t)`$ is exactly the $`t`$-th reconstruction term. Since $`\dot{\mathbf{z}}_{t-1}`$ is distributed according to $`q_\phi(\mathbf{z}_{t-1} \mid \mathbf{x}_{1:T})`$, the expectation of the KL evaluated at $`\dot{\mathbf{z}}_{t-1}`$ is exactly the $`t`$-th regularisation term. ∎

> **In words.** Each term of the ELBO is an *average* over latent states, and nothing non-linear is applied to those averages afterwards. Plugging in one sample per average gives an estimate that is right on average: some trajectories overshoot, others undershoot, and the errors cancel in expectation. That is why training with **one trajectory per sequence** is legitimate; averaging over the sequences of a minibatch reduces the noise.

## Hierarchical versus nested Monte Carlo

The ELBO can be written as iterated conditional expectations,

```math
\mathbb{E}_{q(\mathbf{z}_1)}\Big[\mathbb{E}_{q(\mathbf{z}_2 \mid \mathbf{z}_1)}\big[\cdots \mathbb{E}_{q(\mathbf{z}_T \mid \mathbf{z}_{T-1})}[\,\cdot\,]\cdots\big]\Big],
```

which *looks* nested. Two very different situations share this look:

| | Hierarchical Monte Carlo | Nested Monte Carlo |
|---|---|---|
| Target | $`\mathbb{E}_y\big[\mathbb{E}_{z \mid y}[\phi(y,z)]\big]`$ | $`\mathbb{E}_y\big[f\big(\mathbb{E}_{z \mid y}[\phi(y,z)]\big)\big]`$, $`f`$ non-linear |
| Inner expectation enters... | linearly | through a non-linear $`f`$ (e.g. $`\log`$) |
| One inner sample per outer sample | unbiased | estimates the wrong quantity |
| Bias with $`M`$ inner samples | none | of order $`1/M`$, negative for concave $`f`$ |
| Example in the DKF | **the ELBO** | $`\log p_\theta(\mathbf{x}_{1:T})`$, IWAE bounds |

**The DKF ELBO is hierarchical.** The tower property collapses the iterated expectations into one expectation over the joint, and ancestral sampling estimates it without bias.

Nesting does appear nearby. The log-likelihood

```math
\log p_\theta(\mathbf{x}_{1:T}) = \log \mathbb{E}_{q_\phi(\mathbf{z}_{1:T} \mid \mathbf{x}_{1:T})}\left[\frac{p_\theta(\mathbf{x}_{1:T}, \mathbf{z}_{1:T})}{q_\phi(\mathbf{z}_{1:T} \mid \mathbf{x}_{1:T})}\right]
```

has a log *outside* an expectation. Estimating it with $`K`$ trajectories gives the importance-weighted (IWAE) bound, which is biased for every finite $`K`$ and equals the ELBO for $`K = 1`$.

## Why compute the KL in closed form?

The regularisation term could also be estimated by sampling, using the log-ratio $`\log q_\phi(\dot{\mathbf{z}}_t \mid \cdot) - \log p_\theta(\dot{\mathbf{z}}_t \mid \cdot)`$ in place of each KL. That is unbiased too. Using the closed form integrates $`\mathbf{z}_t`$ out exactly given $`\dot{\mathbf{z}}_{t-1}`$: this is **Rao–Blackwellisation**. By the law of total variance, it lowers the variance of **each KL term**.

Two subtleties, both demonstrated numerically in [`elbo_expectations.ipynb`](https://github.com/CL-BZH/Deep-Kalman-Filters/blob/main/Notebooks/elbo_expectations.ipynb):

* Lower variance for each term does not guarantee lower variance for the **sum**: the sampled log-ratios are correlated with the reconstruction terms and partly cancel them. Near the optimum, the fully sampled ELBO value can even be *less* noisy.
* For the **gradients** used in training, the closed-form KL gave lower variance for every encoder tried, by a moderate margin. This is the direction the paper reports.

What the factorisation of page 5 really buys is that a closed form exists at all: a KL between two distributions over whole trajectories has none when the dynamics are neural networks.

## Check your understanding

<details>
<summary>1. A colleague proposes to sample 10 values of z<sub>t</sub> for each sampled z<sub>t−1</sub> "to estimate the inner expectation properly". Is that needed?</summary>

No. Because the inner expectation enters linearly, one sample is already unbiased. More inner samples only reduce variance, and the closed-form KL already removes the inner sampling entirely for the regularisation term.
</details>

<details>
<summary>2. Why can a model with a small training loss still have a poor log-likelihood estimate from importance sampling with K = 100?</summary>

Because $`\log p(\mathbf{x})`$ is a nested target: its estimate with $`K`$ samples is biased downwards, and the bias is small only when $`K`$ is much larger than the relative variance of the importance weights. For long sequences that variance grows quickly with the mismatch between $`q_\phi`$ and the posterior.
</details>

---
Previous: [The sequential ELBO](The-Sequential-ELBO) · Next: [Training and forecasting](Training-and-Forecasting)
