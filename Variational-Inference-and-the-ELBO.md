# 2. Variational inference and the ELBO

This page treats a single data point $`\mathbf{x}`$ with a single latent variable $`\mathbf{z}`$, as in a variational auto-encoder (VAE). The next pages apply the same ideas to whole sequences.

## The problem

A latent-variable model $`p_\theta(\mathbf{x}, \mathbf{z}) = p_\theta(\mathbf{x} \mid \mathbf{z})\,p(\mathbf{z})`$ defines the likelihood

```math
p_\theta(\mathbf{x}) = \int p_\theta(\mathbf{x} \mid \mathbf{z})\,p(\mathbf{z})\,d\mathbf{z}.
```

When $`p_\theta(\mathbf{x} \mid \mathbf{z})`$ is a neural network, this integral has no closed form. Neither does the posterior $`p_\theta(\mathbf{z} \mid \mathbf{x}) = p_\theta(\mathbf{x}, \mathbf{z}) / p_\theta(\mathbf{x})`$.

## The trick: a lower bound

Pick any distribution $`q(\mathbf{z} \mid \mathbf{x})`$ and multiply and divide by it inside the integral:

```math
\log p_\theta(\mathbf{x})
= \log \mathbb{E}_{q(\mathbf{z} \mid \mathbf{x})}\!\left[\frac{p_\theta(\mathbf{x}, \mathbf{z})}{q(\mathbf{z} \mid \mathbf{x})}\right]
\;\geq\; \mathbb{E}_{q(\mathbf{z} \mid \mathbf{x})}\!\left[\log \frac{p_\theta(\mathbf{x}, \mathbf{z})}{q(\mathbf{z} \mid \mathbf{x})}\right]
=: \mathcal{L}(\theta, q; \mathbf{x}).
```

The inequality is **Jensen's inequality**: the logarithm is concave, so the log of an average is at least the average of the logs. The right-hand side is the **Evidence Lower Bound** (ELBO).

## How far below? Exactly the KL to the posterior

Write $`p_\theta(\mathbf{x}, \mathbf{z}) = p_\theta(\mathbf{x})\,p_\theta(\mathbf{z} \mid \mathbf{x})`$ inside the ELBO:

```math
\mathcal{L}(\theta, q; \mathbf{x})
= \log p_\theta(\mathbf{x}) - \mathrm{KL}\big(q(\mathbf{z} \mid \mathbf{x}) \,\|\, p_\theta(\mathbf{z} \mid \mathbf{x})\big).
```

> **In words.** The ELBO is the log-likelihood minus a penalty for how badly $`q`$ approximates the true posterior. Maximising the ELBO with respect to $`q`$ improves the approximation of the posterior; maximising it with respect to $`\theta`$ improves the model. One objective does both jobs, and neither requires computing $`p_\theta(\mathbf{x})`$.

## The usual form: reconstruction minus regularisation

Writing instead $`p_\theta(\mathbf{x}, \mathbf{z}) = p_\theta(\mathbf{x} \mid \mathbf{z})\,p(\mathbf{z})`$:

```math
\mathcal{L} = \underbrace{\mathbb{E}_{q(\mathbf{z} \mid \mathbf{x})}\big[\log p_\theta(\mathbf{x} \mid \mathbf{z})\big]}_{\text{reconstruction}}
\;-\; \underbrace{\mathrm{KL}\big(q(\mathbf{z} \mid \mathbf{x}) \,\|\, p(\mathbf{z})\big)}_{\text{regularisation}}.
```

The first term asks that codes drawn from $`q`$ explain the data. The second keeps $`q`$ close to the prior. With Gaussian $`q`$ and prior, the KL has a closed form.

## Amortisation

A VAE does not fit a separate $`q`$ for each data point. It uses one network, the **encoder** $`q_\phi(\mathbf{z} \mid \mathbf{x})`$, that outputs the mean and variance of $`q`$ for any input. This is called *amortised* inference: the cost of inference is paid once, during training.

## The reparameterisation trick

The reconstruction term is an expectation under $`q_\phi`$, estimated by sampling. To differentiate the sample with respect to $`\phi`$, write it as a deterministic function of $`\phi`$ and of parameter-free noise:

```math
\mathbf{z} = \boldsymbol{\mu}_\phi(\mathbf{x}) + \boldsymbol{\sigma}_\phi(\mathbf{x}) \odot \boldsymbol{\epsilon},\qquad \boldsymbol{\epsilon} \sim \mathcal{N}(\mathbf{0}, \mathbf{I}).
```

Here $`\boldsymbol{\sigma}_\phi`$ is the vector of **standard deviations**, not variances: only then does $`\mathbf{z}`$ have variance $`\boldsymbol{\sigma}_\phi^2`$. Networks usually output $`\log \boldsymbol{\sigma}^2`$, and the code computes $`\boldsymbol{\sigma} = \exp(\frac{1}{2} \log \boldsymbol{\sigma}^2)`$.

## Check your understanding

<details>
<summary>1. When is the ELBO equal to the log-likelihood?</summary>

When $`q(\mathbf{z} \mid \mathbf{x}) = p_\theta(\mathbf{z} \mid \mathbf{x})`$, because then the KL term is zero. Equivalently, when the ratio $`p_\theta(\mathbf{x}, \mathbf{z}) / q(\mathbf{z} \mid \mathbf{x})`$ does not depend on $`\mathbf{z}`$, so that Jensen's inequality is an equality.
</details>

<details>
<summary>2. Why is a single sample of z enough to get an unbiased estimate of the reconstruction term, but not of log p(x)?</summary>

The reconstruction term is an expectation of $`\log p_\theta(\mathbf{x} \mid \mathbf{z})`$: averaging samples of it is unbiased. $`\log p_\theta(\mathbf{x})`$ is the *log of* an expectation: plugging in a sample-average and then taking the log is biased downwards (Jensen again). Page 6 develops this distinction, which is central to the DKF.
</details>

---
Previous: [From Kalman to Deep Kalman](From-Kalman-to-Deep-Kalman) · Next: [The DKF model and d-separation](The-DKF-Model-and-D-Separation)
