# 1. From Kalman to Deep Kalman

## State-space models

A **state-space model** describes a system whose true state $`\mathbf{z}_t`$ we never see directly. It has two ingredients:

* a **transition model** $`p(\mathbf{z}_t \mid \mathbf{z}_{t-1})`$: how the state evolves from one step to the next;
* an **emission model** $`p(\mathbf{x}_t \mid \mathbf{z}_t)`$: how each observation is produced from the current state.

Together with a distribution for the first state, they define the joint distribution of a whole sequence:

```math
p(\mathbf{x}_{1:T}, \mathbf{z}_{1:T}) = \prod_{t=1}^{T} p(\mathbf{x}_t \mid \mathbf{z}_t)\, p(\mathbf{z}_t \mid \mathbf{z}_{t-1}),
```

where, for $`t = 1`$, $`p(\mathbf{z}_1 \mid \mathbf{z}_0)`$ is the distribution of the initial state. This one formula is the backbone of everything that follows, for the Kalman filter and for the DKF alike.

## The linear-Gaussian case: the Kalman filter

The Kalman filter assumes

```math
\mathbf{z}_t = \mathbf{G}\mathbf{z}_{t-1} + \mathbf{B}\mathbf{u}_t + \boldsymbol{\varepsilon}_t,\qquad
\mathbf{x}_t = \mathbf{F}\mathbf{z}_t + \boldsymbol{\eta}_t,
```

with Gaussian noises $`\boldsymbol{\varepsilon}_t \sim \mathcal{N}(\mathbf{0}, \boldsymbol{\Sigma})`$ and $`\boldsymbol{\eta}_t \sim \mathcal{N}(\mathbf{0}, \boldsymbol{\Gamma})`$, and known inputs $`\mathbf{u}_t`$.

Linear maps of Gaussians are Gaussian, so **every distribution we could ask for is Gaussian and has a closed form**:

| Question | Distribution | Computed by |
|---|---|---|
| Where is the state now, given what I have seen? | $`p(\mathbf{z}_t \mid \mathbf{x}_{1:t})`$ (filtering) | The Kalman filter |
| Where was the state at time $`t`$, given the whole sequence? | $`p(\mathbf{z}_t \mid \mathbf{x}_{1:T})`$ (smoothing) | The Rauch–Tung–Striebel smoother |
| How likely is the observed sequence? | $`p(\mathbf{x}_{1:T})`$ | The innovations of the Kalman filter |

The filter alternates a **prediction step**, which pushes the current belief through the dynamics, and an **update step**, which corrects the prediction with the new measurement, weighted by the Kalman gain.

> **In words.** In the linear-Gaussian world, "inference" means updating a mean vector and a covariance matrix with a few matrix products. Nothing is approximated.

## What breaks when the model becomes non-linear

Real systems are rarely linear. The Deep Kalman Filter replaces the matrices by neural networks:

```math
p_\theta(\mathbf{z}_t \mid \mathbf{z}_{t-1}) = \mathcal{N}\big(\boldsymbol{\mu}_{\theta}(\mathbf{z}_{t-1}),\ \mathrm{diag}\,\boldsymbol{\sigma}^2_{\theta}(\mathbf{z}_{t-1})\big),\qquad
p_\theta(\mathbf{x}_t \mid \mathbf{z}_t) = \mathcal{N}\big(\boldsymbol{\mu}_{\theta}(\mathbf{z}_{t}),\ \mathrm{diag}\,\boldsymbol{\sigma}^2_{\theta}(\mathbf{z}_{t})\big).
```

Each *conditional* distribution is still Gaussian. But a Gaussian pushed through a neural network is no longer Gaussian, so the filtering and smoothing distributions lose their closed form, and so does $`p_\theta(\mathbf{x}_{1:T})`$. Two problems follow:

1. **Inference.** We cannot compute the posterior over the hidden states.
2. **Learning.** We cannot compute the log-likelihood, so we cannot maximise it directly to train $`\theta`$.

The DKF solves both with the tool that solved the same problems for single data points: **variational inference**, as used in the variational auto-encoder. That is the subject of the next page.

## Check your understanding

<details>
<summary>1. In the DKF, each transition is Gaussian. Why is the distribution of z<sub>3</sub> (given nothing) not Gaussian?</summary>

$`\mathbf{z}_3`$ is obtained by sampling $`\mathbf{z}_2`$, passing it through the network $`\boldsymbol{\mu}_\theta`$, and adding Gaussian noise. Its distribution is a *mixture* of Gaussians whose means $`\boldsymbol{\mu}_\theta(\mathbf{z}_2)`$ follow the (already non-Gaussian) distribution of $`\mathbf{z}_2`$ mapped through a non-linear function. Conditionally Gaussian is not the same as Gaussian.
</details>

<details>
<summary>2. Which of filtering and smoothing uses future observations?</summary>

Smoothing: $`p(\mathbf{z}_t \mid \mathbf{x}_{1:T})`$ conditions on all observations, including those after $`t`$. The DKF's inference network approximates the smoothing posterior, as page 4 explains.
</details>

---
Next: [Variational inference and the ELBO](Variational-Inference-and-the-ELBO)
