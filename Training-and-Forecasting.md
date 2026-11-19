# 7. Training and forecasting

## One training step

For a minibatch of sequences $`\mathbf{x}`$ of shape `(seq_len, batch_size, x_dim)`:

1. **Summarise the future.** Run the backward RNN over $`\mathbf{x}_{1:T}`$: $`\mathbf{b}_t`$ summarises $`\mathbf{x}_{t:T}`$.
2. **Sample a latent trajectory** (ancestral sampling, page 6). For $`t = 1, \dots, T`$: combine $`\dot{\mathbf{z}}_{t-1}`$ with $`\mathbf{b}_t`$, compute $`\boldsymbol{\mu}_\phi`$ and $`\log \boldsymbol{\sigma}^2_\phi`$, and draw $`\dot{\mathbf{z}}_t = \boldsymbol{\mu}_\phi + \boldsymbol{\sigma}_\phi \odot \boldsymbol{\epsilon}_t`$.
3. **Evaluate the transition** at the *sampled* previous states: the parameters of $`p_\theta(\mathbf{z}_t \mid \dot{\mathbf{z}}_{t-1})`$.
4. **Decode** each $`\dot{\mathbf{z}}_t`$: the parameters of $`p_\theta(\mathbf{x}_t \mid \dot{\mathbf{z}}_t)`$.
5. **Compute the loss** $`-\hat{\mathcal{L}}`$.
6. **Backpropagate** through everything, including the sampling, thanks to the reparameterisation trick, and take an optimiser step.

`DKF_Base.forward` in `Models/dkf_models.py` performs steps 1–4; `loss_function` in `Utils/loss_fcts.py` performs step 5.

## The loss as implemented

Using $`-2\log \mathcal{N}(x; \mu, \sigma^2) = \frac{(x-\mu)^2}{\sigma^2} + \log \sigma^2 + \log 2\pi`$ and the closed-form KL of page 5, the code computes, per sequence,

```math
\frac{1}{T}\left(\sum_{t,i} \left[\frac{(x_{t,i} - \hat{x}_{t,i})^2}{\hat{\sigma}^2_{t,i}} + \log \hat{\sigma}^2_{t,i}\right]
+ \beta \sum_{t,i}\left[\frac{\sigma^2_{q,i} + (\mu_{p,i} - \mu_{q,i})^2}{\sigma^2_{p,i}} + \log \sigma^2_{p,i} - \log \sigma^2_{q,i}\right]\right),
```

averaged over the minibatch. Compared with $`-\hat{\mathcal{L}}`$, it omits the factor $`\frac{1}{2}`$, the constant $`\log 2\pi`$ per observed dimension and the constant $`-1`$ per latent dimension, and divides by $`T`$. None of these changes the minimiser.

* With $`\beta = 1`$, the loss **is** the single-trajectory, closed-form-KL ELBO estimator of page 6, up to a positive factor and a constant.
* With $`\beta \neq 1`$ it is a weighted ($`\beta`$-VAE-style) objective.
* With `loss_type='mse'` the decoder variance is dropped, so the reconstruction term is no longer a log-likelihood and the objective is no longer an ELBO.

In the experiments, $`\beta`$ is raised linearly to 1 over the first 20 epochs and kept at 1 for the remaining 100 (`beta` and `beta_warmup_epochs` in `Config/training_conf.yaml`), so most of the training minimises $`-\hat{\mathcal{L}}`$ itself. This **warm-up** is a common practice for VAEs. With $`\beta = 1`$ from the first epoch, the loss often stayed on a plateau for tens of epochs, and in some runs for the whole training.

## Forecasting

`predict` reconstructs the observed part of a sequence and then extends it:

1. Sample a latent trajectory $`\dot{\mathbf{z}}_{1:T}`$ from the inference network, as in training.
2. Starting from $`\dot{\mathbf{z}}_T`$, apply the transition repeatedly: sample $`\mathbf{z}_{T+1} \sim p_\theta(\cdot \mid \dot{\mathbf{z}}_T)`$, then $`\mathbf{z}_{T+2}`$, and so on, decoding each into a forecast.

> **In words.** At the last step, the inference network has no future observations to look at, so $`\dot{\mathbf{z}}_T`$ is a sample from (an approximation of) the **filtering** distribution $`p(\mathbf{z}_T \mid \mathbf{x}_{1:T})`$: everything observed, nothing more. Pushing samples of it through the learned dynamics is the non-linear analogue of the Kalman prediction step.

Two consequences are worth keeping in mind when reading results:

* **A forecast is one sampled path**, not the mean of the predictive distribution. Its error includes sampling noise. Averaging many paths, or reporting a probabilistic score, gives a fairer picture.
* **Forecasting tests the transition model; reconstruction does not.** A flexible inference network can reconstruct the observed part of a sequence well even if the transition model is poor. Compare the reconstruction error, measured against the clean signal, with the noise level: below it, the model denoises; at it, the model may simply be copying its input. Either way, it says little about the learned dynamics.

## Check your understanding

<details>
<summary>1. Why are the transition parameters evaluated at the sampled z<sub>t−1</sub> rather than at the mean of q?</summary>

Because the regularisation term is an expectation over $`q_\phi(\mathbf{z}_{t-1} \mid \mathbf{x}_{1:T})`$ of a KL that depends non-linearly on $`\mathbf{z}_{t-1}`$. Evaluating it at a sample gives an unbiased estimate; evaluating it at the mean would give the KL at the mean, which is a different (biased) quantity.
</details>

<details>
<summary>2. The training loss decreases, the reconstruction is excellent, but forecasts are poor. What is the likely explanation?</summary>

The inference network does the work: it passes each observation through the latent state, and the decoder reproduces it, while the transition model has not learned the dynamics. The vanilla DKF on sine waves shows a mild form of this: it reconstructs well, but its forecasts drift out of phase with the signal. The autoregressive variants (next page) were designed to address it.
</details>

---
Previous: [Estimating the ELBO](Estimating-the-ELBO) · Next: [Autoregressive extensions](Autoregressive-Extensions)
