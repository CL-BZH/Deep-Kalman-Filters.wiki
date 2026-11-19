# 7. Training and forecasting

## One training step

For a minibatch of sequences $`\mathbf{x}`$ of shape `(seq_len, batch_size, x_dim)`:

1. **Summarise the future.** Run the backward RNN over $`\mathbf{x}_{1:T}`$: $`\mathbf{b}_t`$ summarises $`\mathbf{x}_{t:T}`$.
2. **Sample a latent trajectory** (ancestral sampling, page 6). For $`t = 1, \dots, T`$: combine $`\dot{\mathbf{z}}_{t-1}`$ with $`\mathbf{b}_t`$, compute $`\boldsymbol{\mu}_\phi`$ and $`\log \boldsymbol{\sigma}^2_\phi`$, and draw $`\dot{\mathbf{z}}_t = \boldsymbol{\mu}_\phi + \boldsymbol{\sigma}_\phi \odot \boldsymbol{\epsilon}_t`$.
3. **Evaluate the transition** at the *sampled* previous states: the parameters of $`p_\theta(\mathbf{z}_t \mid \dot{\mathbf{z}}_{t-1})`$.
4. **Decode** each $`\dot{\mathbf{z}}_t`$: the parameters of $`p_\theta(\mathbf{x}_t \mid \dot{\mathbf{z}}_t)`$.
5. **Compute the loss** $`-\hat{\mathcal{L}}`$ (next section).
6. **Backpropagate** through everything, including the sampling, thanks to the reparameterisation trick, and take an optimiser step.

`DKF_Base.forward` in `Models/dkf_models.py` performs steps 1–4; `loss_function` in `Utils/loss_fcts.py` performs step 5.

## From the formula to the code

The estimator of page 6 is still written with $`\log p_\theta`$ and $`\mathrm{KL}`$. To code it, each of them has to be developed until only sums, squares, divisions and logarithms of network outputs are left. This section does that, then matches every symbol with a tensor and every operation with a line of `loss_function`.

### Step 1: develop the two terms completely

The decoder defines a Gaussian with diagonal covariance, so its log-density is a sum over the $`d_x`$ dimensions of $`\mathbf{x}_t`$:

```math
-\log p_\theta(\mathbf{x}_t \mid \dot{\mathbf{z}}_t)
= \frac{1}{2} \sum_{i=1}^{d_x} \left[\frac{(x_{t,i} - \hat{x}_{t,i})^2}{\hat{\sigma}^2_{t,i}} + \log \hat{\sigma}^2_{t,i} + \log 2\pi\right],
```

where $`\hat{\mathbf{x}}_t`$ and $`\hat{\boldsymbol{\sigma}}^2_t`$ are the mean and the variance that the decoder computes from $`\dot{\mathbf{z}}_t`$. The inference network and the transition are diagonal Gaussians too, so the closed-form KL of page 5 gives a sum over the $`d_z`$ dimensions of $`\mathbf{z}_t`$:

```math
\mathrm{KL}_t = \frac{1}{2} \sum_{i=1}^{d_z} \left[\frac{\sigma^2_{q,t,i} + (\mu_{p,t,i} - \mu_{q,t,i})^2}{\sigma^2_{p,t,i}} + \log \sigma^2_{p,t,i} - \log \sigma^2_{q,t,i} - 1\right],
```

where $`(\boldsymbol{\mu}_{q,t}, \boldsymbol{\sigma}^2_{q,t})`$ are the outputs of the inference network at $`(\dot{\mathbf{z}}_{t-1}, \mathbf{x}_{t:T})`$ and $`(\boldsymbol{\mu}_{p,t}, \boldsymbol{\sigma}^2_{p,t})`$ those of the transition at $`\dot{\mathbf{z}}_{t-1}`$. Summing over time:

```math
-\hat{\mathcal{L}} = \underbrace{\frac{1}{2}\sum_{t=1}^{T}\sum_{i=1}^{d_x} \left[\frac{(x_{t,i} - \hat{x}_{t,i})^2}{\hat{\sigma}^2_{t,i}} + \log \hat{\sigma}^2_{t,i}\right]}_{\mathcal{L}_{\text{rec}}}
+ \underbrace{\frac{1}{2}\sum_{t=1}^{T}\sum_{i=1}^{d_z}\left[\frac{\sigma^2_{q,t,i} + (\mu_{p,t,i} - \mu_{q,t,i})^2}{\sigma^2_{p,t,i}} + \log \sigma^2_{p,t,i} - \log \sigma^2_{q,t,i}\right]}_{\mathcal{L}_{\text{reg}}}
+ \text{const},
```

with $`\text{const} = \frac{T d_x}{2}\log 2\pi - \frac{T d_z}{2}`$. Nothing is left to derive: every quantity in this expression is an output of one of the three networks.

### Step 2: match each symbol with a tensor

`forward` returns exactly the seven tensors that the expression needs. All have the shape `(seq_len, batch_size, dim)`: the sum over $`t`$ runs along dimension 0, the minibatch along dimension 1, and the sum over $`i`$ along dimension 2.

| In the formula | Tensor | Computed by |
|---|---|---|
| $`x_{t,i}`$ | `x` | the data |
| $`\hat{x}_{t,i}`$ | `x_hat` | `decoder(sampled_z)` |
| $`\log \hat{\sigma}^2_{t,i}`$ | `x_hat_logvar` | `decoder(sampled_z)` |
| $`\mu_{q,t,i}`$ | `z_mean` | `encoder(combiner(...))`, inside the loop over $`t`$ |
| $`\log \sigma^2_{q,t,i}`$ | `z_logvar` | `encoder(combiner(...))`, inside the loop over $`t`$ |
| $`\mu_{p,t,i}`$ | `z_transition_mean` | `p_z(z_t_minus_1)` |
| $`\log \sigma^2_{p,t,i}`$ | `z_transition_logvar` | `p_z(z_t_minus_1)` |

Two things make the translation direct:

* **The networks output log-variances, not variances.** A log-variance can be any real number, so the network needs no constraint, and the variance $`\exp(\cdot)`$ is always positive. Every $`\log \sigma^2`$ of the formula is then a tensor as it is, and every $`\sigma^2`$ is that tensor followed by `.exp()`.
* **"Evaluated at the sampled previous state" is a shift by one time step.** The loop of `forward` samples $`\dot{\mathbf{z}}_1, \dots, \dot{\mathbf{z}}_T`$ one after the other, because each step of the inference network needs the previous sample. The transition does not need a loop: it is applied once to the same trajectory shifted by one step, $`(\mathbf{z}_0, \dot{\mathbf{z}}_1, \dots, \dot{\mathbf{z}}_{T-1})`$.

```python
for t in range(0, seq_len):
    combined = self.combiner(sampled_z_t, [q_b_rnn_out[t,:,:]])  # (z_{t-1} sampled, b_t)
    mu, logvar = self.encoder(combined)                          # mu_q, log sigma_q^2
    self.z_mean[t,:,:] = mu
    self.z_logvar[t,:,:] = logvar
    sampled_z_t = self.sampler(mu, logvar)                       # z_t = mu_q + sigma_q * eps
    self.sampled_z[t,:,:] = sampled_z_t

z_t_minus_1 = torch.cat([z_0, self.sampled_z[:-1, :,:]], 0)     # (z_0, z_1, ..., z_{T-1})
self.z_transition_mean, self.z_transition_logvar = self.p_z(z_t_minus_1)  # mu_p, log sigma_p^2
self.x_hat, self.x_hat_logvar = self.decoder(self.sampled_z)    # x_hat, log sigma_hat^2
```

(Excerpt of `DKF_Base.forward`, with its comments replaced by the ones on the right.) Nothing is ever sampled from the transition during training: thanks to the closed-form KL, its mean and variance are enough.

### Step 3: read the code against the formula

The reconstruction term, in `loss_function` (`Utils/loss_fcts.py`), comments added:

```python
var = x_hat_logvar.exp()                 # sigma_hat^2
loss = torch.div((x - x_hat)**2, var)    # (x - x_hat)^2 / sigma_hat^2
loss += x_hat_logvar                     # + log sigma_hat^2
loss = loss.sum(dim=2)                   # sum over i = 1..d_x
loss = loss.sum(dim=0)                   # sum over t = 1..T
loss = loss.mean()                       # average over the minibatch
return loss / seq_len                    # divide by T
```

The regularisation term:

```python
kl_loss = (z_transition_logvar - z_logvar +                 # log sigma_p^2 - log sigma_q^2 +
           torch.div((z_logvar.exp() +                      #   ( sigma_q^2 +
                     (z_transition_mean - z_mean).pow(2)),  #     (mu_p - mu_q)^2 )
                     z_transition_logvar.exp()))            #   / sigma_p^2

kl_loss = kl_loss.sum(dim=2)             # sum over i = 1..d_z
kl_loss = kl_loss.sum(dim=0)             # sum over t = 1..T
kl_loss = kl_loss.mean()                 # average over the minibatch
kl_loss = kl_loss / seq_len              # divide by T

total_loss = reconstruction_loss + beta * kl_loss
```

Each bracket of Step 1 is one expression, each $`\sum`$ is one `.sum(dim=...)`.

### Step 4: what the code leaves out

The code therefore computes $`\frac{2}{T}\big(\mathcal{L}_{\text{rec}} + \beta\,\mathcal{L}_{\text{reg}}\big)`$, averaged over the minibatch. Compared with $`-\hat{\mathcal{L}}`$, it omits the factor $`\frac{1}{2}`$ and the constant, and divides by $`T`$. None of these changes the minimiser.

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
