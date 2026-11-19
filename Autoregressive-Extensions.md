# 8. Autoregressive extensions

## Motivation

The vanilla DKF forecasts only through its transition $`p_\theta(\mathbf{z}_t \mid \mathbf{z}_{t-1})`$. Nothing forces that model to carry the information needed for long-range prediction, and on simple sine waves its forecasts drift out of phase with the signal. The **AR DKF** gives the dynamics direct access to the history of observations:

```math
p_\theta(\mathbf{z}_t \mid \mathbf{z}_{t-1}, \mathbf{x}_{0:t-1}),
```

where $`\mathbf{x}_0`$ is a fixed or learned initial value. A forward RNN (`pz_f_rnn`) run over $`(\mathbf{x}_0, \dots, \mathbf{x}_{T-1})`$ produces $`\mathbf{h}_{t-1}`$, a summary of $`\mathbf{x}_{0:t-1}`$, and an MLP maps $`(\mathbf{z}_{t-1}, \mathbf{h}_{t-1})`$ to the transition's mean and log-variance. When forecasting, each new forecast is appended to the history, so the model conditions on its own predictions: it is a genuinely autoregressive forecaster.

## The new generative model

In graph terms, the AR DKF **adds edges** from every past observation to every later state:

```
  z1 -----> z2 -----> z3
  | \       | \       |
  |  `----->|  `----->|        (and x1 -> z3, x1 -> z4, ...)
  v         v         v
  x1        x2        x3
```

The joint distribution becomes

```math
p_\theta(\mathbf{x}_{1:T}, \mathbf{z}_{1:T}) = \prod_{t=1}^{T} p_\theta(\mathbf{x}_t \mid \mathbf{z}_t)\, p_\theta(\mathbf{z}_t \mid \mathbf{z}_{t-1}, \mathbf{x}_{0:t-1}).
```

It is still a valid causal model. The sequential ELBO (page 5) keeps its form, with the new transition inside the KL terms, and is estimated in the same way (page 6).

## What the new edges do to the posterior

Changing the model changes its posterior. Redo the d-separation argument of page 4 on the new graph, with $`\mathbf{z}_{1:t-1}`$ and all observations given:

* **Earlier states still drop out.** Paths through the latent chain are blocked at $`\mathbf{z}_{t-1}`$. Any other path must pass through an observation; each observation has a single parent, so it is never a collider, and since it is observed, it blocks the path.
* **Past observations no longer drop out.** $`\mathbf{x}_{t-1}`$ is now a **parent** of $`\mathbf{z}_t`$. The edge $`\mathbf{x}_{t-1} \to \mathbf{z}_t`$ is a path with no intermediate node, which nothing can block.

So the true posterior of the AR DKF is

```math
p_\theta(\mathbf{z}_{1:T} \mid \mathbf{x}_{1:T}) = \prod_{t=1}^{T} p_\theta(\mathbf{z}_t \mid \mathbf{z}_{t-1}, \mathbf{x}_{1:T}),
```

and each factor depends on the **past and the future** observations.

> **In words.** In the vanilla DKF, past observations influence $`\mathbf{z}_t`$ only *through* $`\mathbf{z}_{t-1}`$, so knowing $`\mathbf{z}_{t-1}`$ makes them redundant. In the AR DKF they influence $`\mathbf{z}_t`$ *directly*, so they can never become redundant. An inference network that looks only at $`\mathbf{z}_{t-1}`$ and $`\mathbf{x}_{t:T}`$ is now missing information the true posterior uses.

## Three inference networks for one generative model

The AR DKF, FAR DKF and BAR DKF share the same generative model above. They differ **only in the inference network**:

| Model | Inference network | Has the posterior's structure? |
|---|---|---|
| AR DKF | $`q_\phi(\mathbf{z}_t \mid \mathbf{z}_{t-1}, \mathbf{x}_{t:T})`$: backward RNN only | No: ignores $`\mathbf{x}_{1:t-1}`$ |
| FAR DKF | $`q_\phi(\mathbf{z}_t \mid \mathbf{z}_{t-1}, \mathbf{x}_{1:T})`$: backward RNN + forward RNN `q_f_rnn` | Yes |
| BAR DKF | $`q_\phi(\mathbf{z}_t \mid \mathbf{z}_{t-1}, \mathbf{x}_{1:T})`$: one bidirectional RNN | Yes |

With the AR DKF's inference network, the gap $`\mathrm{KL}(q_\phi \,\|\, p_\theta(\cdot \mid \mathbf{x}))`$ in the ELBO cannot close in general, whatever the network's capacity. The **FAR DKF** is the principled inference model for this generative model; the BAR DKF is a more compact alternative with the same information.

Note that the extra RNNs of FAR and BAR feed the **combiner** of the inference network. They do not change the transition model.

## What the experiments say, and what they do not

Every experiment was trained four times. The models are trained on the ELBO, with the warm-up described on page 7.

* **Sine waves.** The AR DKF forecasts better than the vanilla DKF in every run. The mean prediction MSE is 0.039 against 0.0041 at $`f = 1`$, and 0.023 against 0.0051 at $`f = 2`$. The vanilla DKF's forecasts oscillate at roughly the right frequency but drift out of phase with the signal. The AR DKF's forecasts stay in phase, and their error is below the noise level of the observations (0.006).
* **Lorenz attractor, forecasting.** On two of the three datasets, the AR DKF has the lowest error in three runs out of four. On the third, whose test trajectory lies far from the training trajectory, all three variants forecast poorly and the BAR DKF is slightly ahead. The richer inference networks of the FAR and BAR DKF bring no consistent improvement in forecasting.
* **Lorenz attractor, ELBO.** The theory predicts a **tighter ELBO** for the FAR and BAR DKF, since their inference networks match the posterior structure. On test data, the ELBOs of the three variants cannot be told apart on the first two datasets (about 2.1 nats per time step, with differences smaller than the spread between runs), and on the third the AR DKF has the highest. The estimated gap $`\mathcal{L}_{100} - \mathcal{L}`$ (page 6) does point in the predicted direction on the first two datasets: it is largest for the AR DKF on average (0.25 and 0.28 nats per time step, against 0.19 to 0.23 for the other two), and in six runs out of eight. But the margin is no larger than the spread between runs, the ordering does not hold on the third dataset, and the estimate is only a lower bound that is still rising at $`K = 100`$. This is weak evidence, not a confirmation.
* **The ELBO is not forecasting accuracy.** Forecasting depends on the transition model, which all three variants share. On the third dataset, the AR DKF had the best ELBO in every run, yet the BAR DKF had slightly lower forecasting errors.

The theoretical argument is sound; showing it empirically would take less run-to-run variability (fixed seeds, more runs) and much tighter estimates of $`\log p(\mathbf{x})`$.

## Check your understanding

<details>
<summary>1. The AR DKF improved forecasting. Why did it need a new inference network at all?</summary>

Because adding edges to the generative model changed its posterior. Inference and generation are tied together by the ELBO: the inference network must be able to approximate the posterior of the model being trained, otherwise the ELBO stays loose and the learned model is biased towards models whose posterior the network *can* represent.
</details>

<details>
<summary>2. Does the FAR DKF's forward RNN in the inference network let the model "cheat" when forecasting?</summary>

No. The inference network is used only on the observed part of the sequence, where all of $`\mathbf{x}_{1:T}`$ is available anyway. Forecasting starts from $`\dot{\mathbf{z}}_T`$ and uses only the transition and the decoder, which see the past and the model's own forecasts.
</details>

---
Previous: [Training and forecasting](Training-and-Forecasting) · Back to [Home](Home)
