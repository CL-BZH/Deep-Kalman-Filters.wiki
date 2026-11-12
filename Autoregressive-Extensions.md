# 8. Autoregressive extensions

## Motivation

The vanilla DKF forecasts only through its transition $`p_\theta(\mathbf{z}_t \mid \mathbf{z}_{t-1})`$. Nothing forces that model to carry the information needed for long-range prediction, and on simple sine waves the forecasts quickly lose phase and amplitude. The **AR DKF** gives the dynamics direct access to the history of observations:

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

With the AR DKF's inference network, the gap $`\mathrm{KL}(q_\phi \,\|\, p_\theta(\cdot \mid \mathbf{x}))`$ in the ELBO can never close, whatever the network's capacity. The **FAR DKF** is the principled inference model for this generative model; the BAR DKF is a more compact alternative with the same information.

Note that the extra RNNs of FAR and BAR feed the **combiner** of the inference network. They do not change the transition model.

## A bug to know about

In the code used for the first experiments, `DKF_Bidirectional_RNN` created its LSTM with `batch_first=True`, while every tensor in the code base is shaped `(seq_len, batch_size, dim)`. The BAR DKF's "bidirectional" recurrence therefore ran across the **sequences of the minibatch**, not across time, and its early results are not results of the BAR DKF. The bug is fixed in the current code.

## What the experiments say, and what they do not

* On sine waves, the AR DKF forecasts far better than the vanilla DKF. The difference is large enough to be visible on a single run.
* On the Lorenz attractor, the AR DKF and the FAR DKF reconstruct equally well (at the noise level). Each has the lower forecasting error on some datasets. With one training run per model, this does not rank them.
* The theory predicts a **tighter ELBO** for the FAR DKF. Whether that translates into **better forecasts** is a separate question, because forecasting depends on the transition model, which both share. A fair comparison needs several seeds, the ELBO or an importance-sampled log-likelihood on test data, and forecasts evaluated with the predictive mean.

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
