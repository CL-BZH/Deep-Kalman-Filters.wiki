# Deep Kalman Filters — a tutorial

This wiki explains, step by step, how a Deep Kalman Filter (DKF) works and **why** each piece is the way it is. It is written for readers who know some probability and some deep learning, and who found the original paper ([Krishnan, Shalit & Sontag, 2015](https://arxiv.org/abs/1511.05121)) hard to follow at the points where it gives formulas without explanations.

The code that goes with it is in this repository. The project report, which covers the experiments, is a separate PDF.

## The idea in three sentences

A Kalman filter tracks a hidden state that evolves over time and emits a noisy observation at each step. When the dynamics are linear and the noise Gaussian, the hidden state can be inferred exactly with matrix algebra. A Deep Kalman Filter keeps the same structure but lets neural networks describe the dynamics and the observations; exact inference then becomes impossible, so a second neural network learns to *approximate* it, exactly as in a variational auto-encoder.

## Contents

| # | Page | What you will understand |
|---|---|---|
| 1 | [From Kalman to Deep Kalman](From-Kalman-to-Deep-Kalman) | State-space models, what the Kalman filter computes, and what breaks when the model becomes non-linear |
| 2 | [Variational inference and the ELBO](Variational-Inference-and-the-ELBO) | Why the ELBO is a lower bound, what the gap is, and the reparameterisation trick |
| 3 | [The DKF model and d-separation](The-DKF-Model-and-D-Separation) | The generative model, and how to read independences off its graph |
| 4 | [The posterior and the inference network](The-Posterior-and-the-Inference-Network) | Why the inference network looks at $`\mathbf{z}_{t-1}`$ and the *future* observations only |
| 5 | [The sequential ELBO](The-Sequential-ELBO) | Where the "sum of KL divergences over time" comes from |
| 6 | [Estimating the ELBO: hierarchical, not nested](Estimating-the-ELBO) | Why **one** sampled trajectory gives an unbiased estimate |
| 7 | [Training and forecasting](Training-and-Forecasting) | How the ELBO estimator becomes code, line by line, and why forecasting starts from the last latent state |
| 8 | [Autoregressive extensions](Autoregressive-Extensions) | What adding edges from past observations does to the posterior, and why the FAR DKF is the principled variant |

Each page ends with a few questions to check your understanding, with answers you can unfold.

## Notation

| Symbol | Meaning |
|---|---|
| $`\mathbf{x}_{1:T}`$ | Observed sequence $`(\mathbf{x}_1, \dots, \mathbf{x}_T)`$ |
| $`\mathbf{z}_{1:T}`$ | Latent (hidden) states |
| $`\mathbf{u}_{1:T}`$ | Known control inputs (absent in the experiments) |
| $`p_\theta`$ | Generative model, with neural-network parameters $`\theta`$ |
| $`q_\phi`$ | Inference network (approximate posterior), with parameters $`\phi`$ |
| $`\mathcal{L}`$ | Evidence Lower Bound (ELBO) |
| $`\dot{\mathbf{z}}_t`$ | A *sampled* value of $`\mathbf{z}_t`$ |

As in the paper, and unlike the robotics literature, $`\mathbf{z}`$ is the hidden state and $`\mathbf{x}`$ the measurement.

## Companion material

* [`Notebooks/elbo_expectations.ipynb`](https://github.com/CL-BZH/Deep-Kalman-Filters/blob/main/Notebooks/elbo_expectations.ipynb): every claim of page 6, checked numerically on a model where everything is exact.
* [Nested-Monte-Carlo-sampling](https://github.com/CL-BZH/Nested-Monte-Carlo-sampling): hierarchical versus nested Monte Carlo from scratch.

## References

* R. G. Krishnan, U. Shalit, D. Sontag. *Deep Kalman Filters.* arXiv:1511.05121, 2015.
* R. G. Krishnan, U. Shalit, D. Sontag. *Structured Inference Networks for Nonlinear State Space Models.* AAAI 2017.
* D. P. Kingma, M. Welling. *Auto-Encoding Variational Bayes.* ICLR 2014.
* D. Koller, N. Friedman. *Probabilistic Graphical Models.* MIT Press, 2009.
* T. Rainforth et al. *On Nesting Monte Carlo Estimators.* ICML 2018.
* Y. Burda, R. Grosse, R. Salakhutdinov. *Importance Weighted Autoencoders.* ICLR 2016.
* S. Thrun, W. Burgard, D. Fox. *Probabilistic Robotics.* MIT Press, 2005.
