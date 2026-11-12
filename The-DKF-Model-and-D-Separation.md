# 3. The DKF model and d-separation

## The generative model as a graph

The DKF generative model is a **Bayesian network**: a directed acyclic graph whose nodes are random variables, together with the rule that the joint distribution is the product of each node's distribution given its parents.

```
   u1        u2        u3
   |         |         |
   v         v         v
  z1 -----> z2 -----> z3 ----> ...
   |         |         |
   v         v         v
  x1        x2        x3
```

The latent states form a chain, each state emits one observation, and each known input $`\mathbf{u}_t`$ drives the transition into $`\mathbf{z}_t`$. The product rule over this graph gives

```math
p(\mathbf{x}_{1:T}, \mathbf{z}_{1:T} \mid \mathbf{u}_{1:T}) = \prod_{t=1}^T p(\mathbf{x}_t \mid \mathbf{z}_t)\, p(\mathbf{z}_t \mid \mathbf{z}_{t-1}, \mathbf{u}_t).
```

Conditioning on $`\mathbf{u}_{1:T}`$ is not a problem even though the inputs are not random: the model is simply a family of distributions indexed by the inputs. In the graph, the inputs are nodes that are always observed.

## Reading independences off the graph: d-separation

The graph tells us more than the factorisation: it tells us which variables are **conditionally independent**. The tool is d-separation. A *path* is any sequence of adjacent nodes, ignoring the direction of the arrows. Every intermediate node on a path is one of three kinds:

| Connection | Shape | Path blocked when... | Name of the effect |
|---|---|---|---|
| Chain | $`A \to B \to C`$ | $`B`$ is observed | screening off |
| Fork | $`A \leftarrow B \to C`$ | $`B`$ is observed | common cause |
| Collider | $`A \to B \leftarrow C`$ | $`B`$ **and all its descendants** are unobserved | explaining away |

Two sets of variables are **d-separated** by a set of observed variables if every path between them is blocked. D-separation implies conditional independence.

### Three examples

* **Chain.** Rain → wet grass → someone slips. Once you know whether the grass is wet, knowing whether it rained tells you nothing more about slipping. The observed middle node *screens off*.
* **Fork.** Fever ← flu → cough. Fever and cough are correlated in the population because both come from the flu; among people known to have the flu, they are not.
* **Collider.** Rain → wet grass ← sprinkler. Rain and sprinkler are independent. But if you observe that the grass is wet, learning that it rained makes the sprinkler *less* likely: the rain *explains away* the wet grass. Observing a common effect creates a dependence between its causes.

> **In words.** Information flows through chains and forks unless the middle node is known; it flows through a collider only if the collider, or something it causes, is known. "Explaining away" is the name of the collider effect, and only of that one.

## Two independences used everywhere in the DKF

1. **The past is screened off by the previous state.** Given $`\mathbf{z}_{t-1}`$, every path from the past ($`\mathbf{z}_{1:t-2}`$, $`\mathbf{x}_{1:t-1}`$, $`\mathbf{u}_{1:t-1}`$) to $`\mathbf{z}_t`$ passes through $`\mathbf{z}_{t-1}`$ as a chain or fork node, and is blocked.
2. **An observation depends only on its own state.** $`\mathbf{z}_t`$ is the only parent of $`\mathbf{x}_t`$, so given $`\mathbf{z}_t`$, $`\mathbf{x}_t`$ is independent of everything else that is not its descendant (it has none).

These two facts give the factorisation above. On the next page, the same tool tells us what the inference network must look at.

## Check your understanding

<details>
<summary>1. Given z<sub>t−1</sub>, is the future observation x<sub>t+1</sub> independent of z<sub>t</sub>?</summary>

No. The path $`\mathbf{z}_t \to \mathbf{z}_{t+1} \to \mathbf{x}_{t+1}`$ is a chain whose middle node $`\mathbf{z}_{t+1}`$ is not observed, so it is active. This is why the posterior of $`\mathbf{z}_t`$ depends on future observations.
</details>

<details>
<summary>2. In a chain A → B → C, does observing B "explain away" A?</summary>

No: it *screens off* $`A`$ from $`C`$. Explaining away happens at colliders, where observing the common effect makes two independent causes dependent.
</details>

---
Previous: [Variational inference and the ELBO](Variational-Inference-and-the-ELBO) · Next: [The posterior and the inference network](The-Posterior-and-the-Inference-Network)
