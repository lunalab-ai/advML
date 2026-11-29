# From Noise Prediction to Sampling — DDPM and DDIM

Advanced Machine Learning for Artificial Intelligence · W14a · December 1, 2026

How do the number of denoiser calls and the randomness added during sampling affect the generated distribution? We will keep the W13 noise predictor fixed and change each part of the sampler in turn.

## 1. Recall the forward marginal

The training schedule sets $\alpha_t=1-\beta_t$ and $\bar\alpha_t=\prod_{j=1}^{t}\alpha_j$. The direct corruption at time $t$ is

$$
x_t=\sqrt{\bar\alpha_t}x_0+\sqrt{1-\bar\alpha_t}\epsilon,\qquad
\epsilon\sim\mathcal N(0,I).
$$

W13 trained $\epsilon_\theta(x_t,t)$ with squared error against the sampled noise. The schedule and fitted model stay fixed throughout this lab. A new generation starts at $x_T$ drawn from a standard Gaussian. [Ho et al., §3, Algorithms 1–2](https://arxiv.org/html/2006.11239#S3)

## 2. Recover an estimate of the clean point

Rearrange the forward marginal and substitute the prediction $\hat\epsilon=\epsilon_\theta(x_t,t)$.

$$
\hat x_0=\frac{x_t-\sqrt{1-\bar\alpha_t}\,\hat\epsilon}
               {\sqrt{\bar\alpha_t}}.
$$

A large-noise state has a small signal coefficient. Dividing by that coefficient magnifies error in the predicted noise. In the one-dimensional example, start with $x_t=0.60$, $\bar\alpha_t=0.25$, and $\hat\epsilon=0.20$. Estimate $x_0$ before checking the next step.

## 3. Choose the next time and the variance

For a target time $s<t$, a generalized reverse update combines the clean estimate, a direction term and an independent standard Gaussian draw $z$.

$$
x_s=\sqrt{\bar\alpha_s}\hat x_0+
     \sqrt{1-\bar\alpha_s-\sigma_{t\to s}^2}\,\hat\epsilon+
     \sigma_{t\to s}z .
$$

$$
\sigma_{t\to s}^2=\eta^2
 \frac{1-\bar\alpha_s}{1-\bar\alpha_t}
 \left(1-\frac{\bar\alpha_t}{\bar\alpha_s}\right).
$$

With $s=t-1$ and $\eta=1$, this formula matches W13's DDPM transition that uses the fixed posterior variance. With $\eta=0$ the update is deterministic given the current state and the model. For a fixed time grid and initial $x_T$, changing the step-noise seed has no effect in that case. Changing $x_T$ can still produce a different sample. Finally $\bar\alpha_0=1$ gives $x_s=\hat x_0$ at $s=0$. There is no call to the network at time zero. [Song et al., Eq. 12 and §4.2](https://arxiv.org/html/2010.02502#S4)

For the hand calculation, use $\bar\alpha_s=0.64$ and $\eta=0$. Compare your $x_s$ with your $\hat x_0$. Which coefficient controls their relationship?

## 4. Control one choice at a time

| Comparison | Change | Hold fixed |
| --- | --- | --- |
| DDIM 40 vs 10 | Call budget | $\eta=0$, model, training schedule, initial noise |
| Two 10-call runs | $\eta=0$ or $\eta=1$ | Call budget, time grid, model, initial noise |
| W13 reference | 160 adjacent DDPM updates | Model, training schedule, initial noise |

The time grid contains both original endpoints. A budget of 10 selects ten transitions along that grid. The denoiser still gets the original time index at each transition. The stochastic 10-call row uses the generalized update on a sparse grid.

## 5. Measure compute and inspect output

![Five panels at the same scale for held-out points and four samplers. Two dashed disks mark the coverage regions.](assets/sampler-comparison.png)

The notebook generates an original two-component Gaussian mixture. It trains once, then evaluates each sampler with five paired initial-noise seeds and 1,200 samples per seed. The figure shows seed 101. The notebook tallies model calls, median warm CPU sampling time, and the percentages inside each radius-0.70 disk and outside both.

Compare the outside rate against a held-out draw from the target distribution. A lower outside rate can reflect over-concentration. Look at the left and right rates and the shape of the clouds before drawing a conclusion. Wall time depends on hardware and execution overhead. The two-dimensional experiment measures behavior on this known mixture. Image-model experiments use additional metrics. [Nichol and Dhariwal, §§2–4](https://proceedings.mlr.press/v139/nichol21a.html)

## 6. Use the Sampling Explorer

In the notebook, compare **Model calls** and **Eta** first. Then connect **Initial seed** to the sampling callback. Run the same settings twice to test the role of the initial state. The explorer draws the final clouds and eight reverse trajectories from the current run.

For the exit question, name the two rows that isolate one variable. Report a compute measure and a distribution measure. Explain what the two disks leave unmeasured.

## Further reading

- Kevin P. Murphy, [Probabilistic Machine Learning: Advanced Topics](https://probml.github.io/pml-book/book2.html), §25.2.3 and §25.5.1.
- Jiaming Song, Chenlin Meng, and Stefano Ermon, [Denoising Diffusion Implicit Models](https://arxiv.org/html/2010.02502), §§4.1–4.2 and 5.1–5.2.
