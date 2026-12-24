# Continuous Factorized Gaussian/NIG Mixture Ratio — Theory & Complement Solution

This note documents the theoretical solution to the **complement distribution problem** $G_c(\underline{\rho}_{t;c})$ for continuous Mixture Ratio (MR) models (Kárný & Ruman, IJACSP 2021, Eq. 15) and lists the corrected Normal-Inverse-Gamma (NIG) approximate recursive update equations relative to Ruman's 2018 MSc thesis (Chapter 6, pp. 31–40).

---

## 1. The Complement Problem $G_c(\underline{\rho}_{t;c})$

In a Mixture Ratio model with heterogeneous or sparse component subsets $S_c \subseteq \{1, \dots, d\}$ (writing $\rho_{t;c} = (x_j)_{j \in S_c}$ and complement $\underline{\rho}_{t;c} = (x_j)_{j \notin S_c}$), the joint density on $\Psi_t = (O_t, \rho_t) \in \mathbb{R}^{1+d}$ is:
$$J(O_t, \rho_t \mid \Theta) = \sum_{c=1}^{C} \alpha_c \, J_c(O_t, \rho_{t;c} \mid \Theta_c) \, G_c(\underline{\rho}_{t;c}),$$
which induces the conditional predictive model:
$$M(O_t \mid \rho_t, \Theta) = \sum_{c=1}^{C} w_c(\rho_t, \Theta) \, M_c(O_t \mid \rho_{t;c}, \Theta_c), \qquad w_c(\rho_t, \Theta) = \frac{\alpha_c \, N_c(\rho_{t;c}, \Theta_c) \, G_c(\underline{\rho}_{t;c})}{\sum_{\tilde c} \alpha_{\tilde c} \, N_{\tilde c}(\rho_{t;\tilde c}, \Theta_{\tilde c}) \, G_{\tilde c}(\underline{\rho}_{t;\tilde c})},$$
where $N_c(\rho_{t;c}, \Theta_c) = \int_{\mathbb{R}} J_c(o, \rho_{t;c} \mid \Theta_c) \, do$.

In the **discrete** case, $\underline{\rho}_{t;c}$ is finite, so the uniform probability mass function $G_c(\underline{\rho}_{t;c}) = 1 / |\underline{\rho}_c|$ is a proper, parameter-free, scale-free choice. On $\mathbb{R}^{d - d_c}$, **no proper uniform density exists**.

### Why a "Very Flat Gaussian" Fails

Setting $G_c(\underline{\rho}_{t;c}) = \mathcal{N}(\underline{\rho}_{t;c} \mid \mu_0, \sigma_0^2 I_{d - d_c})$ breaks down in three fundamental ways:

1. **Bartlett–Lindley dimensional collapse:** If component $c_1$ models $d_1$ regressors and component $c_2$ models $d_2 > d_1$ regressors, then:
   $$\frac{G_{c_1}(\underline{\rho}_{t;c_1})}{G_{c_2}(\underline{\rho}_{t;c_2})} \propto \frac{\sigma_0^{-(d - d_1)}}{\sigma_0^{-(d - d_2)}} = \sigma_0^{-(d_2 - d_1)} \xrightarrow{\sigma_0 \to \infty} 0.$$
   As $\sigma_0$ becomes large to "approximate uniform," lower-dimensional components are **killed unconditionally**, regardless of how well they fit the data.
2. **Scale and unit sensitivity:** Under an affine reparameterization $x_j \mapsto a_j x_j + b_j$ ($a_j \ne 0$), the Jacobian $|a_j|^{-1}$ multiplies $N_c$ for $j \in S_c$ but is missing from a fixed-variance $G_c$ for $j \notin S_c$, distorting $w_c(\rho_t, \Theta)$ arbitrarily whenever coordinates have different units.
3. **Mean placement and drift:** Any fixed $\mu_0$ introduces an artificial bias
   $$\ln \frac{G_{c_1}}{G_{c_2}} \supset -\frac{1}{2\sigma_0^2}\left(\sum_{j \notin S_{c_1}} (x_j - \mu_{0j})^2 - \sum_{j \notin S_{c_2}} (x_j - \mu_{0j})^2\right),$$
   which does not vanish for non-zero operating points or drifting offsets unless $\sigma_0$ is made so large that (1) dominates.

---

## 2. Proposed Solution: Causal Shared Reference Marginal (`empirical_marginal`)

For each regressor coordinate $j \in \{1, \dots, d\}$, maintain a strictly causal, parameter-free 1D reference density $q_{t-1}(x_j)$ estimated from past observations $D^{t-1}$ via an exact conjugate 1D Normal-Inverse-Gamma (NIG) model (4 scalars per coordinate: $\nu_j, n_j, \mu_j, \Lambda_j$), evaluated strictly *before* observing step $t$ as either its Bayesian predictive Student-$t$ (`q_family="student_t"`) or matched predictive Gaussian (`q_family="gaussian"`).

Define:
$$G_{t;c}(\underline{\rho}_{t;c}) \equiv \prod_{j \notin S_c} q_{t-1}(x_j).$$

Dividing numerator and denominator of $w_c(\rho_t, \Theta)$ by the common positive factor $\prod_{j=1}^d q_{t-1}(x_j)$ gives:
$$w_c(\rho_t, \Theta) = \frac{\alpha_c \, \dfrac{N_c(\rho_{t;c}, \Theta_c)}{\prod_{j \in S_c} q_{t-1}(x_j)}}{\sum_{\tilde c=1}^{C} \alpha_{\tilde c} \, \dfrac{N_{\tilde c}(\rho_{t;\tilde c}, \Theta_{\tilde c})}{\prod_{j \in S_{\tilde c}} q_{t-1}(x_j)}}.$$

### Key Properties

1. **Proper joint density:** For every fixed $t$, $\int J(O_t, \rho_t \mid \Theta) \, dO_t \, d\rho_t = 1$ (no improper Lebesgue limit).
2. **Exact affine invariance (for heterogeneous dimensions!):** Under $x_j \mapsto a_j x_j + b_j$, both $N_c(\rho_{t;c})$ and $\prod_{j \in S_c} q_{t-1}(x_j)$ pick up the exact same Jacobian factor $\prod_{j \in S_c} |a_j|^{-1}$, which **cancels identically** even when $d_1 \ne d_2$.
3. **Strictly parameter-free w.r.t. $\Theta$:** Because $q_{t-1}$ depends only on $D^{t-1}$, Bayes' rule, the auxiliary densities $\tilde Q_{t;c}(\Theta)$, and the Kerridge projection equations (Paper C §4) remain completely unchanged — **zero extra gating parameters**.
4. **Exact generalization of the discrete case:** When $q(x_j) = 1 / |X_j|$ (discrete uniform), $G_c(\underline{\rho}_{t;c}) = 1 / |\underline{\rho}_c|$ is recovered identically.
5. **Natural likelihood-ratio interpretation:** The effective dynamic weight of component $c$ is proportional to $\alpha_c$ times the dimensionless likelihood ratio $N_c(\rho_{t;c}) / Q_{S_c}(\rho_{t;c})$, measuring how specifically $\rho_{t;c}$ belongs to component $c$'s local regime relative to the global marginal.

*Other supported options for comparison:*
- `complement_mode="none"`: valid when all components share the full regressor vector $S_c = \{1, \dots, d\}$ (e.g., Paper C §5.1 Eq. 27), where $G_c \equiv 1$.
- `complement_mode="flat_gaussian"`: retained as an ablation baseline to empirically verify its collapse.

---

## 3. Factorized Gaussian/NIG Model & Corrected Update Equations

Each component $c$ models $\phi_{t;c} = (O_t, \rho_{t;c}) \in \mathbb{R}^{n_c}$ ($n_c = 1 + |S_c|$) using a chain-rule product of scalar linear-Gaussian regressions **with an explicit intercept `1`** in each factor regressor $\tilde\psi_{ci} = [1, \phi_{c, i+1}, \dots, \phi_{c, n_c}]^T \in \mathbb{R}^{p_{ci}}$ ($p_{ci} = n_c - i + 1$):
$$J_c(\phi_{t;c} \mid \Theta_c) = \prod_{i=1}^{n_c} \mathcal{N}\!\left(\phi_{ci} \mid \theta_{ci}^T \tilde\psi_{ci},\, r_{ci}\right).$$
This is exactly equivalent in expressiveness to an arbitrary multivariate Gaussian $\mathcal{N}(\mu_c, \Sigma_c)$ while admitting conjugate scalar NIG posteriors:
$$P(\theta_{ci}, r_{ci} \mid \hat\theta_{ci}, V_{\psi, ci}, \nu_{ci}, \Lambda_{ci}) = \frac{r_{ci}^{-(\nu_{ci} + p_{ci} + 2)/2}}{N(\nu_{ci}, \Lambda_{ci}, V_{\psi, ci})} \exp\!\left(-\frac{1}{2 r_{ci}} \left[(\theta_{ci} - \hat\theta_{ci})^T V_{\psi, ci} (\theta_{ci} - \hat\theta_{ci}) + \Lambda_{ci}\right]\right),$$
where $N(\nu, \Lambda, V_\psi) = (2\pi)^{p/2} |V_\psi|^{-1/2} (\Lambda/2)^{-\nu/2} \Gamma(\nu/2)$.

Because factor $i = 1$ models $O_t \mid \rho_{t;c}$ and integrates to $1$ over $O_t \in \mathbb{R}$:
$$N_c(\rho_{t;c}, \Theta_c) = \prod_{i=2}^{n_c} \mathcal{N}(\phi_{ci} \mid \theta_{ci}^T \tilde\psi_{ci}, r_{ci}), \qquad H(\rho_t, \Theta) = \left(\sum_{c=1}^{C} \alpha_c G_{t;c}(\underline{\rho}_{t;c}) N_c(\rho_{t;c}, \Theta_c)\right)^{-1}.$$
Thus $\partial H / \partial \theta_{c1} = 0$ and $\partial H / \partial r_{c1} = 0$.

### Exact Corrections Relative to MSc Thesis (Ruman 2018, Ch. 6)

1. **Explicit intercept `1`** in every $\tilde\psi_{ci}$ so component means are unconstrained.
2. **Factor of $1/2$ in $\partial H / \partial r_{ci}$** ($i \ge 2$):
   $$H_d \frac{\partial H}{\partial r_{ci}}\bigg|_{\tilde Q_d} = -\tilde w_{d, c} \frac{(e_{ci}^{(d)})^2 - \tilde r_{ci}^{(d)}}{2 (\tilde r_{ci}^{(d)})^2}, \qquad \tilde w_{d, c} = H_d \tilde\alpha_c^{(d)} G_{t;c} \tilde N_c^{(d)}.$$
3. **Corrected exact NIG covariances** (with $\tilde r = \Lambda / (\nu - 2)$, enforcing $\nu \ge 2.05$):
   - $\operatorname{Cov}(r, 1/r) = -\dfrac{2}{\nu - 2}$ *(Ch. 6 Eq. 6.28 printed $+2/(\nu+2)$)*,
   - $\operatorname{Cov}(r, \ln r) = +\dfrac{2\Lambda}{(\nu - 2)^2}$ *(omitted in Ch. 6 Eq. 6.27)*,
   - $\operatorname{Cov}(r, \theta / r) = -\dfrac{2}{\nu - 2}\hat\theta$,
   - $\operatorname{Cov}(r, \theta\theta^T / r) = -\dfrac{2}{\nu - 2}\hat\theta\hat\theta^T$,
   - $\operatorname{Cov}(g_\theta^T \theta, \theta / r) = V_\psi^{-1} g_\theta$,
   - $\operatorname{Cov}(g_\theta^T \theta, \theta\theta^T / r) = (V_\psi^{-1} g_\theta)\hat\theta^T + \hat\theta(V_\psi^{-1} g_\theta)^T$.
4. **Corrected 1D projection equation for $\nu$** (Ch. 6 Eq. 6.34 dropped the `1/2` factor and had a stray $\Gamma$):
   $$\ln(\nu / 2) - \psi(\nu / 2) = s_1 + \ln(s_2), \qquad \Lambda = \frac{\nu}{s_2},$$
   where $s_1 = \mathbb{E}_{\tilde P_t}[\ln r]$, $s_2 = \mathbb{E}_{\tilde P_t}[1/r]$, $m_1 = \mathbb{E}_{\tilde P_t}[\theta/r]$, $M_2 = \mathbb{E}_{\tilde P_t}[\theta\theta^T/r]$, $\hat\theta = m_1/s_2$, and $V_\psi^{-1} = M_2 - s_2 \hat\theta\hat\theta^T$.

### Log-Space Numerical Stability & Taylor Damping Safeguard

Evaluating $\ell_c^{(d)} = \ln \tilde\alpha_c^{(d)} + \ln G_{t;c} + \ln \tilde N_c^{(d)}$ and shifting by $m_d = \max_c \ell_c^{(d)}$ makes every gradient depend only on the normalized weights $\tilde w_{d, c} \in (0, 1)$, preventing overflow/underflow at arbitrary scales. If first-order Taylor terms ever push $s_2 \le 0$, $s_1 + \ln s_2 \le 10^{-12}$, or $\lambda_{\min}(V_\psi^{-1}) \le 10^{-10}$, a backtracking damping factor $\eta \in \{1.0, 0.5, 0.25, 0.0\}$ scales the first-order covariance terms (at $\eta = 0$, positivity and SPD are guaranteed by Jensen's inequality).

### 3.1 Why Natural Precision ($\tau = 1/r$) Beats Variance ($r$) for Taylor Expansion

Empirical testing on correlated real-world time series (UCI Beijing PM2.5) revealed a critical instability in MSc Ch. 6's choice of expanding $H(\rho_t, \Theta)$ linearly in the **variance** $r \sim \operatorname{IG}(\nu/2, \Lambda/2)$:
- Because $\mathbb{E}[r] = \Lambda / (\nu - 2)$ and $\operatorname{Cov}(r, \ln r) = 2\Lambda / (\nu - 2)^2$ both blow up as $\nu \to 2^+$, small negative fluctuations in $\nu$ create a **positive-feedback loop** driving $\nu_x \to 2.05$ and exploding $r_x \to 10^4\text{–}10^5$ on correlated AR streams.
- Switching the expansion point to the **light-tailed natural exponential-family precision parameter $\tau = 1/r \sim \operatorname{Gamma}(\nu/2, \Lambda/2)$** (with $\tilde\tau = \mathbb{E}[\tau] = \nu / \Lambda$) eliminates every $1/(\nu - 2)$ singularity (all moments finite for all $\nu > 0$):
  $$H_d \frac{\partial H}{\partial \tau_{ci}}\bigg|_{\tilde Q_d} = -\frac{\tilde w_{d, c}}{2}\left(\frac{1}{\tilde\tau_{ci}^{(d)}} - (e_{ci}^{(d)})^2\right), \qquad H_d \frac{\partial H}{\partial \theta_{ci}}\bigg|_{\tilde Q_d} = -\tilde w_{d, c} \tilde\tau_{ci}^{(d)} e_{ci}^{(d)} \tilde\psi_{ci}.$$
  With exact Gamma/NIG covariances $\operatorname{Cov}(\tau, \ln r) = -2\tilde\tau / \nu$ and $\operatorname{Var}(\tau) = 2\tilde\tau^2 / \nu$, the first-order increments become:
  $$\Delta s_1 = \sum_d \frac{w_d \tilde w_{d, c}}{\tilde\nu_{ci}^{(d)}}\left(1 - \tilde\tau_{ci}^{(d)} (e_{ci}^{(d)})^2\right), \qquad \Delta s_2 = -\sum_d \frac{w_d \tilde w_{d, c} \tilde\tau_{ci}^{(d)}}{\tilde\nu_{ci}^{(d)}}\left(1 - \tilde\tau_{ci}^{(d)} (e_{ci}^{(d)})^2\right).$$
  Critically, each term satisfies the **exact first-order degrees-of-freedom conservation identity** $\Delta s_1 + \Delta s_2 / \tilde\tau = 0$, preventing spurious collapse of $\nu_{ci}$ and keeping regressor variances completely bounded on correlated streams.
