"""M4: hierarchical Bayesian process-skill diagnosis model.

Layer map (research plan M4):

- observation layer: Bernoulli with global slip/guess
      P(y=1) = g + (1 - s - g) * sigmoid(eta)
- ability layer (few-subjects fix): partial pooling across agents with
  component covariates, non-centered:
      theta_a = mu + B x_a + sigma_theta * eps_a
- item layer (non-static items fix): difficulty is *parameterized*, never
  estimated per item:
      b_j = b0 + w · emb_j + v · z_j
- dependency layer (local-independence fix): trajectory random effect
  (testlet) + cascade covariate:
      eta_j = qn_j · theta_a - b_j + gamma_traj - lambda * prev_fail_j

Inference: SVI with an AutoNormal guide (mean-field), posterior summarized
by S samples. Every layer has an ablation switch (experiment V5).
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

import jax
import jax.numpy as jnp
import numpyro
import numpyro.distributions as dist
from numpyro.infer import SVI, Predictive, Trace_ELBO
from numpyro.infer.autoguide import AutoNormal
from numpyro.optim import Adam

from .dataset import ModelArrays


@dataclass(frozen=True)
class ModelConfig:
    # ablation switches (V5)
    use_hierarchy: bool = True         # partial pooling of theta
    use_agent_covariates: bool = True  # component features shift theta prior
    use_embedding_items: bool = True   # item difficulty from step embeddings
    use_env_covariates: bool = True    # item difficulty from env covariates z
    use_testlet: bool = True           # trajectory random effect gamma
    use_cascade: bool = True           # prev-failure penalty lambda
    use_slip_guess: bool = True
    # inference
    svi_steps: int = 4000
    learning_rate: float = 0.02
    n_posterior_samples: int = 200
    seed: int = 0

    def ablate(self, **kwargs) -> "ModelConfig":
        return replace(self, **kwargs)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


class DiagnosisModel:
    """Fit on a training subset of step observations; predict anywhere."""

    def __init__(self, config: ModelConfig | None = None):
        self.cfg = config or ModelConfig()
        self._posterior: dict[str, np.ndarray] | None = None
        self._fit_sizes: dict[str, int] | None = None
        self._train_traj_set: set[int] = set()

    # ------------------------------------------------------------------ model
    def _model(self, data: dict) -> None:
        cfg = self.cfg
        A, K, T = data["A"], data["K"], data["T"]
        X = data["X"]                       # (A, P)
        P = X.shape[1]
        E, D = data["emb"].shape[1], data["z"].shape[1]

        # ability layer -----------------------------------------------------
        if cfg.use_hierarchy:
            mu = numpyro.sample("mu", dist.Normal(0.0, 1.0).expand([K]).to_event(1))
            sigma_theta = numpyro.sample(
                "sigma_theta", dist.HalfNormal(0.7).expand([K]).to_event(1))
            if cfg.use_agent_covariates:
                B = numpyro.sample("B", dist.Normal(0.0, 0.5).expand([P, K]).to_event(2))
                prior_mean = mu + X @ B
            else:
                prior_mean = jnp.broadcast_to(mu, (A, K))
            eps = numpyro.sample("theta_raw", dist.Normal(0.0, 1.0).expand([A, K]).to_event(2))
            theta = prior_mean + sigma_theta * eps
        else:
            # no pooling: wide independent priors (V5 "- hierarchy")
            theta = numpyro.sample("theta_raw", dist.Normal(0.0, 3.0).expand([A, K]).to_event(2))
        theta = numpyro.deterministic("theta", theta)

        # item layer ---------------------------------------------------------
        b0 = numpyro.sample("b0", dist.Normal(0.0, 1.0))
        b = jnp.broadcast_to(b0, (data["qn"].shape[0],))
        if cfg.use_embedding_items and E > 0:
            w = numpyro.sample("w", dist.Normal(0.0, 0.5).expand([E]).to_event(1))
            b = b + data["emb"] @ w
        if cfg.use_env_covariates and D > 0:
            v = numpyro.sample("v", dist.Normal(0.0, 1.0).expand([D]).to_event(1))
            b = b + data["z"] @ v

        # dependency layer -----------------------------------------------------
        if cfg.use_testlet:
            sigma_gamma = numpyro.sample("sigma_gamma", dist.HalfNormal(0.7))
            gamma_raw = numpyro.sample("gamma_raw", dist.Normal(0.0, 1.0).expand([T]).to_event(1))
            gamma = numpyro.deterministic("gamma", sigma_gamma * gamma_raw)
            gamma_obs = gamma[data["traj_idx"]]
        else:
            gamma_obs = 0.0
        if cfg.use_cascade:
            lam = numpyro.sample("lam", dist.HalfNormal(1.0))
        else:
            lam = 0.0

        # observation layer ----------------------------------------------------
        skill_term = jnp.sum(data["qn"] * theta[data["agent_idx"]], axis=1)
        eta = skill_term - b + gamma_obs - lam * data["prev_fail"]
        if cfg.use_slip_guess:
            # slip/guess hard-bounded to [0, 0.5): keeps 1 - slip - guess > 0,
            # which kills the label-switching symmetry
            # (slip, guess, eta) -> (1 - guess, 1 - slip, -eta) that otherwise
            # lets SVI converge to a mirrored mode with negated theta/w/v.
            slip = numpyro.deterministic(
                "slip", 0.5 * numpyro.sample("slip_raw", dist.Beta(2.0, 10.0)))
            guess = numpyro.deterministic(
                "guess", 0.5 * numpyro.sample("guess_raw", dist.Beta(2.0, 10.0)))
            p = guess + (1.0 - slip - guess) * jax.nn.sigmoid(eta)
        else:
            p = jax.nn.sigmoid(eta)
        p = jnp.clip(p, 1e-6, 1.0 - 1e-6)
        with numpyro.plate("obs", data["qn"].shape[0]):
            numpyro.sample("y", dist.Bernoulli(probs=p), obs=data["y"])

    # ------------------------------------------------------------------- fit
    def fit(self, arrays: ModelArrays, train_idx: np.ndarray,
            progress: bool = False) -> "DiagnosisModel":
        """SVI fit on the rows selected by ``train_idx``.

        The testlet plate spans *all* trajectories so unseen-trajectory
        gammas stay at their prior (≈ marginalization at prediction time)
        while trajectories with training steps get informed posteriors.
        """
        cfg = self.cfg
        train_idx = np.asarray(train_idx)
        self._train_traj_set = set(np.unique(arrays.traj_idx[train_idx]).tolist())
        data = {
            "A": arrays.n_agents, "K": arrays.n_skills, "T": arrays.n_trajs,
            "X": jnp.asarray(arrays.agent_features),
            "qn": jnp.asarray(arrays.qn[train_idx]),
            "emb": jnp.asarray(arrays.emb[train_idx]),
            "z": jnp.asarray(arrays.z[train_idx]),
            "prev_fail": jnp.asarray(arrays.prev_fail[train_idx]),
            "agent_idx": jnp.asarray(arrays.agent_idx[train_idx]),
            "traj_idx": jnp.asarray(arrays.traj_idx[train_idx]),
            "y": jnp.asarray(arrays.y[train_idx]),
        }
        self._fit_sizes = {"A": data["A"], "K": data["K"], "T": data["T"]}

        guide = AutoNormal(self._model)
        svi = SVI(self._model, guide, Adam(cfg.learning_rate), Trace_ELBO())
        rng = jax.random.PRNGKey(cfg.seed)
        result = svi.run(rng, cfg.svi_steps, data, progress_bar=progress)

        predictive = Predictive(
            self._model, guide=guide, params=result.params,
            num_samples=cfg.n_posterior_samples,
            return_sites=[s for s in ["theta", "gamma", "sigma_gamma", "b0",
                                      "w", "v", "lam", "slip", "guess"]],
        )
        samples = predictive(jax.random.PRNGKey(cfg.seed + 1), data)
        self._posterior = {k: np.asarray(v) for k, v in samples.items()}
        self._losses = np.asarray(result.losses)
        return self

    # -------------------------------------------------------------- posterior
    @property
    def posterior(self) -> dict[str, np.ndarray]:
        if self._posterior is None:
            raise RuntimeError("call fit() first")
        return self._posterior

    def theta_summary(self) -> tuple[np.ndarray, np.ndarray]:
        """Posterior mean and sd of theta, shapes (A, K)."""
        th = self.posterior["theta"]
        return th.mean(axis=0), th.std(axis=0)

    # -------------------------------------------------------------- predict
    def predict_proba(self, arrays: ModelArrays, idx: np.ndarray,
                      marginalize_gamma: bool | None = None,
                      seed: int = 123) -> np.ndarray:
        """Posterior-predictive P(y=1) for the given rows.

        gamma handling: rows whose trajectory had >= 1 training step use the
        learned posterior gamma; rows from unseen trajectories marginalize
        over fresh gamma ~ N(0, sigma_gamma) draws (per posterior sample).
        ``marginalize_gamma=True`` forces marginal predictions everywhere
        (router use-case: predicting a *future* trajectory).
        """
        cfg = self.cfg
        post = self.posterior
        idx = np.asarray(idx)
        S = post["theta"].shape[0]
        rng = np.random.default_rng(seed)

        qn = arrays.qn[idx]                      # (n, K)
        emb = arrays.emb[idx]
        z = arrays.z[idx]
        pf = arrays.prev_fail[idx]
        a_ix = arrays.agent_idx[idx]
        t_ix = arrays.traj_idx[idx]

        theta = post["theta"]                    # (S, A, K)
        skill = np.einsum("nk,snk->sn", qn, theta[:, a_ix, :])

        b = np.broadcast_to(post["b0"].reshape(S, 1), (S, len(idx))).copy()
        if cfg.use_embedding_items and "w" in post:
            b = b + post["w"] @ emb.T
        if cfg.use_env_covariates and "v" in post and z.shape[1] > 0:
            b = b + post["v"] @ z.T

        if cfg.use_testlet and "gamma" in post:
            gamma = post["gamma"][:, t_ix]       # (S, n)
            if marginalize_gamma is True:
                fresh = rng.normal(0.0, 1.0, size=gamma.shape) * post["sigma_gamma"].reshape(S, 1)
                gamma = fresh
            elif marginalize_gamma is None:
                unseen = np.array([t not in self._train_traj_set for t in t_ix])
                if unseen.any():
                    fresh = rng.normal(0.0, 1.0, size=(S, int(unseen.sum())))
                    gamma[:, unseen] = fresh * post["sigma_gamma"].reshape(S, 1)
        else:
            gamma = 0.0

        lam = post["lam"].reshape(S, 1) if cfg.use_cascade and "lam" in post else 0.0
        eta = skill - b + gamma - lam * pf.reshape(1, -1)
        if cfg.use_slip_guess and "slip" in post:
            slip = post["slip"].reshape(S, 1)
            guess = post["guess"].reshape(S, 1)
            p = guess + (1.0 - slip - guess) * _sigmoid(eta)
        else:
            p = _sigmoid(eta)
        return p.mean(axis=0)

    # --------------------------------------------------- profile-facing API
    def predict_step_proba_for_agents(self, qn: np.ndarray, emb: np.ndarray,
                                      z: np.ndarray, prev_fail: float = 0.0
                                      ) -> tuple[np.ndarray, np.ndarray]:
        """Marginal P(success) of one hypothetical step for *every* agent.

        Returns (mean, sd) over the posterior, each shape (A,). Used by the
        M5 router (E[P(success | theta_a, q_hat, z)]) and its counterfactual
        explanation interface.
        """
        post = self.posterior
        S, A, K = post["theta"].shape
        skill = np.einsum("k,sak->sa", qn, post["theta"])
        b = post["b0"].reshape(S, 1)
        if self.cfg.use_embedding_items and "w" in post and emb.size:
            b = b + (post["w"] @ emb).reshape(S, 1)
        if self.cfg.use_env_covariates and "v" in post and z.size:
            b = b + (post["v"] @ z).reshape(S, 1)
        lam = post["lam"].reshape(S, 1) if "lam" in post else 0.0
        eta = skill - b - lam * prev_fail
        # marginalize the testlet effect: E[sigmoid(eta + gamma)] with
        # gamma ~ N(0, sigma_gamma^2), MacKay's approximation
        # ≈ sigmoid(eta / sqrt(1 + pi * sigma^2 / 8))
        if self.cfg.use_testlet and "sigma_gamma" in post:
            sg = post["sigma_gamma"].reshape(S, 1)
            eta = eta / np.sqrt(1.0 + (np.pi / 8.0) * sg**2)
        if self.cfg.use_slip_guess and "slip" in post:
            p = post["guess"].reshape(S, 1) + (
                1.0 - post["slip"].reshape(S, 1) - post["guess"].reshape(S, 1)
            ) * _sigmoid(eta)
        else:
            p = _sigmoid(eta)
        return p.mean(axis=0), p.std(axis=0)
