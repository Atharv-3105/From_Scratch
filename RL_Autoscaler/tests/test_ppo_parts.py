import numpy as np
import torch
from rl.checkpoint import load_checkpoint, save_checkpoint
from rl.gae import compute_gae
from rl.networks import ActorCritic
from rl.normalize import RunningNorm
from rl.ppo import PPOConfig, ppo_loss, ppo_update
from rl.rollout import collect_rollout
from rl.sanity_check import OBS_DIM, SanityEnv, load_sim_config
from rl.trainer import make_optimizer, train, warm_up_norm


# ---------- normaliser ----------
def test_norm_in_two_batches_matches_numpy_on_all_data():
    rng = np.random.default_rng(0)
    data = rng.normal(5, 3, size = (1000, 4))
    norm = RunningNorm(4)
    norm.update(data[:300])
    norm.update(data[300:])
    assert np.allclose(norm.mean, data.mean(axis = 0), atol = 1e-6)
    assert np.allclose(norm.var, data.var(axis = 0), rtol = 1e-4)


def test_norm_clips_and_roundtrips():
    norm = RunningNorm(2, clip = 5.0)
    norm.update(np.random.default_rng(1).normal(size = (500, 2)))
    assert norm(np.array([[1e6, -1e6]])).max() == 5.0 and norm(np.array([[1e6, -1e6]])).min() == -5.0
    other = RunningNorm(2)
    other.load_state_dict(norm.state_dict())
    x = np.array([[0.3, -1.2]])
    assert np.array_equal(norm(x), other(x))


# ---------- GAE ----------
def test_gae_lambda_one_is_discounted_return_minus_value():
    rewards = np.array([[1.0], [2.0], [3.0]])
    values = np.array([[0.5], [0.5], [0.5]])
    adv, ret = compute_gae(rewards, values, np.zeros((3, 1)), np.array([0.0]), gamma = 0.5, lam = 1.0)
    expected_return = [1 + 0.5 * 2 + 0.25 * 3, 2 + 0.5 * 3, 3]
    assert np.allclose(ret[:, 0], expected_return)
    assert np.allclose(adv[:, 0], np.array(expected_return) - 0.5)


def test_gae_lambda_zero_is_one_step_td():
    rewards = np.array([[1.0], [2.0]])
    values = np.array([[1.0], [3.0]])
    adv, _ = compute_gae(rewards, values, np.zeros((2, 1)), np.array([10.0]), gamma = 0.9, lam = 0.0)
    assert np.allclose(adv[:, 0], [1 + 0.9 * 3 - 1, 2 + 0.9 * 10 - 3])


def test_gae_done_cuts_the_chain_and_bootstrap_is_used_only_if_not_done():
    rewards = np.ones((3, 1))
    values = np.zeros((3, 1))
    adv, _ = compute_gae(rewards, values, np.array([[0.0], [1.0], [0.0]]), np.array([5.0]), gamma = 1.0, lam = 1.0)
    # step 1 ended its episode: steps 0-1 see only their own rewards, step 2 bootstraps from last_value
    assert np.allclose(adv[:, 0], [2.0, 1.0, 6.0])
    adv_done, _ = compute_gae(rewards, values, np.array([[0.0], [1.0], [1.0]]), np.array([5.0]), gamma = 1.0, lam = 1.0)
    assert adv_done[2, 0] == 1.0                      # ended on the last step: last_value ignored


def test_gae_environments_are_independent():
    rng = np.random.default_rng(2)
    r, v, d = rng.normal(size = (6, 3)), rng.normal(size = (6, 3)), (rng.random((6, 3)) < 0.2).astype(float)
    last = rng.normal(size = 3)
    both, _ = compute_gae(r, v, d, last, 0.97, 0.9)
    for k in range(3):
        alone, _ = compute_gae(r[:, [k]], v[:, [k]], d[:, [k]], last[[k]], 0.97, 0.9)
        assert np.allclose(both[:, k], alone[:, 0])


# ---------- loss and update ----------
def make_batch(model, n = 64, seed = 0):
    gen = torch.Generator().manual_seed(seed)
    obs = torch.randn(n, OBS_DIM, generator = gen)
    actions, logp, value = model.act(obs)
    return {"obs": obs, "actions": actions, "logp": logp, "values": value,
            "adv": torch.randn(n, generator = gen), "returns": value + torch.randn(n, generator = gen)}


def test_loss_at_ratio_one_is_minus_mean_advantage():
    model = ActorCritic(OBS_DIM, 6)
    mb = make_batch(model)
    cfg = PPOConfig(vf_coef = 0.0, ent_coef = 0.0)
    loss, stats = ppo_loss(model, mb, cfg)
    assert abs(loss.item() + mb["adv"].mean().item()) < 1e-5
    assert stats["clip_fraction"] == 0.0 and abs(stats["approx_kl"]) < 1e-6


def test_clipped_samples_give_no_policy_gradient():
    model = ActorCritic(OBS_DIM, 6)
    mb = make_batch(model)
    mb["adv"] = mb["adv"].abs() + 0.1                 # all positive
    mb["logp"] = mb["logp"] - 1.0                     # new/old ratio = e = 2.7, far above 1 + clip
    cfg = PPOConfig(vf_coef = 0.0, ent_coef = 0.0)
    loss, stats = ppo_loss(model, mb, cfg)
    loss.backward()
    assert stats["clip_fraction"] == 1.0
    assert all(p.grad.abs().max() == 0 for p in model.actor.parameters())


def test_update_changes_weights_and_stops_early_on_kl():
    model = ActorCritic(OBS_DIM, 6)
    before = [p.clone() for p in model.parameters()]
    mb = make_batch(model, n = 128)
    cfg = PPOConfig(target_kl = -1.0, minibatch_size = 32, epochs = 4)    # any KL is "too much"
    stats = ppo_update(model, make_optimizer(model, cfg), mb, cfg, torch.Generator().manual_seed(0))
    assert stats["epochs_run"] == 1
    assert any(not torch.equal(a, b) for a, b in zip(before, model.parameters()))


def test_update_does_not_modify_the_stored_advantages():
    model = ActorCritic(OBS_DIM, 6)
    mb = make_batch(model)
    adv = mb["adv"].clone()
    cfg = PPOConfig(minibatch_size = 32)
    ppo_update(model, make_optimizer(model, cfg), mb, cfg, torch.Generator().manual_seed(0))
    assert torch.equal(mb["adv"], adv)


# ---------- rollout ----------
def test_rollout_shapes_resets_and_frozen_normaliser():
    config = load_sim_config(kappa = 0.0)
    env = SanityEnv(config, n_episodes = 3, length = 10, seed = 0)
    model, norm = ActorCritic(OBS_DIM, env.n_actions), RunningNorm(OBS_DIM)
    obs = env.reset()
    mean_before = norm.mean.copy()
    batch, next_obs, raw = collect_rollout(env, model, norm, obs, steps = 25, gamma = 0.99, lam = 0.95)   # 2.5 episodes
    assert batch["obs"].shape == (75, OBS_DIM) and batch["actions"].shape == (75,)
    assert raw.shape == (75, OBS_DIM) and next_obs.shape == (3, OBS_DIM)
    assert np.array_equal(norm.mean, mean_before)       # rollout only reads the normaliser
    assert torch.isfinite(batch["adv"]).all()


# ---------- checkpoint ----------
def test_checkpoint_roundtrip_is_exact(tmp_path):
    config = load_sim_config(kappa = 0.0)
    env = SanityEnv(config, n_episodes = 4, length = 20, seed = 0)
    model, norm = ActorCritic(OBS_DIM, env.n_actions), RunningNorm(OBS_DIM)
    cfg = PPOConfig(minibatch_size = 32)
    warm_up_norm(env, norm, steps = 20)
    optimizer = make_optimizer(model, cfg)
    train(env, model, norm, cfg, iterations = 3, steps = 20, optimizer = optimizer)

    path = tmp_path / "ckpt.pt"
    save_checkpoint(path, model, optimizer, norm, cfg, iteration = 3)
    model2, optimizer2, norm2, cfg2, iteration = load_checkpoint(path)

    obs = env.reset()
    x1 = torch.as_tensor(norm(obs), dtype = torch.float32)
    x2 = torch.as_tensor(norm2(obs), dtype = torch.float32)
    assert iteration == 3 and cfg2 == cfg
    assert torch.equal(x1, x2)                                       # normaliser stats came back
    assert torch.equal(model.distribution(x1).logits, model2.distribution(x2).logits)
    assert torch.equal(model.value(x1), model2.value(x2))
    assert len(optimizer2.state_dict()["state"]) == len(optimizer.state_dict()["state"])