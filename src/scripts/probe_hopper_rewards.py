import numpy as np
from dm_control import suite


def probe(task: str, steps: int = 5000, seed: int = 0):
    rng = np.random.default_rng(seed)
    env = suite.load("hopper", task)
    a_spec = env.action_spec()
    phys = env.physics
    ts = env.reset()

    rewards = []
    heights = []

    for _ in range(steps):
        a = rng.uniform(a_spec.minimum, a_spec.maximum, size=a_spec.shape)
        ts = env.step(a)
        r = 0.0 if ts.reward is None else float(ts.reward)
        rewards.append(r)
        heights.append(float(phys.named.data.xpos["torso"][2]))

    rewards = np.asarray(rewards, dtype=np.float64)
    heights = np.asarray(heights, dtype=np.float64)

    nz = rewards != 0.0
    print(f"\nTASK={task}")
    print("obs keys:", list(env.observation_spec().keys()))
    print("reward min/mean/max:", rewards.min(), rewards.mean(), rewards.max())
    print("reward nonzero frac:", float(nz.mean()), "nonzero count:", int(nz.sum()))
    if nz.any():
        print("reward nonzero mean/max:", float(rewards[nz].mean()), float(rewards[nz].max()))

    print("torso_z min/mean/max:", float(heights.min()), float(heights.mean()), float(heights.max()))
    for thr in [0.9, 0.8, 0.7, 0.6]:
        m = heights < thr
        if m.any():
            print(
                f"torso_z<{thr}: frac={float(m.mean()):.3f}, "
                f"reward_nonzero_frac={float((rewards[m]!=0).mean()):.5f}, "
                f"reward_mean={float(rewards[m].mean()):.6f}"
            )
    env.close()


if __name__ == "__main__":
    for t in ["stand", "hop", "run"]:
        try:
            probe(t, steps=5000, seed=0)
        except Exception as e:
            print(f"TASK={t} unavailable: {e}")