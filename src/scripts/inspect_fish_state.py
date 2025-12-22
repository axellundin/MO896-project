import numpy as np
from dm_control import suite

from util.simulation_help import extract_state


def main():
    env = suite.load(domain_name="fish", task_name="swim")
    obs_spec = env.observation_spec()

    print("Observation keys and specs:")
    for k, spec in obs_spec.items():
        print(f"- {k}: shape={spec.shape}, dtype={spec.dtype}")

    ts = env.reset()
    obs = ts.observation
    print("\nSample observation values at reset:")
    for k, v in obs.items():
        arr = np.array(v)
        print(
            f"- {k}: shape={arr.shape}, min={arr.min():.5f}, max={arr.max():.5f}, first3={arr.flat[:3]}"
        )

    target_keys = [k for k in obs.keys() if "target" in k.lower()]
    if target_keys:
        print("\nTarget-related observation entries found:")
        for k in target_keys:
            print(f"- {k}")
    else:
        print("\nNo observation entries containing 'target' were found.")

    flat_state = extract_state(ts).numpy()
    print(f"\nFlattened state length: {len(flat_state)}")
    print(f"First 10 elements of flattened state: {flat_state[:10]}")


if __name__ == "__main__":
    main()

