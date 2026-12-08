"""Compare two untrained policies on the same seeded CartPole starts."""

import argparse
from statistics import mean

import gymnasium as gym


def episode_return(env, seed, policy):
    observation, _ = env.reset(seed=seed)
    env.action_space.seed(seed)
    total = 0
    while True:
        action = policy(observation, env.action_space)
        observation, reward, terminated, truncated, _ = env.step(action)
        total += reward
        if terminated or truncated:
            return total


def balance_pole(observation, _action_space):
    _, _, pole_angle, pole_angular_velocity = observation
    return int(pole_angle + 0.25 * pole_angular_velocity > 0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.episodes < 1 or args.seed < 0:
        parser.error("--episodes must be positive and --seed must be nonnegative")

    env = gym.make("CartPole-v1")
    try:
        for name, policy in (
            ("Random actions", lambda _obs, actions: actions.sample()),
            ("Hand-coded balance", balance_pole),
        ):
            scores = [
                episode_return(env, args.seed + index, policy)
                for index in range(args.episodes)
            ]
            print(f"{name}: mean={mean(scores):.1f}, min={min(scores):g}, max={max(scores):g}")
    finally:
        env.close()


if __name__ == "__main__":
    main()
