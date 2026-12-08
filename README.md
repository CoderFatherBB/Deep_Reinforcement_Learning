# Deep Reinforcement Learning

Three notebook experiments in training agents, plus a small runnable CartPole baseline. Start with the baseline to see how actions, observations, rewards, and episode boundaries fit together before opening the older training notebooks.

## Run the CartPole baseline

From the repository root, using Python 3.13:

```sh
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-demo.txt
python examples/cartpole_baseline.py --episodes 10 --seed 42
```

The command prints each policy's mean, minimum, and maximum episode return. It compares uniformly sampled actions with a hand-coded policy that uses pole angle and angular velocity. Both are evaluated on the same seeded initial states. This is a headless [Gymnasium CartPole-v1](https://gymnasium.farama.org/v1.2.3/environments/classic_control/cart_pole/) demo, not a training run or a benchmark of the archived DQN notebook. It needs no GPU, model files, dataset, or network access after setup.

## Archived training notebooks

| Environment | Notebook | What it explores | Original stack |
| --- | --- | --- | --- |
| CartPole | [Pole balancing](Pole_Balancing/Deep_Reinforcement_Learning.ipynb) | DQN training, episode evaluation, and weight reload | OpenAI Gym, TensorFlow/Keras, Keras-RL2 |
| LunarLander | [Lunar landing](Lunar_Landing/Stable_Baselines_Tutorial.ipynb) | ACER training and model evaluation | OpenAI Gym/Box2D, original Stable Baselines, TensorFlow 1.x |
| Super Mario Bros. | [Mario tutorial](Mario/Mario_Tutorial.ipynb) | Grayscale frame stacking, PPO, and periodic checkpoints | OpenAI Gym, NES-Py, PyTorch, Stable-Baselines3 |

The notebooks preserve the original exercises. Their dependencies are not interchangeable with the modern demo or with one another. Browse them on GitHub before running anything, and use a separate, isolated environment for each if you want to recreate its original stack. The historical training runs were not re-executed for this update. The scripts assume locally created checkpoints where applicable; no trained weights are supplied. The Mario notebook records a CUDA-specific setup, so its install cells should not be copied as a general setup command.

Maintained by [Bhavin Baldota](https://github.com/CoderFatherBB).
