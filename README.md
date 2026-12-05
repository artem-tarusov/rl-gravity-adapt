# rl-gravity-adapt

## Paper

**Low-Rank Adaptation of Humanoid Locomotion under a Gravity Shift**\
[Read the paper (PDF)](paper.pdf)

### Abstract

A change in gravity can disrupt learned locomotion. This study examines Humanoid-v5 locomotion under a simulated change from Earth to Mars gravity using small multilayer perceptron policies. Without adaptation, the fraction of episodes reaching the time limit falls from 97.0% to 5.1%. The study compares full fine-tuning, last-layer adaptation, and Low-Rank Adaptation (LoRA) applied to the actor alone or to both actor and critic. Each method uses Proximal Policy Optimization (PPO) to adapt the same ten Earth-trained policies within a common Mars interaction budget. Full fine-tuning achieves the highest mean return. Last-layer adaptation provides a competitive baseline with fewer trainable parameters. At higher ranks, both LoRA variants achieve higher mean return and forward displacement than their corresponding last-layer baselines while using fewer trainable parameters than full fine-tuning. For example, rank-32 Actor–Critic LoRA uses 71.9% fewer trainable parameters and achieves an 8.8% lower mean return than full fine-tuning.

## Project overview

Humanoid locomotion policy adaptation from Earth gravity to Mars gravity.
The project compares training from scratch, full fine-tuning, last-layer adaptation, and LoRA using
PPO, Gymnasium's `Humanoid-v5`, MuJoCo, and PyTorch.

## Installation

Requires Python 3.13 or later. Pinned dependencies were tested with Python 3.13.15
on macOS arm64 (Apple Silicon).

Run from the repository root:

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install --no-build-isolation -e .
```

## Usage

Run commands from the repository root. Settings are stored in [configs/](configs/)
and can be overridden on the command line. The supplied training configurations
use CPU and a budget of 5,000,000 transitions.

`model.actor_adaptation` and `model.critic_adaptation` select `full`, `last_layer`,
or `lora` independently. LoRA ranks apply only when the corresponding mode is `lora`.
Older configurations and checkpoints are converted to these settings when loaded.

Each training run saves its configuration, logs, and `checkpoint.pt` under `runs/`
and prints the directory path. Checkpoints and videos are generated locally and
are not included in the repository.

### Train on Earth

```bash
python -m gravity_adapt.train --config configs/earth.yaml
```

To train from scratch on Mars, use `configs/mars.yaml` instead.

### Fine-tune on Mars

Replace `EARTH_RUN_ID` with the directory name from Earth training.

```bash
python -m gravity_adapt.train --config configs/mars_finetune.yaml \
    --checkpoint runs/EARTH_RUN_ID/checkpoint.pt --mode finetune
```

### Adapt with LoRA

This example applies rank-64 LoRA to the actor and fully fine-tunes the critic.

```bash
python -m gravity_adapt.train --config configs/mars_lora_actor_rank64.yaml \
    --checkpoint runs/EARTH_RUN_ID/checkpoint.pt --mode finetune
```

For LoRA on both networks, use `configs/mars_lora_actor_critic_rank64.yaml`.
Both variants have configurations and results for ranks 4, 16, 32, and 64 below.

### Adapt only the last layer

Use `configs/mars_last_layer_actor.yaml` with the fine-tuning command to train
the actor's output layer and `log_std`, with a fully trainable critic.
Use `configs/mars_last_layer_actor_critic.yaml` to train only the output layers
of both networks and `log_std`. Hidden-layer weights remain frozen.

### Evaluate a checkpoint

Replace `RUN_ID` with the training or adaptation directory name.
Evaluation uses the checkpoint's gravity setting.

```bash
python -m gravity_adapt.evaluate --checkpoint runs/RUN_ID/checkpoint.pt \
    --seed 10000 --episodes 100
```

Add `--video` to record evaluation episodes.
For interactive training, evaluation, and plots, see the
[Earth pilot notebook](notebooks/earth_pilot.ipynb).

List available command-line options:

```bash
python -m gravity_adapt.train --config configs/earth.yaml --help
python -m gravity_adapt.evaluate --help
```

## Experiments

Each experiment covers ten training seeds and 100 evaluation episodes per model.
Reports include the protocol, per-seed summaries, and per-episode data.

| Experiment | Configuration | Report |
|---|---|---|
| Earth baseline | [earth.yaml](configs/earth.yaml) | [Results](results/earth_baseline/report.md) |
| Mars baseline | [mars.yaml](configs/mars.yaml) | [Results](results/mars_baseline/report.md) |
| Earth → Mars without adaptation | Earth checkpoints evaluated on Mars | [Results](results/earth_to_mars/report.md) |
| Earth → Mars full fine-tuning | [mars_finetune.yaml](configs/mars_finetune.yaml) | [Results](results/earth_to_mars_finetune/report.md) |
| Actor last-layer adaptation | [Configuration](configs/mars_last_layer_actor.yaml) | [Results](results/earth_to_mars_last_layer_actor/report.md) |
| Actor + Critic last-layer adaptation | [Configuration](configs/mars_last_layer_actor_critic.yaml) | [Results](results/earth_to_mars_last_layer_actor_critic/report.md) |
| Actor LoRA, rank 4 | [Configuration](configs/mars_lora_actor_rank4.yaml) | [Results](results/earth_to_mars_lora_actor_rank4/report.md) |
| Actor LoRA, rank 16 | [Configuration](configs/mars_lora_actor_rank16.yaml) | [Results](results/earth_to_mars_lora_actor_rank16/report.md) |
| Actor LoRA, rank 32 | [Configuration](configs/mars_lora_actor_rank32.yaml) | [Results](results/earth_to_mars_lora_actor_rank32/report.md) |
| Actor LoRA, rank 64 | [Configuration](configs/mars_lora_actor_rank64.yaml) | [Results](results/earth_to_mars_lora_actor_rank64/report.md) |
| Actor + Critic LoRA, rank 4 | [Configuration](configs/mars_lora_actor_critic_rank4.yaml) | [Results](results/earth_to_mars_lora_actor_critic_rank4/report.md) |
| Actor + Critic LoRA, rank 16 | [Configuration](configs/mars_lora_actor_critic_rank16.yaml) | [Results](results/earth_to_mars_lora_actor_critic_rank16/report.md) |
| Actor + Critic LoRA, rank 32 | [Configuration](configs/mars_lora_actor_critic_rank32.yaml) | [Results](results/earth_to_mars_lora_actor_critic_rank32/report.md) |
| Actor + Critic LoRA, rank 64 | [Configuration](configs/mars_lora_actor_critic_rank64.yaml) | [Results](results/earth_to_mars_lora_actor_critic_rank64/report.md) |

## License and acknowledgments

Released under the [MIT License](LICENSE).
Parts of the PPO implementation are adapted from [CleanRL](https://github.com/vwxyzjn/cleanrl).
See [third-party notices](THIRD_PARTY_NOTICES.md) for attribution and license terms.
