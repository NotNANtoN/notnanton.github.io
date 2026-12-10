---
title: "Real-Robot Learning on a Budget: Setup, Stack, and Techniques"
description: "Technical overview of our robot learning setup: hardware, software, imitation learning, reward models, and reinforcement learning on a real SO-101 arm."
date: 2026-03-13
tags:
  - reinforcement-learning
  - robotics
  - imitation-learning
authors:
  - name: Anton Wiehe
    url: https://notnanton.github.io
    affiliation: Pharos Labs / AdaLab
featured: true
thumbnail: /assets/img/robot-cube-thumb.jpg
giscus: true
bibliography: 2026-03-13-robot-learning-setup.bib
---

## Introduction
> **March 2026 snapshot.** This describes our setup, results, and plans as of March 2026. For newer work, see [Using video models to learn robot actions](/blog/2026/video-models-as-robot-policies/).

This post documents the technical setup behind our robot learning experiments, a two-person project I run with a friend at the [Attraktor](https://attraktor.org/) makerspace in Hamburg. It is meant as a standalone reference for the hardware, stack, and algorithms we use.

Our goal is to teach a cheap robot arm manipulation tasks with as little human effort as possible. So far, our actual manipulation results come from imitation learning, while our simpler RL runs are groundwork toward improving those policies online. Everything runs on a single-GPU workstation and a 120-euro arm.

<figure class="post-figure" data-zoomable>
  <img src="/assets/img/robot-cube.jpg" alt="The SO-101 arm at our workspace, ready for cube sorting." loading="lazy" />
  <figcaption>The SO-101 arm at our workspace, set up for cube sorting.</figcaption>
</figure>

For the full lab diary of how we got here (including the dead ends and debugging), see the [companion post](/blog/2026/robot-rl-experiments/).

## Results at a Glance
Here are the headline numbers from our March 2026 setup:

| Task | Policy | Training | Result |
|------|--------|----------|--------|
| Matchbox pick-and-place | ACT (bs=1, 100k steps) | 40 FPV demos | observed successful grasps |
| Cube sorting | ACT (bs=64, 10k steps) | 40 FPV demos | ~5/10 successes (informal recalled count) |
| Cube sorting | ACT (bs=1, 100k steps) | 40 FPV demos | 1/10 successes in earlier exploratory trials |
| Position holding (joints only) | SAC | online, real robot | reduced motion; reward near zero at ~800 env steps |
| Position holding + current penalty | SAC + weight norm | online, real robot | reward plateaued around ~1,600 env steps |

All of these come from small exploratory runs rather than formal benchmarks: the ~5/10 cube-sorting count is from memory, the earlier 1/10 was a rough baseline, and the RL step counts are from single observed runs.


## Hardware
### Robot Arm

The **SO-101** is an open-source arm with **5 arm DOF plus 1 gripper DOF** (6 servos total), built from 3D-printed parts, Feetech STS3215 servos, and a parallel-jaw gripper. It talks over a single USB-to-serial bus using the Feetech protocol.

Key properties:
- 6 controlled channels: `shoulder_pan`, `shoulder_lift`, `elbow_flex`, `wrist_flex`, `wrist_roll`, `gripper`
- Position control up to 30 Hz
- Motor-current readings from the `Present_Current` register (used as a rough load proxy for reward shaping and action attenuation; we do not have calibrated torque or force sensing)
- Cheap (~120 EUR in parts), with plenty of backlash and unit-to-unit mechanical slop

We call ours "shabby" for a reason. The imprecision makes it a fun testbed for learning under noisy mechanics, though how much transfers directly to stiffer arms with different dynamics is still an open question.

### Sensors

**Camera.** A single USB camera mounted on the wrist (first-person view / FPV), capturing 640×480 RGB at 30 fps. Images are downsampled to 128×128 for policy input (or 64×64 for some RL runs).

Going FPV-only is deliberate. Most tabletop setups rely on fixed external cameras that see the whole workspace, whereas with only a wrist camera the arm can only see what sits right in front of its gripper. Tasks like "find the object" end up needing memory or exploration, which is closer to what mobile manipulators face.

**Proprioception.** Six position channels (five arm joints plus the gripper) and six motor-current channels, read from the servo bus at the control rate. Units depend on the control interface and normalization, and the gripper channel is a jaw opening rather than a joint angle.

### Teleoperation

We collect demonstrations with a **leader-follower** setup: a human moves a second SO-101 arm (the leader) by hand, and the follower mirrors its joint positions in real time. Joint positions and camera frames are saved as a LeRobot dataset at 30 Hz, while our RL control loop runs at 10 Hz.

This gives kinematically natural demos without writing inverse kinematics or motion planners. The main catch is that you get no force feedback through the leader arm, so you cannot feel what the follower is pushing against.


## Software Stack
Everything sits on top of [**LeRobot**](https://github.com/huggingface/lerobot), HuggingFace's robot learning library. We keep a [fork](https://github.com/NotNANtoN/lerobot) on the `feat/human-reward-rl` branch adding:

- **Joint-space control** in the gym environment (the upstream path we started from only handled Cartesian end-effector control)
- **Delta action conversion** with linear interpolation for oversized demo steps
- **Reward classifier training and evaluation** from demonstration datasets
- **Human-in-the-loop keyboard rewards** during live RL
- **Motor-current load penalty and command attenuation**
- **XQC-inspired policy** (a local distributional SAC variant with batch and weight normalization; details below)
- **Combined Experience Replay** mixing recent transitions with the replay buffer
- **Rerun integration** for live visualization of images, actions, and metrics

Training and logging run on **PyTorch** and **Weights & Biases (W&B)**. For faster iteration on real hardware, we also wrote `minimal_rl.py`, a single-process SAC script that skips the distributed actor-learner stack and talks directly to the arm.


## Imitation Learning

We train visuomotor policies from demos using two architectures.

### ACT

**Action Chunking with Transformers** <d-cite key="zhao2023act"></d-cite> is a CVAE-based policy. During training, a latent encoder takes demonstrated action chunks and joint positions to infer a latent distribution. Separately, a ResNet encodes camera frames, and a transformer encoder fuses visual features, proprioception, and the latent code so the decoder can predict a *chunk* of future actions (typically 50–100 steps) in one pass. At inference, the latent encoder is dropped and the latent is fixed to zero.

Key details in our setup:
- Pretrained ImageNet ResNet backbone
- Works reasonably well with small datasets (40–100 demos)
- Predicts absolute joint positions
- Trained with L1 action reconstruction loss plus a weighted KL regularizer
- With `n_action_steps=50` and no temporal ensembling, the policy commits to ~5 seconds of open-loop action commands at 10 Hz (though the servos still run their own low-level position loops). Dropping `n_action_steps` to 5–10 refreshes observations much faster at the cost of more frequent inference.

### SmolVLA

**SmolVLA** <d-cite key="shukor2025smolvla"></d-cite> adapts a pretrained SmolVLM-2 vision-language model for robot control. Its SigLIP vision encoder and language-model layers process images, text instructions, and projected robot state, and a **Flow-Matching Transformer action expert** integrates a learned velocity field from noise into an action chunk.

Key details:
- Loading the pretrained VLM weights is essential; we accidentally trained from scratch for months and got near-random policies.
- The rectified-flow action head alternates cross-attention (to cached VLM features) and self-attention blocks. The [paper](https://arxiv.org/html/2506.01844v1#S4.SS3) and [official config](https://github.com/huggingface/lerobot/blob/main/src/lerobot/policies/smolvla/configuration_smolvla.py) default to `num_steps=10` Euler integration steps with feature caching. That integration step count is separate from `chunk_size` (predicted actions) and `n_action_steps` (executed actions before replanning).
- At ~450M parameters, it fits on consumer GPUs (and can even run on CPU).
- Designed for 512×512 images, though we often train at 128×128 to iterate faster.
- LoRA/PEFT fine-tuning works in principle, though our setup for it is still rough.
- In our runs, SmolVLA was fairly sensitive to hyperparameters, and we haven't isolated how much of its behavior comes from VLM pretraining versus architecture or training length.

### Training Details

| Setting | ACT | SmolVLA |
|---------|-----|---------|
| Learning rate | 1e-5 | 1e-4 |
| Batch size | 1–64 | 64 |
| Training steps | 10k–100k | 15k–200k |
| Image resolution | dataset native | 128×128–512×512 |
| Pretrained backbone | ResNet (ImageNet) | SmolVLM-2 |
| Action chunk length | 50–100 | 50 |

What stood out in our training runs:
- **Batch size and data exposure were confounded.** ACT at `bs=64` for 10k steps got around 5/10 on cube sorting versus 1/10 at `bs=1` for 100k steps. That's 640k sampled training examples versus 100k (with repeats), so these runs don't cleanly isolate batch size, training duration, or overfitting.
- **Overfitting shows up on small datasets.** With 40–100 episodes, validation error sometimes climbs while training loss keeps dropping (as in the plot below). That pushed us to add validation tracking, early stopping, and EMA weight averaging, though the exact sweet spot varies per run.
- **Training loss is only a rough diagnostic.** ACT's L1+KL loss and SmolVLA's flow-matching loss aren't on the same scale, and even within one model lower loss doesn't guarantee better rollouts. Comparing models fairly requires identical inference settings, preprocessing, and normalization, followed by real rollouts.
- **Single-frame FPV lacks context.** With `n_obs_steps=1`, the policy has no memory of what it just saw. We tried 16-frame context (~0.5 s at our 30 Hz recording rate), which still wasn't enough for search tasks; longer windows (2–5 s) or recurrent backbones like xLSTM are on our list to test.

<figure class="post-figure" data-zoomable>
  <img src="/assets/img/robot-rl/il-training-loss-comparison.png" alt="W&B training-loss curves for ACT and SmolVLA on cube sorting." loading="lazy" />
  <figcaption>W&B training-loss curves on the same 40-episode cube-sorting dataset. Three ACT runs (orange, green, red) plateau around 1.5–2.0 while SmolVLA (teal) drops near zero. Because ACT uses L1 + KL loss and SmolVLA uses flow matching, the raw curves are on different scales and cannot be compared directly.</figcaption>
</figure>

<figure class="post-figure" data-zoomable>
  <img src="/assets/img/robot-rl/il-validation-loss-overfitting.png" alt="Inference-time validation loss for a SmolVLA run on cube sorting." loading="lazy" />
  <figcaption>Validation loss (computed with inference logic instead of teacher forcing) for a SmolVLA cube-sorting run. Loss bottoms out around 60k steps (vertical line) and climbs past 80k, which led us to add early stopping and EMA weight averaging.</figcaption>
</figure>


## Reward Models

For RL, we combine three reward signals depending on the experiment.

**Learned reward classifier.** A ResNet-10 binary classifier trained on demo frames: we heuristically label the last N frames of each successful demo as `1.0` and earlier frames as `0.0`, using `pos_weight` for class imbalance. On visually distinct scenes (like a matchbox on a bag vs. an empty table), positive frames score around 0.7; in cluttered scenes, false positives climb quickly.

**Motor-current load penalty.** Since we don't have force or torque sensors, we penalize high motor current as a rough load proxy (bearing in mind that gravity, acceleration, friction, and gripping also draw current):

$$\text{penalty} = \text{scale} \cdot \log\left(1 + \exp\left(0.5 \cdot \left(\frac{\sum_i I_i^2}{1000} - 10\right)\right)\right)$$

where $I_i$ is the current on motor $i$ and `scale` is tunable. We can exclude the gripper servo so grasping isn't penalized.

**Human-in-the-loop rewards.** During live RL, an operator presses keys `0`–`9` for graded rewards (`0.0` to `0.9`) or `-` for punishment (`-0.5`), letting us shape behavior without training a visual reward model first.


## Reinforcement Learning
### SAC

Our baseline RL algorithm is **Soft Actor-Critic** <d-cite key="haarnoja2018sac"></d-cite>, jointly training:

- An **actor**: outputs a squashed Gaussian over delta joint actions
- A **twin critic**: two Q-networks taking the minimum to limit overestimation
- A **temperature** $\alpha$: automatically tuned toward a target entropy

On top of vanilla SAC we added:
- **Delayed policy updates** (TD3-style): updating the actor every 4 critic updates to let the critic settle
- **Weight normalization**: `minimal_rl.py` projects trainable Linear weights to unit norm after optimizer steps, skipping the actor and critic output heads (this differs slightly from our separate XQC policy below)
- **UTD ratio of 4**: 4 gradient steps per real-robot environment step to squeeze more learning out of slow hardware interaction

<figure class="post-figure" data-zoomable>
  <img src="/assets/img/robot-rl/rl-base-learning-curves.png" alt="SAC on real hardware: position holding with six position channels." loading="lazy" />
  <figcaption>First end-to-end SAC run on the real arm (position holding across all 6 channels). Reward (negative distance to home) approaches zero around 800 steps, Q-values settle near -150 to -200, the current-derived load trace stays around 0.5–1.5 (uncalibrated units), control holds at 6–8 Hz, and alpha drops from 0.20 to 0.12.</figcaption>
</figure>

<figure class="post-figure" data-zoomable>
  <img src="/assets/img/robot-rl/rl-weight-norm-learning-curves.png" alt="Position holding with weight normalization and current-based load penalty." loading="lazy" />
  <figcaption>Position holding after adding both weight normalization and the current-based load penalty. Reward is noisier with periodic dips and levels out near 1,600 steps, while Q-values sit around -5 to -8 and alpha falls more slowly. Because the reward and normalization changed together, these two runs aren't directly comparable and don't isolate either change.</figcaption>
</figure>

### Action Spaces

**Absolute vs. delta.** Demos store absolute joint targets, whereas our RL policy outputs small delta increments relative to the current position:

$$a_{\text{target}} = q_{\text{current}} + \text{tanh}(\pi(s)) \cdot \Delta_{\max}$$

with $\Delta_{\max} = \text{action\_scale\_per\_s} / \text{fps}$ (default `50 / 10 = 5.0` interface position units per step across all 6 channels).

**Demo conversion.** When seeding the replay buffer from demos, we convert absolute targets to deltas. Any transition larger than $\Delta_{\max}$ gets split into N sub-steps with linearly interpolated joint positions and repeated (zero-order-hold) camera frames. Those intermediate transitions are synthetic, which keeps action magnitudes consistent at the cost of freezing the camera image across split steps.

### Controller and Compliance

Early RL exploration can easily strain cheap servos. To soften commands under load, we swapped direct position commands for a **low-gain PI controller** plus current-based attenuation. These are simple load-limiting heuristics under human supervision, so we always keep a hand near the kill switch.

**PI Compliance.** The controller computes error between target and actual position and applies a low-gain proportional-integral update so motions are less snappy (though sustained error can still wind up the integral term).

**Current-Aware Action Limiting.** Two extra guards sit in the environment wrapper:
- **Proactive:** every RL delta is clamped to $\pm 5$ position units per step.
- **Reactive:** when live motor current crosses a threshold, commanded motion gets scaled down. Moves toward the home pose bypass attenuation so the arm can back out of gravity-loaded poses (though depending on contact geometry, moving toward home can occasionally push into an obstacle instead).

Because both sit in the environment loop, they directly alter the transitions the policy experiences while the current penalty supplies the learning signal.

### Human-in-the-Loop Rewards

During live RL, pressing number keys sends immediate rewards to the current transition:

| Key | Reward |
|-----|--------|
| 0–9 | 0.0 to 0.9 (graded) |
| - | -0.5 (punishment) |

Human rewards add onto whatever automated signal (current penalty or classifier) is active. In practice, keeping operator timing and scoring consistent is the main challenge.

### XQC

**XQC: Well-conditioned Optimization Accelerates Deep Reinforcement Learning** <d-cite key="palenicek2026xqc"></d-cite> ([paper](https://arxiv.org/html/2509.25174v2), [official code](https://github.com/danielpalenicek/xqc)) builds on SAC and **Cross-Q** <d-cite key="bhatt2024crossq"></d-cite>, keeping target critics while conditioning optimization with:
- **Target networks** for bootstrapping (unlike original Cross-Q, which drops them)
- **Batch Normalization (BN)** on critic inputs and hidden layers, using a joined current/next-state-action forward pass for BN statistics
- **Weight Normalization (WN)** projecting incoming weight vectors to unit norm after optimizer steps (including output kernels by default)
- **Distributional critic (C51-style)** outputting a 101-atom categorical return distribution trained with cross-entropy against a projected Bellman target

We have an XQC-inspired policy implemented in our fork (`XQCConfig` with 101 atoms on `[-5, 5]` and `weight_normalize_` over all trainable `nn.Linear.weight`, including output heads, plus eval-mode switching in `select_action` for single-step BN inference). By contrast, our standalone `robot/minimal_rl.py` sticks to twin scalar MSE critics and skips `mu`, `log_std`, and `head` layers during weight projection. We have only tested the full XQC policy in simulation so far and haven't validated it on the real arm yet.


## Experimental Settings

We've been building bottom-up, validating the simplest real-robot RL loops before tackling full visual manipulation.

**Imitation learning task: pick and place.** Pick up a cube or matchbox and place it at a target spot using 40–100 teleoperated FPV demos. This is our main benchmark for ACT and SmolVLA.

**RL task 1: Position holding (joints only).** Reward is negative distance to a home pose across the 6 position channels, with no camera. Early in the run the arm flailed around, then settled into holding position with reward near zero around 800 steps. Since the servos' internal controllers already hold setpoints, we still need a zero-delta baseline to measure how much the learned policy contributes, but the run verified our whole SAC-to-hardware loop end to end.

**RL task 2: Current-penalized position holding (joints only).** Same task plus the motor-current penalty, plateauing around 1,600 steps. Watching exploration push the servos hard on this task is what led us to add the low-gain PI controller and current attenuation.

**Planned next RL tasks:**
- Position holding with wrist-camera input as a stepping stone to visual RL
- Vision-based pick and place, combining an IL policy with online RL via ResFiT or direct fine-tuning


## Open Problems

What we planned to tackle next from March 2026, roughly in priority order:

**Residual fine-tuning (ResFiT).** Freeze a pretrained IL policy and train a small residual SAC policy on top so RL only needs to fix systematic errors. In the paper, ResFiT took a base ACT policy on a dexterous humanoid woolly-ball task from 14% to 64% success in 134 autonomous rollouts (~15 minutes of execution) <d-cite key="ankile2025resfit"></d-cite>.

**RL with visual observations.** Our RL runs so far only use joint positions. Adding visual encoders to the actor and critic (likely with DrQ-style augmentations and more data) is the main jump needed to bring RL to real manipulation.

**Temporal context for FPV.** One wrist-camera frame misses too much context. We want to compare stacking longer frame windows, recurrent models like xLSTM (which keep inference cost bounded even if practical memory is still finite), or an explicit spatial memory.

**Hierarchical RL.** To handle sparse rewards over longer horizons, we've been sketching a two-level manager/worker setup where a high-level policy picks discrete goal codes every K steps for a low-level worker trained on dense goal-reaching rewards, plus hindsight relabeling.

**Better reward models.** The binary ResNet classifier is too brittle on cluttered scenes. Better options include dense visual features (color histograms, optical flow), active human querying on uncertain frames, or combining vision with proprioception and motor current.
