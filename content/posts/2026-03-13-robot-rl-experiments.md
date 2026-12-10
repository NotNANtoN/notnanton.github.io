---
title: "Robot RL: From Demonstrations to Online Learning on a Real SO-101"
description: Seven months of building a real-robot learning pipeline on a cheap SO-101 arm, including the bugs, dead ends, and what actually worked.
date: 2026-03-13
tags:
  - reinforcement-learning
  - robotics
authors:
  - name: Anton Wiehe
    url: https://notnanton.github.io
    affiliation: Pharos Labs / AdaLab
featured: true
thumbnail: /assets/img/robot-matchbox-thumb.jpg
giscus: true
bibliography: 2026-03-13-robot-learning-setup.bib
---

## Overview
> **March 2026 snapshot.** This diary covers our setup, observations, and plans as of March 2026. For newer work, see [Using video models to learn robot actions](/blog/2026/video-models-as-robot-policies/).

This is a lab diary covering about seven months of trying to get a cheap robot arm to learn manipulation tasks. I wanted an honest record of the bugs, dead ends, and things that eventually worked for anyone building a similar real-robot setup.

I build this together with a friend at the [Attraktor](https://attraktor.org/) makerspace in Hamburg ("we" below means the two of us; "I" marks the parts I worked on solo). For a cleaner technical breakdown of the hardware, stack, and algorithms, see the [companion setup post](/blog/2026/robot-learning-setup/).

Long term, I want language-guided goal setting where the arm learns new tasks quickly. Our first concrete target was tiny: pick up a matchbox and put it somewhere else. Even that took months of yak-shaving.

**Where things stood in March 2026:**
- Imitation learning produces working pick-and-place policies on the real arm, though success is still inconsistent.
- Simple proprioceptive RL (holding a home pose) learns to stop flailing and stay put, which validates the hardware loop even though we haven't reached RL-based manipulation yet.
- Vision-based RL and residual fine-tuning of our IL policies were next in line. See the [results table](/blog/2026/robot-learning-setup/#results-at-a-glance) in the setup post.

<figure class="post-figure">
  <video autoplay loop muted controls playsinline preload="metadata">
    <source src="/assets/video/robot-matchbox.webm" type="video/webm">
  </video>
  <figcaption>The SO-101 picking up a matchbox during one of our first working imitation learning runs.</figcaption>
</figure>

Everything builds on [LeRobot](https://github.com/huggingface/lerobot), with heavy changes in our [fork](https://github.com/NotNANtoN/lerobot) (`feat/human-reward-rl` branch) for joint-space control, delta action conversion, keyboard reward feedback, motor-current attenuation, and RL experiments.


## Hardware and Software

- **Robot**: SO-101 follower arm ("shabby"), 5 arm DOF + 1 gripper DOF (6 Feetech STS3215 servos)
- **Teleoperation**: SO-101 leader arm for collecting demos
- **Camera**: Single wrist-mounted camera (FPV), 640×480 downsampled to 128×128
- **Compute**: Single NVIDIA GPU for training, robot control on CPU
- **Framework**: LeRobot (fork), PyTorch, W&B for logging
- **Location**: [Attraktor](https://attraktor.org/) makerspace in Hamburg


## Timeline
### Aug–Sep 2025: Getting started with IL

We started at Attraktor trying to get imitation learning running on the matchbox task. The first few weeks went almost entirely into fighting tooling:

- Dataset recording worked, except for swapped channel orders, corrupted episodes (40 episodes recorded, only 3 MP4s on disk), and manual version tagging.
- Our first reward classifier trained cleanly but threw constant false positives.
- ACT trained fine, then crashed on the arm because of hardcoded feature dimensions (6 position inputs vs. 12 when velocities were enabled).
- Pulling upstream LeRobot broke things again because `gym_manipulator.py` only supported end-effector control, not joint space.

By September we had **SmolVLA** <d-cite key="shukor2025smolvla"></d-cite> and **ACT** <d-cite key="zhao2023act"></d-cite> training on 40 FPV episodes. Below 500 steps nothing moved; past 1,000 steps both started reacting to the matchbox. SmolVLA at 10k steps even grasped and placed it once, though it looked mostly lucky.

### Oct–Nov 2025: First RL attempts and overfitting

In October we tried RL for the first time and immediately blew up RAM due to duplicate image buffers in LeRobot's replay path. Even after cutting the dataset by 8×, the actor script still crashed the machine.

On SmolVLA, we had `n_action_steps=50`, which meant ~5 seconds before replanning at our 10 Hz control rate (~1.7 s at the 30 Hz recording rate). Dropping it to 5–10 made the arm noticeably more reactive at the cost of running inference more often.

Early IL runs made small batches look better:
- 200k steps SmolVLA (`lr=1e-4`, `bs=64`): overfit badly, repeating motions without reacting to the camera
- 200k steps ACT (`lr=1e-5`, `bs=64`): poor rollouts
- 100k steps ACT (`lr=1e-5`, `bs=1`): first decent FPV policy that reliably grasped the matchbox

Then in November an informal test flipped that impression: `bs=64` ACT at 10k gradient steps got roughly 5/10 on cube sorting versus 1/10 for `bs=1` at 100k steps. Those counts are from memory on small trial sets, and `64 × 10k = 640k` sampled examples versus `100k` confounds batch size with data exposure, so we can't blame one factor alone. Still, taking SmolVLA out to 500k steps clearly made later checkpoints worse than 100k.

The setup post has the [training-loss curves](/blog/2026/robot-learning-setup/#training-details) for these runs.

<figure class="post-figure" data-zoomable>
  <img src="/assets/img/robot-rl/il-validation-loss-overfitting.png" alt="Validation loss for a SmolVLA run." loading="lazy" />
  <figcaption>Validation loss for a SmolVLA cube-sorting run. Loss bottoms out near 60k steps (vertical line) and climbs past 80k, which led us to add validation checkpointing, early stopping, and EMA weight averaging.</figcaption>
</figure>

This was also when the narrow wrist-camera view kept biting us. We tried feeding ~16 past frames (~0.5 s at 30 Hz), which was all our GPU could fit, and suspected we might eventually need 2–5 seconds of temporal context to handle searching for objects.

Around the same time we set up W&B logging and added inference-time validation loss tracking so we weren't staring blindly at training loss (keeping in mind that raw losses across different architectures still aren't directly comparable).

### Nov 2025: The pretrained weights bug

By late November I was really frustrated. Months in, SmolVLA still wasn't performing consistently, and the PEFT policy kept outputting actions right around the default calibration pose. Digging in revealed an embarrassing bug: we had been training SmolVLA completely from scratch without loading the pretrained VLM weights for months.

Once we fixed that, we recorded a bigger dataset (nearly 100 episodes of 4-cube sorting) and turned on early stopping with EMA weight averaging.

### Jan 2026: Resetting our priorities

After a holiday break, we narrowed down what to tackle next:
- Fix the broken 16-frame observation window
- Get RL working with a pretrained policy and human-in-the-loop rewards
- Decide between a learned reward classifier and direct human feedback

### Jan–Feb 2026: First working RL

Late January finally brought movement on simple RL runs:
- The ResNet reward classifier still gave too many false positives in cluttered scenes.
- We added motor-current readings (excluding the gripper) as a negative load penalty. Current is only a rough proxy for load rather than calibrated torque or contact force, so treat any "torque" labels in our plots and code that way.
- We added UMAP plots of visited states to see what the policy was exploring.

We also went through the **ResFiT** paper (Ankile et al. 2025) <d-cite key="ankile2025resfit"></d-cite> and listed the pieces we wanted to steal: n-step returns, a higher UTD ratio (we were sitting around ~0.2 effective while training at 2 Hz and acting at 10 Hz), delayed policy updates, and DrQ image augmentations.

In a late-night session on February 13 we sketched out our ResFiT plan: freeze the IL policy, let SAC learn residual deltas bounded to 20% of action range, use a shallow ViT with DrQ augmentations and LayerNorm in the critic, update the actor every 2–8 critic steps, and mix 50/50 expert and online data. Seeing ResFiT take an ACT policy from 14% to 64% success in 134 online rollouts (~15 minutes on real hardware, starting from ~1,000 demos) made this our main bet.

I also went to the Mannheim RL Workshop 2026, which helped clarify how I think about RL codebases: separating the core algorithm (like the replay buffer) from stabilization tricks (like target networks). I also chatted with folks from Jan Peters' group in Darmstadt and picked up the idea of using future state entropy for exploration.

### Feb–Mar 2026: Minimal RL and compliance

LeRobot's distributed actor-learner setup had too many moving parts to debug quickly, so I wrote `minimal_rl.py`: a ~1,000-line single-process SAC script that talks straight to the arm.

I started with the dumbest possible task: hold the home pose using only the 6 position channels (no camera) and negative distance as reward. In the run below, the arm moved around wildly at first and then settled into holding home over ~800 steps. That was enough to prove the real-robot training loop worked end to end, though we still need a zero-delta baseline since the servos' internal controllers already hold setpoints on their own.

<figure class="post-figure" data-zoomable>
  <img src="/assets/img/robot-rl/rl-base-learning-curves.png" alt="A selected position-holding RL run on the real robot." loading="lazy" />
  <figcaption>A position-holding run from minimal_rl.py on the real arm: reward approaches zero over ~800 steps, Q-values settle around -200, the motor-current load trace (labelled torque) stays moderate, control runs at 6–8 Hz, and entropy alpha decreases.</figcaption>
</figure>

Next I added the motor-current penalty. The policy learned to hold home with low penalty, and watching exploration push hard against joint limits convinced me we needed better load protection before letting RL explore freely.

In early March I added a **low-gain PI controller** plus current-based command attenuation and per-step delta clamping. These heuristics cut down aggressive motion and high current spikes during supervised runs (though they are simple software guards under human supervision, not calibrated force control).

I also tried adding an **XQC**-inspired weight-projection step <d-cite key="palenicek2026xqc"></d-cite> (projecting Linear weights onto the unit sphere after each gradient step) alongside TD3-style delayed policy updates (actor every 4 critic steps). Training looked calmer with both turned on, though I changed them together and haven't ablated which one helped more, and this standalone tweak is much simpler than full XQC.

<figure class="post-figure" data-zoomable>
  <img src="/assets/img/robot-rl/rl-weight-norm-learning-curves.png" alt="Position holding with weight projection, delayed policy updates, and a motor-current penalty." loading="lazy" />
  <figcaption>Position holding with weight projection, delayed policy updates, and the motor-current penalty. Reward dips occasionally and levels out around 1,600 steps, with current penalty near zero and Q-values around -5 to -8 (not directly comparable to the earlier run since both reward and architecture settings changed).</figcaption>
</figure>

From there, the plan was to add wrist-camera input to simple RL tasks before trying online RL on real pick-and-place.


## The Pipeline

Our full pipeline has three stages, though in March 2026 I spent almost all my time iterating on stage 3 in `minimal_rl.py`.

### Step 1: Demonstration Collection

Leader-follower teleoperation records joint positions, wrist-camera frames, and timestamps as LeRobot episodes (details in the [setup post](/blog/2026/robot-learning-setup/#teleoperation)).

Recording hotkeys:
- **Right Arrow**: save episode
- **Left Arrow**: discard and re-record
- **Escape**: stop

### Step 2: Reward Labeling and Classifier Training

A post-processing script labels terminal frames of successful demos to train a reward classifier. Because the classifier alone was noisy, we paired it with human keyboard rewards and the motor-current penalty; see [Reward Models](/blog/2026/robot-learning-setup/#reward-models).

### Step 3: Reinforcement Learning

Two ways to run it:

**Distributed (LeRobot's actor-learner)**: the actor runs on the robot and streams transitions over gRPC to a separate SAC learner. Having two processes and gRPC in the loop made bugs much harder to trace.

**Minimal single-process (`minimal_rl.py`)**: everything runs in one Python script, which made debugging dramatically faster. See [Reinforcement Learning](/blog/2026/robot-learning-setup/#reinforcement-learning) for the full algorithm details.


## Current Setup — Minimal RL

Configuration of `minimal_rl.py` as of March 2026:

| Parameter | Value | Notes |
|-----------|-------|-------|
| FPS | 10 | Control loop frequency |
| Learning rate | 3e-4 | Adam, shared across networks |
| Batch size | 64 | |
| Buffer size | 10,000 | Simple deque |
| Discount | 0.99 | |
| Tau | 0.005 | Soft target update rate |
| UTD ratio | 4 | Critic updates per env step |
| Warmup | 50 steps | Random actions before learning |
| Episode length | 200 steps | Max steps per episode |
| Policy delay | 4 | Actor update every 4 critic updates |
| Weight norm | On | XQC-inspired unit-sphere projection |
| Batch norm | Off | Separate XQC implementation, not used in `minimal_rl.py` |
| Reward norm | Off | Running mean/std still buggy |
| Mixed precision | bf16 | On CUDA |

The network is tiny: a 256-dim encoder (Linear + LayerNorm + ReLU), a 2-layer actor MLP outputting tanh-squashed Gaussian actions, and twin 2-layer critic MLPs. The 6 position inputs (5 arm joints + gripper) are normalized to `[-1, 1]`. Camera input is wired up as an option, though I kept it off while debugging the proprioceptive loop.

Reward at that point was `reward = -distance_to_home / 100 - torque_penalty`, where `torque_penalty` is our motor-current softplus penalty: `scale * log(1 + exp(0.5 * (sum_I_squared/1000 - 10)))`.

On `Ctrl+C`, the script automatically saves:
- Learning curves (reward, Q-values, current load proxy, entropy temperature)
- Heatmaps of critic Q-values and actor outputs across joint space
- UMAP plots of visited states using policy distribution distances


## Key Technical Decisions
Most of our choices came down to keeping the servos intact, making every hardware step count, and keeping debugging simple:

- **Delta actions + interpolation:** keep per-step commands small and split large demo jumps when seeding replay; see [Action Spaces](/blog/2026/robot-learning-setup/#action-spaces).
- **Current penalty + command limits:** penalize high motor current and attenuate commands under load; see [Reward Models](/blog/2026/robot-learning-setup/#reward-models) and [Controller and Compliance](/blog/2026/robot-learning-setup/#controller-and-compliance).
- **Weight projection:** unit-norm projection to stabilize low-data updates; see [XQC](/blog/2026/robot-learning-setup/#xqc).
- **Human keyboard rewards:** fast shaping whenever the visual classifier misfires; see [Human-in-the-Loop Rewards](/blog/2026/robot-learning-setup/#human-in-the-loop-rewards).


## What Worked and What Didn't

**Worked well:**
- **Leader-follower teleoperation:** reliable and easy to pick up.
- **Small ACT policies (`bs=1`, 100k steps):** got us our first real matchbox grasps, even though later runs found faster configs.
- **Delta action interpolation:** necessary to feed IL demos into a delta-action RL buffer.
- **Minimal single-process RL:** cut debugging turnaround dramatically compared to distributed gRPC.
- **Weight projection + delayed policy updates:** runs looked steadier together (still need to test each one solo).
- **Motor-current penalty, attenuation, and low-gain PI control:** noticeably reduced servo strain during supervised exploration.

**Still in progress:**
- **Reward classifier:** works on high-contrast scenes, gets noisy when the table is cluttered.
- **Batch normalization in RL:** implemented in our separate XQC policy (with eval mode for single-step inference), still waiting for real-robot testing.
- **Reward normalization:** running mean/std still needs debugging.
- **RL with vision:** IL uses the wrist camera fine, but we haven't gotten visual RL working on the arm yet.

**Didn't work well:**
- **SmolVLA from scratch:** accidentally skipped pretrained weights for months.
- **Over-training on small IL datasets:** long runs (e.g., 500k steps) degraded later checkpoints.
- **Distributed actor-learner:** too much overhead when you just need to debug basic hardware loops.


## What's Next

**Immediate (as planned in March 2026):**
- **ResFiT (residual fine-tuning):** freeze a pretrained ACT or SmolVLA policy and train small SAC residuals on top.
- **XQC on real hardware:** test our separate categorical-critic + batch-norm implementation on the physical arm ([implementation notes](/blog/2026/robot-learning-setup/#xqc)).
- **Visual RL tasks:** move from joint-only position holding to camera-conditioned manipulation (matchbox grasp, cube sorting).

**Medium-term:**
- **Hierarchical RL:** test a two-level manager/worker setup with discrete goal codes, dense worker rewards, and hindsight relabeling for sparse-reward tasks.
- **Temporal context for FPV:** try xLSTM or longer frame windows so the wrist-camera policy has memory across steps.
- **Better reward signals:** explore dense visual features (color histograms, optical flow) and active human querying on ambiguous frames.

**Longer-term:**
- **Mannheim RL Workshop 2027:** aiming for a poster or talk on the real-robot RL pipeline.
- **Language-conditioned goal setting:** the original dream of telling the arm what to do in plain language and having it learn quickly.
