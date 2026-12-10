---
title: Using video models to learn robot actions
description: Offline experiments with Cosmos and LTX video features, task video fine-tuning, and representation distillation for an SO-101 robot.
date: 2026-08-29
tags:
  - robotics
  - video-models
  - world-models
  - imitation-learning
authors:
  - name: Anton Wiehe
    url: https://notnanton.github.io
    affiliation: Pharos Labs / AdaLab
featured: true
thumbnail: /assets/img/video-vam/lora-ep19-contact-sheet.png
---

Can pretrained video models help a robot learn actions from a few dozen demonstrations? Since video models are trained to predict how scenes evolve, I wanted to see if their internal features carry over well to action prediction. I tested NVIDIA Cosmos-Predict2 2B and Lightricks LTX-2.5 as feature extractors for an SO-101 arm learning to pull a cube out of a box, all on a single RTX 4090.

So far I have only evaluated predicted actions offline on held-out recordings; real-robot success rates are still to come. The code builds on [LeRobot](https://github.com/huggingface/lerobot) and [mimic-video](https://github.com/mimic-video/mimic-video). Upstream mimic-video pairs a video world model with a flow-matching DiT action decoder trained from scratch (World2Action). Generating future video clips is handy for sanity-checking what the backbone knows, though the actual policy skips video generation and reads internal features straight from a single forward pass.

<figure class="post-figure">
  <video controls loop muted playsinline preload="metadata" width="1920" height="544" poster="/assets/img/video-vam/cosmos-ep19-three-way.jpg">
    <source src="/assets/video/video-vam/cosmos-ep19-three-way.mp4" type="video/mp4">
  </video>
  <figcaption>Left: base Cosmos. Center: video-LoRA Cosmos. Right: recorded ground truth. Both models get the same five RGB frames and roll out 5.6 seconds of future video via repeated denoising. Shown on episode 19 from the training split.</figcaption>
</figure>

## Data and measurement

All runs use [hubnemo/cube_out_of_box_dataset (v1, pinned to revision 243370c3c08bcbd860133c4a0d658ea7c1d2e77e)](https://huggingface.co/datasets/hubnemo/cube_out_of_box_dataset/tree/243370c3c08bcbd860133c4a0d658ea7c1d2e77e). It has 40 episodes: 32 for training (0–31) and 8 for validation (32–39). Evaluation runs over 88 sampled observation windows with a 30-step action horizon and single-camera 480×640 input at 10 Hz.

I score policies by masked global aggregate RMSE over valid action targets (lower is better). Because this mixes five joint angles with a 0–100 gripper channel, the number is an aggregate error across channels rather than degrees. A few runs also differed in preprocessing or evaluation details, so treat the table below as an experiment log rather than a strict leaderboard.

## From video features to actions

In the diagram below, `T` is the number of VAE latent frames. Both Cosmos paths use the same video-LoRA backbone, with different input lengths and feature pooling.

<figure class="post-figure">
  <iframe src="/assets/interactive/cosmos-feature-paths.html" title="Interactive Cosmos feature paths: reference T=16 and proposed T=2" width="1200" height="800" loading="lazy" style="display:block;width:100%;height:800px;border:1px solid var(--color-border);border-radius:12px;background:#fff"></iframe>
  <figcaption>Switch paths to trace the layer-20 readout into SmolExpert. Both undistilled paths share the same video-LoRA weights, with T=2 dropping the 14 latent noise slots (and changing spatial pooling). Timings reflect feature extraction only. <a href="/assets/interactive/cosmos-feature-paths.html" target="_blank" rel="noopener">Open the interactive figure full size.</a></figcaption>
</figure>

To map video features to robot actions, I compared two action heads:
1. **World2Action**: the native mimic-video head, a flow-matching Diffusion Transformer trained from scratch with cross-attention to the video tokens.
2. **SmolExpert**: an action head initialized from SmolVLA's pretrained action expert. It reads visual features via prefix key/value attention, combines them with current joint state, and predicts a 30-step action chunk with flow matching.

To iterate faster on the heads, I freeze the video backbone and cache its features to disk before training. That saves time during experiments, though on the real robot you still pay feature extraction latency every control cycle. LTX uses a separate extractor tapping block 34.

## Recorded results

| Configuration | Aggregate RMSE |
|---|---:|
| Repeat current joint state | 18.86 |
| SmolVLA, train-only normalization | 14.93 |
| Frozen Cosmos + World2Action (mimic-video from-scratch DiT) | 14.51 |
| Frozen Cosmos + SmolExpert (SmolVLA pretrained head) | 13.65 |
| Video-LoRA Cosmos, T=16 + SmolExpert | 13.06 |
| Video-LoRA Cosmos, T=2 + SmolExpert | 13.74 |
| Frozen LTX-2.5 + SmolExpert | 13.84 |

Two effects are worth separating here. First, on identical frozen Cosmos features, swapping mimic-video's from-scratch World2Action head for the pretrained SmolExpert head dropped RMSE from 14.51 to 13.65 and reached its best checkpoint in about 2.5 hours of head training.

Second, I tried adapting the video backbone to the task first by training a video-prediction LoRA, freezing it, and then training SmolExpert on top. That brought RMSE down to 13.06. The caveat is that a later frozen-Cosmos run using causal-prefix VAE encoding scored 13.81 instead of the earlier 13.65, so preprocessing differences muddy how much of that gap comes purely from the LoRA.

I also tried one joint video/action co-training run and it did poorly. That only tells me that specific setup didn't work well; I wouldn't rule out co-training in general, or claim smaller models have a broad sample-efficiency edge from these runs alone.

## What got faster

Cutting the latent length from T=16 to T=2 dropped Cosmos feature extraction from 1,163 ms to 204 ms (5.7× faster), at the cost of 0.68 higher RMSE (13.06 → 13.74). Keep in mind that pooling and feature context also changed between the two paths, and extraction time is only part of full end-to-end policy latency.

On cached features, the T=2 head reached its best checkpoint in about 46 minutes (excluding feature extraction and video-LoRA pretraining).

<figure class="post-figure" data-zoomable>
  <img src="/assets/img/video-vam/cosmos-t16-t2-training.svg" alt="Two stacked panels comparing validation action RMSE for T=16 and T=2 against optimizer steps and elapsed head-training loop time." loading="lazy">
  <figcaption>Two archived single-seed W&B runs using the same video-LoRA backbone, batch size 8, and 88 held-out windows: T=16 with pool2 (blue) vs. T=2 unpooled (orange). Validation action RMSE is plotted against optimizer steps and elapsed head-training time on cached features.</figcaption>
</figure>

The T=2 head stepped faster, though it didn't beat T=16 to every error threshold in wall-clock time. Faster extraction should also cut cache-building time, though I didn't log directly comparable cache-build totals for those runs.

For CPU-streamed LTX, shrinking the latent sequence from 8 frames to 2 barely moved the needle (1,243 vs. 1,228 ms). Moving to GPU-resident INT4 got extraction down to 780 ms, though I haven't evaluated downstream action accuracy on the quantized features yet.

## Representation distillation

To keep the fast T=2 path while recovering some of T=16's accuracy, I also tried distilling T=16's internal features directly into T=2:

- A frozen T=16 teacher takes the same five-frame causal RGB input as the T=2 student, runs its full-context pass, and saves layer-20 features from the **first two conditioning slots** as targets.
- The student trains LoRA adapters in blocks 0–19 to match those cached teacher features with MSE and cosine-similarity losses.
- I then freeze the student, cache its features, and train the action head as before.

Early distillation runs improved action prediction, though I want matched re-evaluations before putting a number in the table. My first attempts had a four-frame offset bug between teacher and student windows, and I also tweaked the targets and auxiliary readout head at the same time, so I can't yet tell which piece mattered most.

## Limits and next tests

All of this is on a single task and a 40-episode dataset. Posture and session statistics also shift around episodes 20–24 (possibly from an operator change or recalibration), and the validation split sits after that shift, so model rankings could move on a cleaner split.

Next up are matched evaluations and actual rollouts on the SO-101, including responsive replanning with real-time chunking so inference overlaps with execution. Smoother chunk transitions should help on hardware, but the real test is whether the arm actually gets the cube out of the box.
