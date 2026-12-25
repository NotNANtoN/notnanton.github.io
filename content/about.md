---
subtitle: "Co-Founder of <a href='https://www.pharos-labs.com'>Pharos Labs</a> and <a href='https://adalab.ai'>AdaLab</a>. Working on medical AI, robot learning, and LLM pretraining."
profile:
  image: /assets/img/prof_pic.jpg
  circular: true
  more_info: "<p>Hamburg, Germany</p>"
---

I'm an AI researcher and co-founder based in Hamburg, splitting my time between medical AI software, real-robot manipulation, and LLM pretraining.

At the [Attraktor](https://attraktor.org/) makerspace, a friend and I train a low-cost SO-101 arm on [LeRobot](https://github.com/huggingface/lerobot) using imitation learning (ACT, SmolVLA), online reinforcement learning with human feedback, and more recently pretrained video models as policy backbones. I've been writing up the [technical setup](/blog/2026/robot-learning-setup/), a [seven-month lab diary](/blog/2026/robot-rl-experiments/), and our [video-model experiments](/blog/2026/video-models-as-robot-policies/).

More recently, I've also been working on LLM pretraining, exploring float-master-free 1.58-bit ternary training with signed integer conviction counters (Notch, write-up coming soon).

For my day job, I co-founded [Pharos Labs](https://www.pharos-labs.com), where I lead engineering and AI for Regulaido. It's a workspace for medical writers handling regulatory documents where every generated claim links straight back to its source passage. Earlier I co-founded [AdaLab](https://adalab.ai), where our ICU prediction models were published in *Brain* and we built Plazmapunk, a music video generator that passed 100,000 creators.

<img class="float-img" src="/assets/img/robot-arm.svg" alt="Curious robot arm" />

The problem that keeps pulling me back is how to build agents that actually adapt on their own: curiosity-driven exploration, self-generated goals, and architectures that keep learning from real interaction on messy hardware.
