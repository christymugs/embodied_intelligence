# Embodied Intelligence: Evolving Robots That Learn

**What happens if you evolve robot bodies for how well they *learn*, instead of how well they finally perform?**

<p align="center">
  <img src="experiments/dissertation_figures/champion_run29_preview.gif" width="400" alt="An evolved five-limb robot walking in MuJoCo">
  <br>
  <em>A five-limb body evolved for learnability. It stays up for the full episode and travels about 12 m.</em>
</p>

Two robots can reach the same final score even though one needed far more training. This project makes that difference the evolutionary objective. It evolves robot bodies in MuJoCo, trains a new controller for each one with reinforcement learning, and compares two ways of choosing which bodies survive:

- **Learnability:** how much, and how early, the controller improves during training
- **Final performance:** the score at the end of training

This was my MSc research project at Queen Mary University of London.

## Results

Four runs, two per objective. Each evolved 96 bodies for 50 generations, with 200,000 PPO training steps per body.

| Run | Selected on | Seed | Best fitness | Champion's limbs | Champion's behaviour |
|---|---|---|---:|---:|---|
| `run29` | Learnability | 0 | 555.01 | 5 | **Walks the full 2,500-step episode** |
| `run32` | Learnability | 1 | 44.34 | 5 | Falls after about 30 steps |
| `run31` | Final performance | 0 | -0.87 | 2 | Falls after about 17 steps |
| `run33` | Final performance | 1 | -0.91 | 2 | Falls after about 16 steps |

The two objectives use different scales, so compare the bodies and behaviour across objectives, not the fitness values.

![Best and mean fitness per generation for all four runs](experiments/dissertation_figures/figure1_fitness_trajectories.png)

**What happened.** Selecting on final performance collapsed to the smallest possible body in both runs. A likely reason is that when almost every body falls over, final scores are nearly identical, so the penalty on extra actuators decides the winner. Selecting on learnability kept five-limb bodies in both runs, and one of them learned to walk.

**What this doesn't show.** With two seeds per objective, one training seed per body and flat terrain only, these results are suggestive, not conclusive. Only one of the two learnability runs produced a walker, and the experiment does not establish that the evolved bodies learn faster in general.

## How it works

```
        ┌──────────────── outer loop: evolution ────────────────┐
        │                                                       │
     genome ──► robot body ──► MuJoCo ──► train PPO ──► learning curve
        ▲                               (inner loop)            │
        │                                                       ▼
      mutate ◄──────────── select the best ◄──────────── fitness score
```

1. **Body.** Each genome is a tree of up to 12 capsule-shaped limbs. Limb sizes, joints and attachment points all evolve.
2. **Training.** Each body gets its own controller, trained from scratch, so its learning curve isn't helped by what another body learned.
3. **Scoring.** The learning curve becomes a fitness score, less a penalty for each actuator.
4. **Selection.** Tournament selection with elitism picks the parents, and mutation creates the next generation.

### Fitness measures

| `--metric` | What it measures |
|---|---|
| `auc` (default) | Learnability: average improvement over the untrained score across training |
| `final` | Score at the end of training |
| `steps_to_threshold` | Training steps needed to reach 60% of the body's best improvement |

For learnability, the untrained score is floored at -50. In an earlier run (`run27`), fitness doubled only because the untrained scores kept getting worse, while no real walking was learned. The floor limits that loophole but does not remove it completely.

## Getting started

```bash
git clone https://github.com/christymugs/embodied_intelligence.git
cd embodied_intelligence
python3 -m venv .env
source .env/bin/activate
pip install -r requirements.txt
```

Check that everything works:

```bash
python -m tests.test_pipeline              # build and simulate a body
python -m scripts.run_evolution --smoke    # tiny run; overwrites experiments/smoke
```

### Watch the walking robot

```bash
python -m scripts.visualizer --run experiments/run29_backup --gen 49 --horizon 2500
```

On macOS, use `mjpython` instead of `python` for this command.

### Run your own evolution

```bash
python -m scripts.run_evolution \
    --population 16 --generations 20 --lifetime-steps 100000 \
    --workers 8 --out experiments/my_run

python -m scripts.plot_run --run experiments/my_run
```

<details>
<summary><strong>Settings used for the four main runs</strong></summary>

```bash
python -m scripts.run_evolution \
    --population 96 --generations 50 \
    --lifetime-steps 200000 --eval-every 5000 --eval-seeds 1 \
    --complexity-weight 1.0 --workers 96 \
    --metric auc --seed 0 --out experiments/my_run
```

Use `--metric final` for the final-performance runs, and `--seed 1` for the second seed. Each run took roughly 2 to 3 hours with 96 workers. The full settings are in each run's `run_manifest.json`.

</details>

## Project structure

| Folder | Contents |
|---|---|
| [`morphology/`](morphology) | Robot genome and MuJoCo model builder |
| [`evolution/`](evolution) | Selection, mutation, novelty search and parallel evaluation |
| [`learning/`](learning) | Locomotion environment and controller training |
| [`fitness/`](fitness) | Learnability measures |
| [`scripts/`](scripts) | Run, plot, visualise and diagnose experiments |
| [`tests/`](tests) | Pipeline check |
| [`experiments/`](experiments) | Saved runs and figures |

Runs save some or all of these files:

| File | Contents |
|---|---|
| `run_manifest.json` | Settings used (later runs only) |
| `generation_stats.csv` | Fitness, body size and timing per generation |
| `history.json` | Detailed history, including learning curves |
| `gen*_best.xml`, `gen*_best_genome.pkl`, `gen*_best_policy.zip` | Each generation's best body and controller |

For runs 23 onwards, policies for every other individual are left out because of their size.

> Only load `.pkl` and policy `.zip` files from sources you trust, as they can run code when opened.

## Built with

[MuJoCo](https://mujoco.org) · [Gymnasium](https://gymnasium.farama.org) · [Stable-Baselines3](https://stable-baselines3.readthedocs.io) · [PyTorch](https://pytorch.org)

## Author

Christy Mugomba
