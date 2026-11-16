# BCI kitchen (FR3/UMI bimanual, MuJoCo) — π0.5 fine-tuning

Data come from the BCI project's planner-driven expert collection (repository
`BCI_Intelligent_Robot`, branch `feature/data-collection-improve`): 3927 qualified
episodes, 98 coarse instructions × 40 episodes, every episode a different
randomized initial scene, 25 Hz, independent exact replay.

## Pipeline

1. **Stage (BCI repo, simulator environment).** Replays every episode once,
   renders the three 224×224 VLA cameras with device visuals and encodes them
   straight to H.264 (GOP 10, CRF 20, no B-frames):

   ```bash
   KITCHEN_DATA_ROOTS=<data root> python -m integration.kitchen.vla.openpi_export \
     --batch <collection dir> --output <staging dir> --jobs 6
   ```

2. **Build the LeRobot v2.1 dataset (this repo).** Links the videos, writes
   parquet + meta (no re-encoding):

   ```bash
   uv run examples/kitchen_bci/build_lerobot.py --staging <staging dir> \
     --output <dataset dir>
   ```

3. **Norm stats** (quantile, state/action; written into the dataset directory, which
   `LeRobotKitchenBCIDataConfig` reads them from). Upstream `compute_norm_stats.py`
   also decodes the videos, so cap the frames:

   ```bash
   uv run scripts/compute_norm_stats.py --config-name pi05_kitchen_bci --max-frames 2000000
   ```

4. **Train** (`pi05_base` initialisation, full fine-tune):

   ```bash
   XLA_PYTHON_CLIENT_MEM_FRACTION=0.9 uv run scripts/train.py pi05_kitchen_bci --exp-name=<run> --fsdp-devices=8
   ```

On the B300 the dataset and `pi05_base` live on the OSS mount: `/mnt/data/jiayu/kitchen_bci_v3_40pi_20261114`
(with `norm_stats.json`), `/mnt/data/jiayu/kitchen_bci_test_percase1` and
`/mnt/data/base_model/pi05_base/params`; the configs point there.

## Dataset contract

| Key | Shape | Meaning |
| --- | --- | --- |
| `observation.images.camera1/2/3` | 224×224×3 video | global (letterboxed), left wrist, right wrist → `base_0_rgb`, `left_wrist_0_rgb`, `right_wrist_0_rgb` |
| `observation.state` | 16 | left q1–q7 [rad], left gripper width [m], right q1–q7, right gripper width (measured) |
| `action` | 16 | absolute joint targets [rad], gripper opening ratio (0 closed, 1 open) |
| `task_index` | 1 | episode (coarse) instruction |
| `fine_task_index` | 1 | current stage (fine) instruction; equals `task_index` for single-stage tasks |
| `frames_to_stage_end` | 1 | frames left in the current stage, including this one |
| `task_type_index` | 1 | index into `meta/kitchen_bci.json` → `task_types` (L1 … D09) |

`meta/kitchen_bci.json` also lists every episode's case, seed and source hash,
and the per-episode sampling repeats.

## Training choices (`pi05_kitchen_bci`)

* **Coarse/fine instruction mixing** (`fine_instruction_probability=0.5`):
  `kitchen_bci_policy.InstructionGranularity` uses the stage instruction for half
  of the multi-stage samples and holds the action chunk at the end of that stage,
  as if the stage were its own episode. One model then accepts both a whole-task
  command and step-by-step commands from an external stage tracker.
* **Task-type reweighting** (`episode_repeats`, rule `sqrt`): atomic tasks are
  short, so each task type is sampled ∝ sqrt(its frames) instead of ∝ frames.
* **Absolute joint actions**; grippers never use deltas
  because state (width, m) and action (opening ratio) have different units.
* `action_horizon=50` (2 s at 25 Hz), discrete state input, `action_dim=32`
  (first 16 used).
* No null-prompt dropout / CFG in the first run (mixed evidence; see the BCI
  repo's `docs/kitchen_platform_v3_20261020/PI05_INSTRUCTION_FOLLOWING_CN.md`).

## Status

Developed and verified on a team-internal openpi fork on an 8×A800 machine
(LeRobot dataset load and video decoding, norm stats, the training data pipeline,
a 300-step smoke run with falling loss, checkpoint inference, and a 5k-step run at
batch 256 / ~3.6 s per step). This branch ports the same code onto upstream
openpi `main`; the port itself has not yet been run (only syntax-checked).
