# PhysiWorldUAV

Physics-prior latent world models for reliable long-horizon quadrotor prediction under out-of-distribution (OOD) wind.

## What this project does

It asks one question: does a known-physics prior make long-horizon, open-loop prediction of a quadrotor more reliable than a pure learned model when the wind differs from the training wind? The model has the form

$$
\dot{s} = f_{\mathrm{phys}}(s, u) + d_\theta(h, s, u)
$$

where $s = (p, v, q, \omega_B)$ is the physical state, $u$ the rotor-speed action, $f_{\mathrm{phys}}$ a rigid-body quadrotor model without aerodynamics, $d_\theta$ a learned residual and $h$ a recurrent latent memory built from IMU history.

The repository covers the whole study:

1. **Data generation:** Isaac Sim 4.1 + OmniDrones (Hummingbird quadrotor) produce validated, reproducible episodes with ground truth, IMU, controls, wind and vehicle parameters.
2. **World models:** baselines B0 to B6 and the proposed model (B3), trained with a horizon curriculum.
3. **Evaluation:** open-loop error per ID and OOD wind role, and diagnostics.
4. **Visualization:** plots, live pages and report figures.

## Install

Requirements: Linux, an NVIDIA GPU, Docker with the NVIDIA container toolkit. Isaac Sim 4.1, Isaac Lab v1.0.0 and OmniDrones are not pip-installable, so everything that touches the simulator runs inside a Docker container.

```bash
git clone git@github.com:ChethanPutran/PhysiWorldUAV.git
cd PhysiWorldUAV

# 1. Build the image (Isaac Sim 4.1, Isaac Lab, OmniDrones, Python 3.10 environment)
docker build -t isaac-sim-omnidrones:4.1.0 -f docker/Dockerfile .

# 2. Create the container. docker/build.sh is a reference `docker run`: adjust the mounts to your machine.
#    The repository must be mounted at /workspace/PhysiWorldUAV.
bash docker/build.sh
docker start -ai isaac-sim          # later: start the existing container
```

If the Python environment is not baked into your image, create it once inside the container:

```bash
cd /workspace/PhysiWorldUAV
uv venv --python 3.10 --seed omnidrones_env && source omnidrones_env/bin/activate
git clone https://github.com/btx0424/OmniDrones.git
git clone https://github.com/isaac-sim/IsaacLab.git && (cd IsaacLab && git checkout v1.0.0)   # v1.0.0 only: later versions need Python 3.12
git clone https://github.com/btx0424/tensordict.git && git clone https://github.com/pytorch/rl.git
export ISAACSIM_PATH=/isaac-sim
uv pip install usd-core==23.11 lxml==4.9.4 tqdm xxhash
(cd IsaacLab && ./isaaclab.sh --install) && (cd tensordict && uv pip install -e .) && (cd rl && uv pip install -e .) && (cd OmniDrones && uv pip install -e .)
uv pip install numpy scipy torch omegaconf hydra-core h5py pandas psutil pyyaml matplotlib pytest   # project dependencies
```

Check the install:

```bash
python -c "from isaacsim import SimulationApp; print('Isaac Sim OK')"
python -c "import omni_drones; print('OmniDrones OK')"
```

## Run experiments

Run every command in the container, in the activated environment, with `src` **appended** to `PYTHONPATH` (overwriting it breaks Isaac's imports):

```bash
docker exec isaac-sim bash -c 'cd /workspace/PhysiWorldUAV && source omnidrones_env/bin/activate && export PYTHONPATH=$PWD/src:$PYTHONPATH && <command>'
```

**1. Generate a dataset.** An experiment config in `config/experiment/` defines the plan (`smoke`, `pilot`, `pilot_v7`, ...). Data goes to `data/datasets/<name>/`.

```bash
python -m physiworld_uav.experiments.generate run experiment=smoke                  # quick test: one episode
python -m physiworld_uav.experiments.generate plan experiment=pilot_v7              # plan only
scripts/generate_parallel.sh --workers 8 --gpus 0,1,2 -- experiment=pilot_v7        # full dataset, parallel
python -m physiworld_uav.experiments.generate validate --dataset data/datasets/<name>
python -m physiworld_uav.data.statistical_validator --dataset data/datasets/<name>  # quality report
```

**2. Train a model.** `--model` is one of `b2`, `b3` (proposed), `b4`, `b4_rw`, `b5a`, `b5b`, `b6b_future`, `b6b_current`. Checkpoints go to `outputs/experiments/<run>/`.

```bash
python -m physiworld_uav.training.run --dataset data/datasets/<name> --name <run> --model b3 \
       --config config/training/default.yaml config/training/compare.yaml
scripts/train_all_baselines.sh data/datasets/<name> <tag> 0,1,2                     # all baselines on several GPUs
```

**3. Evaluate.** Open-loop: each model starts from the true state and is rolled forward with the recorded actions.

```bash
python -m physiworld_uav.evaluation.run --dataset data/datasets/<name> \
       --models b0 b1 b3=outputs/experiments/<run>/checkpoints/best.pt --horizon 20 --out outputs/eval/<name>.json
scripts/eval_baselines.sh data/datasets/<name> <tag>                                # all baselines with the same tag
```

**4. Visualize the model results.** Plots and tables come from the evaluation JSONs; videos re-run the episode in Isaac Sim and draw every model's open-loop prediction as a coloured ghost quadrotor next to the real vehicle (1 s rollouts restarted from the true state every second), with wind, legend and running position error. Videos need Isaac Sim and a GPU, so run them in the container. Do not set `CUDA_VISIBLE_DEVICES` for rendering; the three `--/...` flags keep Kit on one GPU.

```bash
python -m physiworld_uav.visualization evaluation outputs/eval/<name>.json --out outputs/reports/evaluation/<dataset>/<tag>   # error vs horizon, heat maps, OOD gap
python -m physiworld_uav.visualization render-video --dataset data/datasets/<name> \
       --models b1_kv b2=outputs/experiments/<run_b2>/checkpoints/best.pt b3=outputs/experiments/<run_b3>/checkpoints/best.pt \
       --roles test_ood_magnitude test_ood_direction --per-template 1 --out outputs/video/<demo> \
       --/renderer/multiGpu/enabled=false --/renderer/activeGpu=0 --/physics/cudaDevice=0
```

One `<episode>.mp4` per selected OOD episode is written to `outputs/video/<demo>/`, with `selection.jsonl` (reusable via `--manifest`) and `render_log.json` (replay checked against the stored episode). Copy the mp4s to your machine with `scp` to watch them. Other commands (live pages, report figures, tables): `python -m physiworld_uav.visualization --help`.

**5. Tests.**

```bash
python -m pytest tests/cpu -q                                                       # CPU tests
python -m pytest tests/isaac --isaac -q                                             # Isaac physics tests (GPU)
```

More: architecture `docs/guides/architecture.md`, configuration `docs/guides/configuration.md`, results `docs/results/`, output layout `outputs/README.md`.
