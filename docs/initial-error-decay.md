# Initial-state error decay experiment

This forward-only experiment measures how a known pipe-state discrepancy evolves under the hydraulic model. It does not perform state estimation, uncertainty propagation, Kalman filtering, or 4D-Var.

## Experiment

1. Build the nominal 100 kg/s Newton steady state with the same Peng–Robinson EOS and Clamond/Colebrook friction used by the pipe model.
2. Starting from that state, integrate a 300 s prehistory with outlet flow set to 102 kg/s. The resulting state is the perturbed initial condition at analysis time zero.
3. From that point, integrate two trajectories with the same fixed 100 kg/s outlet boundary: one from the prehistory state and one from the Newton state. A shared adaptive time grid is accepted only when both trajectories pass ASDoLE's local error test.
4. At every accepted time, compare all dynamic pressure nodes (excluding the prescribed inlet pressure) and all internal face flows. Report RMS and maximum absolute errors.

The default thresholds (1,000 Pa maximum pressure error and 1 kg/s maximum internal-flow error) are provisional analysis tolerances. Set them from the application requirements before interpreting the “forgotten” time. The reported time is the first sampled time after which **both maximum errors remain below their thresholds for every later sample through the chosen horizon**. If this does not happen, the result is “not reached” for that horizon.

This is a deterministic error-decay measurement for one specified perturbation. It does not establish that all possible errors or a probability distribution have decayed. The integration horizon, state perturbation, boundary conditions, and tolerances should be varied in subsequent experiments.

## Run

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DTHERMOGPU_SOURCE_DIR="$HOME/Sync/ThermoGPU" \
  -DFRICTION_SOURCE_DIR="$HOME/Sync/FrictionLibraryCpp20" \
  -DASDOLE_SOURCE_DIR="$HOME/Sync/ASDoLE-Observability" \
  -DPIPE_INITIALIZERS_SOURCE_DIR="$HOME/Sync/PipeSteadyStateInitializers"
cmake --build build --target pipe_initial_error_decay --parallel
./build/pipe_initial_error_decay \
  --horizon-s 1800 \
  --pressure-tolerance-pa 1000 \
  --flow-tolerance-kg-s 1 \
  --csv results/pipe-initial-error-decay.csv
```

The CSV contains one row per accepted time node with pressure/flow RMS and maximum errors, thresholds, and a pointwise below-threshold flag. The console summary reports the first sustained crossing.

## Compare an optimizer estimate

The state recovery example can export its final scaled conserved state, one coordinate per line:

```bash
./build/pipe_short_transient_state_recovery \
  --horizon-s 1800 --max-iterations 100 \
  --recovered-state-output results/optimizer-initial-state.txt \
  > results/optimizer-fit.csv
```

The error-decay example accepts that file with `--recovered-state`. In this mode, it regenerates the known 300 s prehistory, then compares the optimizer state against that known truth state while both are propagated under the same nominal 100 kg/s outlet-flow boundary:

```bash
./build/pipe_initial_error_decay \
  --horizon-s 14400 \
  --pressure-tolerance-pa 34473.8 \
  --flow-tolerance-kg-s 1 \
  --recovered-state results/optimizer-initial-state.txt \
  --csv results/optimizer-error-decay.csv
```

This measures decay of the optimizer's initial-state error under the nominal hydraulic dynamics. The optimizer state is in the model's scaled conserved coordinates; do not edit or rescale the exported values.
