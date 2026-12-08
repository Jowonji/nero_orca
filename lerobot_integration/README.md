# lerobot_integration · D1-L1-OFFLINE-01

LeRobot `Robot` adapter for NERO 7 + ORCA 17, its data contract, the October-data audit/conversion,
and the ACT / SmolVLA smoke runs. Offline only: no port, SDK, enable, calibration or network.
Base `02897f0`, branch `research/d1-l1-offline-01`. LeRobot 0.4.4 (pinned by the existing venv).

| File | Purpose |
|---|---|
| `contract.py` | 24-D order and units, Global/Local RGB keys, timebase, `ObservationMeta`, `DispatchRecord` |
| `robot.py` | `NeroOrcaRobot` (`nero_orca` RobotConfig), `ExistingSafetyPathBackend`, `LeRobotCameraSource` |
| `october_audit.py` | Read-only audit of the October datasets: views, provenance, timing, boundaries, ROM |
| `convert_october.py` | Usable October episodes → local smoke dataset, MuJoCo render dropped |
| `fake_two_view.py` | Synthetic dataset in the new two-view contract (not robot data) |
| `smoke_act.py` | Load/replay → `lerobot-train` → checkpoint → reload → offline inference → no-send robot loop |
| `smoke_vla.py` | SmolVLA stage by stage, with the blocker for each stage it cannot run |
| `offline_infer.py` | No-drive inference from any checkpoint on dataset frames (shape, finite, latency); the Thor tool. Exit code 1 when the result is not `pass` |
| `multiview.py` | D1-MULTIVIEW-SERVER-02 P1: two-view recorder on `NeroOrcaRobot`, fake / replay / device camera sources, timing diagnosis, episode accept/reject, `verify` (load + replay) |
| `deploy_check.py` | P2: deployment manifest (code SHA, file SHA-256, 24-D / camera schema) made on the dev PC, checked on the server |
| `server/train.sh`, `server/thor_infer.sh` | A6000 / Thor commands. train.sh checked here with `DEVICE=cpu` only; **not run on a server** |
| `server/env_check.sh`, `setup_env.sh`, `gpu_check.sh`, `make_bundle.sh`, `collect_logs.sh`, `common.sh`, `A6000_RUNBOOK.md` | P2: user-run read-only env check, isolated install (no GPU, dry run by default), CUDA check on allocated GPUs only, bundle, evidence collection, shared pre-checks, runbook (Korean) |
| `../tests/test_lerobot_multiview.py` | 6 tests: bad episodes excluded + clean ones replay; timestamp / sequence faults vs a missing device stamp; bad observation stops dispatch; save_episode failure kept; no-send never delivered; delivered = device-received |
| `../tests/test_lerobot_deploy_check.py` | 4 tests: full SHA only, changed / extra code file, legacy vs D1 class, bad timing contract / save_failed |
| `../tests/test_lerobot_robot.py` | 13 tests: schema, connect opens nothing, missing/stale/readback → NaN, no-send, delegate, rejection |
| `../tests/test_lerobot_offline_infer.py` | 2 tests: `offline_infer` exit code follows its status |

Outputs go to `datasets/d1_l1_offline_01/` in this worktree (ignored by `.gitignore` `datasets/`).

## Contract

`observation.state` and `action`: float32 (24,), degrees, this order:

| Index | Names | Unit / frame |
|---|---|---|
| 0–6 | `nero_joint1`–`nero_joint7` | deg, NERO model frame (`model_q = NERO_JOINT_SIGN * real_q + NERO_JOINT_OFFSET`, hardware.py) |
| 7–23 | `wrist, thumb_cmc, thumb_abd, thumb_mcp, thumb_dip, index_abd, index_mcp, index_pip, middle_abd, middle_mcp, middle_pip, ring_abd, ring_mcp, ring_pip, pinky_abd, pinky_mcp, pinky_pip` | deg, orca_core joint space (= `OrcaHandConfig.joint_ids`) |

Same names and order as every October dataset (test checks both against `info.json` and the hand config).

| Key | Device | Shape (provisional) |
|---|---|---|
| `observation.images.global_rgb` | ZED2i, left RGB eye, whole workcell | 360 × 640 × 3 |
| `observation.images.local_rgb` | Orbbec Gemini fixed on the workbench, hand/object close-up | 480 × 640 × 3 |

- **State** = measured feedback only. A missing, non-finite, stale (NERO, older than
  `NERO_FEEDBACK_TIMEOUT`) or readback-flagged (ORCA) joint is invalid and its value is NaN; the read
  value is never returned for it. A missing, wrong-shape or > 0.2 s old frame is invalid. By default
  `get_observation` raises `ObservationInvalid`; with `allow_invalid_observation` it returns NaN for
  every invalid joint and zero frames for invalid images, and `last_observation_meta` says why
  (`joint_valid[i]` is false exactly where the value is NaN). No simulated fallback (the October sink fell back to MuJoCo silently).
- **Action** returned by `send_action` = what the safety path delivered, NaN where nothing was sent.
  `last_dispatch` (`DispatchRecord`) keeps the request, the delivered value, per-device status
  (`sent / not_sent / held / rejected`) and reasons.
- **Timebase** = `time.monotonic()` of the Ubuntu PC. Observation: request/done, NERO device read
  stamp and age, ORCA read window (orca_core gives no stamp), per-camera stamp = host monotonic time
  at which `async_read()` returned the frame. **This is not the sensor capture / exposure time**;
  the capture-to-return delay of ZED2i / Gemini is unmeasured, so image age and image-to-state
  alignment are bounded only by that return time. LeRobot `timestamp` stays frame_index / fps.

## Safety delegation

`NeroOrcaRobot` opens nothing. The operator's process connects `NeroOutput` / `OrcaOutput` and the
cameras as today and injects them (`ExistingSafetyPathBackend(nero, orca)`). `calibrate()` raises;
`is_calibrated` is always true (owned by operations).

- `dispatch="no_send"` (default): the request is validated and recorded; the backend is not called.
- `dispatch="delegate"`: NERO → `NeroOutput.send` (joint clip, 0.6 rad/s, 0.35 rad tracking hold,
  stale-feedback hold); ORCA → `OrcaHandConfig.clamp_joint_positions` (the clamp orca_core applies)
  → `OrcaOutput.send`. Those only send in `real` mode, and the backend rejects `real` devices unless
  built with `allow_real_dispatch=True` (a constructor argument, not a config/CLI field).
- Rejected without reaching a device: missing/extra key, non-finite value, delegate without a valid
  observation, or one older than 0.25 s.

## Reproduce (this PC, robot-control venv used read-only)

```bash
cd ~/workspace/nero_orca/datasets/worktrees/d1-l1-offline-01
PY=../../../../orca_teleop/.venv/bin/python; W=datasets/d1_l1_offline_01
export HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=""
$PY -W error::ResourceWarning -m unittest tests.test_lerobot_robot
$PY -m lerobot_integration.october_audit
$PY -m lerobot_integration.convert_october
$PY -m lerobot_integration.fake_two_view
$PY -m lerobot_integration.smoke_act --dataset $W/lerobot/october_real_smoke --run $W/runs/act_october
$PY -m lerobot_integration.smoke_act --dataset $W/lerobot/fake_two_view --run $W/runs/act_fake_two_view
$PY -m lerobot_integration.smoke_vla --dataset $W/lerobot/fake_two_view --out $W/runs/smolvla_fake_two_view.json
$PY -m lerobot_integration.smoke_vla --dataset $W/lerobot/october_real_smoke --out $W/runs/smolvla_october_real_smoke.json
$PY -m lerobot_integration.offline_infer --ckpt $W/runs/act_october/train/checkpoints/last/pretrained_model \
    --dataset $W/lerobot/october_real_smoke --frames 20 --out $W/runs/act_october/offline_infer_cpu.json
```

## Results (2026-12-08)

Versions: Python 3.12.3, lerobot 0.4.4, torch 2.10.0, torchvision 0.25.0, torchcodec 0.10.0, av 15.1.0,
numpy 2.3.5, transformers not installed, CUDA unusable on this PC (driver/library mismatch) → CPU.

**October data** (`audit/october_audit.json`). Every set has 1 real RGB view (`observation.images.data`,
Orbbec Gemini 335 data camera, 640 × 480) + `observation.images.frontal` (MuJoCo render, excluded).
`timestamp` = frame / fps (no wall clock); frame indices contiguous, one episode per set.
`action` = NERO IK command before `NeroOutput` filtering + ORCA retarget command, i.e. the request,
not the delivered command of the new contract.

| Dataset | Frames | Use | Reason |
|---|---|---|---|
| `pick-yellow-tape` | 2319 | smoke | nero/orca=real (log 10-14 17:09), after hand-sign fix; arm \|state−action\| mean 0.55° |
| `nero-orca-pick-real-test` | 1559 | smoke only | real/real (10-23); **ORCA wrist state 81.3° in every frame (ROM −65…35), pinky_mcp 2 spikes to 171°** (readback wrap, DEVELOPMENT_LOG H1) |
| 7 others | — | excluded | no log for device modes and/or before 10-14 16:38 hand-sign fix; `nero-real-arm-test` empty |

**Conversion** → `lerobot/october_real_smoke`: 2 episodes, 3878 frames, `frontal` dropped, sources
unchanged (file list/size/mtime identical before/after). Replay at first/middle/last frame of each
episode: state, action equal to source, decoded image mean abs diff 0.0.

**ACT** (tiny config, random backbone, 5 steps, CPU): both runs pass all stages.

| Run | Inputs | Losses (finite) | Offline inference |
|---|---|---|---|
| `runs/act_october` | `images.data`, `state` | 58.6 … 77.8 | (24,), finite, repeatable; 20 frames p50 74 ms CPU |
| `runs/act_fake_two_view` | `images.global_rgb`, `images.local_rgb`, `state` | 72.8 … 73.9 | (24,), finite; robot loop 5 steps: obs valid, status not_sent, device sends 0/0, no enable |

**SmolVLA** (`runs/smolvla_*.json`): `config_features` pass (24 ≤ max 32 for state/action, cameras
mapped), `preprocess` pass (rename, batch, newline, normalize on a DataLoader batch: state [2,1,24],
action chunk [2,50,24], finite). `tokenizer`, `train_checkpoint`, `no_drive_inference` **blocked**:
transformers not installed, `lerobot/smolvla_base` and `HuggingFaceTB/SmolVLM2-500M-Video-Instruct`
not cached, no usable CUDA here. π₀.₅ not attempted (same transformers blocker, 3B weights).

**Tests**: `tests/test_lerobot_robot.py` + `tests/test_lerobot_offline_infer.py` 15/15
(`logs/unittest_lerobot_review_fix.log`, after the review fixes). Full suite, 2026-12-08, before the
review fixes:

| Where | Result | Log |
|---|---|---|
| this nested worktree | Ran 183: failures 5, errors 69 (FAILED) | `logs/unittest_full_in_worktree_meshpath.log` |
| copy at the original directory depth | Ran 216: OK | `logs/unittest_full_depth_copy.log` |

All 74 failures/errors trace to the MJCF meshes `../../agx_arm_urdf`, which from the nested worktree
resolve to the non-existent `datasets/worktrees/agx_arm_urdf` (location only; untouched). The two
runs are **not the same executed test set** (183 vs 216 run): discovery finds the same 216 tests
in both trees, but in the worktree 6 classes (`test_arm_robot_frame` ×2, `test_position_first` ×4,
33 tests) fail in `setUpClass` and are counted as 6 errors instead of running; the remaining
difference of 6 is not traced in these logs. They show that the failures are path-caused and that
the suite passes at the right depth, not a test-by-test comparison.

## D1-MULTIVIEW-SERVER-02 · two-view recorder (P1) and A6000 preparation (P2)

Branch `research/d1-multiview-server-02`, base `725af50`. Outputs in `datasets/d1_multiview_server_02/`
(ignored). Contract, robot adapter, `smoke_act`, `smoke_vla`, `offline_infer` reused unchanged.

**Recorder** (`multiview.py`). Loop = `NeroOrcaRobot.get_observation` → action source →
`send_action`, paced at `fps` on `time.monotonic()`. Each camera is wrapped in `TimedSource`, which
keeps per frame: device capture stamp (camera clock, None for UVC/LeRobot cameras), host receive
(monotonic), sequence number (else a content hash). Per step it records, in the non-policy column
`timing.monotonic_s` (float64, 10 values, NaN = unavailable) and in
`meta/d1_multiview/steps/attempt_NNNNNN.jsonl`: observation request/done, NERO stamp, ORCA read
mid, both host receives, both device captures, action request/done, plus state, request,
delivered, statuses and problems. A step is bad on: invalid observation (missing / stale /
readback, robot.py), missing frame, frame reused, host or device stamp not increasing,
|host receive − state stamp| or |global − local| > 1/fps, loop period off by > 0.5/fps, action
before observation, action not delivered (label `delivered`) or request rejected. An episode is
saved only if it ran its full length, was not aborted and has no bad step; otherwise
`clear_episode_buffer` drops its frames and only `attempts.jsonl` + its step log stay.
Action label per recording (`meta/d1_multiview/recording.json`): `delivered` (needs
dispatch=delegate), `fake_request` / `replay_request` (need dispatch=no_send); the constructor
refuses any other pairing, so a no-send step is never stored as delivered.
`real_training_eligible` is true only for device cameras + real outputs + delivered; this branch
never produces it. Device cameras: `device_camera_sources(zed, gemini)` wraps cameras the operator
already connected (ZED2i left half → `global_rgb`, Gemini → `local_rgb`); not run (no camera access).
Depth: not recorded; planned as an optional lossless side stream after the camera approval
(RGB first, no point clouds).

**P1 results (2026-12-08, this PC, CPU)** · logs in `datasets/d1_multiview_server_02/logs/`

| Run | Result |
|---|---|
| `multiview fake --faults` (6 attempts × 30 frames, 15 fps) | attempts 0, 5 saved as episodes 0, 1; 1 local drop, 2 global reuse, 3 global skew (0.1 s), 4 abort → rejected with those reasons (before the review fixes; re-run after them as `multiview_fake_faults_r2`, 7 attempts incl. a sequence gap: 2 saved, verify pass) |
| `verify` on it | pass: 2 episodes / 60 frames = accepted; state, action (float32) and timing (float64) equal the step log for every frame; frame_index contiguous, timestamp = index/fps; decoded image channel means within 4 of the logged ones |
| `multiview fake --action delivered` (real-mode NeroOutput/OrcaOutput on FakeNero/FakeOrca) | 2/2 saved, verify pass |
| `multiview replay` of episode 1 above (state, action, both views) | 1/1 saved, verify pass; state and action equal the source episode; image mean diff ≤ 1.4 after re-encode |
| `smoke_act` on `multiview_fake_faults` | all 4 stages pass; policy inputs = the two views + state (timing column not used); losses 110.8 … 91.7 |
| `smoke_vla` on it (rename → camera1/2, placeholder) | config_features, preprocess pass; tokenizer / train / inference blocked (no transformers, weights, CUDA) |
| `tests.test_lerobot_multiview` | 3/3 OK |

**P2 local checks** · `bash -n` on every script; `env_check.sh` on this PC (read-only); `setup_env.sh`
dry run + refusals (no source, existing dir); `train.sh` refusals (no `GPU_IDS`, no `SMOLVLA_PATH`)
and a full `DEVICE=cpu` ACT run (3 steps: finite losses, checkpoint SHA-256, `offline_infer` pass);
`make_bundle.sh` from a scratch clone commit → `sha256sum -c` → unpack → `deploy_check check` pass, and
fail on one changed parquet + a wrong code SHA; `train.sh` from the unpacked bundle (code SHA from
`CODE_SHA`) + `collect_logs.sh` (no unmasked paths). Server environment and CUDA: **unverified**
until the user runs `server/A6000_RUNBOOK.md`.

```bash
PY=../../../../orca_teleop/.venv/bin/python; W=datasets/d1_multiview_server_02
export HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=""
$PY -m unittest tests.test_lerobot_multiview tests.test_lerobot_robot tests.test_lerobot_offline_infer
$PY -m lerobot_integration.multiview fake --out $W/lerobot/multiview_fake_faults --frames 30 --faults
$PY -m lerobot_integration.multiview verify --root $W/lerobot/multiview_fake_faults --out $W/runs/verify_multiview_fake_faults.json
$PY -m lerobot_integration.multiview fake --out $W/lerobot/multiview_fake_delivered --frames 30 --action delivered
$PY -m lerobot_integration.multiview replay --replay $W/lerobot/multiview_fake_faults --episode 1 --out $W/lerobot/multiview_replay
$PY -m lerobot_integration.smoke_act --dataset $W/lerobot/multiview_fake_faults --run $W/runs/act_multiview_fake
PATH=$(dirname $PY):$PATH POLICY=act DEVICE=cpu STEPS=3 LOG_FREQ=1 BATCH=2 WORKERS=0 \
  DATA_ROOT=$PWD/$W/lerobot/multiview_fake_faults OUT=$PWD/$W/runs/train_sh_act_cpu bash lerobot_integration/server/train.sh
```

**Independent review fixes (BLOCKER, 2026-12-08).** P1: observation and frames are diagnosed
before `send_action`; the first bad observation ends the episode with no action sent. Required
host stamps must be finite and inside the observation window; ORCA window / NERO stamp causal;
action stamps after the observation. Source sequence contract (`contiguous` / `increasing` /
`none`) catches gaps, reuse and reversal. Device capture: None = not provided (allowed, logged), a
provided non-finite value = fault; device clocks are never compared with host time or each other
(camera-state skew uses the ORCA read window, host clock). `save_episode` failure: reason in
`attempts.jsonl` + `recording.json["save_failed"]`, the recorder refuses further episodes and
`finalize`, `verify` fails, nothing is deleted. `TIMING_KEY` / `TIMING_NAMES` moved to contract.py
(additive). P2: install (`setup_env.sh`, no GPU, pip config ignored, own pip cache) separated from
`gpu_check.sh` (GPU_IDS validated against nvidia-smi, exactly that many devices); `train.sh`
pre-validates GPU_IDS, SMOLVLA_PATH (absolute local dir, config + weights, VLM in the approved
HF_HOME cache), RENAME_MAP, ACT backbone cache, and refuses existing OUT sidecars; manifest needs
the full 40-hex SHA and hashes every code file; datasets classified `legacy_one_view` /
`d1_multiview_timing`; make_bundle resolves relative PY / BUNDLE (keeping a venv symlink) and moves
a complete bundle only; RUNBOOK: env_check.sh shipped alone with its hash, checksum-gated unpack,
masking is not a security guarantee. Evidence: `logs/unittest_multiview_review_fix.log`,
`logs/unittest_deploy_check_review_fix.log`, `logs/p1_review_fix_cli.log`,
`logs/p2_review_fix_checks.log` (scratch-only simulation). ACT CPU training was not rerun.

**Second review fixes (3 BLOCKERs, 2026-12-08).** (1) GPU: on the CUDA path no script sets or
changes `CUDA_VISIBLE_DEVICES`; it must already be set by the scheduler / the user per the approval,
`GPU_IDS` must equal it exactly and be listed by nvidia-smi (`common.sh validate_gpu_allocation`);
unset, empty or different -> stop. (2) RUNBOOK steps 1 and 2 run as `bash -u <<'EOF'` blocks
with an explicit `|| exit 1` per command (no reliance on `set -e`, which `( ... ) || echo`
disabled), check against the separately recorded hashes of `env_check.sh` / `SHA256SUMS`, unpack
only the tars listed in the verified `SHA256SUMS` whose members stay in their folder, into a new
`DEPLOY` made with `mkdir` (existing path refused); the blocks themselves were run with failure
inputs (`logs/p2_review2_checks.{sh,log}`). (3) `recording.json["status"]` goes `recording` ->
`complete` only at the end of a successful `finalize` (`save_failed` / `finalize_failed`
otherwise; a killed process leaves `recording`); `contract.require_usable` (JSON only, also
checks the timing column float64 shape [10] + names) refuses an incomplete D1 recording before
any loader in replay_rig, verify, smoke_act, smoke_vla, offline_infer, train.sh, and through
`deploy_check` in make_bundle / server check. Non-D1 data (October one-view) is unchanged.
`multiview_fake_faults_r2` predates the status field and is now refused; `multiview_fake_faults_r3`
(same 7-attempt plan, 2 saved, verify pass) replaces it.

**Third review fixes and operating scope (2026-12-08).** (1) The initial ACT / SmolVLA smokes are
**single-GPU only**: `GPU_IDS` / `CUDA_VISIBLE_DEVICES` must name one GPU and `GPUS` must be 1
(`common.sh require_single_gpu`, in `gpu_check.sh` and `train.sh`); the accelerate branch was
removed; multi-GPU is a follow-up research item. The scheduler visibility rule is unchanged.
(2) Bundle archive names: `code.tar`, `manifest.json`, `data_<name>.tar` with
`<name>` = `[A-Za-z0-9][A-Za-z0-9._-]*`; `make_bundle.sh` refuses other dataset folder names, and the
RUNBOOK deploy block refuses any `SHA256SUMS` line that is not `<64 hex>  <allowed name>`, unpacks
exactly the names of the verified lines and re-checks each tar's hash right before unpacking.
(3) `complete`, `save_failed`, `finalize_failed` are final (`contract.D1_TERMINAL`):
`record_episode` / `finalize` are refused once one is reached, so a second `finalize` cannot turn a
failure into `complete`; the common gate also refuses any failure on record (`save_failed` /
`finalize_failed` key, `save_error` in `attempts.jsonl`) whatever the status says. Evidence:
`logs/unittest_review3.log`, `logs/p2_review3_checks.{sh,log}`.

Open after camera approval: real camera modes and sizes, device time bases (capture → host
offset), simultaneous load and sustained write rate at 15 fps, image-writer threads vs loop jitter
(the replay run showed 35–42 ms observation stalls before frames were pre-decoded), depth side stream.

## Needs separate approval (prepared, not done)

1. A6000 server: access / read-only env check; venv with `lerobot[smolvla]==0.4.4` (transformers
   4.57–5.0) and a CUDA torch; download of `lerobot/smolvla_base` + SmolVLM2 (+ ImageNet ResNet18 for
   ACT); copy of `october_real_smoke` (103 MB) and `fake_two_view` (0.2 MB); job run
   (`server/train.sh`, first with `STEPS=200`). SmolVLA: read the base checkpoint's camera keys from
   its `config.json`, then set `RENAME_MAP`.
2. Jetson Thor: access, JetPack/torch check, checkpoint + dataset copy, `server/thor_infer.sh`
   (no robot, dataset frames only).
3. Installing transformers in a new local venv (not the robot-control venv) if the SmolVLA
   tokenizer stage should also run on this PC.

## Required entry conditions before the first policy run on hardware

Recorded here, not implemented in this task (review decision 2026-12-08):

1. **Partial-dispatch record** · when one device is sent and the other held/rejected (e.g. NERO
   `sent`, ORCA `rejected`), the step must be recorded and handled explicitly (raw log + stop/hold
   rule); today `DispatchRecord` only carries per-device status.
2. **Policy wrist safety limit** · the policy's ORCA wrist would only get the ROM clamp (−65…35°),
   not the teleop wrist shaping (D06 flex cap +20°, deadband, 120°/s). Set policy-side limits.
3. **Table / workspace protection** · the teleop path's table guard and workspace box (arm_ik) are
   not in the policy dispatch path; `NeroOutput.send` only clips joints and rates.
4. **Camera capture-time verification** · measure ZED2i / Gemini capture-to-`async_read()` delay
   and decide the stamp source before images gate policy actions.

## Open items for later stages

- The new recorder must write `delivered` actions and keep request/no-send/hold in a raw log; this
  adapter provides both, but the recording loop and Teleoperator integration are out of scope.
- `ExistingSafetyPathBackend` must be the only caller of its outputs; combining it with a running
  `CombinedNeroOrcaSink` (which also refreshes and sends) needs one owner per device.
- Camera modes, sizes and SDK time bases are provisional until measured (D18).
