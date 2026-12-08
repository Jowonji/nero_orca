# A6000 사용자 직접 실행 가이드 (D1-MULTIVIEW-SERVER-02 P2)

서버에서는 AI 에이전트(Codex, Claude Code)를 실행하지 않고 원격 접속도 하지 않는다. 아래 명령은 모두
**사용자가 직접** 실행한다. 각 단계는 보안 정책에 따른 별도 승인 범위 안에서만 진행한다.

**반출 원칙:** 스크립트의 자동 마스킹(경로·토큰 치환)은 편의 기능일 뿐 보안을 보장하지 않는다. 호스트
이름, 내부 경로, 계정, 내부 설정이 로그에 남을 수 있다. 서버 밖으로 나가는 것은 사용자가 모든 파일을 직접
열어 확인하고 보안 정책상 반출이 승인된 결과뿐이다.

**운영 범위 (초기 스모크):**
- **GPU 1개만 지원한다.** `GPU_IDS`와 `CUDA_VISIBLE_DEVICES`는 GPU 하나여야 한다. `GPUS`가 1이 아니거나 GPU를
  여러 개 지정하면 `gpu_check.sh`와 `train.sh`가 시작 전에 거부한다. 멀티 GPU(Accelerate) 실행은 후속 연구
  항목이며 이 가이드의 범위가 아니다.
- 스케줄러 가시성 조건은 그대로다: 스크립트는 `CUDA_VISIBLE_DEVICES`를 바꾸지 않는다. `GPU_IDS`가 그 값과
  같아야 하고, `nvidia-smi` 목록에 있어야 한다.
- 번들 파일명은 `code.tar`, `manifest.json`, `data_<이름>.tar`만 허용한다. `<이름>` 규칙은
  `[A-Za-z0-9][A-Za-z0-9._-]*`이다(공백·따옴표·역슬래시·줄바꿈, 맨 앞 `.`/`-` 불가). 개발 PC의
  `make_bundle.sh`와 서버 배포 블록 양쪽에서 거부한다.
- D1 데이터셋은 `recording.json` status가 `complete`이고 실패 이력(`save_failed`, `finalize_failed`,
  `attempts.jsonl`의 `save_error`)이 없을 때만 쓴다. `complete`·`save_failed`·`finalize_failed`는 종료
  상태라서 바뀌지 않는다.

| 단계 | 어디서 | 만드는 것 (기존 경로는 덮어쓰지 않음) | 스크립트 |
|---|---|---|---|
| 0 준비 | 개발 PC | `env_check.sh`와 그 해시, 번들 | `git show`, `make_bundle.sh` |
| 1 환경 조회 | 서버 | `OUT` 파일 하나 (읽기 전용 조회) | `env_check.sh` |
| 2 배포 | 서버 | 새 `<DEPLOY>`(`code/`, `data/`) | 체크섬 → 검증된 tar만 압축 해제 |
| 3 격리 설치 | 서버 | `ENV_DIR`, `.install.log`, `.freeze.txt`, pip 캐시 | `setup_env.sh` (GPU 사용 없음) |
| 4 배포 검증 | 서버 | `deploy_check.json` | `deploy_check.py` |
| 5 GPU 검증 | 서버 | `gpu_check.txt` | `gpu_check.sh` (배정된 GPU만) |
| 6 ACT CUDA 스모크 | 서버 | `OUT` 디렉터리와 부속 파일 | `train.sh POLICY=act` |
| 7 SmolVLA 스모크 | 서버 | `OUT` 디렉터리와 부속 파일 | `train.sh POLICY=smolvla` |
| 8 결과 수집 | 서버 → 개발 PC | `ARCHIVE` 파일 하나 | `collect_logs.sh` |

표기: `<WORK>` = 승인된 서버 작업 경로, `<GPU>` = 배정받은 GPU 번호 하나(예: `3`),
`<SHA>` = 리뷰를 마친 커밋의 전체 40자리 SHA, `<DEPLOY>` = 2단계에서 새로 만든 배포 경로.

## 0. 개발 PC 준비

서버에는 아직 코드가 없으므로, 1단계용 `env_check.sh`만 먼저 따로 옮긴다.

```bash
cd ~/workspace/nero_orca/datasets/worktrees/d1-multiview-server-02
SCRATCH=$(mktemp -d)
git show <SHA>:lerobot_integration/server/env_check.sh > "$SCRATCH/env_check.sh"
(cd "$SCRATCH" && sha256sum env_check.sh | tee env_check.sh.sha256)
```

`env_check.sh`와 `env_check.sh.sha256`를 승인된 방법으로 옮긴다. 해시 값은 별도 경로(메모 등)로도 기록해
두고 서버에서 대조한다.

번들(2단계 이후용)도 만든다. `BUNDLE`과 데이터셋 루트는 상대 경로를 써도 된다. `PY`는 venv python의 절대 경로로
준다. `..`이 든 경로와 제어문자가 든 경로는 거부되고, venv 링크는 그대로 쓴다.

```bash
SHA=<SHA> BUNDLE=../d1_bundle_<날짜> PY="$HOME/workspace/orca_teleop/.venv/bin/python" \
  bash lerobot_integration/server/make_bundle.sh <데이터셋 루트> [<데이터셋 루트> ...]
sha256sum ../d1_bundle_<날짜>/SHA256SUMS   # 이 값도 별도로 기록
```

번들 안 파일: `code.tar`(SHA 시점의 `lerobot_integration/`과 전체 SHA가 든 `CODE_SHA`),
`data_<name>.tar`, `manifest.json`(전체 SHA, 코드 파일별 SHA-256, 데이터 파일별 SHA-256, 데이터셋 계약 분류),
`SHA256SUMS`, `env_check.sh`와 `env_check.sh.sha256`. 번들은 임시 경로에서 다 만든 뒤에만 `BUNDLE`로
옮기므로, 실패하면 `BUNDLE`이 생기지 않는다.

데이터셋 계약 분류(`manifest.json` → `schema.contract`):

| 분류 | 의미 | 예 |
|---|---|---|
| `d1_multiview_timing` | `global_rgb`·`local_rgb` 두 뷰(계약 shape), `timing.monotonic_s`(float64 shape [10], 계약 이름), `recording.json` status `complete`(정상 종료). 미완료면 번들 생성 거부 | `multiview_fake_faults_r3` (가짜 2뷰, 학습 경로 확인용, 로봇 데이터 아님) |
| `legacy_one_view` | 10월 변환 데이터: 실물 RGB 1뷰, 타이밍 열 없음. **RGB 경로 확인용이며 멀티뷰·타이밍 계약이 아님** | `october_real_smoke` (약 103 MB, MuJoCo 렌더 제외) |

어느 데이터셋을 옮길지는 승인 대상이다(미확정).

## 1. 환경 조회 (읽기 전용)

아래 블록을 통째로 붙여 넣는다. 첫 세 줄의 `<...>`만 채운다. `ENV_CHECK_SHA256`에는 0단계에서
**별도 경로로 기록한 해시**를 넣는다. 함께 옮긴 `.sha256` 파일은 스크립트와 같이 바뀔 수 있으므로 기준으로
쓰지 않는다.

<!-- runbook-block:env_check -->
```bash
ENV_CHECK_SHA256=<0단계에서 따로 기록한 env_check.sh 해시 64자리> \
WORK_DIR=<WORK> \
OUT=<새 파일 경로> \
bash -u <<'EOF'
printf '%s  env_check.sh\n' "$ENV_CHECK_SHA256" | sha256sum --check --strict \
  || { echo "STOP: env_check.sh 해시 불일치. 실행하지 않음" >&2; exit 1; }
bash env_check.sh </dev/null || { echo "STOP: env_check.sh 실패" >&2; exit 1; }
EOF
rc=$?; echo "step1 exit=$rc"; (exit $rc)
```

`env_check.sh`가 있는 디렉터리에서 실행한다. `step1 exit=0`이 아니면 멈춘다. 해시가 다르면 `env_check.sh`는
한 줄도 실행되지 않는다. 블록 안의 명령은 하나씩 `|| exit 1`로 직접 검사한다. `set -e`는 `||`·`if` 안에서
꺼지는 예외 규칙이 있어서 쓰지 않는다. `MODEL_DIR`이 필요하면 `OUT=` 줄 아래에
`MODEL_DIR=<승인된 smolvla_base 로컬 경로> \` 줄을 넣는다.
스크립트는 설치·다운로드·전송을 하지 않고 `OUT`만 쓴다(이미 있으면 중단).
확인 항목: OS·아키텍처, Python 버전과 venv 지원, NVIDIA 드라이버·GPU 메모리·사용량·지원 CUDA 버전, 스케줄러
유무, 작업 경로 용량·inode·쓰기 권한, pip/conda 소스(자격 증명 마스킹), HF·torch 캐시 변수, `MODEL_DIR`가
있으면 SmolVLA `config.json`의 입력 카메라 키·state 차원·`vlm_model_name`.
**출력 파일 전체를 읽고 반출 가능한 부분만 전달한다.**

결과가 오기 전까지 미확정: Python 버전, PyTorch/CUDA wheel 조합, 패키지 미러 또는 wheelhouse, 스케줄러 사용
방식, GPU 번호, 작업 디렉터리, HF/torch 캐시 위치, 모델 접근 방법.


## 2. 배포 (검증된 아카이브만, 새 경로에만 압축 해제)

아래 블록을 통째로 붙여 넣는다. 첫 세 줄만 채운다.
- `SUMS_SHA256`: 0단계에서 따로 기록한 `SHA256SUMS` 해시
- `DEPLOY`: 아직 없는 새 경로(예: `<WORK>/d1_<SHA 앞 12자리>`). 이미 있으면 거부한다. 이전 배포 경로는 다시 쓰지 않는다.

`SHA256SUMS`의 모든 줄이 `<해시 64자리><공백 2칸><허용 파일명>` 형식이어야 한다. 하나라도 어긋나면 해시 대조 전에
멈춘다. 압축을 푸는 대상은 검증한 줄에 적힌 tar 이름 그대로이고, 각 tar는 풀기 직전에 해시를 한 번 더 대조한다.

<!-- runbook-block:deploy -->
```bash
SUMS_SHA256=<0단계에서 따로 기록한 SHA256SUMS 해시 64자리> \
B=<WORK>/bundle \
DEPLOY=<WORK>/d1_<SHA 앞 12자리> \
bash -u <<'EOF'
cd "$B" || exit 1
# 1) SHA256SUMS 자체를 따로 기록한 값과 대조
printf '%s  SHA256SUMS\n' "$SUMS_SHA256" | sha256sum --check --strict || { echo "STOP: SHA256SUMS 불일치" >&2; exit 1; }
# 2) 이름 규칙: 모든 줄이 "<해시 64자리><공백 2칸><허용 이름>". 공백·따옴표·역슬래시 등이 든 이름은 거부
NAME='(manifest\.json|code\.tar|data_[A-Za-z0-9][A-Za-z0-9._-]*\.tar)'
if grep -qvE "^[0-9a-f]{64}  $NAME\$" SHA256SUMS; then echo "STOP: SHA256SUMS에 허용되지 않는 줄/파일명" >&2; exit 1; fi
grep -qE '^[0-9a-f]{64}  manifest\.json$' SHA256SUMS || { echo "STOP: manifest.json이 목록에 없음" >&2; exit 1; }
grep -qE '^[0-9a-f]{64}  code\.tar$' SHA256SUMS || { echo "STOP: code.tar가 목록에 없음" >&2; exit 1; }
# 3) 목록 전체 해시 대조. 실패하면 압축 해제 전에 종료
sha256sum --check --strict SHA256SUMS || { echo "STOP: 체크섬 불일치. 압축 해제 안 함" >&2; exit 1; }
# 풀 대상 = 방금 검증한 줄에 적힌 tar 이름 그대로 (공백 없는 이름만 남았으므로 분리 안전)
TARS=$(sed -nE 's/^[0-9a-f]{64}  ((code|data_[A-Za-z0-9][A-Za-z0-9._-]*)\.tar)$/\1/p' SHA256SUMS)
for t in $TARS; do  # 아카이브 안 경로가 자기 폴더(code/ 또는 <이름>/) 밖이거나 ..이면 거부
  top=code; if [[ $t == data_* ]]; then top=${t#data_}; top=${top%.tar}; fi
  list=$(tar -tf "$t") || { echo "STOP: $t 목록 읽기 실패" >&2; exit 1; }
  awk -v top="$top" '$0 != top && index($0, top "/") != 1 { bad = 1 } /(^|\/)\.\.(\/|$)/ { bad = 1 } END { exit bad }' <<<"$list" \
    || { echo "STOP: $t 에 $top/ 밖의 경로" >&2; exit 1; }
done
mkdir -- "$DEPLOY" || { echo "STOP: $DEPLOY 가 이미 있거나 만들 수 없음 (기존 배포 경로는 쓰지 않음)" >&2; exit 1; }
mkdir -- "$DEPLOY/data" || exit 1
for t in $TARS; do  # 풀기 직전에 그 파일의 해시를 다시 대조 (검증한 파일 = 푸는 파일)
  awk -v t="$t" '$2 == t' SHA256SUMS | sha256sum --check --strict --quiet || { echo "STOP: $t 해시가 바뀜" >&2; exit 1; }
  if [[ $t == code.tar ]]; then dst=$DEPLOY; else dst=$DEPLOY/data; fi
  tar --keep-old-files --no-same-owner -C "$dst" -xf "$t" || { echo "STOP: $t 압축 해제 실패" >&2; exit 1; }
done
echo "unpacked OK into $DEPLOY"
EOF
rc=$?; echo "step2 exit=$rc"; (exit $rc)
```

`step2 exit=0`과 `unpacked OK`가 아니면 다음 단계로 가지 않는다. 체크섬이 실패하면 `DEPLOY`는 만들어지지 않는다.
압축 해제 도중 실패하면 `DEPLOY`가 일부만 남을 수 있다. 그 경로는 쓰지 말고 새 `DEPLOY`로 처음부터 다시 한다.
이후 단계의 `<DEPLOY>`는 이 경로다.

## 3. 격리 학습 환경 설치 (GPU를 쓰지 않음)

```bash
cd <DEPLOY>/code
# dry run: 실행할 명령만 출력하고 설치하지 않음
PYTHON=<1단계에서 고른 python 절대 경로> ENV_DIR=<WORK>/venv-d1 \
TORCH_SPEC="torch==<ver> torchvision==<ver>" \
TORCH_INDEX_URL=<승인된 CUDA wheel 인덱스> PIP_INDEX_URL=<승인된 미러> \
bash lerobot_integration/server/setup_env.sh
# 출력된 명령을 검토한 뒤 같은 변수에 APPLY=1을 붙여 다시 실행
```

- **패키지 소스 범위:** 지정한 `WHEELHOUSE` 또는 `PIP_INDEX_URL`/`TORCH_INDEX_URL`만 사용한다. 사용자·전역 pip 설정
  파일은 무시한다(`PIP_CONFIG_FILE=/dev/null`). 둘 다 없으면 실행을 거부한다(기본 PyPI 없음). 인터넷이 막혀
  있으면 `WHEELHOUSE=<승인된 wheel 디렉터리>`를 쓴다(`--no-index`).
- **캐시 범위:** pip 캐시는 `PIP_CACHE_DIR`(기본 `<ENV_DIR>.pipcache`)에만 둔다.
- root로 실행하면 거부한다. sudo·시스템 패키지·셸 설정은 건드리지 않는다. `ENV_DIR`, `.install.log`,
  `.freeze.txt` 중 하나라도 이미 있으면 중단한다.
- 기본 패키지: `lerobot[smolvla]==0.4.4`(개발 PC 계약과 같은 버전, transformers 포함).
- 이 단계에서는 `CUDA_VISIBLE_DEVICES=""`로 GPU를 건드리지 않는다. 설치 확인은 import와 버전 출력까지만 한다.

## 4. 배포 검증

```bash
cd <DEPLOY>/code
<WORK>/venv-d1/bin/python -B -m lerobot_integration.deploy_check check --manifest <WORK>/bundle/manifest.json \
  --dataset-base <DEPLOY>/data --code-root <DEPLOY>/code --out <WORK>/deploy_check.json
```

`status: pass`가 아니면 진행하지 않는다. 확인 항목:
- `CODE_SHA`가 manifest의 전체 40자리 SHA와 정확히 같은지
- 코드 파일 전부의 해시(누락·추가·변경, `__pycache__` 제외)
- 데이터 파일 해시
- 계약 분류와 스키마(24축 이름·순서·float32, 카메라 키·shape, 타이밍 열, `save_failed` 없음)

원본 데이터는 그대로 두고 학습 산출물은 `<WORK>/runs/` 아래 새 경로에만 만든다.

## 5. GPU 검증 (배정된 GPU에서만)

5~7단계는 **GPU 배정이 이미 적용된 셸**에서 실행한다. 스케줄러를 쓰면 할당 작업 안의 셸이고, 스케줄러가
없으면 사용자가 승인된 번호로 직접 `export CUDA_VISIBLE_DEVICES=<GPU>`를 해 둔 셸이다. 스크립트는
`CUDA_VISIBLE_DEVICES`를 설정하거나 바꾸지 않는다.

```bash
cd <DEPLOY>/code
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES-<unset>}"   # 배정 근거. 승인 번호와 같은지 눈으로 확인
ENV_DIR=<WORK>/venv-d1 GPU_IDS=<GPU> OUT=<WORK>/gpu_check.txt bash lerobot_integration/server/gpu_check.sh
```

`GPU_IDS`에는 승인받은 배정을 스케줄러가 적은 그대로(번호 또는 `GPU-<uuid>`) 넣는다. 다음 중 하나라도
해당하면 아무것도 실행하지 않고 `ERROR:`로 끝난다.
- `CUDA_VISIBLE_DEVICES`가 없음(배정 근거 없음) 또는 빈 값
- `GPU_IDS`가 `CUDA_VISIBLE_DEVICES`와 다름(배정 범위 밖). 예를 들어 스케줄러가 `3,4`를 줬는데 `GPU_IDS=3`이면
  범위를 좁히려고 가시성을 바꾸지 않고 중단한다. 필요한 만큼만 다시 할당받는다.
- 형식 오류나 중복, 또는 `nvidia-smi` 목록에 없는 번호
- GPU가 2개 이상(초기 스모크는 GPU 1개만 지원. 1개만 할당받아 다시 실행)

그다음 torch가 보는 장치 수가 `GPU_IDS` 개수와 같은지 확인하고 장치별 matmul을 한 번 한다. `PASS`가 나와야
다음 단계로 간다.

## 6. ACT CUDA 스모크 (GPU 1개, 작은 설정)

```bash
cd <DEPLOY>/code && source <WORK>/venv-d1/bin/activate
POLICY=act GPU_IDS=<GPU> DATA_ROOT=<DEPLOY>/data/multiview_fake_faults_r3 OUT=<WORK>/runs/act_smoke STEPS=200 \
  bash lerobot_integration/server/train.sh
```

- 시작 전에 검증하는 것: `GPU_IDS`(5단계와 같은 배정 검사, GPU 1개, `GPUS`는 1만 허용), `DATA_ROOT/meta/info.json`,
  D1 데이터셋이면 녹화가 정상 종료됐는지(`recording.json` status `complete`, 타이밍 열 shape [10], 아니면
  로더 호출 전에 거부), 그리고
  `OUT`·`OUT.env.txt`·`OUT.log`·`OUT.ckpt_sha256.txt`가 없는지. 하나라도 걸리면 아무것도 쓰지 않고 끝난다.
- 기본 설정: `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, 작은 ACT, ImageNet 백본 없음.
  `ACT_BACKBONE=ResNet18_Weights.IMAGENET1K_V1`을 쓰려면 `TORCH_HOME`에 승인된
  `hub/checkpoints/resnet18-*.pth`가 있어야 한다(없으면 거부, 다운로드 안 함).
- 통과 기준:
  - `logged losses`가 모두 유한함
  - 체크포인트가 생성되고 `OUT.ckpt_sha256.txt`가 작성됨
  - `offline_infer_cuda.json`이 `status: pass` (24차원 유한 행동)
  - 로봇·카메라 연결이 없으므로 구동은 없다.
- 실패하면 스크립트가 0이 아닌 코드로 끝난다. STEPS·BATCH 확장은 실측 결과를 보고 정한다.
  멀티 GPU는 후속 연구 항목이다.

## 7. SmolVLA 스모크

사전 조건: 승인된 `smolvla_base`가 로컬 절대 경로에 있어야 하고(`config.json`, `model.safetensors`),
`HF_HOME`은 승인된 기존 캐시를 가리켜야 한다. config의 `vlm_model_name`은 로컬 디렉터리이거나 이미
`$HF_HOME/hub`에 있어야 한다. `train.sh`가 이 조건을 시작 전에 검사하고, 맞지 않으면 다운로드를 시도하지
않고 중단한다. 카메라 키는 1단계 `MODEL_DIR` 출력의 `input_features`를 보고 정한다.

```bash
cd <DEPLOY>/code && source <WORK>/venv-d1/bin/activate
HF_HOME=<승인된 HF 캐시> POLICY=smolvla GPU_IDS=<GPU> SMOLVLA_PATH=<승인된 smolvla_base 절대 경로> \
  DATA_ROOT=<DEPLOY>/data/multiview_fake_faults_r3 OUT=<WORK>/runs/smolvla_smoke STEPS=200 BATCH=8 \
  RENAME_MAP='{"observation.images.global_rgb": "observation.images.<base 키1>", "observation.images.local_rgb": "observation.images.<base 키2>"}' \
  [EXTRA_ARGS="--policy.empty_cameras=<사용하지 않는 base 카메라 수>"] \
  bash lerobot_integration/server/train.sh
```

미검증 항목(서버 결과로 확인):
- base config의 `input_features`(state 차원 포함)는 그대로 쓰이고, output만 데이터셋의 24축으로 바뀐다
  (lerobot 0.4.4 `make_policy`). base state shape이 24와 달라서 오류가 나면 그 메시지를 그대로 전달한다.
- `offline_infer.py`는 체크포인트에 저장된 전처리(rename, tokenizer)와 데이터셋의 `task` 문자열을 쓴다.
  tokenizer 단계는 개발 PC에서 실행하지 못했다.
- VRAM이 부족하면 `BATCH`를 줄이고, 실패한 단계와 오류를 기록한다.

## 8. 결과 수집과 확인

```bash
cd <DEPLOY>/code
RUN=<WORK>/runs/act_smoke WORK=<WORK> ARCHIVE=<WORK>/act_smoke_evidence.tar.gz \
  bash lerobot_integration/server/collect_logs.sh <WORK>/deploy_check.json <WORK>/gpu_check.txt <WORK>/venv-d1.install.log
tar -tzvf <WORK>/act_smoke_evidence.tar.gz
```

수집 대상:
- `env.txt`(코드 SHA, 버전, GPU), 학습 로그, 체크포인트 SHA-256, `offline_infer_*.json`
- 체크포인트의 `config.json`·`train_config.json`, 체크포인트 파일 목록(이름과 크기)
- 명령에 추가로 지정한 파일

가중치와 데이터는 넣지 않는다. 경로와 토큰처럼 보이는 문자열은 자동으로 바꾸지만 **그것으로 안전해지지는
않는다.** 압축을 풀어 모든 파일을 열어 보고, 내부 정보를 지운 뒤, 승인된 결과만 반출한다.

개발 PC에서는 반출된 로그만 분석하고 다음을 대조한다.
- `code_sha`가 리뷰 SHA와 같은지
- `deploy_check`와 `gpu_check` 결과가 pass인지
- loss가 유한한지
- 체크포인트 파일 목록과 해시
- 추론 JSON의 `status`, `bad_frames`, latency

서버 학습·추론 성공은 이 증거를 확인한 뒤에만 기록한다.

## 실패 시 전달할 것 (반출 승인 후)

| 단계 | 전달 |
|---|---|
| 해시/배포 | 실패한 줄(`FAILED`), `STOP` 메시지 |
| 설치 | `+` 명령 줄, `install.log` 마지막 40줄, `pip check` 출력 |
| 배포 검증 | `deploy_check.json`의 `problems` |
| GPU | `gpu_check.txt`의 `FAIL` 줄 또는 `ERROR:` 메시지 |
| 학습 | `ERROR:` 메시지, 또는 `${OUT}.env.txt`와 `${OUT}.log` 마지막 80줄(Traceback 포함) |
| 추론 | `offline_infer_*.json` 또는 Traceback |
