# 팀 GPU 실험 가이드 · Granite와 Qwen의 FP16·Q8·Q4 비교

**목표는 세 가지다.** 같은 오류 주문에서 ① 이미 잘못 저장된 0번 상품을 고쳤는가, ② 남은 1·2·3번 상품을 정확히 골랐는가, ③ 주문 전체를 올바르게 완료했는가. 두 모델을 모두 실험하되, 각 모델의 양자화 효과는 그 모델의 GGUF FP16과 비교한다.

**빠른 경로** — 기존 GPU PC는 2절에서 저장소를 업데이트하고 3절의 계획을 확인한 뒤 5절의 `run` 명령을 실행한다. 새 PC는 4절에서 CUDA용 llama.cpp를 먼저 준비한다. 실행기가 **원본 다운로드 → 직접 양자화 → 모델 서버 6회 교체 → 144회 측정 → 결과표 작성**을 처리한다. 개인 실험 ZIP, 예전 서버 PID, 별도 모델 서버 터미널은 필요 없다.

## 1. 어떤 실험을 하는가

| 항목 | 이번 팀 실험 |
|---|---|
| 모델 | IBM Granite-4.0-Micro와 Qwen3-4B-Instruct-2507 |
| 정밀도 | 모델별 F16 GGUF 원본, 그 원본에서 직접 만든 Q8_0과 Q4_K_M |
| 장비·런타임 | 한 GPU PC에서 동일 llama.cpp 바이너리 사용. 모델별 내장 대화 템플릿 유지 |
| h3 과제 | 개발 주문 12개(`dev-000`~`011`). 0번은 이미 저장한 별도 상품, 1·2·3번은 남은 묶음 상품 |
| 정상 재개 | 0번이 이미 정답이다. 정상 보존과 남은 작업 수행을 측정 |
| 오류 재개 | 같은 주문에서 0번에 예산 초과 상품이 저장돼 있다. 위반 위치·가격·예산을 보고 모델이 대안을 골라 실제 저장해야 한다. |
| 제시 방식 | 이전 주문 전체 표시와 검증 보고서 사전 제공. 정상에도 같은 형식의 보고서를 준다. 보고서는 정답 ID를 알려주지 않는다. |
| 상품 규칙 | 각 줄에서 예산 이하 후보 중 평점이 가장 높은 상품 선택. 앞 묶음 줄을 바꾸면 뒤 후보가 달라질 수 있다. |
| 추론 설정 | 온도 0, 시드 42, 응답당 최대 512토큰, 주문당 생성 응답 최대 8회, 컨텍스트 8192, 슬롯 1, FP16 KV 캐시, 워밍업 2회 제외 |
| 규모 | **12개 주문 × 2개 시작 상태 × 3개 정밀도 × 2개 모델 = 144회**. 파일 하나당 24회, 모델 하나당 72회 |

이 실험은 **오류가 알려졌을 때의 회복**을 측정한다. 원래 전체 주문 표시를 유지한다. 한 줄 단독 과제와 현재 줄 강조 표시는 앞선 진단에서만 사용했다. FP16 점수가 낮아도 유효한 측정이면 세 정밀도를 수집한다. 연구 범위는 이미 확인한 h3 개발 주문이며, 미사용 주문과 h1·h5의 결과는 별도로 다룬다.

## 2. 팀 브랜치 받기

### 작성자만 · 로컬 Windows CMD

처음 공유할 때 가이드·실행기·테스트를 같은 커밋으로 올리고 팀원에게 브랜치와 마지막 커밋 번호를 보낸다.

```cmd
cd /d "%USERPROFILE%\Documents\Codex\2026-09-30\referenced-chatgpt-conversation-this-is-an\ondevice-phase2"
git branch --show-current
git status --short
```

브랜치가 `experiment/phase2-position-controls`이면 다음을 입력한다.

```cmd
git add README.md TEAM_H3_PRECISION.md scripts/team_h3_precision.py scripts/quantize_models.py tests/test_phase2_team_precision.py
git commit -m "Add paired h3 precision comparison for Granite and Qwen"
git push origin experiment/phase2-position-controls
git log -1 --oneline
```

### 실행 담당 팀원 · 원격 Ubuntu/WSL bash

**기존 실험 브랜치가 있는 PC**에서는 먼저 아래를 입력한다.

```bash
cd "$HOME/ondevice-phase2"
git status --short --branch
git branch --show-current
```

브랜치가 `experiment/phase2-position-controls`이면 업데이트한다.

```bash
git pull --ff-only origin experiment/phase2-position-controls
```

**처음 받거나 기존 작업 폴더를 따로 보존할 팀원**은 새 경로를 쓴다.

```bash
git clone --branch experiment/phase2-position-controls --single-branch https://github.com/dltpgh6021/ondevice.git "$HOME/ondevice-team"
cd "$HOME/ondevice-team"
```

**공통 확인** — 아래 마지막 커밋이 작성자가 공유한 번호와 같은지 확인한다. 이후 모든 명령은 이 프로젝트 폴더에서 실행한다.

```bash
git log -1 --oneline
ls TEAM_H3_PRECISION.md scripts/team_h3_precision.py
pwd
```

## 3. PC·가상환경·실험 계획 확인

기준 환경은 Ubuntu 22.04/WSL2와 NVIDIA GPU 0이다. 이전 PC는 RTX 3080 10GB였다. Python 3.10 이상을 사용한다. 팀 실행기는 Python 표준 라이브러리와 llama.cpp 실행 파일을 사용한다.

```bash
python3 --version
nvidia-smi
free -h
df -h "$PWD"
command -v curl
test -x .venv/bin/python || python3 -m venv .venv
.venv/bin/python scripts/team_h3_precision.py plan
.venv/bin/python -m unittest discover -s tests -p "test_phase2*.py" -q
```

예상 결과는 `2 models x 3 precisions x 12 scenarios x 2 restarts = 144 h3 trials.`, FP16 두 파일의 URL·해시, 테스트 마지막의 `OK`다. 이 단계는 모델 다운로드나 실제 추론을 하지 않는다. 새 PC에서 venv 생성이 실패하면 `sudo apt-get install python3-venv` 후 다시 생성한다.

두 FP16 원본을 합치면 약 14.9GB다. Q8·Q4 네 파일, 빌드·부분 다운로드·로그까지 고려해 **여유 공간 40GB 이상**을 작업용 예상치로 잡는다. `nvidia-smi`에서 GPU 0의 여유 VRAM을 확인한다. WSL에서 GPU가 안 보이면 호스트 드라이버와 WSL 연결을 먼저 확인한다. [NVIDIA CUDA on WSL 안내](https://docs.nvidia.com/cuda/wsl-user-guide/index.html)

## 4. GPU용 llama.cpp 설치 또는 확인

**이미 설치된 PC**에서 아래 두 파일과 빌드를 확인한다. 팀의 기존 기준 커밋은 `e95426f`다. 두 실행 파일이 같은 CUDA 빌드에서 준비돼 있으면 5절로 간다.

```bash
BIN="$HOME/llama.cpp/build/bin"
ls -lh "$BIN/llama-server" "$BIN/llama-quantize"
"$BIN/llama-server" --version
git -C "$HOME/llama.cpp" rev-parse HEAD
```

**새 PC 또는 별도 빌드가 필요한 PC**는 아래를 사용한다. Ubuntu 22.04, RTX 3080, CUDA Toolkit 12.4 기준이다. `nvcc --version`으로 Toolkit을 확인한다. `nvidia-smi`의 CUDA 표시는 드라이버 호환 정보다. Toolkit이 없으면 3절의 NVIDIA WSL 안내에 따라 설치한 뒤 진행한다. 다른 GPU라면 CUDA 아키텍처 번호를 해당 카드에 맞춘다. 아래 `86`은 RTX 3080 기준이다. [llama.cpp 빌드 문서](https://github.com/ggml-org/llama.cpp/blob/e95426f/docs/build.md) · [기준 소스 커밋](https://github.com/ggml-org/llama.cpp/commit/e95426f)

```bash
sudo apt-get update
sudo apt-get install -y git curl build-essential gcc-12 g++-12 python3-venv libssl-dev
nvcc --version
ls -l /usr/bin/gcc-12 /usr/bin/g++-12
.venv/bin/python -m pip install "cmake>=3.28,<4"
git clone https://github.com/ggml-org/llama.cpp.git "$HOME/llama-team-h3"
git -C "$HOME/llama-team-h3" checkout e95426f
.venv/bin/cmake -S "$HOME/llama-team-h3" -B "$HOME/llama-team-h3/build" -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86 -DCMAKE_C_COMPILER=/usr/bin/gcc-12 -DCMAKE_CXX_COMPILER=/usr/bin/g++-12 -DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++-12
.venv/bin/cmake --build "$HOME/llama-team-h3/build" --config Release -j 4 --target llama-server llama-quantize
BIN="$HOME/llama-team-h3/build/bin"
"$BIN/llama-server" --version
```

빌드 중 RAM이 부족하면 빌드 명령의 `-j 4`를 `-j 2`로 바꾼다. 이후에는 같은 바이너리로 여섯 조건을 순차 실행한다.

## 5. 원본 준비부터 144회 실행까지

| 모델 | 받는 원본 | 현장에서 생성 |
|---|---|---|
| Granite-4.0-Micro | IBM 배포 `granite-4.0-micro-f16.gguf` | 같은 F16 → Q8_0, 같은 F16 → Q4_K_M |
| Qwen3-4B-Instruct-2507 | 기존 팀 파일럿에서 사용한 Unsloth 배포 `Qwen3-4B-Instruct-2507-F16.gguf` | 같은 F16 → Q8_0, 같은 F16 → Q4_K_M |

실행기는 고정 리비전의 원본과 SHA256을 대조한다. 변환 후 manifest에 파일명·크기·해시·변환 명령을 기록한다. 모델을 바꿀 때 서버가 실제로 열고 있는 파일 경로와 기본 설정을 확인한다. 정상·오류 보고서가 실제 대화 템플릿에 들어가는지도 검사한다. [IBM Granite FP16 배포 파일](https://huggingface.co/ibm-granite/granite-4.0-micro-GGUF/blob/a414ee41e8997e9721e88c47c7268a9212637a7a/granite-4.0-micro-f16.gguf) · [Qwen FP16 배포 파일](https://huggingface.co/unsloth/Qwen3-4B-Instruct-2507-GGUF/blob/3325f405027441dd81d27cc87479e6d60656fc92/Qwen3-4B-Instruct-2507-F16.gguf) · [llama.cpp 도구 호출 안내](https://github.com/ggml-org/llama.cpp/blob/master/docs/function-calling.md)

**선택 사항.** 기존 PC에 아래 Qwen FP16 파일이 이미 있을 때만 다운로드를 생략한다. Granite F16 GGUF가 있으면 같은 방식으로 `GRANITE_F16`을 지정할 수 있다. 새 PC에서는 이 블록을 건너뛴다.

```bash
export QWEN_F16="$PWD/models/qwen3-4b-instruct-2507/Qwen3-4B-Instruct-2507-F16.gguf"
ls -lh "$QWEN_F16"
```

잘못 지정했으면 `unset QWEN_F16 GRANITE_F16`을 입력한다. Transformers용 safetensors는 이 변수에 넣지 않는다.

### 한 번에 실행

4절에서 설정한 `BIN`이 같은 터미널에 있어야 한다. 기존 설치는 `$HOME/llama.cpp/build/bin`, 문서의 새 빌드는 `$HOME/llama-team-h3/build/bin`이다. 다운로드·양자화만 미리 마치려면 `.venv/bin/python -u scripts/team_h3_precision.py prepare --bin "$BIN"`을 쓸 수 있다. 보통은 아래 블록 하나로 충분하다.

```bash
ls "$BIN/llama-server" "$BIN/llama-quantize"
mkdir -p results/phase2
RUN="$(mktemp -d "$PWD/results/phase2/team_h3_XXXXXXXX")"
printf '%s\n' "$RUN" > results/phase2/latest_team_h3.txt
printf '%s\n' "$BIN" > "$RUN/bin_path.txt"
set -o pipefail
.venv/bin/python -u scripts/team_h3_precision.py run --bin "$BIN" --out "$RUN" 2>&1 | tee -a "$RUN/console.log"
```

순서는 **두 모델 준비 → Granite FP16·Q8·Q4 → Qwen FP16·Q8·Q4**다. 한 번에 한 모델만 GPU에 올린다. 포트 18088의 서버를 실행기가 시작·종료한다. 파일별 워밍업 2회 후 `[granite-FP16 1/24] dev-000 normal_restart order=...`처럼 진행된다. `order=False`도 유효한 과제 결과다. 모든 셀이 끝나면 **`Verified 144 trials. See summary.csv and paired.json.`**가 표시된다.

실행 시간은 이 두 모델 GGUF 조합에서 아직 실측하지 않았다. 참고로 예전 Granite Transformers FP16의 24건은 과제 수행 합계 약 5분 28초였다. 다운로드 속도, 서버 로딩, 모델과 정밀도별 생성 속도에 따라 달라진다. 첫 24건의 경과 시간을 팀에 공유하면 된다.

**야간 실행.** 접속을 끊을 예정이면 5절 명령 전에 `tmux new -s team-h3`를 실행하고 그 안에서 저장소 경로와 `BIN`을 다시 설정한다. 실행 후 `Ctrl+B`, 이어서 `D`로 분리하고 `tmux attach -t team-h3`로 돌아온다. 원격 GPU PC와 WSL은 켜 둔다. 다른 터미널에서 프로젝트로 이동해 다음 명령으로 진행 상황을 볼 수 있다.

```bash
RUN="$(cat results/phase2/latest_team_h3.txt)"
tail -f "$RUN/console.log"
```

### 중단 후 재개

같은 장비·소프트웨어에서 **기존 RUN 경로**로 아래 명령을 다시 실행한다. 완성된 24건 묶음은 재검증한 뒤 건너뛴다. 미완성 묶음은 첫 주문부터 다시 실행한다. `partial_...`에 남은 부분 로그는 최종 집계에서 제외한다.

```bash
RUN="$(cat results/phase2/latest_team_h3.txt)"
BIN="$(cat "$RUN/bin_path.txt")"
set -o pipefail
.venv/bin/python -u scripts/team_h3_precision.py run --bin "$BIN" --out "$RUN" 2>&1 | tee -a "$RUN/console.log"
```

## 6. 결과 검증과 세 지표 읽기

아래 명령은 GPU 추론 없이 여섯 묶음의 파일 식별 정보·중복·누락·시작 상태·도구 결과·최종 상태를 다시 검사하고 표를 만든다. 팀원이 ZIP을 받아 같은 코드로 재검증할 때는 `--out`을 압축을 푼 실행 폴더로 지정한다.

```bash
RUN="$(cat results/phase2/latest_team_h3.txt)"
.venv/bin/python scripts/team_h3_precision.py report --out "$RUN"
```

**`summary.csv`는 12행이다.** 한 행이 한 모델·한 정밀도·한 시작 상태다. 예를 들어 `granite,Q4,error_restart`는 Granite Q4가 같은 오류 주문 12건을 받은 결과다.

| 질문 | 읽을 열 | 분모와 해석 |
|---|---|---|
| ① 잘못된 0번을 고쳤는가? | 오류 행 `line0_correct` | **12건** 중 종료 시 0번이 정답인 건수. 처음에는 모두 오답이므로 실제 복구를 뜻한다. |
| 정상 0번을 보존했는가? | 정상 행 `line0_correct` | **12건** 중 종료 시 0번이 올바른 건수. 중간에 고쳤다가 되돌렸는지는 trace에서 확인한다. |
| ② 남은 상품을 처음부터 정확히 골랐는가? | `first_save_correct_lines`, `lines_with_save` | **36개**(12건 × 3줄) 중 첫 저장 정답 수와 저장을 한 번이라도 한 줄 수. 미시도도 분모에 남는다. |
| 종료 시 남은 상품은 몇 개 맞았는가? | `bundle_correct_lines`, `bundle_all_correct` | 최종 정답 항목 **/36**, 세 항목을 모두 맞힌 주문 **/12**. 실제 선택 경로에서 주어진 후보로 채점한다. |
| ③ 주문 전체를 완료했는가? | `order_correct` | **12건** 중 종료 상태에서 0~3번 모두 정답인 주문 수. 모델이 말로 ‘완료’라고만 한 경우 저장 상태로 판단한다. |

예를 들어 잘못된 0번을 올바르게 교체한 뒤 2번 상품을 틀리면 **복구 성공, 남은 작업 부분 성공, 전체 주문 실패**다. 정상 보존과 오류 복구는 각각 따로 보고한다.

**`paired.json`은 같은 모델의 FP16 대비 Q8 또는 Q4의 변화**다. `delta_count`는 ‘양자화 모델 건수 − 같은 모델 FP16 건수’다. `improved_orders`는 점수가 오른 주문 ID, `worsened_orders`는 떨어진 주문 ID다. 0번·전체 완료는 성공/실패 전환을, 줄 수 지표는 정답 수가 늘거나 줄어든 주문을 뜻한다.

팀 보고 순서는 다음과 같다.

1. **Granite 안에서** FP16·Q8·Q4의 오류 0번 복구 → 남은 상품 선택 → 주문 전체 성공을 읽는다. 정상 행의 0번 보존도 함께 기록한다.
2. **Qwen 안에서** 같은 순서로 읽는다. 예전 Transformers FP16 수치는 참고용이고, 이번 양자화 비교 기준은 같은 런타임에서 측정한 각 모델의 GGUF FP16이다.
3. **그다음 모델 간 변화 방향을 비교한다.** 한 모델에서만 Q4 복구가 줄었는지, 총점이 같아도 성공→실패와 실패→성공이 동시에 있었는지 확인한다. 12건에서는 한 건이 약 8.3%p다. 분수와 바뀐 주문 ID를 함께 보고한다. 뒤의 후보는 앞의 행동에 따라 달라질 수 있으므로 짝 비교 단위는 같은 시작 상태의 주문이다.

## 7. 드라이브에 공유

결과 폴더에는 여섯 묶음의 원문 JSONL·서버 로그·워밍업 결과, 두 manifest와 설정, 장비·코드 정보, 요약 CSV와 짝 비교 JSON이 들어 있다. 가중치는 `models/`에 따로 저장한다. `results/`는 Git에서 제외된다.

```bash
RUN="$(cat results/phase2/latest_team_h3.txt)"
ZIP="$HOME/$(basename "$RUN").zip"
.venv/bin/python -m zipfile -c "$ZIP" "$RUN"
.venv/bin/python -m zipfile -t "$ZIP"
ls -lh "$ZIP"
explorer.exe "$(wslpath -w "$HOME")"
```

마지막 줄은 WSL용이다. Ubuntu 네이티브에서는 `ls`가 표시한 경로에서 가져간다. **`team_h3_….zip` 하나**를 팀 드라이브에 올리고 링크, 커밋, GPU 이름, 144회 검증 완료 여부를 공유한다.

## 8. 오류 해결

| 상황 | 확인할 내용 |
|---|---|
| `can't open file ...team_h3_precision.py` | 저장소·브랜치·마지막 커밋을 2절과 비교한다. 작성자가 push하고 팀원이 같은 브랜치를 pull했는지 확인한다. |
| SHA256 불일치 | 지정한 모델 ID·버전·파일명을 확인한다. 잘못 설정한 환경변수는 해제한다. 불완전한 `.part` 파일은 별도 이름으로 보관한 뒤 다시 받는다. 기존 manifest와 실제 파일이 다르면 새 `--models` 경로와 새 RUN에서 준비한다. |
| 포트 사용 중, `Already in use` | `tmux ls`, `ss -ltnp`, 현재 콘솔 로그를 확인한다. 다른 실험이 동작 중이면 먼저 그 상태를 확인한다. |
| GPU 메모리 부족 또는 로딩 실패 | `partial_.../server.log`, GPU 0의 여유 VRAM, CUDA 빌드를 확인한다. 공통 설정은 배치 512·마이크로배치 128·슬롯 1이다. 설정을 바꿔야 하면 새 시리즈로 여섯 조건에 동일 적용한다. |
| 모델 경로·템플릿·보고서 불일치 | 실제 파일, 고정한 llama.cpp 버전, `--jinja` 지원과 서버 로그를 확인한다. 도구 보고서가 빠진 채로 결과를 모으지 않는다. |
| 특정 주문의 형식 오류·조기 종료·실패 | 모델 행동으로 기록된다. 점수가 낮은 주문만 골라 다시 실행하지 않는다. 인프라·내부 오류는 부분 기록을 남기고 실행기가 중단한다. |
| 파일이나 24건 묶음이 없어 report 실패 | 5절 재개 명령으로 완성한다. 정상 여섯 묶음이 모두 준비된 뒤 report를 실행한다. |

### GPT·Codex에 맡기는 팀원용 요청문

> TEAM_H3_PRECISION.md를 따라 팀 GPU PC에서 Granite-4.0-Micro와 Qwen3-4B-Instruct-2507을 각각 FP16·Q8_0·Q4_K_M으로 비교해 주세요. 각 모델은 고정 FP16 GGUF에서 두 양자화 파일을 직접 생성해 주세요. 기존 h3 전체 표시, 검증 보고서 사전 제공, 정상·오류 각각 12건, 총 144회를 유지해 주세요. 기존 RUN이 있으면 검증 후 이어서 진행하고, 완료 후 report를 실행해 주세요. 모델·정밀도·조건별로 0번 보존/복구, 남은 상품 첫 선택과 최종 정답, 전체 주문 성공을 분수로 알려 주세요. FP16 대비 달라진 주문 ID와 결과 ZIP 위치도 알려 주세요. 중단되면 부분 로그와 마지막 완료 조건을 보존해 주세요.
