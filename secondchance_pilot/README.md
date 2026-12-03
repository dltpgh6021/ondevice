# SecondChance로 Qwen3 양자화 전후의 오류 회복 비교하기

목표는 같은 실수가 이미 발생한 지점에서 출발했을 때 모델이 오류를 고치고 남은 작업까지 마칠 수 있는지 측정하는 것입니다. 1차에서는 Qwen3-4B, 2차에서는 같은 Qwen3 기본 시리즈의 0.6B·1.7B·4B를 비교합니다. 각 크기의 F16 GGUF 하나에서 Q8_0과 Q4_K_M을 직접 생성합니다. 지난 실험의 Qwen3-4B-Instruct-2507과는 체크포인트가 다릅니다.

## 1. GPU가 있는 WSL에 코드 놓기

팀이 쓰던 CUDA 지원 llama.cpp가 설치된 WSL Ubuntu를 기준으로 합니다. 실습 PC의 VS Code WSL 터미널에서 아래 명령을 실행합니다. 처음 한 번만 복제하면 됩니다.

```bash
git clone --single-branch --branch experiment/secondchance-qwen https://github.com/dltpgh6021/ondevice.git ~/ondevice-secondchance
cd ~/ondevice-secondchance/secondchance_pilot
nvidia-smi
bash go.sh pilot
```

실행기가 `~/llama-team-h3/build/bin`, 이어서 `~/llama.cpp/build/bin`을 확인합니다. 두 곳에 없으면 아래처럼 실제 빌드 폴더를 지정하고 다시 실행합니다.

```bash
export BIN="$HOME/llama.cpp/build/bin"
ls "$BIN/llama-server" "$BIN/llama-quantize"
bash go.sh pilot
```

Ubuntu 기본 도구가 없는 경우 `sudo apt install git curl python3-venv util-linux`로 설치합니다. 최초 실행 때 인터넷이 필요합니다. 모델 내려받기 전에 검사만 하려면 `bash setup.sh`와 `work/venv/bin/python verify_runner.py`를 실행하세요. 기존 프로젝트 가상환경은 활성화할 필요가 없습니다.

## 2. 먼저 4B FP16 결과 읽기

`pilot`은 공식 벤치마크 버전과 BFCL 실행 환경을 고정하고 사례 복원을 검증합니다. 공식 공개 실행 기록 10건을 재생해 채점이 맞는지 검사한 뒤 약 8.05 GB의 4B FP16을 받습니다. GPU 0, 로컬 포트 18132에서 서버를 직접 띄우고 워밍업합니다. 대기 중인 별도 llama-server를 수동으로 시작할 필요가 없습니다.

화면에 `[4B FP16 1/12] bfcl-001 U`처럼 진행률이 표시됩니다. 사례 6개 각각을 두 번 평가합니다.

| 조건 | 모델이 체크포인트에서 받는 정보 | 해석 |
| --- | --- | --- |
| U | 오류가 발생하기까지의 대화와 도구 기록 | 별도 도움 없이 회복할 수 있는가 |
| PA | 같은 기록과 공식 복구 계획 | 계획을 제공하면 회복할 수 있는가 |

두 조건 모두 이미 오류가 있는 상태에서 시작합니다. U에서 실패했다는 사실만으로 모델이 오류를 인지하지 못했다고 단정할 수는 없습니다. 각 사례의 실제 도구 호출로 원인을 확인하세요. 정상 상태에서 시작한 일반 과제 수행률은 이 실험의 측정 범위 밖입니다.

```bash
cat results/pilot/summary.csv
```

- `corrected`는 종료 시 최초 오류를 고친 사례 수입니다. 판정 불가 수는 `correction_unknown`에 나옵니다.
- `task_success`는 BFCL이 요구한 남은 모든 턴의 상태를 맞춘 사례 수입니다.
- `complete`는 SecondChance 공식 완전 회복 판정을 받은 사례 수입니다. 사례별 JSON에는 중간에 고쳤다가 다시 망가뜨린 횟수와 최종 상태도 들어 있습니다.
- `n`은 해당 조건의 사례 수입니다. 예를 들어 2/6은 오류 6개 중 2개를 고쳤다는 뜻입니다. U와 PA는 같은 6개 사례를 공유합니다.
- `mean_seconds`는 사례당 경과 시간입니다. 환경 실행과 입력 길이 점검을 포함하고 모델 다운로드와 워밍업은 제외합니다. `file_gb`는 GGUF의 실제 크기입니다. `peak_device_mib`는 0.5초마다 측정한 해당 모델 실행 중 GPU 전체의 최고 사용량으로, U와 PA가 공유합니다. 다른 GPU 작업을 종료하고 측정하세요. `token_limit_hits`는 출력 길이 한도에 닿은 응답 수입니다.

U·PA에서 모두 `corrected=0`이면 BFCL 복원 검사, 출력 잘림, 도구 호출 및 채점 기록부터 확인하세요. 두 조건 다 완전 회복이 0이어도 `corrected`에서 차이가 관찰될 수 있습니다. 파일럿 6건으로 모델 간 우열을 결론 내리기는 어렵습니다.

## 3. 같은 6개 사례에서 4B Q8·Q4 실행

```bash
cd ~/ondevice-secondchance/secondchance_pilot
bash go.sh quant
cat results/pilot/paired.csv
```

기존 FP16 결과를 확인한 뒤 같은 FP16 파일에서 Q8_0과 Q4_K_M을 각각 생성합니다. 각 정밀도에서 체크포인트·프롬프트·도구·출력 한도·채점기가 같습니다. 원본 및 결과 파일의 SHA-256을 기록합니다. 세 정밀도를 합하면 36회입니다. FP16이 이미 끝났으면 24회를 추가 실행합니다.

`paired.csv`에서 `fp16_only`는 동일 사례에서 FP16만 성공한 수, `quant_only`는 양자화 모델만 성공한 수입니다. `delta_pp`는 양자화 모델 성공률에서 FP16 성공률을 뺀 퍼센트포인트 차이이며, 양쪽 판정이 있는 `known` 쌍으로 계산합니다. 종료 시 오류 수정, 남은 작업 성공, 완전 회복이 각각 한 줄씩 나옵니다. 파일럿에서 정밀도 사이에 차이가 없는 것도 보고할 결과입니다.

## 4. 모델 크기 비교로 확장

기본 모델 성능과 로그를 검토하고 실험 설정을 확정한 뒤 실행합니다. 파일럿에서 사용한 기본 시나리오와 번호가 겹치는 변형을 제외하고, 나머지에서 기본 시나리오별 한 사례를 고정했습니다.

```bash
cd ~/ondevice-secondchance/secondchance_pilot
bash go.sh sizes
cat results/heldout/summary.csv
```

새 사례 6개 × U·PA × 3개 크기 × 3개 정밀도 = 108회입니다. 한 셀만 실행하려면 다음 예시에서 크기와 정밀도를 바꾸세요.

```bash
work/venv/bin/python -u run.py run --split heldout --size 1.7B --precision Q8
```

크기별 세 정밀도를 모두 보고하세요. 크기의 영향은 같은 정밀도에서 세 모델의 결과를 비교하고, 양자화의 영향은 각 모델의 FP16 대비 변화를 비교합니다. 이 구성은 복구 가능성이 입증된 SecondChance BFCL 일부를 대상으로 합니다. 사례 6개에서 한 건 차이는 약 16.7%p이므로 소규모 탐색 결과로 해석하세요.

## 5. 중단·복구·공유

- 같은 명령을 다시 실행하면 완료한 사례를 건너뜁니다. 설정이나 모델이 바뀌면 중단합니다. 서버 장애·입력 길이 초과는 과제 실패 점수에 포함하지 않습니다. 한 턴의 공식 행동 한도를 소진한 경우에는 모델 행동 결과로 기록합니다.
- 기본값은 컨텍스트 16384, GPU 레이어 20, 출력 한도 512, temperature 0, seed 0, thinking off입니다. 10 GB GPU에서 CPU에도 가중치를 배치하는 설정입니다. 속도는 해당 배치 방식에서 측정한 값입니다. 이 설정의 실제 메모리 여유와 소요시간은 첫 실행에서 확인하세요.
- 메모리 부족 또는 입력 길이 초과 시 실패 위치의 `server_*/server.log` 또는 `failure.json`을 확인하세요. 예를 들어 GPU 메모리 부족이면 `export SC_GPU_LAYERS=12`, 입력 길이 부족이면 `export SC_CTX=32768`로 변경할 수 있습니다. 설정을 바꿀 때는 `export SC_RESULTS_ROOT="$PWD/results_revised"`처럼 새 경로를 정한 뒤 비교할 모든 조건을 다시 실행하세요.
- 원격 연결이 끊길 수 있으면 실행 전에 `tmux new -s secondchance`로 들어가세요. 실행 중 `Ctrl+B` 다음 `D`로 빠져나오고, `tmux attach -t secondchance`로 다시 볼 수 있습니다.
- 결과 공유에는 아래 명령을 사용하세요. 원본 기록, 실행 설정, 모델 출처와 파일 해시, 요약표가 포함됩니다. 모델 가중치는 `work/models`에 있습니다.

```bash
tar -czf secondchance_pilot_results.tar.gz results/pilot
```

공식 벤치마크와 데이터는 설치 스크립트가 지정한 버전에서 가져옵니다. [SecondChance 공식 코드](https://github.com/atahandokme/secondchance/tree/15425f09bd72b43b53c6d44d7c8f159be82680a4) · [SecondChance 논문](https://arxiv.org/abs/2611.31586) · [4B FP16 배포본](https://huggingface.co/ggml-org/Qwen3-4B-GGUF/tree/2f3b082b1356a6123f7ed71e65aea340da25d53c)
