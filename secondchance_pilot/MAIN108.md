# Qwen3-4B-Instruct-2507 본실험 실행 가이드

**같은 GPU 실습 PC의 WSL 터미널에서** 이전 실험 폴더 옆에 새 브랜치를 복제하세요. 이전 실험 폴더에는 가상환경, 모델 경로 기록, 야간 진단의 원본 결과가 있습니다. 큰 모델을 다시 다운로드하거나 양자화할 필요가 없습니다.

## 1. 복제 및 사전 점검

```bash
git clone --branch experiment/secondchance-2507-main --single-branch https://github.com/dltpgh6021/ondevice.git ~/ondevice-main108
cd ~/ondevice-main108/secondchance_pilot
bash main108.sh check
```

첫 점검의 예상 출력은 `Validated 6 imported PA episodes. Scored 6/114. Remaining 108.`입니다. 체크포인트 19개를 복원하고 2507 모델 3개의 SHA-256, 서버 빌드, GPU·드라이버 및 기존 6회의 채점을 확인합니다. 모델 파일을 읽어 해시를 계산하는 동안 잠시 출력이 없을 수 있습니다. 기본 Qwen3-4B와 2507은 별도 모델입니다. 본실험에는 2507 결과만 포함합니다.

기본 이전 폴더는 `~/ondevice-secondchance/secondchance_pilot`입니다. 이전 폴더나 llama.cpp 설치 위치가 다르면 아래처럼 **자신의 실제 경로**를 먼저 지정하세요. 사전 점검과 실행은 같은 터미널에서 진행하세요.

```bash
export SC_PREVIOUS="$HOME/ondevice-secondchance/secondchance_pilot"
export BIN="$HOME/llama.cpp/build/bin"
```

모델 파일만 이동했다면 오류가 지목한 정밀도의 `SC_MODEL_FP16`, `SC_MODEL_Q8`, `SC_MODEL_Q4`에 실제 GGUF 파일 절대 경로를 지정하세요. 이전 결과 폴더 대신 압축파일만 남았다면 이전 프로젝트의 `results/` 아래에 받은 `sc_pa_night.tar.gz`를 풀어서 `results/sc_pa_night/settings.json`과 원본 JSON이 보이도록 하세요. 실행은 이전 `work/venv`와 공식 벤치마크 체크아웃을 사용합니다.

## 2. 한 번에 실행

```bash
bash main108.sh start
tail -f results/main108.log
```

첫 `RUNNING`에서 사례 ID와 정밀도를 확인하세요. `Ctrl+C`는 로그 보기만 종료합니다. 원격 접속을 종료해도 백그라운드 작업은 계속됩니다. 실습 PC와 WSL은 켜 둡니다. 이미 시작한 작업을 다시 확인하려면 `bash main108.sh status`를 쓰세요.

| 순서 | 평가 대상 | 신규 실행 |
|---|---|---:|
| 먼저 PA | 공식 복구 계획을 제시. 19개 중 기존 PA 진단 2개를 제외한 17개 × 3개 정밀도 | 51 |
| 다음 U | 추가 도움 없이 동일한 오류 상태에서 재개. 19개 × 3개 정밀도 | 57 |

정밀도 순서는 FP16, Q8_0, Q4_K_M입니다. PA 성공 수와 무관하게 U까지 진행합니다. 기존 설정의 출력 상한 512, temperature 0, seed 0, thinking off, 컨텍스트 16384 및 GPU 배치를 유지합니다. 새 서버는 동적으로 선택한 로컬 포트를 쓰며 모델 응답 대기는 요청당 900초입니다. 각 서버의 워밍업은 사례 시간에서 제외합니다.

이미 채점된 결과는 원자적으로 저장합니다. 실행이 멈추면 `status.json`, `last_error.txt`, 해당 서버의 `server.log`와 실패 기록을 확인하세요. 일시적 추론 연결 오류는 새 서버에서 해당 사례를 처음부터 한 번 재시도합니다. 입력 길이 초과 사례는 미완료로 기록하고 다른 사례를 계속 수행합니다. 미완료는 0점으로 집계하지 않습니다. 원인을 해결한 후 같은 폴더에서 `bash main108.sh start`로 재개하세요. 실험 도중 설정을 바꾸면 기존 조건과 합칠 수 없습니다.

## 3. 결과 전달

```bash
bash main108.sh status
explorer.exe results
```

`DONE`과 `main108.tar.gz` 생성이 확인되면 그 파일 하나를 공유하세요. 중단된 경우 `main108_incomplete.tar.gz`와 `main108.log`를 공유하세요. 가장 최근 실패 로그가 재개 이후에도 남을 수 있으므로 최종 상태는 `status.json`과 건수로 판단하세요.

- `summary.csv`는 정밀도·도움 조건별 종료 시 원래 오류를 고친 수, 전체 과제 성공 수, 완전 회복 수, 시간, 저장공간을 제공합니다. 분모는 `n`, 예정 건수는 `expected`입니다.
- `episodes.csv`는 사례별 중간 복구 여부·되돌림 횟수·도구 호출 수·출력 한도 도달 횟수와 출처를 담습니다. `paired.csv`는 같은 조건과 체크포인트에서 FP16만 성공한 수와 양자화 모델만 성공한 수를 비교합니다. `delta_pp`는 양자화 모델에서 FP16을 뺀 성공률 차이입니다.
- `memory.csv`는 서버 세션별 GPU 전체 최대 사용량(MiB)을 담습니다. 같은 GPU에서 다른 작업을 함께 돌리지 마세요.
- `diagnostic2`는 모델 선정에 사용한 015·016, `other17`은 나머지, `all19`는 전체입니다. 두 사례의 U 결과는 이번에 새로 측정합니다. 19개는 체크포인트 수이며 일부는 같은 기본 과제의 변형입니다. 이전 기본 4B 파일럿에서 사용한 사례도 포함되므로 나머지 17개를 완전한 맹검 표본이라고 해석하지 않습니다.
- 기존 두 사례의 실측 약 9.6분/건을 단순 적용하면 신규 108회는 약 17시간입니다. 실제 시간은 대화 길이와 호출 횟수에 따라 달라집니다.
