# DECISIONS — 결정 기록

중요한 선택을 할 때마다 한 항목씩 추가해요. 결정을 바꿀 때는 지우지 말고 새 항목을 만들고 이전 항목에 "→ D-0xx로 대체"라고 적어요.

형식:
```
## D-0xx 제목 (YYYY-MM-DD) · 상태: 결정 / 보류 / 대체됨
- 배경:
- 선택지:
- 결정:
- 이유:
```

---

## D-001 프로젝트 이름과 성격 (2026-11-16) · 상태: 결정
- 배경: 팀 프로젝트 RoadPush가 공모전 심사 중. 교육 최종 프로젝트로 RoadPush 확장을 내려다가, 교육 제출은 다른 주제로 하기로 함.
- 결정: 이름 `RP_Plus`, 패키지 `rp_plus`. 교육 과정에 제출하지 않는 **개인 포트폴리오 프로젝트**로 진행. 마감 없음.
- 이유: 공모전과 교육 제출 사이의 중복·노출 우려를 없애고, RoadPush에서 못 한 AI 엔진 구현을 직접 해 보기 위해.

## D-002 팀 자산 미사용 (2026-11-16) · 상태: 결정
- 결정: RoadPush 팀 코드(FE·BE), DeepLab 등 팀 가중치, 화면 디자인, 데이터, 발표 자료를 쓰지 않음. 이번에 새로 작성하는 부분만 저장소에 넣음.
- 이유: RoadPush는 팀 공동 결과물. 개인 저장소에는 개인 기여만.

## D-003 저장소와 공개 시점 (2026-11-16) · 상태: 결정
- 결정: 개인 계정 private 저장소. README에 출발점(RoadPush에서 출발한 개인 확장)과 기여 범위를 처음부터 기록. public 전환은 공모전 결과 이후 docs/08 점검표를 통과한 뒤.
- 라이선스: AGPL-3.0 (Ultralytics 사용).

## D-004 GPU 환경 (2026-11-16) · 상태: 대체됨 → D-008
- 배경: 교육용 Colab Enterprise L4는 교육 과정 자원이고 11/20까지만 사용 가능.
- 결정: 개발은 Mac mini M4(MPS/CPU), 보고용 성능 측정은 Kaggle 무료 GPU T4 한 장으로 고정. 교육용 L4는 쓰지 않음.
- 영향: 수업에서 L4로 잰 수치는 비교 대상이 아니라 "방향 참고"로만 씀.

## D-005 실시간 정의와 분석 FPS (2026-11-16) · 상태: 결정
- 결정: Stream당 분석 10 FPS. 지표는 RTF = 처리 FPS ÷ (Stream 수 × 10). RTF ≥ 1인 최대 카메라 수를 보고. 표현은 "실시간 처리가 가능한 성능 검증".
- 이유: 30fps 4개 영상 전 프레임(120 FPS)은 수업 측정(4 Stream 약 79 FPS, L4)으로 볼 때 비현실적.

## D-006 이벤트 엔진 설계 원칙 (2026-11-16) · 상태: 결정
- 결정: 이벤트 엔진은 추적 로그만으로 동작하는 순수 Python 모듈. 시간 규칙은 초 단위. 구역은 카메라마다 직접 그린 다각형. 규칙 값은 조정 구간에서만 조정.
- 이유: GPU 없이 개발 가능, stride를 바꿔도 같은 뜻 유지, 수업 3-4의 "결과 보고 기준선 고르기" 실수 방지.

## D-007 Stream별 추적기 구현 방식 · 상태: 보류 (M3-3에서 결정)
- 선택지: 1안 Ultralytics 내부 BYTETracker 직접 생성 / 2안 supervision ByteTrack / 3안 Stream별 model.track 유지
- 결정: (M3에서 조사 후 기록)

## D-008 개발·측정 장비를 RTX 4060 노트북으로 (2026-11-16) · 상태: 결정
- 배경: 개발 장비가 MSI Katana 17 (i7-13620H, RAM 32GB, RTX 4060 Laptop GPU 8GB, Windows 11)로 정해짐. D-004(Mac + Kaggle T4)를 대체.
- 결정:
  - 개발과 보고용 성능 측정을 모두 이 노트북의 RTX 4060 한 장으로. 교육용 L4는 계속 쓰지 않음. Kaggle·Colab 무료 GPU는 노트북을 못 쓸 때 동작 확인용.
  - OS는 **WSL2 Ubuntu 24.04**, 저장소와 영상은 WSL 홈(`~/work/RP_Plus`) 아래. `.wslconfig` memory=24GB.
  - 측정 조건 고정: 전원 어댑터 연결, MSI Center Extreme Performance, Windows 최고 성능, GPU 쓰는 앱 종료, 반복 사이 60초 쉬기, 클럭·온도·전력 기록.
  - X5 TensorRT FP16을 선택 → 권장으로 올림.
- 이유:
  - 내 GPU라 사용 시간 제한·세션 끊김·영상 업로드가 없음. 개발하던 그 자리에서 바로 측정 가능.
  - WSL2는 Windows와 CUDA 추론 속도가 거의 같으면서 torch.compile·TensorRT 같은 추가 최적화를 시도하기 쉽고, 수업 Colab과 같은 Linux 명령을 씀.
  - `/mnt/c` 경로는 파일 읽기가 느려 영상 디코딩 측정을 왜곡할 수 있음.
- 영향: 결과는 "RTX 4060 Laptop 8GB, 최대 성능 모드" 조건과 함께 보고. 노트북 GPU라 같은 이름이어도 다른 노트북과는 전력 한도가 달라 직접 비교하지 않음. 수업 L4 수치는 방향 참고만.

## D-009 GPU 샘플러 질의 항목과 PyTorch CUDA 빌드 (2026-11-16) · 상태: 결정
- 배경: docs/03 2절의 샘플러 질의 항목 중 WSL에서 `[N/A]`인 것이 있는지 확인해야 함 (M0-5). PyTorch CUDA 빌드도 설치 시점의 최신으로 정해야 함 (M0-4).
- 확인 (Ubuntu-24.04 WSL, 드라이버 616.92, nvidia-smi 615.71.08):
  - `timestamp, utilization.gpu, memory.used, clocks.sm, temperature.gpu, power.draw` 6개 모두 값이 나옴. Windows 쪽 nvidia-smi와 같은 값.
  - 샘플러에 없는 `power.limit`, `fan.speed`는 `[N/A]`.
- 결정:
  - 샘플러 질의는 docs/03 2절 그대로 6개 항목을 씀. 빼는 항목 없음.
  - PyTorch는 `cu132` 인덱스의 torch 2.15.0 + torchvision 0.29.2. 정확한 버전은 `requirements.lock.txt`.
- 이유: docs/03의 `cu128`은 예시였고, 설치 시점에 최신 torch(2.15.0)가 올라온 인덱스가 `cu132`였음.
- 영향: 전력 한도(`power.limit`)를 읽을 수 없으므로 "전력 제한에 걸렸는지"는 `power.draw`와 `clocks.sm` 변화로 판단.
