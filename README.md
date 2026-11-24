# RoadPush_Plus

**다중 거리 영상에서 보행안전 이벤트를 찾아내는 GPU 추론 엔진**

고정 카메라 영상 여러 개를 GPU 한 장으로 동시에 분석합니다. "보행자가 보도에서 차도로 밀려나는 순간"과 "보도를 막고 서 있는 차량·이륜차"를 이벤트로 기록하고, 측정을 근거로 처리 성능을 끌어올립니다.

> 상태: 🚧 개발 중 (2026-11 시작). 결과 수치는 실험이 끝나면 이 문서에 채웁니다.

---

## 출발점과 기여 범위

이 저장소는 팀 프로젝트 **RoadPush**(2026 AI 라이프 솔루션 챌린지 출품작, "AI 기반 보도 단절 판정 및 보행안전 관제 플랫폼")에서 출발한 **개인 확장 작업**입니다.

- RoadPush에서 저는 팀장으로 프로젝트를 이끌며 백엔드·서버를 주로 맡았습니다. RoadPush는 사진 한 장에서 보도 단절을 판정합니다.
- RoadPush_Plus는 그 문제를 **영상**과 **여러 대의 카메라**로 넓히고, 탐지·추적·이벤트 판정·성능 최적화를 제가 직접 구현하는 프로젝트입니다.
- 이 저장소의 코드는 모두 새로 작성했습니다. RoadPush 팀의 코드, 학습 가중치(DeepLab 등), 화면 디자인, 데이터는 포함하지 않습니다.
- RoadPush의 아이디어와 이름은 RoadPush 팀의 공동 결과물입니다.

## 무엇을 찾아내나요

| 코드 | 이벤트 | 판정 방법 (요약) |
|---|---|---|
| E1 | 보행자 차도 이탈 | 보도에 있던 사람의 발 위치가 차도 구역에 일정 시간 이상 머묾 (횡단보도 제외) |
| E2 | 보도 점유 | 차량·이륜차의 발 위치가 보도 구역에 일정 시간 이상 머묾 |
| E1+E2 | 점유로 인한 차도 보행 의심 | 같은 카메라에서 E2가 진행 중일 때 생긴 E1을 묶어 표시 |
| C1 | 통행량 | 보도 위 기준선을 지나간 사람 수 (방향별) |
| E3 (선택) | 이륜차 보도 주행 | 자전거·오토바이가 보도 안에서 일정 거리 이상 이동 |

자세한 정의: [docs/00_기획서.md](docs/00_기획서.md), [docs/04_이벤트엔진_명세.md](docs/04_이벤트엔진_명세.md)

## 구조

```mermaid
flowchart LR
  subgraph R[Reader 스레드 × Stream 수]
    V1[영상 S01] --> Q
    V2[영상 S02] --> Q
    V3[영상 S03] --> Q
    V4[영상 S04] --> Q
  end
  Q[(Frame Queue)] --> B[Batch Builder]
  B --> G[GPU Worker<br/>YOLO11 predict 1회]
  G --> T1[추적기 S01]
  G --> T2[추적기 S02]
  G --> T3[추적기 S03]
  G --> T4[추적기 S04]
  T1 & T2 & T3 & T4 --> E[이벤트 엔진<br/>구역 판정 + 상태 기계]
  E --> O[(events.csv<br/>증거 이미지<br/>결과 영상)]
```

여러 영상의 프레임을 한 batch로 묶어 탐지하고, 결과를 영상(Stream)마다 따로 둔 ByteTrack 추적기에 나눠 넣습니다. 이 "Stream별 추적기"가 이 프로젝트의 핵심 기술 과제입니다. 자세한 설계: [docs/02_아키텍처.md](docs/02_아키텍처.md)

## 결과 (작성 예정)

| 항목 | Baseline | 최종 | 비고 |
|---|---|---|---|
| 4 Stream 처리량 (FPS) | – | – | 같은 GPU, 같은 프레임 |
| 실시간 처리 가능한 최대 카메라 수 | – | – | Stream당 10 FPS 기준 |
| E1 정밀도 / 재현율 | – | – | 평가 구간, 직접 만든 정답 |
| E2 정밀도 / 재현율 | – | – | |

"실시간"은 **처리 속도 배율 = 실제 처리 FPS ÷ (카메라 수 × 10 FPS) ≥ 1** 로 정의합니다. 저장된 영상 파일로 측정한 값이므로 "실시간 처리가 가능한 성능을 검증"한 것이며, 실제 CCTV 스트림에 연결한 시스템은 아닙니다.

## 실행 방법 (작성 예정)

```bash
# 1) 환경
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install -e .

# 2) 추적 로그 만들기 (영상 1개)
python scripts/make_tracklog.py --stream S01

# 3) 추적 로그로 이벤트 판정 (GPU 불필요)
python scripts/run_events.py --stream S01

# 4) 성능 실험 (GPU)
python scripts/run_experiment.py --config configs/experiments/X1.yaml
```

영상 원본은 저장소에 넣지 않습니다. 출처 링크와 라이선스는 [docs/DATA.md](docs/DATA.md)에 있습니다.

## 기술 스택

Python 3.12 · PyTorch · Ultralytics YOLO11 · ByteTrack · OpenCV · pandas · pytest · Streamlit · WSL2 Ubuntu · NVIDIA RTX 4060 Laptop GPU 8GB (개발·측정)

## 한계 (작성 예정)

- 고정 카메라만 다룹니다. 이동 카메라는 범위 밖입니다.
- COCO 사전학습 모델을 쓰므로 전동킥보드는 따로 탐지하지 않습니다.
- 정답 이벤트 목록은 직접 만든 소규모 표본입니다.

## 문서

| 문서 | 내용 |
|---|---|
| [docs/00_기획서.md](docs/00_기획서.md) | 배경, 문제, 목표, 이벤트 정의, 범위, 성공 기준 |
| [docs/01_최종계획서.md](docs/01_최종계획서.md) | 마일스톤, 일정, 관문, 위험, 우선순위 |
| [docs/02_아키텍처.md](docs/02_아키텍처.md) | 구조, 모듈, 파일 형식 |
| [docs/03_개발환경_가이드.md](docs/03_개발환경_가이드.md) | WSL2·GPU 환경, 측정 조건 고정, 작업 방식 |
| [docs/04_이벤트엔진_명세.md](docs/04_이벤트엔진_명세.md) | 이벤트 판정 규칙, 상태 기계, 테스트 사례 |
| [docs/05_실험계획.md](docs/05_실험계획.md) | 성능 측정 방법, 실험 B0·X1~X5 |
| [docs/06_품질평가.md](docs/06_품질평가.md) | 정답 목록, 정밀도·재현율 |
| [docs/07_데이터_영상관리.md](docs/07_데이터_영상관리.md) | 영상 선정, 라이선스, 개인정보 |
| [docs/08_출처_권리_원칙.md](docs/08_출처_권리_원칙.md) | 넣으면 안 되는 것, 공개 전 점검표 |
| [docs/09_보고서_포트폴리오.md](docs/09_보고서_포트폴리오.md) | README 완성 기준, 포트폴리오 구성 |

## 라이선스

AGPL-3.0. 이 프로젝트는 AGPL-3.0으로 배포되는 [Ultralytics](https://github.com/ultralytics/ultralytics)를 사용합니다.
