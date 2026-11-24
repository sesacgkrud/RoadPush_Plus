# CLAUDE.md — RoadPush_Plus 작업 지침

이 파일은 이 저장소에서 일하는 AI 코딩 도우미(Claude)가 매 세션 처음에 읽는 지침이에요. 사람(하경)도 같은 규칙을 따라요.

## 1. 프로젝트 한 줄

고정 카메라 거리 영상 여러 개를 GPU 한 장으로 동시에 분석해 보행안전 이벤트(E1 보행자 차도 이탈, E2 보도 점유, E1+E2, C1 통행량)를 기록하고, 측정을 근거로 처리 성능을 최적화하는 개인 프로젝트예요. 팀 프로젝트 RoadPush에서 출발한 개인 확장 작업이에요.

## 2. 세션 시작할 때 할 일

1. `TASKS.md`에서 지금 진행 중인 마일스톤과 다음 체크박스를 확인해요.
2. `DECISIONS.md`의 최근 결정을 확인해요. 결정과 다르게 구현하려면 먼저 하경에게 물어요.
3. 작업과 관련된 docs 문서를 읽어요 (아래 표).

| 작업 | 먼저 읽을 문서 |
|---|---|
| 이벤트 판정, 구역, 상태 기계 | docs/04_이벤트엔진_명세.md |
| 파이프라인, 추적기, 파일 형식 | docs/02_아키텍처.md |
| 성능 측정, 실험 스크립트 | docs/05_실험계획.md |
| 정답 목록, 정밀도·재현율 | docs/06_품질평가.md |
| 영상 추가, 출처 기록 | docs/07_데이터_영상관리.md, docs/DATA.md |
| 저장소 공개, README, 외부 자산 | docs/08_출처_권리_원칙.md |

## 3. 절대 규칙 (어기면 안 돼요)

1. **RoadPush 팀 자산을 넣지 않아요.** 팀 저장소(RoadPush_FE, RoadPush_BE)의 코드를 복사하거나 고쳐서 넣지 않고, DeepLab 등 팀 학습 가중치, 화면 디자인, 데이터, 발표 자료도 넣지 않아요. 팀 코드를 "참고해서 비슷하게" 다시 쓰는 것도 하지 않아요. 필요한 기능은 이 문서의 명세로부터 새로 설계해요.
2. **수업 노트북 코드를 그대로 붙여 넣지 않아요.** GPU 과정·퓨리오사 과정에서 배운 개념은 쓰되, 코드는 이 저장소 구조에 맞게 직접 다시 작성해요.
3. **영상 원본, 추적 로그 원본, 모델 가중치(.pt, .engine)는 커밋하지 않아요.** `.gitignore`를 지켜요. 영상은 `docs/DATA.md`에 링크와 라이선스만 기록해요.
4. **사람 얼굴·번호판이 알아볼 수 있게 찍힌 이미지는 커밋하지 않아요.** 증거 이미지와 데모 GIF는 흐림 처리한 것만 `results/`에 넣고, 증거 이미지 파일 이름은 `blur_`로 시작해요 (`.gitignore`가 그 이름만 허용해요).
5. **측정 숫자를 지어내거나 추정해서 문서에 쓰지 않아요.** 모든 숫자는 `results/`의 CSV에서 나와야 하고, 아직 없으면 "–" 또는 "측정 전"으로 둬요.
6. **성능 비교는 같은 GPU(RTX 4060 Laptop)에서 같은 조건으로 잰 값끼리만 해요.** 측정 전 docs/03 2절 체크리스트를 확인하고, GPU 이름·성능 모드·클럭·온도를 결과에 같이 저장해요.
7. **평가 구간을 보고 규칙 값(N, T, margin 등)을 고르지 않아요.** 값은 조정 구간에서만 정해요 (docs/06).

## 4. 코드 작성 원칙

- 실행 환경: Windows 11 노트북의 **WSL2 Ubuntu**, 저장소는 `~/work/RoadPush_Plus` (`/mnt/c` 아래 금지). GPU는 RTX 4060 Laptop 8GB, `device=0`.

- 언어: Python 3.12. 패키지 이름은 `rp_plus`, 코드는 `src/rp_plus/` 아래에 둬요.
- 이벤트 엔진(`events.py`, `zones.py`)은 **GPU·Ultralytics에 의존하지 않는 순수 Python + numpy/OpenCV**로 만들어요. 추적 로그 CSV만 있으면 GPU 없이 돌아가야 해요.
- 시간 기준 규칙은 **프레임 수가 아니라 초(media_ts)** 로 정해요. 분석 FPS(stride)를 바꿔도 규칙이 같은 뜻이 되게 하려는 거예요.
- 설정 값은 코드에 박지 않고 `configs/` 아래 YAML/JSON에서 읽어요. 실험 하나 = 설정 파일 하나.
- 결과 파일에는 실행 조건을 같이 남겨요: 설정 파일 이름, git commit, GPU 이름, 라이브러리 버전.
- 테스트: `pytest`. 이벤트 엔진 규칙을 바꾸면 `tests/`의 사례를 먼저 고치거나 추가하고 나서 코드를 바꿔요.
- 작은 단위로 커밋하고, 커밋 메시지는 한국어로 "무엇을 왜" 한 줄 + 필요하면 본문.
- 외부 라이브러리 API(특히 Ultralytics 내부 추적기)는 버전마다 달라요. 추측하지 말고 설치된 버전의 소스를 열어 확인한 다음 쓰고, 확인한 버전을 주석으로 남겨요.

## 5. 수업 밖 기술 표시

이 프로젝트에는 수업(GPU 다중 영상 추론 과정)에서 배우지 않은 기술도 들어가요. 문서와 README에서는 그런 기술을 "직접 새로 익힌 것"으로 따로 표시해요. 현재 목록:
- `cv2.pointPolygonTest` 기반 다각형 구역 판정
- batch 탐지 결과를 Stream별 ByteTrack 추적기에 나눠 넣기 (`tracking.py`, Ultralytics 내부 BYTETracker 직접 사용 — D-007)
- WSL2 환경 구성, 노트북 GPU 측정 조건 고정(전원·성능 모드·클럭/온도 기록)
- (선택) TensorRT export, 얼굴 흐림 처리, Streamlit 대시보드(5주차에 배우지 않았다면)

새로 추가하면 이 목록과 DECISIONS.md에 적어요.

## 6. 하경과 일하는 방식

- 설명은 한국어 해요체로, 처음 보는 사람도 이해할 수 있게 차근차근 써요. 필요하면 mermaid 그림을 곁들여요.
- 하경이 직접 구현하며 배우는 것이 이 프로젝트의 목적이에요. 큰 기능은 한 번에 다 짜지 말고, 설계 → 핵심 함수 → 테스트 → 연결 순서로 나눠서 진행하고 단계마다 무엇을 했는지 짧게 설명해요.
- 결정이 필요한 갈림길(구조 변경, 범위 추가, 규칙 값 변경)에서는 선택지와 장단점을 제시하고 하경이 고르게 해요. 고른 것은 `DECISIONS.md`에 기록해요.
- 작업을 끝내면 `TASKS.md` 체크박스를 갱신하고, 그날 작업은 `docs/logs/YYYY-MM-DD.md`(템플릿: docs/templates/작업일지.md)에 남겨요.
- 실험을 돌리면 `docs/experiments/` 아래에 실험 기록(템플릿: docs/templates/실험기록.md)을 남겨요.

## 7. 자주 쓰는 명령 (구현되면 갱신)

```bash
pytest -q                                              # 테스트 (GPU 테스트 제외)
pytest -q -m gpu                                       # GPU 테스트 (실제 YOLO11 + ByteTrack, 가중치 내려받음)
python scripts/make_tracklog.py --stream S01           # 추적 로그
python scripts/draw_zones.py --stream S01              # 구역 미리보기
python scripts/run_events.py --stream S01              # 이벤트 판정
python scripts/evaluate.py --split tune                # 품질 평가 (조정 구간, 여러 번 가능)
python scripts/evaluate.py --split eval                # 품질 평가 (평가 구간, 마지막에 한 번만)
python scripts/run_experiment.py --config configs/experiments/B0.yaml  # 성능 실험 (GPU)
python scripts/compare_consistency.py --a X0_baseline --b X0_batched      # X0 정합성 비교
python scripts/profile_experiment.py --config configs/experiments/B0.yaml  # Profiler (GPU)
python scripts/render_video.py --stream S01            # 결과 영상 (흐림 처리, data/renders/)
python scripts/make_figures.py --throughput B0 X1 X2 --profiler B0 X1   # 보고용 그림 (results/figures/)
streamlit run app/dashboard.py                         # 대시보드
```
