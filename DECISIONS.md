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
- 결정: 이름 `RP_Plus`, 패키지 `rp_plus` (이름은 D-015에서 `RoadPush_Plus`로 바꿈). 교육 과정에 제출하지 않는 **개인 포트폴리오 프로젝트**로 진행. 마감 없음.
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

## D-007 Stream별 추적기 구현 방식 (2026-11-16) · 상태: 결정
- 배경: batch로 탐지한 결과를 Stream마다 따로 추적해야 함. `model.track`은 모델 객체 안에 추적기를 하나만 들고 있음.
- 선택지: 1안 Ultralytics 내부 BYTETracker 직접 생성 / 2안 supervision ByteTrack / 3안 Stream별 model.track 유지
- 조사 (M3-3, RTX 4060, ultralytics 8.4.215, 샘플 사진에서 창을 옮겨 만든 가짜 영상 2개 × 40프레임):
  - 1안: "Stream별 model.track"과 "predict 한 번(batch 2) + Stream별 BYTETracker"의 프레임별 ID가 40/40 모두 일치.
  - 탐지만 비교하면 batch 1과 batch 2의 좌표 차이는 최대 약 1.3px. 탐지 개수는 모든 프레임에서 같음.
  - 추적기가 돌려주는 박스는 화면 밖으로 나갈 수 있고, model.track은 이를 화면 안으로 잘라서 줌. 자르지 않으면 좌표가 최대 약 41px 달랐음 → 1안에서도 똑같이 자름.
  - 2안: supervision 0.31.7에는 추적기 모듈이 없음. 대체는 Roboflow `trackers` 2.7.0 (Apache-2.0)의 `ByteTrackTracker`인데, 구현과 인자가 달라 Baseline과 ID가 같게 나오지 않고 의존성(supervision, scipy 등)이 늘어남.
- 결정: **1안**. `src/rp_plus/tracking.py`의 `StreamTrackers`가 Stream마다 `ultralytics.trackers.byte_tracker.BYTETracker`를 만들어 관리.
- 이유: Baseline과 같은 추적 코드라 정합성(X0) 비교가 깨끗하고, 새 의존성이 없음.
- 위험과 대응: Ultralytics 내부 API라 버전이 바뀌면 깨질 수 있음. 버전은 `requirements.lock.txt`로 고정하고, 올릴 때는 `pytest -m gpu`의 두 경로 ID 일치 테스트로 확인. 막히면 3안으로 물러남.
- 한계: 위 확인은 사진 한 장으로 만든 짧은 가짜 영상 기준. 실제 거리 영상 4개에서의 정합성은 X0(M3-10, M4-1)에서 다시 봄.

## D-008 개발·측정 장비를 RTX 4060 노트북으로 (2026-11-16) · 상태: 결정
- 배경: 개발 장비가 MSI Katana 17 (i7-13620H, RAM 32GB, RTX 4060 Laptop GPU 8GB, Windows 11)로 정해짐. D-004(Mac + Kaggle T4)를 대체.
- 결정:
  - 개발과 보고용 성능 측정을 모두 이 노트북의 RTX 4060 한 장으로. 교육용 L4는 계속 쓰지 않음. Kaggle·Colab 무료 GPU는 노트북을 못 쓸 때 동작 확인용.
  - OS는 **WSL2 Ubuntu 24.04**, 저장소와 영상은 WSL 홈(`~/work/RoadPush_Plus`) 아래. `.wslconfig` memory=24GB.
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

## D-010 영상 확보 전에 이벤트 엔진부터 개발 (2026-11-16) · 상태: 결정
- 배경: M0-6 영상 후보 조사에서 "3분 이상 + 고정 카메라 + 라이선스 분명"을 만족하는 공개 영상이 드물었음. 스톡 사이트 클립은 1분 미만이고, Wikimedia Commons에서 찾은 2개(C01, C02)는 하경이 보고 탈락시킴. docs/01은 M1 → M2 → M3 순서를 지키라고 적어 둠.
- 선택지: 1안 영상을 다 찾을 때까지 개발을 미룸 / 2안 영상이 필요 없는 작업부터 먼저 진행
- 결정: 2안. 순서를 **M2 엔진(가짜 데이터) → M1 영상·추적 로그·구역 → M2-8·M2-9 정답 목록·규칙 값 조정**으로 바꿈.
  - 영상 없이 진행: M2-1 ~ M2-6 (규칙 값 초안, 구역 판정, 상태 기계, 추적 로그 형식), M3-1 (측정 도구).
  - 영상이 있어야 진행: M1-4 ~ M1-7, M2-7 ~ M2-9, M3-2 이후.
  - 영상은 YouTube CC BY 영상 중심으로 하경이 틈날 때 모음. 권리가 조금이라도 불분명한 영상은 쓰지 않음 (docs/07 2절에 원칙 추가).
- 이유: docs/04의 테스트 T1~T15는 처음부터 가짜 구역과 가짜 발 위치로 만들게 되어 있어, 엔진 개발에는 영상이 필요 없음. 영상 찾기에 막혀 멈춰 있지 않기 위해.
- 영향: docs/01 4절의 관문 1("M1이 끝나야 이벤트 엔진을 만들 수 있다")은 "M1이 끝나야 엔진을 실제 장면에 붙이고 규칙 값을 조정할 수 있다"로 읽음. 규칙 값은 여전히 조정 구간에서만 정하고, 그 전까지는 docs/04 3절의 초안 값을 그대로 둠.

## D-011 이벤트 엔진 세부 규칙 (2026-11-16) · 상태: 결정 (조정 구간에서 재확인)
- 배경: M2-2 ~ M2-6을 구현하면서 docs/04가 정하지 않은 부분을 정해야 했음. 영상이 없는 상태에서 정한 것이라, 실제 영상의 조정 구간에서 다시 확인함.
- 결정:
  - 공통
    - `min_conf` 미만 탐지는 엔진에게 "안 보인 것"과 같음 (판정, 관찰 기간, 놓침 계산 모두).
    - "애매"(경계 근처)는 어떤 상태에서도 이전 상태를 유지.
    - end_ts는 "실제로 끝난 시각". 종료 보고는 그보다 늦게 나올 수 있음. 종료 이유를 `end_reason` 열에 남김.
  - 구역·기준선 (`zones.py`)
    - 같은 type의 구역이 겹치면 더 깊이 들어가 있는 구역을 고름.
    - 기준선의 `positive`는 화면 방향(`east`=오른쪽, `north`=위쪽 등)으로 해석. p1·p2 순서와 무관.
    - 기준선은 선분 양 끝 안쪽에서만 판정. 그래서 기준선은 보도 폭을 넉넉히 가로지르게 그림.
  - E1
    - end_ts = 보도로 돌아온 첫 시각 (`returned`), 횡단보도 진입 시각 (`crosswalk`), 마지막으로 본 시각 (`lost`).
    - 쿨다운 중에 차도로 내려가 계속 머물면, 쿨다운이 끝나는 시각부터 후보로 셈.
    - 놓친 ID는 새 ID처럼 관찰 기간부터 다시 시작하되, E1 쿨다운은 유지.
    - `min_track_age_sec`는 사람(E1, C1)에게만 적용. 차량에 적용하면 T8의 "확정 = 진입 + 10초"가 어긋남.
  - E2
    - 이미 보도에 머무는 차량의 애매한 프레임은 "머무는 중"으로 봄. 확정은 보도로 판정된 프레임에서만.
    - 보도를 `e2_end_gap_sec` 미만으로 벗어났다 돌아오면 체류 시간을 이어서 셈.
    - end_ts = 마지막으로 보도에 있던 시각. 그 뒤에도 화면에 보였으면 `left`, 아니면 `lost`.
  - E1+E2
    - E1E2 행은 E1 확정 순간의 연결 기록. 종료가 없고 end_ts는 비어 있음.
    - 거리는 사람 발 위치와, 차량이 마지막으로 보도에 있을 때의 발 위치 사이.
  - C1
    - 쪽이 바뀐 지 `c1_reverse_ignore_sec` 안에 또 바뀌면 바로 세지 않고, 그 시간만큼 조용히 그쪽에 머물면 그때 셈. docs/04 7절의 "2초 안의 반대 방향 통과 무시"를 왕복이 길어져도 한 번만 세도록 구현한 것.
    - 본문에만 있던 2초를 `c1_reverse_ignore_sec` 설정 값으로 뺌.
  - 출력
    - events.csv에 `end_reason`, `confirm_frame_idx` 열 추가 (docs/02 4.4절 갱신). 실행 조건은 `<stream>.meta.json`.
    - `rp_plus`를 `pip install -e .`로 설치 (scripts에서 import하기 위해). 결과 저장 모듈 `eventlog.py` 추가.
- 다시 볼 것 (실제 영상의 조정 구간에서):
  - 횡단보도 가장자리(margin 미달)에 선 사람이 "차도"로 판정되는 것 → E1 오탐 여부.
  - E2에서 애매를 "머무는 중"으로 보는 것 → 보도를 스친 뒤 경계에 선 차량의 오탐 여부.
  - 관찰 기간 때문에 보도에 0.5초 미만 보였다가 차도로 내려간 사람을 놓치는 정도.

## D-012 추적기 설정과 track_buffer (2026-11-16) · 상태: 보류 (실제 영상의 조정 구간에서 결정)
- 배경: docs/02는 "추적기의 frame_rate를 분석 FPS(10)로 맞춘다"고 적어 뒀는데, 설치된 ultralytics 8.4.215 소스를 열어 보니 그 인자가 없음.
- 확인한 것 (ultralytics 8.4.215, `trackers/byte_tracker.py`, `trackers/track.py`, `engine/model.py`):
  - `BYTETracker.__init__(self, args)` — `frame_rate` 인자 없음. `max_frames_lost = args.track_buffer` (프레임 수 그대로).
  - 추적 ID는 추적기 객체마다 따로 매김.
  - `update(results, img)`는 `Boxes`를 `.cpu().numpy()`한 것을 받고, `[x1, y1, x2, y2, track_id, score, cls, idx]` 배열을 돌려줌.
  - `model.track()`은 conf를 안 주면 0.1, batch는 1로 둠.
- 선택지 (track_buffer, 분석 10 FPS 기준):
  - 30프레임(기본값, 약 3초): 가려졌다 나온 대상을 같은 ID로 되찾기 쉬움. 대신 다른 대상에 ID가 잘못 이어질 위험이 큼.
  - 10프레임(약 1초): 원본 30fps 전 프레임에 기본값을 쓸 때와 같은 시간. 가림에 약함.
- 결정: 지금은 기본값 30을 `configs/trackers/bytetrack.yaml`에 둠. 영상이 생기면 조정 구간에서 ID 끊김·잘못 이어짐을 보고 정함.
- 영향:
  - 추적기가 3초까지 같은 ID로 되찾을 수 있으므로, 엔진의 `lost_sec`(1초) 뒤에 같은 ID가 다시 나타나는 일이 실제로 생김. 엔진은 이때 새 ID처럼 관찰 기간부터 다시 보고 E1 쿨다운만 유지 (D-011).
  - D-007(Stream별 추적기 방식)의 1안은 위 `update()` 형식으로 구현 가능해 보임. 결정은 M3-3에서.

## D-013 FP16은 `quantize=16`으로 넘김 (2026-11-16) · 상태: 결정
- 배경: docs/05의 X2는 `half=True`로 FP16을 켠다고 적어 뒀는데, 설치된 ultralytics 8.4.215에서 `half=` 인자를 넘기면 "deprecated, use quantize instead" 경고가 나옴.
- 확인한 것 (ultralytics 8.4.215, `cfg/default.yaml`): `quantize`가 `half`·`int8`을 대체. predict에서는 `16`/`fp16`이 FP16, `32`/`fp32`/없음이 FP32.
- 결정: 실험 설정 파일의 키는 `half: true/false` 그대로 두고(문서·결과 CSV의 열 이름과 맞춤), Ultralytics에 넘길 때만 `quantize=16`으로 바꿈 (`pipeline/common.py`의 `precision_kwargs`).
- 영향: X2 실험 기록에는 "half=true → quantize=16"이라고 적음. TensorRT export(X5a)의 인자도 같은 방식으로 바뀌었을 수 있으니 그때 소스를 다시 확인.

## D-014 품질 평가 도구의 세부 규칙 (2026-11-16) · 상태: 결정 (정답 목록을 만들 때 재확인)
- 배경: M5-2(`eval/gt.py`, `eval/score.py`, `eval/run.py`, `scripts/evaluate.py`)를 영상보다 먼저 만들면서 docs/06이 정하지 않은 부분을 정함.
- 결정:
  - 정답 목록에 type `C1_WINDOW`(ts = 시작, end_ts = 끝)를 추가. C1은 정해 둔 구간에서만 세므로, 어느 구간을 셌는지 있어야 엔진 개수와 비교할 수 있음. 구간이 없으면 C1은 채점하지 않음.
  - "애매" 정답: note에 "애매"가 들어 있으면 평가에서 뺌. 놓쳐도 누락이 아니고, 엔진이 그 근처(허용 오차 안)에서 잡은 이벤트도 맞음·오탐 어느 쪽으로도 세지 않음. 확실한 정답과 먼저 짝지은 뒤 남은 이벤트에만 적용.
  - 구간(split): 엔진 이벤트는 start_ts, 정답은 ts가 그 구간에 속한 것만 사용.
  - E1E2 행은 E1의 연결 기록이라 따로 채점하지 않음.
  - 합계 줄의 정밀도·재현율은 Stream별 비율의 평균이 아니라 합친 개수로 계산.
  - 0으로 나눌 수 없는 비율은 0이 아니라 빈 값.
  - C1은 방향별로 합쳐서 셈 (기준선이 Stream에 여러 개여도 구분하지 않음).
  - 허용 오차 2초는 `configs/eval.yaml`의 `match_tolerance_sec`.
  - 평가 구간(`--split eval`) 결과가 이미 있으면 덮어쓰지 않고 멈춤. `--overwrite`를 줘야 다시 계산.
  - 출력: `results/events/<split>_summary.csv`, `_matches.csv`(사건별 판정), `_c1.csv`, `_meta.json`.
- 이유: 평가 구간 점수를 여러 번 보며 값을 고르는 실수를 도구 차원에서 한 번 더 막고, 사건별 판정 파일로 실패 사례 분석(M5-3)을 바로 시작할 수 있게 하려는 것.

## D-015 저장소·프로젝트 이름을 RoadPush_Plus로 변경 (2026-11-24) · 상태: 결정
- 배경: `RP_Plus`는 줄임말이라 저장소 첫 화면만 봐서는 RoadPush에서 출발한 프로젝트인지 알기 어려움.
- 결정: GitHub 저장소 이름과 문서·화면의 프로젝트 이름을 `RoadPush_Plus`로 바꿈 (`github.com/sesacgkrud/RoadPush_Plus`). 작업 폴더는 `~/work/RoadPush_Plus`, 백업 폴더는 `RoadPush_Plus_backup/`. 파이썬 패키지 `rp_plus`와 환경 변수 `RP_PLUS_REPO`는 그대로 둠. `docs/logs/`의 지난 작업일지는 기록이라 고치지 않음.
- 이유: 이름에서 RoadPush와의 관계가 바로 보이게 하려는 것. 패키지 이름까지 바꾸면 모든 import와 설치를 다시 해야 해서 이득에 비해 변경이 큼.
