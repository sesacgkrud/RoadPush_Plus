# TASKS — RoadPush_Plus 할 일

체크박스는 끝날 때마다 갱신해요. 각 마일스톤의 **완료 기준**을 만족해야 다음으로 넘어가요. 일정·우선순위는 docs/01_최종계획서.md.

상태: 🟡 M2 엔진 먼저 진행 중 (D-010) · M0-3 드라이버 확인, M0-6·M1 영상은 병행 (최종 갱신 2026-11-16)

---

## M0 준비 (제안 11/27, 2h)

- [x] M0-1 개인 계정에 **private** 저장소 `RP_Plus` 생성, 이 문서 세트 커밋·push (2026-11-24 `RoadPush_Plus`로 이름 변경, D-015)
- [x] M0-2 GitHub에서 LICENSE 추가 (AGPL-3.0)
- [ ] M0-3 Windows NVIDIA 드라이버 최신화, WSL2 Ubuntu 24.04 설치, `.wslconfig` 메모리 24GB (docs/03 3.1) — WSL·`.wslconfig` 완료, 드라이버 최신 여부 확인만 남음 (현재 616.92)
- [x] M0-4 WSL 안에 Python 3.12 가상환경, CUDA PyTorch + requirements 설치, `requirements.lock.txt` 저장 (docs/03 3.2)
- [x] M0-5 `nvidia-smi` 질의 항목(클럭·온도·전력) 중 WSL에서 N/A인 것 확인 → DECISIONS.md
- [ ] M0-6 영상 후보 8개 링크·라이선스 수집 → docs/DATA.md 후보 표

**완료 기준**: 저장소에 문서가 있고, WSL에서 `torch.cuda.is_available()`이 True, 기기 이름이 RTX 4060 Laptop GPU.

## M1 데이터 확보 (제안 11/28~29, 8h)

- [ ] M1-1 후보 8개 → 4개 선발 (docs/07 기준), docs/DATA.md 작성, 영상은 `~/work/RoadPush_Plus/data/videos/`에 두고 Google Drive에 백업
- [ ] M1-2 `configs/streams.yaml` 작성: 사용 구간, 조정/평가 경계 (정답 만들기 전에)
- [x] M1-3 `src/rp_plus/video.py`: 영상 정보 읽기(fps, 해상도, 길이), stride 계산, media_ts
- [ ] M1-4 `scripts/make_tracklog.py`: RTX 4060에서 Stream별 추적 로그 + 분석 프레임 목록 저장 (docs/02 4.2) — 스크립트 완료(샘플 사진 영상으로 GPU 동작 확인), 실제 영상 4개 실행이 남음
- [ ] M1-5 Stream마다 첫 프레임 저장 — make_tracklog가 `data/frames/S0x.jpg`로 같이 저장, 실제 영상 실행이 남음
- [x] M1-6 `src/rp_plus/zones.py` (불러오기, 그리기) + `scripts/draw_zones.py`: 구역 미리보기 이미지
- [ ] M1-7 `configs/zones/S01~S04.json` 작성 (장면 의미 기준, 근거 메모 포함)
- [ ] M1-8 작업일지, DECISIONS.md에 영상 선정 결정 기록

**완료 기준**: 추적 로그 4개, 구역 미리보기 4장이 장면과 맞음.

## M2 이벤트 엔진 (제안 11/30~12/6, 12h)

- [x] M2-1 `configs/events.yaml` 초안 (docs/04 3절)
- [x] M2-2 `zones.py` 구역 판정: 부호 있는 거리, margin, 우선순위, 기준선 쪽 판정 + 테스트
- [x] M2-3 테스트 T1~T7 작성 → E1 상태 기계 구현
- [x] M2-4 테스트 T8~T11 작성 → E2, E1+E2 구현
- [x] M2-5 테스트 T12~T15 작성 → C1, min_track_age, lost 처리 구현
- [x] M2-6 `tracklog.py` + `scripts/run_events.py`: 추적 로그 → events.csv, counts.csv
- [x] M2-7 `evidence.py`: 확정 프레임 증거 이미지 + 흐림 처리 — 가짜 영상과 샘플 사진으로 확인, 실제 영상 적용은 M1 이후
- [ ] M2-8 정답 목록 시작 (조정 구간부터): `labels/gt/S0x.csv`
- [ ] M2-9 조정 구간에서 규칙 값 1차 조정 (바꾼 값과 이유를 DECISIONS.md에)

**완료 기준**: `pytest` 전부 통과, 4개 영상 모두 events.csv 생성, 증거 이미지 눈으로 확인.

## M3 다중 Stream 파이프라인 (제안 12/7~13, 12h)

- [x] M3-1 `bench/timer.py`, `bench/env.py`, `bench/gpu_sampler.py` (쉼표 확인)
- [x] M3-2 `pipeline/baseline.py`: round-robin + Stream별 모델 객체 `model.track`
- [x] M3-3 Stream별 추적기 1안/2안 조사 → 선택 → DECISIONS.md
- [x] M3-4 `tracking.py`: StreamTrackers (frame_rate = 분석 FPS, 클래스 필터)
- [x] M3-5 `pipeline/batched.py`: Reader 스레드 → Queue → Batch Builder → predict → 결과 나누기 → 추적기 → EventEngine
- [x] M3-6 프레임별 시각 기록(읽기, 꺼냄, 추론 끝, 이벤트 끝)과 디코딩 시간
- [x] M3-7 `scripts/run_experiment.py`: 설정 파일 → 반복 실행 → 결과 CSV + 환경 JSON
- [ ] M3-8 `configs/experiments/X0, B0, X1~X4.yaml` — B0, X1, X2, X0(baseline·batched) 작성. X3·X4는 최적 설정이 정해진 뒤
- [ ] M3-9 10초 구간으로 두 경로 모두 끝까지 실행 (측정 아님, 동작 확인)
- [ ] M3-10 X0 정합성(로컬 예비): 두 경로의 ID 수·이벤트 수 비교 — 가짜 영상 2개에서는 일치(GPU 테스트), 비교 스크립트(compare_consistency.py) 준비됨, 실제 영상 4개로 다시 확인 필요
- [x] M3-11 반복 사이 60초 쉬기, 클럭·온도·전력 샘플링을 실험 스크립트에 넣기

**완료 기준**: 두 파이프라인이 끝까지 돌고, 이벤트 결과가 거의 같음. 실험은 설정 파일 하나로 실행만 하면 됨.

## M4 성능 실험 (제안 12/14~20, 10h, RTX 4060 · docs/03 2절 체크리스트 먼저)

- [ ] M4-1 X0 정합성
- [ ] M4-2 B0
- [ ] M4-3 X1 Batch
- [ ] M4-4 X2 FP16
- [ ] M4-5 X3 n/s × 640/960
- [ ] M4-6 X4 1·2·4·8 Stream
- [ ] M4-7 Profiler: B0 vs 최종 — 도구(profile_experiment.py) 완료, 실제 영상으로 B0·최종 기록이 남음
- [ ] M4-8 X5 TensorRT FP16 (권장, VRAM 확인 후) — 설치는 X5a를 할 때 (2026-11-16 확인: 미설치, PyPI에 tensorrt-cu13 11.4.0 있음, 변환에 onnx·onnxslim도 필요)
- [ ] M4-9 최종 설정으로 결과 영상 렌더링 (흐림 처리) — 도구(render_video.py) 완료, 최종 설정 결과로 실제 렌더링이 남음
- [ ] M4-10 결과 커밋, 실험마다 docs/experiments/ 기록

**완료 기준**: 모든 실험 3회 반복, CV 5% 이하(넘으면 원인 기록), summary.csv 생성.

## M5 평가·마무리 (제안 12/21~27, 12h)

- [ ] M5-1 정답 목록 완성 (평가 구간)
- [ ] M5-2 `eval/score.py` + `scripts/evaluate.py` → 평가 구간 점수 1회 계산 — 도구 완료(가짜 정답으로 테스트), 실제 점수 계산이 남음
- [ ] M5-3 실패 사례 원인 분류 → docs/failure_cases.md
- [ ] M5-4 그래프 (docs/05 8절) → results/figures/ — 도구(make_figures.py) 완료, 실제 결과로 그리기가 남음
- [ ] M5-5 `app/dashboard.py`: 결과 영상 + 이벤트 목록 + 성능 차트 (저장된 결과만 읽음) — 도구 완료(가짜 결과로 테스트), 실제 결과로 확인이 남음
- [ ] M5-6 데모 GIF (흐림 처리)
- [ ] M5-7 README 완성 (docs/09 1절 기준), 새 환경에서 실행 방법 따라 해 보기
- [ ] M5-8 회고 docs/retrospective.md

**완료 기준**: README만 읽고도 문제·구조·결과·한계를 이해할 수 있음.

## M6 공개 판단 (공모전 결과 이후)

- [ ] M6-1 docs/08 3절 공개 전 점검표 모두 체크
- [ ] M6-2 public 전환, 저장소 설명·토픽 설정
- [ ] M6-3 포트폴리오·이력서에 링크

---

## 확장 (필수 완료 후, 고르면 위로 올리기)

- [ ] E3 이륜차 보도 주행
- [ ] 공개 분할 모델로 구역 자동 제안 (팀 DeepLab 가중치는 쓰지 않음)
- [ ] 소규모 파인튜닝 (킥보드 등)
- [ ] 이벤트 목록 → LLM 관제 요약 리포트
- [ ] 이벤트를 HTTP API로 내보내기 (FastAPI)
