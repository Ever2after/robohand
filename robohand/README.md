# robohand

저장소의 Python 패키지입니다. 세 부분으로 되어 있습니다.

- **캡처 도구:** Camera Studio, Depth Replay 3D
- **다시점 손 복원:** `recon/`
- **MuJoCo 시뮬레이션:** `sim/`

명령은 모두 저장소 루트에서 실행합니다. 저장소 개요는 [루트 README](../README.md)에, VIVE 트래커는 [Tracker Studio](../tracker_studio/README.md)에, 실시간 양손 리타겟과 로봇 제어는 [live_hand_retarget](../live_hand_retarget/README.md)에 있습니다.

| 도구 | 실행 | 하는 일 |
| --- | --- | --- |
| **Camera Studio** | `Camera Studio.cmd` | D405 / D435 / 4K RGB 미리보기(탭 전환), 동시 녹화, 통합 외부 보정 |
| **Depth Replay 3D** | `Depth Replay 3D.cmd` | 녹화 재생: 카메라 포인트클라우드를 보드 좌표계에 겹치고 글러브 3D 손 골격을 함께 표시 |
| **Linux 웹 뷰어** | `./replay.sh` | RGB-D 녹화와 SAM 3D·MHR 피팅 결과 재생 ([사용법](#linux-서버에서-녹화-3d-재생)) |
| **손 복원** | `python -m robohand.recon.*` | 녹화 RGB 영상으로 양손 21개 키포인트를 3D 복원 ([아래](#다시점-손-복원-robohandrecon)) |
| **시뮬레이션** | `python -m robohand.sim.scene` | 보드 좌표계 MuJoCo 장면: 로봇 손, 니들홀더, 패드 ([아래](#시뮬레이션-mujoco-real2sim)) |

## 준비물

- Windows 10/11 x64, Python 3.13 (64-bit)
- Intel RealSense D405 × 3. USB 3 연결을 권장하며, USB 2로 연결하면 15 fps로 동작합니다.
- 선택: RealSense D435(i) × 2, UVC MJPEG 웹캠 × 4 (OBSBOT Tiny 2 Lite로 확인). 4K 웹캠 1대는 약 150 Mbps라 USB 2 허브 하나에 여러 대를 꽂으면 fps가 떨어집니다.
- 선택: MANUS Metaglove Pro와 [MANUS Core 3.2.1](https://www.manus-meta.com/). Core가 실행 중이어야 하며, Core에 들어 있는 `ManusSDK.dll`을 사용합니다.
- 선택: VIVE Tracker 3.0과 Lighthouse 2.0 베이스스테이션. libsurvive를 쓰므로 SteamVR은 필요 없습니다.
- 보정용 ChArUco 보드: 7×5, DICT_6X6_250, 사각형 25 mm, 마커 18 mm 기준

## 설치

```powershell
git clone https://github.com/Ever2after/robohand.git
cd robohand
.\setup.cmd        # .venv를 만들고 requirements.txt를 설치합니다
```

설치가 끝나면 `Camera Studio.cmd`를 실행하세요. 다른 카메라 앱은 먼저 종료해야 합니다.

### 데이터 폴더

코드와 데이터는 분리되어 있습니다. 녹화, 스냅샷, 보정 결과, 설정, 로그는 모두 `DATA_ROOT` 아래에 저장됩니다.
`DATA_ROOT`의 기본값은 `<repo>/data/`이며 git에는 올라가지 않습니다.
다른 위치를 쓰려면 환경 변수를 지정하세요.

```powershell
setx ROBOHAND_DATA "D:\robohand-data"
```

```
DATA_ROOT/
├─ settings.json          # 카메라 일련번호 배치, 깊이 범위, UI 선택
├─ calibration.json       # 현재 적용 중인 카메라 외부 보정
├─ webcam_intrinsics.json # 웹캠 렌즈(내부) 보정값, USB 장치 경로별
├─ dg5f_mount.json        # (실시간 리타겟) 로봇 손 장착 위치와 모터 부호·영점
├─ models/                # (실시간 리타겟) MediaPipe 손 모델 등
├─ recordings/<세션>/      # 녹화 세션 (실시간 리타겟은 recordings/live_hand_capture/)
├─ captures/<시각>/        # 스냅샷과 프레임 검증 결과
├─ calibrations/<시각>/    # 보정 촬영 원본, 오버레이, 이전 보정 백업
└─ logs/                  # camera_studio.log, depth_player.log, live_hand_capture.log ...
```

MANUS SDK가 기본 경로(`C:\Program Files\MANUS\Core 3\ManusCore`)에 없으면 `MANUS_SDK_DIR` 환경 변수로 지정합니다.

## Camera Studio

- 열마다 RGB-D 1·2·3이 배치되고, 위는 컬러, 아래는 컬러에 정렬된 깊이 영상입니다.
  - **D405는 USB 3에서 최대 해상도로 동작합니다.** 컬러와 깊이 모두 1280×720 · 30 fps입니다(`hub.py`의 `D405_PROFILE`).
  - USB 2로 잡히면 640×480 · 15 fps로 자동으로 낮춥니다.
- 영상을 클릭하면 그 지점의 깊이(5×5 유효 픽셀 중앙값, 광축 방향 거리)를 표시합니다. 더블클릭은 확대/복귀, F11은 전체 화면입니다.
- **장치·깊이** 탭에서 카메라를 일련번호로 슬롯에 배치하고, 카메라별 깊이 표시 범위를 정합니다.
- **스냅샷 저장**(Ctrl+S)은 모든 카메라의 컬러, 깊이 원본(`.npy`/16비트 PNG), 메타데이터를 `captures/`에 저장합니다.
- LIVE MONITOR 위의 **D405 × 3 / D435 × 2 / 4K RGB × 4** 버튼으로 카메라 묶음을 전환합니다. D435와 4K RGB는 화면에 보이거나 **녹화 탭에서 선택된** 동안만 켜집니다.
- 4K RGB(UVC 웹캠)는 PyAV로 DirectShow MJPEG를 그대로 받습니다. 탭의 **웹캠 캡처**에서 4K · 1080p · 720p(모두 30 fps)를 고르며, 화면에는 960 px · 10 fps로 줄여 표시합니다. OBSBOT Center가 켜져 있으면 웹캠 영상이 들어오지 않습니다.
- **스냅샷 저장**은 켜져 있는 D435(컬러 PNG, 깊이 `.npy`)와 웹캠(카메라 원본 JPEG)도 함께 저장합니다.
- MANUS 글러브와 VIVE 트래커 기능(`devices/`, 녹화 source, 3D 재생)은 코드에 남아 있지만 지금은 대시보드에서 숨겨져 있습니다. `robohand/ui/studio.py`의 `GLOVE_TRACKER_UI = True`로 되돌립니다.
- **D435는 USB 3에서 최대 해상도로 동작합니다.** 깊이 센서 1280×720을 컬러 1920×1080에 정렬하며 30 fps입니다(`extra.py`의 `D435_PROFILE`).
  - 미리보기, 녹화 트랙, 3D 재생 모두 1920×1080입니다.
  - USB 2로 잡히면 640×480 · 15 fps로 자동으로 낮춥니다.
  - 1080p D435 두 대는 깊이와 컬러를 합쳐 약 2.9 Gbps를 씁니다. 이 정도 대역폭에서는 D435를 D405와 같은 USB 컨트롤러에 두지 말고, 허브를 거치지 말고 직접 연결하세요. 대시보드에서 끄려면 `studio.py`의 `D435_UI = False`로 바꿉니다.
  - D435 한 대 1080p 녹화는 깊이 원본(FFV1)이 약 7 MB/s입니다.

### 녹화

**녹화** 탭에서 저장할 스트림(D405 1–3, D435 1–2의 컬러·깊이, 4K RGB 1–4)을 고른 뒤 **녹화 시작**(Ctrl+R)을 누릅니다.
선택한 카메라에 실시간 영상이 없으면 녹화는 시작되지 않고 이유가 표시됩니다.

**녹화는 항상 카메라 최대 설정으로 저장됩니다.**
- 해상도: D405 1280×720, D435 컬러 1920×1080·깊이 1280×720, 웹캠은 선택한 캡처 해상도이며 모두 30 fps입니다.
- 대시보드 미리보기는 녹화를 방해하지 않도록 줄여서 보여 줍니다.
  - RealSense는 640 px로 줄인 영상입니다.
  - **녹화 중에는 모든 미리보기가 초당 1장**으로 바뀝니다.
- **RealSense 카메라는 대당 별도 프로세스에서 동작합니다**(`cameras/rs_process.py`).
  - 각 프로세스가 수신, 깊이 정렬, 녹화 인코딩을 직접 합니다.
  - 대시보드에는 미리보기만 보냅니다. 스냅샷과 보정 검증에는 원본 해상도 프레임을 받아 옵니다.
  - 수신 스레드와 처리 스레드가 나뉘어 있어서, 처리가 잠깐 밀려도 프레임을 버리지 않습니다.
  - 녹화 프레임 `i`에는 `i / 30`초에 가장 가까운 시각에 촬영된 카메라 프레임이 들어갑니다.
- H.264는 가능하면 내장 GPU 인코더(AMD AMF)를 쓰고, 없으면 x264를 씁니다. 인코더는 우선순위를 낮춰 실행합니다.
- 9대(D405 ×3, D435 ×2, 4K 웹캠 ×4)를 동시에 녹화하면 약 130 MB/s(분당 약 8 GB)를 저장하며 CPU는 약 40%를 씁니다. 이때 반복 프레임은 0입니다(Ryzen 9 7900X에서 측정).

| 파일 | 내용 |
| --- | --- |
| `d405*_color.mp4`, `d435_*_color.mp4` | 컬러, 카메라 해상도, H.264, 30 fps 시간축. 프레임이 빠진 곳은 직전 프레임을 반복합니다. |
| `*_depth_raw.mkv` | 깊이 트랙의 유일한 파일(색상 깊이 영상은 저장하지 않음). 컬러에 정렬된 uint16 깊이, 컬러와 같은 해상도, FFV1 무손실. 미터 = 값 × `depth_scale_m`(D405 0.1 mm, D435 1 mm). 0과 65535는 무효값입니다. 크기는 `session.json`의 `raw_depth_resolution`에 있습니다. |
| `*_timestamps.csv` (RGB-D) | 출력 프레임별 시각, 원본 프레임 번호, 반복·미수신 여부 |
| `rgb4k_N.mkv` | 웹캠 MJPEG를 재인코딩 없이 그대로 담은 MKV(가변 프레임, pts = `t_host_s` ms). 4K는 약 19 MB/s, 1080p는 약 10 MB/s |
| `rgb4k_N_timestamps.csv` | 웹캠 프레임별 `t_host_s`(도착 시각), `t_device_s`(DirectShow 샘플 시각, 같은 시계 · 약 1.0 s 고정 오프셋), 바이트 수 |
| `manus.jsonl` | MANUS raw(IMU와 센서 5개), ergonomics(관절 40개, 도), skeleton(25노드, m). 약 66 Hz |
| `vive.jsonl` | 트래커 포즈(위치 m, 쿼터니언 wxyz, 광학/관성 상태). 약 250 Hz |
| `session.json` | 장치, 내부 파라미터, 깊이 스케일, 트랙별 통계, `webcams`(·`manus`/`vive`) 요약, 경고 |
| `calibration.json` | 녹화 시작 시점에 적용 중이던 외부 보정의 사본. `session.json`의 `calibration`에 요약이 들어갑니다. |

**시간 동기화:** 모든 RGB-D 영상 프레임, 웹캠 프레임(`rgb4k_N_timestamps.csv`), `manus.jsonl`·`vive.jsonl`의 `t_host_s`는 같은 PC의 monotonic 시계 기준이며, 세션 시작(`session.json`의 `start_monotonic_s`)부터 잰 초입니다.
RGB-D 영상 프레임 `i`의 시각은 `i / 30`초이고, 웹캠은 프레임마다 시각이 기록됩니다. 장치 간 하드웨어 동기화는 아닙니다.
원본 장치 시계도 함께 저장합니다. MANUS는 `publish_utc_ms`(UTC, 1 ms), libsurvive는 `pose_time_s`입니다.

```python
from robohand.devices.manus import load_manus
from robohand.devices.vive import load_vive

session = "data/recordings/20261116_230529_191799"
gloves = load_manus(session)       # gloves["skeleton"][glove_id]["nodes"]  -> (N, 25, 8)
trackers = load_vive(session)      # trackers["trackers"]["T20"]["position"] -> (N, 3)
```

```python
import cv2   # 원본 깊이 프레임 하나 읽기
cap = cv2.VideoCapture(f"{session}/d405_depth_raw.mkv", cv2.CAP_FFMPEG, [cv2.CAP_PROP_CONVERT_RGB, 0])
cap.set(cv2.CAP_PROP_POS_FRAMES, 100)
ok, depth_u16 = cap.read()         # uint16 (720, 1280); 2026-11-20 이전 녹화는 (480, 640)
```

**MANUS 주의:** MANUS 대시보드에서 녹화를 마치면 대시보드가 녹화 *재생 모드*로 바뀝니다. 이 상태에서 Core는 실시간 대신 재생 프레임만 보냅니다.
글러브 줄에 "재생 모드"가 보이면 대시보드에서 재생을 해제하세요.
SDK로 받는 스트림은 약 66 Hz이고, 글러브 자체 샘플링은 약 110 Hz입니다.

VIVE 트래커 녹화(`vive.jsonl`)의 주의 사항, 페어링, 베이스스테이션 보정은 [Tracker Studio](../tracker_studio/README.md)에 있습니다.

### 카메라 외부 보정

**보정·검증** 탭의 기능입니다.

- **외부 보정 실행**
  1. 인쇄한 보드의 사각형 한 변(mm)을 자로 재서 입력합니다. 마커 크기는 25 : 18 비율로 자동 계산됩니다.
  2. 실행하면 실시간 연결이 잠시 끊기고, 카메라마다 1280×720 영상을 16장 촬영합니다.
  3. 공장 내부 보정값은 고정하고, ChArUco 코너로 카메라마다 `T_board_from_camera`를 구합니다.
  4. 결과는 `calibration.json`에 적용되고, 이전 파일은 `calibrations/<시각>/`에 백업됩니다.
  5. 촬영한 프레임 중 절반은 계산에서 빼고 검증(재투영 오차, depth 평면 오차)에 씁니다.
  6. **Depth 기준 스케일 추가 보정**을 켜면, 입력한 크기 대신 depth 평면 오차로 역산한 유효 크기를 적용합니다.
- **프레임 검증 / 3D 보기:** 현재 프레임으로 재투영·depth 오차를 다시 계산하고, 포인트클라우드와 가상 보드를 겹쳐 봅니다.
- **보드 좌표계:** 단위는 m입니다. X는 체커 열 방향, Y는 행 반대 방향, Z는 보드 위쪽입니다. 카메라를 옮기면 보정을 다시 해야 합니다.

#### 통합 보정 (D405 + D435 + 4K RGB)

모든 카메라를 같은 보드 좌표계에 놓습니다. **D435 · 4K RGB도 함께 보정**을 켜고 **외부 보정 실행**을 누르면,
D405 다음에 D435와 웹캠을 한 대씩 열어 같은 정지 보드를 16장씩 찍습니다(한 대씩 열어서 USB 대역폭을 나눠 쓰지 않습니다).

- **RealSense(D405, D435):** 공장 내부 보정값을 그대로 씁니다. D435는 1280×720에서 지원되는 가장 낮은 fps로 촬영하며, 깊이 평면 검증도 합니다.
- **4K RGB 웹캠:** 공장 내부 보정값이 없으므로 먼저 **4K RGB 렌즈(내부) 보정**을 웹캠마다 한 번 해야 합니다.
  1. 웹캠을 고르고 **렌즈 보정 시작**을 누릅니다.
  2. 보드를 손에 들고 화면 여기저기, 여러 각도로 옮기며 잠깐씩 멈춥니다. 멈춰 있고 이전과 다른 자세일 때만 자동으로 찍습니다.
  3. 20장이 모이면(또는 **중지하고 계산**) 렌즈 모델(fx, fy, 주점, 왜곡 5계수)을 풀어 `DATA_ROOT/webcam_intrinsics.json`에 저장합니다.
  - 줌과 자동 추적은 끄고 초점은 고정하세요. 바뀌면 다시 보정해야 합니다. 다른 캡처 해상도(1080p 등)는 같은 화각이면 자동으로 환산합니다.
  - 웹캠은 일련번호가 없어 슬롯(USB 경로 순서)으로 구분합니다. 다른 포트로 옮겨 꽂으면 슬롯이 바뀔 수 있으며, 경로가 바뀌면 경고를 표시합니다.
- 보드가 안 보이거나 렌즈 보정이 없는 D435·웹캠은 건너뛰고 `calibration.json`의 `failed_cameras`에 이유를 남깁니다.
- D405는 배치돼 있고 연결돼 있는 것만 촬영합니다. 연결된 D405가 하나도 없으면 D435·웹캠만으로 보정합니다(이때 D405 기준 Depth 스케일 보정은 건너뜁니다). 배치된 D405가 보드를 못 찾으면 보정은 실패합니다.
- **실시간 Real / Sim 오버레이**는 D435와 웹캠 화면에도 보드 모델을 겹쳐 보여 줍니다. 3D 재생은 D435 깊이도 보드 좌표계에 겹칩니다.
- `calibration.json`(format 2)의 카메라 항목: `T_board_from_camera`, `T_camera_from_board`, `intrinsics`, `kind`(`realsense`/`webcam`), `serial` 또는 `device_path`, 검증 오차. `relative_transforms`는 보정된 모든 카메라 쌍을 담습니다.

## Depth Replay 3D

- 최근 녹화(또는 지정한 세션)를 엽니다. 카메라 일련번호가 보정 파일에 있으면 **보드 좌표계에 겹쳐서** 표시합니다.
  내부 파라미터는 `session.json`에 기록된 값을 씁니다. 외부 보정은 녹화 당시 것을 아래 순서로 찾습니다. 어떤 보정을 썼는지는 화면 아래 설명에 표시됩니다.
  1. 녹화 폴더의 `calibration.json` (녹화 시작 때 저장된 사본)
  2. 사본이 없는 예전 녹화: `calibrations/`에서 녹화 시작 직전에 만든 보정
  3. 둘 다 없으면 현재 `calibration.json` (경고 표시)
- 상단의 **RGB-D 1·2·3** 체크박스로 카메라를 켜고 끕니다. 점 색상은 실제 컬러, 깊이 색상, 카메라별 색상 중에서 고릅니다.
- `manus.jsonl`이 있으면 오른쪽 패널에 글러브 손 골격이 영상 시각에 맞춰 함께 재생됩니다.
  아직 손목 트래커를 연동하지 않아서, 각 손은 자기 손목을 기준으로 그려집니다.
- **PLY 저장**은 표시 중인 카메라를 합쳐 보드 좌표계로 내보냅니다.
- Space는 재생, ←/→는 한 프레임 이동입니다. 마우스 왼쪽 드래그로 회전, 가운데 드래그로 이동, 휠로 확대합니다.

## Linux 서버에서 녹화 3D 재생

Python 3.10 이상이 필요합니다. 이 서버에서는 Ubuntu 22.04 / Python 3.11로 검증했습니다.
서버에 X11, Qt, OpenGL 디스플레이, CUDA, RealSense 카메라, MANUS SDK를 설치할 필요가 없습니다.
서버가 CPU에서 16비트 원본 깊이를 복원하고, 접속한 브라우저가 WebGL로 3D를 그립니다.
Windows용 `requirements.txt` 대신 **`requirements-replay.txt`**를 사용하세요.

```bash
./setup.sh
.venv/bin/python -m robohand.tools.download_data
./replay.sh
```

디스플레이가 없는 Linux에서는 `.venv/bin/python -m robohand`도 같은 웹 뷰어를 실행합니다.

다운로드 명령은 기본적으로 공개 데이터셋의 현재 리비전 전체를 `data/`에 저장합니다.
`--include`를 반복하면 필요한 녹화와 보정 파일만 받을 수 있습니다.
[Ever2after/robohand-data](https://huggingface.co/datasets/Ever2after/robohand-data)

```bash
.venv/bin/python -m robohand.tools.download_data \
  --include 'recordings/20261117_143843_991204/*' \
  --include 'calibrations/*/calibration.json'
```

다운로드는 중단 후 재실행할 수 있으며, 파일 크기와 LFS SHA256을 검증한 뒤
정확한 데이터셋 revision을 `data/download_manifest.json`에 남깁니다.
이 서버에서는 HTTP 전송을 기본으로 사용합니다. Hub/Xet 전송은 `--transport hub`로 선택할 수 있습니다.
다른 데이터 경로는 실행 전에 `export ROBOHAND_DATA=/path/to/robohand-data`로 지정합니다.

서버는 기본적으로 `127.0.0.1:8765`에서 실행됩니다. **접속할 PC**에서 다음 터널을 열고
브라우저로 `http://localhost:8765`에 접속하세요. `<사용자>@<서버>`를 실제 SSH 접속 정보로 바꿉니다.

```bash
ssh -N -L 8765:127.0.0.1:8765 <사용자>@<서버>
```

이미 포트를 전달하는 개발 환경에서는 8765 포트를 전달하면 됩니다.
내부망에서 직접 접속하려면 `./replay.sh --host 0.0.0.0 --port 8765`로 실행합니다.
뷰어는 인증 기능이 없으므로 SSH 터널이나 접근 제어가 있는 내부망에서 사용하세요.
특정 세션만 열려면 `./replay.sh data/recordings/20261117_143843_991204`로 실행합니다.

- 상단에서 녹화를 선택하고 카메라 3대의 원본 깊이 포인트클라우드를 보드 좌표계에 겹쳐 재생합니다.
- 재생·일시정지, 프레임 이동, 타임라인 탐색, 0.25–2배속, 컬러/깊이/카메라별 색상, 점 간격·크기를 지원합니다.
- 각 카메라의 녹화 당시 깊이 범위를 기본으로 사용합니다. 체크박스로 공통 범위를 적용할 수 있습니다.
- 녹화 폴더의 `analysis/`에 SAM 3D·MHR 피팅 결과가 있으면 상단의 분석 선택 메뉴에서 결과를 엽니다.
  물체와 손 메시를 포인트클라우드와 같은 좌표계에서 돌려보고, 카메라별 피팅 비교 이미지를 확인할 수 있습니다.
  **추정 프레임만 재생**을 켜면 피팅 결과가 있는 프레임을 순서대로 재생합니다.
- `manus.jsonl`이 있는 녹화는 영상 시각과 100 ms 이내의 가장 가까운 손 골격을 별도 패널에 표시합니다.
  손은 손목 기준 좌표로 표시하며, 카메라 좌표계와 글러브 사이의 미구현 정렬을 가정하지 않습니다.
- three.js와 UI 자원은 저장소에 포함된 파일을 사용하므로 재생 중 외부 CDN 연결이 필요하지 않습니다.

다운로드 후 데이터 검증과 회귀 테스트:

```bash
# 카메라별 처음/중간/마지막 프레임, 보정 및 글러브 동기화 검사
.venv/bin/python -m robohand.tools.verify_replay
# 모든 컬러·원본 깊이 프레임을 끝까지 디코딩하고 프레임 수 검사
.venv/bin/python -m robohand.tools.verify_replay --full-decode
# 작은 무손실 테스트 영상으로 깊이 단위, 랜덤 탐색, 보정 및 HTTP 전송 검사
.venv/bin/python -m pip install pytest
.venv/bin/python -m pytest -q
```

검증 결과는 `data/replay_verification.json`, 서버 로그는 `data/logs/depth_web.log`에 저장됩니다.
실시간 카메라 녹화·MANUS Core 연결·VIVE 장치 연결의 Linux 이식은 포함하지 않습니다.

## D405 3대와 RGB 4대의 웹 재생

[Robohand 데이터셋](https://huggingface.co/datasets/Ever2after/robohand-data)의 봉합·절개·니들 홀더 시연을 브라우저에서 재생합니다. D405 원본 깊이는 녹화 당시 보드 좌표계에서 합칩니다. VGGT-Omega로 RGB 카메라 자세를 추정하고 D405 보정값으로 미터 단위에 맞춥니다. 고해상도 ChArUco 촬영을 제공하면 홀드아웃 코너 오차를 계산하고 오차가 감소할 때 보정 자세를 적용합니다.

Python 3.11 이상에서 `pip install -r requirements-omega.txt`를 실행합니다. `estimate` 단계는 CUDA, PyTorch와 torchvision이 필요합니다. [공식 VGGT-Omega 체크아웃](https://github.com/facebookresearch/vggt-omega)과 [1B-512 가중치](https://huggingface.co/facebook/VGGT-Omega)를 준비합니다. 추출·정합·내보내기에는 GPU나 RealSense SDK 없이 CPU를 사용합니다.

데이터셋의 `recordings/<작업>/<테이크>/` 구조를 유지합니다. 기본값은 봉합 `20261120_131813_212182`, 절개 `20261120_132331_273600`, 니들 홀더 `20261120_132631_612320`입니다. 각 테이크의 원본 깊이, 컬러, 웹캠 영상, 타임스탬프 CSV, `session.json`, `calibration.json`이 필요합니다. 같은 D405 보정과 고정 카메라 배치를 사용한 다른 녹화는 `extract --take 작업/테이크`를 작업당 한 번씩 지정합니다.

```bash
python -m robohand.replay.omega extract data/omega-input/recordings data/omega/frames
python -m robohand.replay.omega estimate data/omega/frames data/omega/predictions \
  --source /path/to/vggt-omega --checkpoint /path/to/vggt_omega_1b_512.pt
python -m robohand.replay.omega align data/omega/frames data/omega/predictions data/omega/camera_poses.json \
  --charuco data/omega-input/calibrations/checkerboard_20261120_130857/highres
python -m robohand.replay.omega export data/omega/frames data/omega/camera_poses.json data/omega/site
python -m http.server 8765 --bind 127.0.0.1 --directory data/omega/site
```

브라우저에서 `http://127.0.0.1:8765`를 열면 WebM 영상 세 개와 인터랙티브 3D 뷰어를 사용할 수 있습니다. 뷰어에서는 4대 RGB 영상의 깊이 재투영을 보고 VGGT-Omega 초기 자세와 보정 자세를 전환할 수 있습니다. 기본 샘플링은 5 Hz이며, 프레임은 공통 호스트 시각에 가장 가까운 원본 샘플로 선택합니다. 카메라 자세, 모델 체크섬, 프레임별 시각은 `camera_poses.json`과 `replay_metrics.json`에 저장됩니다.

## SAM 3D 생성과 RGB-D 피팅

녹화 당시의 D405 보정과 원본 깊이를 사용합니다. SAM 3.1 영상 분할에서 얻은 기준 프레임의 RGB·마스크·깊이 점을 SAM 3D Objects에 넣어 물체 메시를 생성합니다. 여러 카메라의 RGB 특징점과 깊이로 물체의 자세를 맞춥니다. 손은 MediaPipe 영상 관절을 삼각측량해 MHR 메시를 피팅합니다. 배치의 마지막 단계는 투영 윤곽과 깊이로 자세를 다시 맞추고, 필요한 뷰에서 SAM 3 이미지 모델로 손 관측을 복구합니다.

```bash
./setup-motion.sh
./setup-sam3d.sh
.venv-motion/bin/hf auth login
.venv-motion/bin/python -m robohand.tools.prepare_motion_assets all
./motion.sh configs/motion_latest.json --doctor
.venv-motion/bin/python -m robohand.motion.batch configs/motion_batch.json
```

예제 설정은 `cuda:7`을 사용합니다. 다른 GPU는 설정의 `device`를 바꿉니다. SAM 3D 작업은 별도 `.venv-sam3d` 환경에서 실행되며 CUDA 툴킷과 C++ 컴파일러가 필요합니다. 기본 배치는 `configs/motion_batch.json`의 세 녹화를 분석합니다. 완료된 단계는 재사용하며, 다시 계산할 때는 `--rerun`을 사용합니다. 완료된 초기 피팅을 별도로 재피팅하거나 투영 진단 이미지를 다시 만들 수도 있습니다.

```bash
.venv-motion/bin/python -m robohand.motion.refine configs/motion_fourth.json \
  --hand-image-checkpoint data/models/sam3/sam3.pt
./motion.sh configs/motion_fourth.json --stages compare --rerun
.venv-motion/bin/python -m robohand.motion.add_tool configs/motion_needle_holder.json
```

결과는 `data/recordings/<세션>/analysis/<run>/`에 저장합니다. `poses.jsonl`은 미터 단위 보드 좌표계의 자세를, `frames/`는 프레임 메시와 적합도 지표를, `comparisons/`는 카메라별 투영·깊이 오차를 담습니다. `sam3d_inputs/`에는 생성기 입력과 전체 해상도 메시가 들어갑니다.

### 촬영 사진의 메시 생성과 피팅

`configs/sam3d_capture_comparison.json`에서 사진 그룹과 생성·검증 뷰를 지정합니다. 입력 폴더의 HEIC·JPEG·PNG 사진을 정방향 RGB로 변환하고 SAM 3으로 분할합니다. [Depth Anything 3](https://github.com/ByteDance-Seed/Depth-Anything-3)로 포인트맵과 카메라 파라미터를 얻습니다. 단일 시점 SAM 3D Objects와 [MV-SAM3D](https://github.com/devinli123/MV-SAM3D)의 공통 검증 사진에서 실루엣과 윤곽을 비교합니다.

`capture_depth`에는 Depth Anything 3 소스와 가중치가, 다중 시점 `capture_mesh`에는 `third_party/MV-SAM3D`가 필요합니다. 각 프로젝트의 의존성은 해당 명령을 실행하는 환경에 설치합니다.

```bash
spec=configs/sam3d_capture_comparison.json
.venv-motion/bin/python -m robohand.tools.prepare_capture_images "$spec"
.venv-motion/bin/python -m robohand.tools.capture_depth "$spec"
.venv-sam3d/bin/python -m robohand.tools.capture_mesh "$spec" single
.venv-sam3d/bin/python -m robohand.tools.capture_mesh "$spec" multi
.venv-motion/bin/python -m robohand.tools.evaluate_capture_meshes "$spec"
.venv-motion/bin/python -m robohand.tools.fit_capture_replay "$spec" multi
```

`fit_capture_replay`는 생성 메시를 `replay.source_config`의 녹화에 맞춥니다. 패드는 홈 무늬와 RGB 특징점, 윤곽, 깊이를 사용합니다. 니들 홀더는 여러 뷰에서 자세와 손잡이 벌어짐 후보를 비교합니다.

## 시뮬레이션 (MuJoCo real2sim)

`robohand/sim/`은 수술 기구, 봉합 패드, 로봇 손을 MuJoCo로 구성합니다. 기본 손은 연구 표준인 **Shadow Hand**이며, Tesollo DG-5F-M으로 바꿀 수도 있습니다. 캡처 도구와 별개이고 macOS에서도 실행됩니다.

```bash
pip install -r requirements-sim.txt
python -m robohand.sim.scene --render workspace.png --xml workspace.xml               # Shadow Hand
python -m robohand.sim.scene --hand dg5f --render workspace.png                       # DG-5F-M
```

- **좌표계:** 월드 좌표계는 보정 보드 좌표계와 같습니다(X 열 방향, Y 행 반대, Z 위, m). 카메라로 복원한 포즈를 변환 없이 넣을 수 있습니다.
- **로봇 손 모델:** 처음 실행할 때 고정 커밋에서 `DATA_ROOT/sim_assets/`로 한 번 내려받습니다.
  - **Shadow Hand** (`shadow.py`): [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie)의 E3M5 모델(Apache-2.0)을 씁니다. 관절 24개, 구동기 20개입니다. 손가락 단면이 14–18 mm라 니들홀더 링(27 × 21 mm)에 가운데 마디까지 들어갑니다.
  - **DG-5F-M** (`dg5f.py`): [tesollo_model](https://github.com/tesollodelto/tesollo_model)(BSD-3)을 씁니다. 원본에 구동기가 없어서 위치 구동기를 추가합니다. 손가락이 22.4 × 19 mm라 링에 끼우려면 어댑터가 필요합니다.
- **손 움직이기:** 손 루트는 자유 관절(`hand_free`)이며, mocap body `hand_target`에 weld로 붙어 있습니다. 타깃의 위치·자세를 바꾸면 손목이 따라가고, `ctrl`로 손가락을 움직입니다. 두 손 모두 루트 좌표계에서 손가락이 +z, 손바닥이 +x, 엄지가 +y를 향합니다.
- **니들홀더** (`needle_holder.py`)
  - 두 반쪽이 박스락 힌지(`boxlock`, 0 = 닫힘)로 연결되어 있습니다.
  - 링은 캡슐을 이어 만들었습니다. MuJoCo 충돌 메시는 볼록체여야 하기 때문입니다.
  - 래칫은 관절 equality 제약이며 `Ratchet.try_lock` / `release`로 켜고 끕니다.
  - 치수는 [데이터셋](https://huggingface.co/datasets/Ever2after/robohand-data/tree/main/tool_images) `tool_images/`의 줄자 사진(IMG_4627–4631)에서 읽었습니다. "not measured"라고 표시된 값은 캘리퍼로 재서 `NeedleHolderSpec`에 넣으세요.
- **패드:** 아직 강체 상자입니다.

### MANO 손 궤적 재생

`mano_fit` 결과의 양손 메시를 보정 보드 좌표계에서 그대로 재생합니다. 테이블·보드·패드는 MuJoCo 기준 배치이고 손은 녹화에 맞춰 움직이는 시각화 메시입니다.

```bash
python -m robohand.sim.replay_mano /path/to/hands3d_wilor_mano.npz
MUJOCO_GL=egl python -m robohand.sim.replay_mano /path/to/hands3d_wilor_mano.npz --render mano-replay.mp4
```

GUI에서는 Space로 일시정지 또는 재개, 좌우 화살표로 한 프레임씩 이동, R로 처음부터 재생합니다. macOS에서는 GUI 실행 시 `python` 대신 `mjpython`을 사용합니다. MP4는 기본 30 fps로 위쪽과 사선 시점을 함께 저장합니다. `MUJOCO_GL=egl`은 디스플레이가 없는 Linux에서 영상을 렌더링할 때 사용합니다.

인접 프레임의 떨림을 줄이려면 MANO 회전과 손목 이동에 대칭 가우시안 필터를 적용합니다. 누락되거나 시각이 크게 벌어진 구간을 경계로 나눠 필터링하고, 동일한 형상 파라미터로 메시를 다시 만듭니다. `--sigma-frames`의 기본값은 1.25입니다.

```bash
python -m robohand.recon.smooth_mano hands3d_wilor_mano.npz \
  --mano-model "$WILOR_ASSETS/mano_data/mano/MANO_RIGHT.pkl" \
  --out hands3d_wilor_mano_smoothed.npz
MUJOCO_GL=egl python -m robohand.sim.replay_mano hands3d_wilor_mano_smoothed.npz \
  --render mano-replay-smoothed.mp4
```

### 7뷰 니들홀더 피팅과 재생

니들홀더는 `d405`, `d405_3`, `d435_1`, `d435_2`, `rgb4k_1`, `rgb4k_2`, `rgb4k_4`의 RGB 실루엣으로 맞춥니다. `rgb4k_3`에서 끝점 재투영 오차와 마스크 겹침을 검증합니다. 기구가 가려지거나 반사가 심한 관측을 제외하고, 적어도 네 시점에서 윤곽이 지지되는 자세를 채택합니다. 저장된 `views`는 최적화 입력이고 `supported_views`는 맞춘 뒤의 지지 시점입니다.

`data/artifacts/tool-fit/seven-view-segment/`의 7뷰 번들에는 카메라 프레임과 크롭이 들어 있는 `seven-view-layout.json`, 손과 기구의 이진 마스크, 검증용 끝점, 최적화 초기값이 있습니다. `seven-view-seed.json`에는 이 결과를 재현할 초기 니들홀더 궤적과 패드·핀셋·메스 핸들의 배치가 들어 있습니다. 마스크의 키는 MANO 프레임 번호입니다. 이 녹화는 빠른 구간을 30fps, 나머지를 5Hz로 샘플링했습니다.

```bash
A=data/artifacts/tool-fit/seven-view-segment
M=data/artifacts/robohand-handbench/hand-motion-wilor-mano-smoothed.npz
S=data/recordings/04_incision_suturing/20261126_133107_361065
python -m robohand.recon.fit_tool_motion "$S" "$M" "$A" \
  --out "$A/tool-poses-seven-view.json" --report "$A/seven-view-validation.json"
python -m robohand.recon.smooth_tools "$A/tool-poses-seven-view.json" \
  --out "$A/tool-poses-seven-view-smoothed.json"
MUJOCO_GL=egl python -m robohand.sim.replay_mano "$M" \
  --tools "$A/tool-poses-seven-view-smoothed.json" \
  --render data/motion_previews/1_seven-view-segment/wilor-mano-mujoco-tools-seven-view-smoothed.mp4
```

`fit_tool_motion`은 프레임별로 먼저 맞춘 뒤, 채택된 프레임을 두 번 더 국소적으로 다시 맞춥니다. 이때 앞뒤 피팅 프레임을 시각 비율로 보간한 자세에서 멀어질수록 벌점을 줍니다(10°·5 mm가 한 단위인 Huber, `--rotation-prior 0.1`, `--position-prior 0.05`). 이웃이 고정되도록 프레임을 번갈아 두 묶음으로 나눠 처리합니다. 이전의 3프레임 블렌드와 비교한 결과는 다음과 같습니다. 이 테이크에서 피팅 단계의 프레임 간 회전 p95가 42°에서 27°로 줄었습니다. `refine_tool_roll` 뒤 `rgb4k_3` 홀드아웃 끝점 오차는 2.0 px, 윤곽 거리는 0.27 px 줄었습니다(쌍대 95% 신뢰구간이 0을 포함하지 않음). `smooth_tools`까지 거치면 차이는 유의하지 않았습니다. 블렌드는 이 단계로 대체되어 없어졌습니다.

손 메시와 기구가 겹치지 않게 하는 벌점도 시험했습니다. 겹침 깊이는 1.4–3 mm 줄었지만 홀드아웃 정확도는 좋아지지 않았고, 시간 prior와 함께 쓰면 최종 IoU가 유의하게 낮아졌습니다. 손 메시 자체의 오차(깊이 표면 대비 중앙값 약 5 mm)가 커서 기본 파이프라인에는 넣지 않았습니다.

궤적을 비교할 때는 첫 번째 궤적을 기준으로 둡니다. `compare_tools`가 홀드아웃 카메라의 마스크 IoU·윤곽 거리, 끝점과 링 표시, 프레임 간 회전, MANO 손 메시 안으로 들어간 기구 깊이를 프레임별로 재고, 기준 대비 차이에 부트스트랩 95% 구간을 붙입니다.

```bash
python -m robohand.recon.compare_tools "$S" "$A" reference.json candidate.json \
  --holdout-masks "$A/rgb4k_3-needle_holder-eight-view.npz" --hands "$M" --out tool-comparison.json
```

홀드아웃 마스크는 조밀해야 합니다. 검수한 `rgb4k_3` 마스크 8장으로는 재피팅이 IoU를 떨어뜨리는 것처럼 보였습니다. 추적 마스크 173장으로 보면 seed 대비 IoU +0.023, 윤곽 −1.0 px, 끝점 −3.7 px로 유의하게 좋아졌습니다.

스무딩은 30fps 재생 자세의 끝점·회전·개폐각에 적용하는 시간 대칭 가우시안 필터입니다. 기본 강도는 1.25프레임입니다. `tool-poses-seven-view.json`을 재생하면 기구 스무딩 미적용본을 볼 수 있습니다. 웹캠 합성본은 `data/motion_previews/1_seven-view-segment/wilor-mano-mujoco-webcams-seven-view-smoothed.mp4`이고, 같은 구간을 11/30 시점의 피팅으로 다시 만든 것이 같은 폴더의 `demo-20261130-webcams-latest-fit.mp4`입니다.

실제 웹캠과 같은 위치·방향의 MuJoCo 뷰는 `--webcam-session "$S" --webcam-layout "$A/seven-view-layout.json"`을 `--render`와 함께 사용해 내보냅니다. 열마다 위에는 실제 웹캠 화면을, 아래에는 대응하는 MuJoCo 카메라를 놓습니다. 각 쌍은 보정된 렌즈와 같은 이미지 크롭을 사용합니다.
- 기본으로는 `rgb4k_2`·`rgb4k_3` 두 대를 씁니다. `--webcam-cameras rgb4k_1 rgb4k_2 rgb4k_3 rgb4k_4`를 주면 네 대를 모두 씁니다.
- `--time-range START END`는 궤적 시계로 그 구간만 렌더링합니다.
- `--label`은 자막에 구간 이름을 넣습니다.

디스플레이가 없는 서버에서는 `MUJOCO_GL=egl PYOPENGL_PLATFORM=egl`로 렌더링하며, PyOpenGL 3.1.7 이상이 필요합니다. glvnd의 `libEGL.so.1`이 없는 환경에서는 Ubuntu `libegl1`·`libopengl0` 패키지를 풀어 둔 폴더를 `LD_LIBRARY_PATH`에 넣습니다. 이때 `ctypes`가 찾을 수 있도록 버전 없는 `libEGL.so`·`libOpenGL.so` 링크도 함께 둡니다.

### 테이크 전체의 기구 추적

`track_instruments`는 니들홀더, 포셉, 메스 손잡이를 테이크 전체에서 추적합니다. SAM 3의 텍스트 프롬프트("needle holder", "scalpel", "tweezers")는 이 장면에서 기구를 놓치거나 서로 바꿔 잡습니다. 그래서 자세를 아는 시점(앵커)에서 시작해 앞뒤로 전파합니다.

1. 마지막으로 채택된 자세를 모든 카메라에 투영합니다. 손에 가린 부분을 뺀 실루엣으로 다음 구간(기본 10샘플)을 SAM 3.1에 추적시킵니다.
   - SAM 입력은 구간마다 카메라별로 새로 자른 원본 해상도 crop입니다(`batch_crop`). 구간 동안 기구가 있을 수 있는 곳을 모두 담습니다: 지금 자세의 기구, 쥔 손이 있으면 그 손과 손을 따라 옮긴 기구, 놓인 기구에 10 cm 안으로 다가오는 손. 여기에 4 cm 여백을 두고 정사각형으로 자릅니다. 한 변이 1008 px(SAM 입력 크기)보다 크면 그만큼만 줄입니다.
   - 카메라마다 고정된 작업대 ROI를 ×0.3으로 줄여 넣던 이전 방식에 비해, 4K 웹캠에서 기구가 약 3배 해상도(12→37~46 px/cm)로 들어갑니다. RealSense는 원래 원본 해상도에 가까웠습니다.
   - 한 구간에서 피팅이 하나도 채택되지 않으면, 구간 시작에 기구를 쥐고 있던 손을 따라 기구 자세를 옮겨 다음 구간을 프롬프트합니다. 마지막으로 본 자리에 그대로 두면 프롬프트가 기구를 계속 놓칩니다. 니들홀더를 넘겨받는 16~18 s의 역방향 패스에서, 자리에 두면 170프레임 중 18개, 손을 따라 옮기면 136개가 채택됐습니다. 아무 손도 쥐고 있지 않던 기구는 그 자리에 둡니다.
   - crop 구간에서 피팅이 절반도 채택되지 않으면, 같은 구간을 카메라 ROI 전체로 다시 추적하고 더 많이 채택된 쪽을 씁니다. 그래도 절반에 못 미치면 다음 구간은 처음부터 ROI 전체로 봅니다. 니들홀더를 다른 손으로 넘기는 17~18 s처럼 추적을 놓친 뒤, crop이 오래된 자세 주변만 보며 회복하지 못하는 것을 막기 위함입니다.
   - 마스크 정리와 프롬프트의 픽셀 임계값은 crop의 px/cm에 맞춰 cm 단위로 정합니다.
2. 추적한 마스크에서 피부와 실리콘 색, 예상 실루엣에서 먼 성분을 지운 뒤 `fit_pose`로 프레임마다 맞춥니다.
   - 손 가림은 MANO 메시를 투영해서 정합니다.
   - seed는 구간 시작 자세와, 손 메시가 2 cm 안에 닿아 있을 때 그 손을 따라 옮긴 자세 두 가지입니다.
   - 기구는 공중에 뜨지 않는다고 봅니다. 손 메시가 4 cm 안에 있거나(쥐고 있음), 가장 낮은 점이 보드 평면에서 4 cm 안이어야(테이블 위) 채택합니다. 작업 공간(보드 기준 x −0.25~0.55, y −0.45~0.25, z −0.03~0.45 m) 밖도 거부합니다(`supported`). 손 근처의 엉뚱한 물체를 잡은 피팅은 막지 못하지만, 놓인 기구 옆에 손이 있을 때 프롬프트가 손을 따라 공중으로 올라가 다른 얇은 물체를 기구로 맞추는 경우를 막습니다. 이 테이크의 최종 피팅 2,019개는 모두 이 조건을 통과합니다.
3. 채택된 마지막 자세가 다음 구간의 프롬프트가 됩니다.
   - 한 구간에서 하나도 채택되지 않으면, 쥐고 있던 손이 없는 기구는 자세를 옮기지 않습니다. 내려놓은 기구가 놓은 손을 따라가지 않게 하려는 것입니다(쥐고 있던 기구는 1단계처럼 손을 따라 옮깁니다).
   - 채택된 자세가 3개 이상, 1 s(30프레임) 넘게 연속으로 5 mm·3° 안에 머물면 기구를 "놓임" 상태로 봅니다. 손이 기구를 잠깐 멈춰 쥐고 있는 것과 구분하고, 틀린 자세가 정지 후보로 그대로 반복 채택되어 잠기는 것을 막기 위함입니다(0.13 s 기준일 때 니들홀더가 16 s에 엉뚱한 자리에 잠긴 적이 있습니다). 이 상태는 구간이 바뀌어도 유지되고, 놓인 자리에서 벗어난 피팅이 연속 2개 채택되어야 풀립니다. 놓인 동안에는 놓인 자세의 비용이 새 피팅보다 0.15 이상 나쁘지 않으면 그 자리에 둡니다. 손이 놓인 기구 위를 지나가며 2D 추적을 끌고 가도 기구가 따라가지 않게 하려는 것입니다(이 테이크에서는 33 s 이후 보드 오른쪽에 놓인 포셉이 왼손을 따라가던 문제가 있었습니다).
   - 마스크 정리 기준이 되는 예상 실루엣은 현재 자세와, 손에 닿아 있으면 손을 따라 옮긴 자세의 합집합입니다.
4. 각 앵커는 이웃 앵커까지 전파합니다. 각 전파의 첫 구간은 앵커 프레임 자체도 맞춥니다. 두 방향에서 모두 맞춘 프레임은 비용이 낮은 쪽을 씁니다.
   - 이어서 기구 양 끝(원점과 축 방향 길이만큼 떨어진 점) 중 하나라도 이웃 피팅의 보간에서 80 mm 넘게 벗어난 프레임을, 가장 심한 것부터 하나씩 지웁니다(`drop_spikes`). 한두 프레임만 엉뚱한 물체를 잡은 경우입니다. 자기 축을 도는 roll은 양 끝을 움직이지 않으므로 지우지 않습니다.
   - 마지막으로 `fit_tool_motion`의 시간 prior 단계를 거칩니다.
5. `merge`가 재생용 앵커를 만듭니다.
   - 빈 구간의 양 끝 자세가 5 mm·3° 안이면 손에 가려진 놓인 기구로 보고 그 자리에 둡니다(`static_park`).
   - 같은 손이 양쪽에서 쥐고 있는 2초 이내의 빈 구간은, 손 좌표계 grip을 보간해 그 손을 따라 채웁니다(`hand_carried`).
   - 손이 닿지 않은 채 추적이 끊기면 `static_park` 앵커가 마지막 자세를 유지합니다.

앵커는 두 가지로 줄 수 있습니다.
- `--anchor-time`: 기존 궤적에서 그 시각의 자세를 가져옵니다.
- `--anchor-marks`: 원본 픽셀 좌표로 기구 끝점을 표시한 JSON입니다. 카메라마다 `tip`, `back`, 그리고 끝이 가려졌을 때 쓰는 축 위의 점 `axis`를 적습니다. 니들홀더의 `back`은 두 링 중심의 중점, 포셉의 `back`은 heel입니다.
  - 끝점이 한 카메라에만 보이면, 다른 카메라의 축선이 만드는 평면과 그 끝점의 광선을 교차시켜 위치를 구합니다.
  - 놓인 기구는 평평하게 눕힌 자세로 시작하고, 실루엣 피팅이 roll을 바로잡습니다.

```bash
F=data/recordings/04_incision_suturing/full_20261126_133107_calib2   # 같은 녹화를 링크한 전체 테이크 세션(혼합 웹캠 보정)
H=$F/recon/hands3d_wilor_mano_smoothed.npz
W=data/artifacts/tool-fit/track-instruments                          # 영상: data/motion_previews/3_track-instruments/
D=data/artifacts/tool-fit/seven-view-segment/demo-20261130          # --anchor-time 자세를 가져올 이전 궤적
python -m robohand.recon.track_instruments layout "$F" "$H" "$A/seven-view-layout.json" "$W" --step 2   # 원본 해상도 ROI 프레임
python -m robohand.recon.track_instruments track "$F" "$H" "$W" "$D/tool-poses-final.json" \
  --tool forceps --anchor-time 24 --anchor-marks "$W/anchor-marks.json" --device cuda:0
python -m robohand.recon.track_instruments merge "$W" "$D/tool-poses-final.json" --hands "$H" --out "$W/tracks.json"
python -m robohand.recon.smooth_tools "$W/tracks.json" --out "$W/tracks-smoothed.json"
```

`tool_silhouettes.instrument_geometry`가 세 기구의 MuJoCo 모델로 실루엣을 만듭니다. 포셉은 두 팔 힌지(최대 12°)가 개폐각을 나눠 갖고, 메스 손잡이는 개폐가 없습니다. 링 단서는 니들홀더에만 씁니다.

원본 RGB 크롭을 다시 꺼낼 때는 `python -m robohand.recon.tool_motion_frames "$S" "$A/seven-view-layout.json" --out <RGB 폴더>`를 사용합니다. 카메라별 검수 마스크와 가림 구간은 `seven-view-reviewed-masks.json`, `seven-view-visible-ranges.json`에 저장되어 있습니다. `tool_motion_masks`는 이 데이터와 SAM3.1로 마스크를 새로 만들거나 기존 예측을 정리할 수 있습니다.

### 자동 기구 추적 (VLM + SAM + 다시점 융합)

`robohand.recon.instruments`는 녹화 세션 하나에서 기구 궤적을 사람 입력 없이 만듭니다. 앵커, 픽셀 표시, 이전 궤적, 템플릿 레이아웃을 쓰지 않습니다. 위의 `track_instruments`는 3D 자세를 투영해 2D 추적을 다시 프롬프트하므로, 3D가 한 번 틀리면 모든 카메라가 함께 틀어지고 회복하지 못했습니다. 여기서는 2D 추적이 3D 결과를 보지 않고, 3D가 2D에 개입하는 곳은 검증된 복구 한 곳뿐입니다.

```bash
# VLM 서버 (Qwen3.6-35B-A3B, 시각 입력 지원 MoE; GPU 약 110 GB)
vllm serve <Qwen3.6-35B-A3B> --served-model-name qwen36 --port 8011 --max-model-len 32768 --limit-mm-per-prompt '{"image": 12}'
python -m robohand.recon.instruments <세션> <작업 폴더> --gpus 0 4 --render <영상.mp4>
```

1. **손:** `<세션>/recon/hands3d_wilor_mano_smoothed.npz`가 없으면 WiLoR → 삼각측량 → MANO → 스무딩을 돌립니다.
2. **프레임:** 손 시간축의 4번째 샘플마다(7.5 fps) 카메라별 영역을 1008 px로 줄여 저장합니다. 영역은 테이크 내내 손이 지나간 곳과 보드를 덮는 상자에 여백 6%를 더한 것입니다. 기구는 손이 집으러 가는 곳에 있기 때문입니다. 작업 공간 전체를 투영하면 화면 전체가 되어, 그만큼 기구가 작게 들어갑니다.
3. **2D 마스크 (`instrument_masks`):** 카메라마다 SAM 3.1이 이름 없는 기구 물체들을 약 2초(16샘플) 구간 단위로 추적합니다. 각 물체는 직전 구간 마지막 샘플의 자기 마스크에서 뽑은 점으로 이어집니다.
   - 매 구간 VLM이 보이는 기구를 모두 답하고, SAM 3가 그 박스를 마스크로 바꿉니다. 그 마스크가 추적 중인 물체 위에 있으면 그 물체에 라벨 한 표를 주고, 아니면 새 물체로 추적을 시작합니다.
   - 새 물체는 과거 쪽으로도 같은 규칙으로 추적합니다(`follow_back`, 프레임을 거꾸로 넣은 SAM 3.1 세션). 이미 다른 물체가 있는 자리에 닿거나 SAM이 놓치면 멈춥니다. VLM은 손에 쥔 기구를 자주 못 찾아서, 절개 중인 메스가 내려놓은 뒤에야 물체로 잡히곤 했습니다. 이 단계로 133217의 메스가 282 → 331/331이 됐습니다.
   - 이름은 "각 구간에 어느 물체가 어느 기구인가"의 배정 열 전체에서 가장 그럴듯한 것을 Viterbi로 고릅니다(`name_objects`). 모델은 두 숫자뿐입니다: VLM 한 번의 답이 맞을 확률 0.7, 기구가 아직 추적 중인 물체를 떠날 확률 구간당 0.05. 그래서 이름은 여러 번의 답이 같은 말을 할 때만 바뀌고, 한 물체가 확실히 포셉이면 다른 물체는 포셉이 될 수 없다는 배타성이 반영되며, VLM이 더는 부르지 않는(가만히 놓인) 기구도 이름을 유지합니다. 이전의 "앞뒤 3구간 다수결 + 없으면 전체 기간" 규칙은 133305에서 VLM이 4구간 동안 메스와 포셉을 바꿔 부르자 그대로 따라가 메스 자세가 254 → 170으로 줄었습니다.
   - 같은 물체를 두 물체가 따라가면 나중에 생긴 쪽을 합칩니다. 모든 물체는 `objects/`에도 저장해 융합 단계가 이름을 다시 정할 수 있게 합니다.
   - `--rename`은 저장된 물체와 투표로 이름만 다시 매깁니다(SAM을 다시 돌리지 않음).
4. **패드 (`pad_track`):** 봉합 실리콘 패드는 테이크 중에 돌리거나 밀립니다.
   - 카메라마다 매 샘플 SAM 3 이미지 모델에 텍스트("orange rubber block", "salmon colored rectangle")와 직전 마스크의 상자를 함께 넣어 패드 마스크를 만듭니다. 직전 마스크와 IoU가 0.2 미만이면 텍스트만으로 다시 찾습니다. "silicone pad"라는 문구는 아무것도 찾지 못했습니다. SAM 3.1 추적은 50샘플 안에 패드 밑의 투명 아크릴판으로, 이어 보드 전체로 번져서 쓰지 않습니다.
   - 패드는 보드 위의 직육면체로 보고, 샘플마다 x, y, yaw를 실루엣 비용(1/4 해상도, MANO 손 영역 제외)으로 맞춥니다. 시작 yaw는 15° 간격 12개입니다. 크기와 높이는 잘 보이는 샘플 12개에서 자세와 번갈아 한 번 정합니다.
   - 중앙값(5샘플)과 가우시안(σ 1샘플)으로 매끄럽게 합니다. yaw는 180° 주기로 풉니다. 재생에서는 mocap 몸체로 움직입니다.
   - 카메라 2대 이상에 보이는 샘플이 절반이 안 되면 패드가 없는 테이크로 보고(`{"absent": true}`) 재생에서 그리지 않습니다.
5. **3D 융합 (`instrument_fusion`):**
   - 마스크가 움직이지 않은 연속 샘플은 한 번만 맞춥니다.
   - 각 샘플은 병렬로, 그 샘플의 마스크만으로 만든 시작 자세에서 맞춥니다. 카메라별 마스크 축이 만드는 평면 중 다른 카메라들이 가장 많이 동의하는 두 평면의 교선이 기구 축이고, 어느 쪽이 끝인지와 손에 가린 쪽이 어디인지로 시작 자세 4개를 만듭니다.
   - 각 피팅은 맞지 않는 카메라를 빼고 다시 맞추고(다시점 합의), 통과한 피팅이 모두 후보가 됩니다.
   - Viterbi가 "피팅 오차 × √(그 노드가 덮는 샘플 수) + 10 × 샘플당 기구 표면점 평균 이동 거리(m)"가 가장 작은 후보 열을 고릅니다. 표면점은 모델 꼭짓점 12개를 고르게 뽑은 것입니다. 앞뒤가 뒤집힌 자세는 피팅 오차가 거의 같아도 표면점이 크게 움직이므로 탈락합니다. 니들홀더가 자기 축을 도는 roll도 링이 움직이므로 비용이 듭니다. 이전처럼 양 끝 두 점만 보면 roll은 공짜였습니다. 반대로 포셉·메스처럼 가늘어 돌아도 모양이 거의 같은 기구의 roll은 거의 공짜로 둡니다.
   - 이어서 모든 노드를 앞뒤 노드가 고른 자세에서 한 번 더 맞춰 후보에 보태고, Viterbi를 다시 돌립니다. 샘플마다 독립으로 맞추면 실루엣으로 거의 정해지지 않는 roll이나 축 방향 위치가 샘플마다 다른 국소해에 떨어지는데, 이웃과 이어지는 후보가 생겨야 Viterbi가 그것을 고를 수 있습니다.
   - 고른 열에서 기구 양 끝 중 하나가 이웃 보간에서 80 mm 넘게 벗어난 샘플은 지웁니다(`drop_spikes`, 위 `track_instruments`와 같은 규칙). 재생에서는 자세가 빈 간격이 2샘플(8프레임) 이하이면 이웃 사이를 보간하고, 그보다 길면 그 구간에서 기구를 숨깁니다.
   - **정체 검사:** 카메라·구간마다 추적된 물체(이름이 있든 없든)를, 다른 카메라들로 융합한 기구 자세의 투영과 IoU 합이 가장 큰 쪽으로 배정합니다(헝가리안, 구간 평균 IoU 0.25 이상일 때만). 바뀐 노드는 다시 맞춥니다. 카메라 하나에서 VLM이 기구를 헷갈려도 다른 카메라들의 3D 합의가 바로잡습니다.
6. **복구:** 다른 카메라 3대 이상이 합의한 자세가 있는데 이 카메라 마스크가 구간 대부분에서 그 투영을 덮지 못하면, 투영 상자를 SAM 3로 분할합니다. 결과가 투영과 맞을 때만 그 구간을 SAM 3.1로 추적해 마스크를 보태고, 다시 융합합니다.
7. **스무딩과 재생:** `smooth_tools`(σ = 0.6샘플, 기본 간격에서 2.4프레임) 후 `--render`가 네 웹캠과 MuJoCo를 나란히 렌더링합니다. rgb4k_3 새 렌즈 모델은 화면 모서리에서 역변환되지 않아, 역변환되는 가장 큰 중앙 crop을 씁니다.

기구 목록과 VLM·SAM 문구, 길이는 `instrument_catalog.py`에 있습니다. 새 기구는 여기와 `tool_silhouettes.instrument_geometry`에 추가합니다. 현재 기준 설정("l")과 다음 단계는 [NEXT_STEPS.md](NEXT_STEPS.md)에 있습니다. 데이터 기본값과 피팅 품질 지표(정의, 04 결과, 선행 데이터셋 비교)는 [METRICS.md](METRICS.md)에 있고, `python -m robohand.recon.metrics`로 다시 계산합니다.

아래 수치는 모두 기준 "l"의 결과입니다. 작업 폴더는 `data/artifacts/tool-fit/auto/<테이크>l/`(내용은 그 위 폴더의 `README.md`), 영상은 `data/motion_previews/4_auto-pipeline-l/`에 있습니다.

결과 (7.5 fps 샘플 중 자세가 나온 비율, 피팅에 쓰인 평균 카메라 수):

| 테이크 | 니들홀더 | 포셉 | 메스 |
|---|---|---|---|
| 133107 (46.6 s) | 327/350, 6.5대 | 348/350, 7.2대 | 350/350, 7.0대 |
| 133217 (44.1 s) | 323/331, 6.2대 | 330/331, 7.5대 | 330/331, 6.6대 |
| 133305 (49.0 s) | 350/368, 6.4대 | 366/368, 7.4대 | 357/368, 3.2대 |
| 134400 (45.3 s) | 337/340, 6.8대 | 340/340, 7.2대 | 333/340, 3.5대 |

- 소요 시간은 GPU 2장으로 두 테이크를 함께 돌릴 때 테이크당 약 35–45분입니다(손 복원 제외). 2D 마스크가 약 10분, 융합 한 번이 6–13분, 나머지는 복구와 렌더링입니다. 패드 마스크가 15분쯤 더 걸립니다(GPU 한 장에 카메라 8대 동시). 패드 피팅은 20초 안쪽입니다.
- **패드:** 네 테이크 모두 모든 샘플에서 자세가 나왔습니다(평균 카메라 7.7–7.9대). 크기는 164–167 × 89–90 mm, 높이는 20–23 mm로 테이크마다 거의 같게 맞았습니다. 높이에는 밑의 투명 아크릴판이 들어간 것으로 보입니다. 아크릴판은 마스크에 잡히지 않습니다.
  - 133107에서는 패드를 약 25° 돌려 봉합하다 끝에 되돌렸고, 133305에서는 3 cm 밀면서 12° 돌렸습니다. 두 움직임 모두 그대로 따라갑니다. 134400에서는 거의 움직이지 않았습니다(6°).
  - 투영한 상자는 손에 가린 순간까지 오버레이에서 패드 테두리와 맞습니다.
  - 패드를 넣어도 기구 궤적은 그대로입니다. 같은 입력으로 융합을 다시 돌린 결과가 이전과 0.00 mm 차이였습니다.
- 133107에서 이전 `track_instruments` 트랙(눈으로 검증한 바늘 통과 구간 19–28 s)과 기구 끝 차이는 중앙값 니들홀더 3.1 mm, 포셉 5.9 mm, 메스 2.0 mm이고, 3 cm 넘게 다른 샘플은 없습니다. 니들홀더 roll 차이는 중앙값 11°입니다(포셉 roll은 실루엣으로 정해지지 않아 비교하지 않음).
- **튐:** 표면점 Viterbi와 이웃 재피팅 전(양 끝 두 점, σ 1.25프레임)과 비교하면, 네 테이크 합계로 니들홀더 한 샘플 튐(앞뒤 샘플 보간에서 3 cm 또는 30° 넘게 벗어남)이 232 → 142건, 60° 넘는 roll 계단이 51 → 27건으로 줄었습니다. 재생 트랙에서 프레임당 10° 넘게 도는 니들홀더 프레임은 333 → 127입니다. 이 중 333 → 201은 스무딩을 σ 2.4프레임으로 늘린 몫입니다. 바늘 통과 구간의 기준 트랙 대비 오차는 늘지 않았습니다(σ를 4프레임으로 늘리면 늘었음).
- **남은 튐:** 대부분 샘플 사이에 10 cm 넘게 움직이는 순간의 흐린 마스크, 그리고 카메라 3–4대에만 보이는 순간입니다. 이웃과 이어지는 후보가 아예 없어 Viterbi가 고르지 못합니다. 맞지 않아 뺀 카메라를 피팅 오차의 벌점(겹침 없음 = 1)으로 넣어 봤지만 효과가 미미했습니다(133107 니들홀더 프레임당 10° 초과 31 → 25). 표면점 대신 국소 축 방향 ±반길이 6점을 쓰면 앞뒤 뒤집힘과 roll의 비용이 같아져 포셉이 5초 동안 뒤집혔습니다(기준 대비 5.9 → 23.7 mm). 손에 쥔 메스가 대부분 가려진 구간(133107 1.6–5.7 s)의 roll 흔들림은 복구 마스크에 따라 실행마다 달라집니다.
- 두 결과가 다른 곳(준비 구간 12–13 s의 니들홀더, 42.5 s, 4.6 s의 메스 등)은 오버레이로 보면 대부분 이전 트랙이 틀린 곳이었습니다.
- 133305·134400의 메스는 테이블 가장자리에 놓여 3–4대에만 보입니다. 피팅에 쓰인 카메라가 적은 이유입니다.
- 아직 틀리는 곳: 절개 중 메스를 내려놓는 순간(133107 5.8 s) 한 샘플이 엉뚱한 자세입니다. 메스 모델에 칼날이 없어, 손에 쥐고 칼날만 보일 때는 자세가 덜 안정적입니다.
- 가위(봉합 끝에 실을 자름)는 모델(`sim/scissors.py`, 자동 측정 11.4 cm)은 있지만 04에서는 추적하지 않습니다. 네 번째 라벨로 넣으면 VLM이 네 기구를 서로 헷갈렸고, 착각 방지용 이름으로만 알려 주면 손에 쥔 니들홀더를 "가위"라고 부르는 일이 늘어 니들홀더 커버리지가 줄었습니다(133107: 336 → 264/350). 그래서 봉합 끝 실을 자르는 구간에서 니들홀더가 가위를 따라가는 경우가 남아 있습니다.

판단 근거 (04_incision_suturing, 133107 테이크):
- **VLM의 역할:** 놓인 기구는 거의 다 맞히고 보드 테두리·케이블은 "none"으로 거릅니다. 그러나 두 기구를 함께 쥐고 있으면 니들홀더와 포셉을 바꿔 부르고, 기구를 확대한 crop이나 같은 테이크의 기구 사진을 예시로 줘도 나아지지 않았습니다(예시 이미지를 함께 주면 박스가 오히려 엉뚱해짐). 그래서 VLM의 답 하나로 정체를 정하지 않고, 모든 답을 함께 설명하는 이름 배정을 고른 뒤 3D 합의로 다시 확인합니다. VLM 판단이 추적 중인 마스크를 바로 덮어쓰게 했을 때는 바늘 통과 구간에서 23프레임이 틀렸습니다.
- **SAM 3 텍스트만으로 시작하지 않는 이유:** "tweezers", "needle holder"가 보드의 검은 테두리를 잡았고, 테두리는 실제 3D 직선이라 다시점 검증도 통과했습니다.
- **영역(ROI)이 결정적입니다.** 화면 전체를 1008 px로 줄이면 니들홀더 마스크가 카메라에 따라 9–23% 샘플에만 남았고(손에 쥔 니들홀더를 다른 기구 라벨이 차지), 자세는 208/350이었습니다. 손과 보드 범위로 자른 영역에서는 336/350입니다.
- **복구 단계의 효과:** 니들홀더 자세 302 → 322 (133217), 피팅에 쓰인 카메라 4.1 → 5.9대.
- **tight crop 재분할은 넣지 않았습니다.** 마스크 박스 주변을 원본 해상도로 다시 SAM 3에 넣으면 경계가 조금 정밀해지지만, 융합 자세는 기구 끝 기준 중앙값 2–3 mm만 바뀌었습니다(웹캠 보정 오차보다 작음). 커버리지와 정체도 그대로였습니다.
- **SAM 3.1 multiplex의 특성:** 세션의 첫 프롬프트 결과를 비워 돌려주므로 버리는 객체를 먼저 넣습니다. 마스크 프롬프트(`add_mask`)와 객체에 묶인 박스 프롬프트는 지원하지 않아, 박스는 SAM 3 이미지 모델로 마스크를 만든 뒤 그 마스크의 점으로 넘깁니다.

#### 다른 과제와 새 기구

과제마다 추적할 기구는 `instrument_catalog.TASKS`에 있고, 세션 경로의 과제 폴더 이름(`04_incision_suturing` 등)으로 고릅니다. `--tools`로 바꿀 수 있습니다. 파이프라인 자체는 과제와 무관합니다.

| 과제 / 테이크 | 기구 | 자세가 나온 샘플, 평균 카메라 수 |
|---|---|---|
| 06_retraction / 20261201_144341 (20 s) | retractor, 포셉 | 153/153 (6.5대), 153/153 (6.7대) |
| 06_retraction / 20261201_144816 (20 s) | retractor, 포셉 | 150/151 (5.3대), 151/151 (6.4대) |
| 06_retraction / 20261201_144843 (16 s) | retractor, 포셉 | 119/119 (6.0대), 119/119 (6.9대) |
| 06_retraction / 20261201_144902 (16 s) | retractor, 포셉 | 115/115 (6.7대), 115/115 (6.5대) |
| 05_tray_preparation / 20261201_141538 (37 s) | 포셉 | 195/272 (4.8대) |
| 05_tray_preparation / 20261201_141859 (36 s) | 포셉 | 213/272 (5.1대) |
| 05_tray_preparation / 20261201_142104 (37 s) | 포셉 | 238/274 (5.5대) |
| 05_tray_preparation / 20261201_142240 (35 s) | 포셉 | 224/262 (5.7대) |

12/08 밤에 과제마다 네 테이크로 늘렸습니다. 지표(held-out, 손–깊이 포함)는 [METRICS.md](METRICS.md)의 "05 트레이 준비 · 06 견인"에 있습니다. 이 날(12/01)의 보정에서는 rgb4k_2가 다른 카메라와 어긋나 융합과 손 삼각측량이 거의 쓰지 않습니다([NEXT_STEPS.md](NEXT_STEPS.md) 2번).

- **견인:** retractor는 새 모델(`sim/retractor.py`: 막대 + 양 끝 10 mm 갈고리)입니다. 두 기구 모두 테이크 전체에서 맞았고, 오버레이로 봐도 손에 든 구간과 놓인 구간이 모두 맞습니다.
- **트레이 준비:** 금속 포셉 하나로 거즈와 솜을 통에서 트레이로 옮깁니다. 처음엔 통 위에, 그다음엔 손에 있는 포셉을 따라가며, 나온 자세는 오버레이로 보면 맞습니다. 빈 구간은 빠르게 움직여 흐린 순간과 통 위에 다시 놓인 시작·끝 일부입니다. 몇몇 카메라(rgb4k_1, rgb4k_4)는 트레이나 천처럼 큰 물체를 포셉으로 잡은 마스크를 냅니다. 기구가 하나뿐이라 "다른 물체가 포셉이면 이것은 아니다"라는 배타성이 걸러 주지 못하고, 어느 카메라에서 그런 마스크를 고르느냐에 따라 결과가 흔들립니다(백워드 추적 전 실행은 210/272에 급점프 2건, 백워드 추적 후 186/272, 현재 설정 195/272). 트레이 안에 처음부터 놓인 두 번째 포셉은 추적하지 않습니다. 이 테이크는 12/01 보정을 쓰고 rgb4k_2의 보정 지지도가 낮아(46%) 피팅에 쓰인 카메라가 04보다 적습니다.
- **현재 설정의 효과(이전 설정 대비):** 재생에서 프레임당 10° 넘게 도는 프레임이 견인 포셉에서 28 → 2로, 5° 넘는 프레임은 81 → 39로 줄었습니다. 트레이 포셉에서는 5° 넘는 프레임이 98 → 61로 줄었고, 10° 넘는 프레임은 14 → 15로 그대로입니다. 한 샘플 튐은 트레이 39 → 33건으로 줄었습니다. 반면 견인 포셉의 roll 튐은 14 → 19건으로 늘었습니다. 가는 포셉의 roll은 실루엣으로 정해지지 않아 거의 공짜로 두기 때문입니다.
- **패드:** 견인 테이크에서는 패드가 다른 자리에 놓였고(164 × 91 mm), 거의 움직이지 않았습니다(9 mm, 6°). 트레이 테이크에는 패드가 없습니다. 카메라 2대 이상에 보이는 샘플이 0/272라 `absent`로 나왔고, 재생에도 그리지 않습니다.

#### 트레이 과제의 소품 (`recon/props.py`)

트레이 준비 과제에서는 포셉 외에 금속 트레이, 거즈·알콜솜 통 두 개와 각 뚜껑, 초록 천(드레이프)도 맞춥니다. 크기는 기구만 찍은 테이크에서 한 번 재고, 테이크마다 자세만 맞춥니다.

```bash
W=data/artifacts/tool-fit/auto/tray-<take>l; S=data/recordings/05_tray_preparation/<세션>
python -m robohand.recon.props measure data/recordings/tools_only/20261201_150605_240397 data/artifacts/tool-fit/props-measure  # 한 번: sizes.json
python -m robohand.recon.props masks $W <camera> --device cuda:0                     # 카메라마다: SAM 3 마스크 → $W/props/<camera>.npz
python -m robohand.recon.props fit $S $W $S/recon/hands3d_wilor_mano_smoothed.npz data/artifacts/tool-fit/props-measure/sizes.json
python -m robohand.recon.props drape $S $W $S/recon/hands3d_wilor_mano_smoothed.npz         # 천 높이 지도만 다시
python -m robohand.recon.props quality $S $W $S/recon/hands3d_wilor_mano_smoothed.npz data/artifacts/tool-fit/props-measure/sizes.json <out.json>
```

- **마스크:** SAM 3 이미지 모델에 "metal tray", "metal lid", "round metal container", "green cloth"를 묻습니다(샘플마다, 1/2 해상도). 트레이는 앞 샘플 마스크와 겹치는 인스턴스를 고릅니다.
- **크기(`props-measure/sizes.json`):** tools_only 테이크의 카메라 8대 한 프레임에서 실루엣 맞춤으로 잽니다. 트레이 205 × 125 × 24 mm(상자), 통 반지름 36 mm·높이 50 mm, 뚜껑 반지름 37 mm·두께 13 mm.
- **트레이:** 보드 위에 놓인 상자(x, y, yaw)를 샘플마다 맞추고(yaw 10° 간격 다중 시작), 높이 z0는 가장 잘 맞는 샘플들에서 한 번 정합니다. 처음 잘 맞는 샘플부터 자세를 두고, 맞지 않는 샘플은 앞 자세를 유지합니다(트레이는 손으로 옮길 때만 움직임).
- **통:** 테이크 내내 고정된 원기둥 두 개(xy만). 앞 60샘플 마스크에서 k-means로 시작점을 잡습니다.
- **뚜껑:** 샘플마다 통 위 뚜껑 마스크가 있는지 카메라별로 투표해 "닫힘/열림"을 정하고(5샘플 중앙값), 열린 동안에는 손에 든 뚜껑을 원판 6-DoF로 맞춥니다(광선 삼각측량 + 반구 축 14개 시작). 닫힌 동안에는 통 위에 둡니다.
- **천:** 변형체라 강체로 맞추지 않고, RealSense 깊이 4대에서 천 마스크(트레이·통·뚜껑·손 마스크 제외)의 점을 1 cm 격자 높이 지도로 모읍니다. 빈 칸은 정규화 가우시안으로 메우고, 트레이 아래 칸은 트레이 바닥보다 1 mm 낮게 눌러 둡니다. 재생에서는 프레임마다 메쉬 정점을 바꿉니다(`sim/replay_mano.py`).
- **재생:** `sim/tool_replay.py`의 `add_props`가 트레이(바닥·벽·칸막이), 통(+흰 내용물), 뚜껑(+손잡이), 천 메쉬를 mocap 물체로 넣습니다. 트랙 파일(`tracks-props.json`)의 `props` 항목에서 읽습니다.
- **네 테이크 결과(`metrics/05_tray_preparation/props-<take>.json`):** 트레이는 풀린 순간(6.9–10.5 s)부터 끝까지 자세가 있고, 그중 15–39% 샘플에서 맞추고 나머지는 자리를 유지합니다(실루엣 IoU 0.61–0.65, 윤곽 8.8–10.0 mm). 뚜껑 덮인 통은 IoU 0.73–0.79(5.7–7.0 mm), 손에 든 뚜껑은 열린 샘플의 79%에 6-DoF가 나오고 IoU 0.78–0.88(4.0–5.1 mm)입니다. 천은 접힌 처음 0.05–0.06 m²(최고 48–51 mm), 펼친 뒤 0.16–0.17 m²(중앙값 5–6 mm)입니다. 품질 지표는 `props quality`로 냅니다.
- **천 높이 지도의 손 그림자:** 처음엔 손·팔 가장자리 깊이가 천 마스크에 섞여 손 밑에 최고 19 cm 기둥이 섰습니다. 점 높이를 6.5 cm로 자르고, MANO 손에서 xy 2 cm 안의 2 cm 넘는 점을 빼고, 7×7 중앙값보다 15 mm 넘게 솟은 칸을 이웃으로 메워 없앴습니다(`props drape`로 천만 다시 만들 수 있음).
- **141538 결과:** 트레이는 6.9 s부터 자세가 있고 그중 87샘플에서 맞췄습니다(z0 8.7 mm). 통 두 개는 오버레이로 모든 4K 카메라에서 맞습니다. 뚜껑 0은 12.3–15.4 s, 뚜껑 1은 17.1–28.6 s에 열려 손에 들렸고, 그동안 각각 24샘플 중 11, 87샘플 중 73샘플에 자세가 나왔습니다. 천은 처음 0.05 m²(트레이 위로 접혀 최고 48 mm)에서 펼친 뒤 0.17 m²(중앙값 5 mm)입니다. 데모: `data/motion_previews/5_tray-props/05-tray-141538.mp4`.
- **한계:** 거즈·솜 자체와 트레이 안 두 번째 포셉은 모델이 없습니다. 천은 위에서 본 높이 지도라 접힌 아랫면이나 들린 가장자리는 표현하지 못합니다.

새 기구는 세 단계로 추가합니다.
1. 길이를 잽니다. 기구만 놓고 찍은 테이크(`recordings/tools_only`)에서 VLM이 카메라마다 상자를 주고, SAM 3가 마스크로 바꿉니다. 마스크 주축이 만드는 평면들 가운데 가장 많은 카메라가 동의하는 두 평면의 교선을 기구 축으로 잡고, 카메라마다 마스크 양 끝을 그 축에 옮겨 길이를 잽니다. retractor는 카메라 8대에서 0.145–0.171 m, 중앙값 0.163 m였습니다.

   ```bash
   python -m robohand.recon.measure_instrument data/recordings/tools_only/20261201_150605_240397 retractor --frame 5 \
     --description "a thin straight metal rod about 16 cm long with a small bent hook at each end"
   ```
2. `robohand/sim/`에 MuJoCo 모델을 만들고 `tool_silhouettes.instrument_geometry`와 `sim/tool_replay.py`에 등록합니다.
3. `instrument_catalog.INSTRUMENTS`에 VLM 설명·SAM 문구·길이를 넣고 `TASKS`에 추가합니다.

## 다시점 손 복원 (robohand.recon)

`robohand/recon/`은 녹화 세션의 RGB 영상만으로 양손 21개 키포인트를 보드 좌표계(m)에 3D로 복원합니다. 깊이는 검증에만 씁니다. 캡처 도구와 별개이며, macOS·Linux·Windows의 CPU에서 돌고 GPU가 있으면 더 빠릅니다.

```bash
pip install -r requirements-recon.txt
S=data/recordings/04_incision_suturing/<세션>
python -m robohand.recon.hands2d  $S                                # 1. 카메라별 2D 손 키포인트 (RTMW 전신 + RTMPose 손 크롭)
python -m robohand.recon.hands3d  $S --out hands3d_pass1.npz        # 2. 시간 맞춤 + 강건 삼각측량 + 평활 + 골격 피팅
python -m robohand.recon.guided   $S --result hands3d_pass1.npz     # 3. 3D 손을 투영한 크롭에서 손 모델 재실행
python -m robohand.recon.hands3d  $S                                # 4. 세 2D 출처 중 카메라별로 골라 다시 복원 -> hands3d.npz
python -m robohand.recon.validate $S --result hands3d_pass1.npz hands3d.npz   # RealSense 깊이로 검증
python -m robohand.recon.overlay  $S --times 12 30                  # 8개 뷰 재투영 확인 (JPEG), --video 는 전체 MP4
```

- **카메라:** `calibration.json`의 외부 보정을 그대로 씁니다. 내부 파라미터는 RealSense는 녹화 스트림 값(`session.json`, D435는 1080p), 웹캠은 렌즈 보정 값입니다. d405_2는 제외합니다(USB 2, 15 fps, 프레임 절반 반복).
- **시간:** RealSense는 프레임 도착 시각을, 웹캠은 장치 시각을 호스트 시계로 옮긴 값을 씁니다. 2D 키포인트를 각 카메라 프레임 사이에서 보간해 공통 30 Hz 시간축에 맞춥니다. 카메라별 고정 지연은 그 카메라를 빼고 복원한 3D에 가장 잘 맞는 값으로 추정합니다(d435_1 = 0).
- **삼각측량:** 관절마다 뷰 쌍 RANSAC(MSAC)으로 일관된 뷰만 남깁니다. 오차는 픽셀이 아니라 관절 깊이에서 관측 광선까지의 거리(기본 12 mm)로 재서, 근접 D405와 원거리 4K 웹캠을 같은 기준으로 봅니다.
- **평활과 골격:** 6 Hz Whittaker 평활 뒤, 15 mm 넘게 벗어난 관측을 버리고 다시 평활합니다. 그다음 피험자별 뼈 길이와 손바닥 형태를 중앙값으로 정하고 프레임마다 맞춥니다(손바닥 강체, PIP/DIP는 경첩). 결과는 `fitted`입니다.
- **출력 `recon/hands3d.npz`:** `times` (T), `joints`·`fitted` (T, 2, 21, 3; 손 0 = 왼손, 1 = 오른손), `valid`, `views`(관절별 채택 뷰 수), `error`(광선 거리, m), `palm_rotation`·`palm_origin`(손바닥 좌표계: y는 중지 MCP 방향, z는 손등 방향), `bone_lengths`, `offsets`(카메라별 지연, s), `cameras`, `sources`.
- **GPU:** `onnxruntime-gpu`를 설치하고 `hands2d`·`guided`에 `--device cuda`를 줍니다(작업자 수는 `--workers`). B200 같은 Blackwell GPU에서는 `onnxruntime-gpu`에 맞는 커널이 없어 `--device cpu`를 써야 합니다. 코어가 많은 서버에서는 CPU로 8대 × 12초를 약 4분에 처리합니다.
- **속도:** M5 Mac CPU에서 8대 × 38초 테이크 기준입니다. 1단계가 약 40분, 3단계가 약 6분이고, 나머지는 1분 안팎입니다.
- **현재 정확도 (04_incision_suturing 테이크 하나, 깊이 검증):**
  - 손가락 관절과 손끝은 RealSense 4대를 합친 손 표면에서 중앙값 3–5 mm, p90 9–17 mm 떨어져 있습니다.
  - 표면에서 20 mm 넘게 벗어난 관절은 0–5%입니다. 손목은 손목 두께 때문에 15–20 mm입니다. MANO 손목 관절도 자기 메시 표면에서 18 mm 안쪽에 있으므로 이 값은 오차가 아닙니다.
  - 관절–표면 거리로 방법의 순위를 매기지 마세요. 피부 쪽으로 치우친 관절이 더 가깝게 나옵니다. RTMW 중간 관절은 3.8 mm로 WiLoR 6.2 mm보다 가까웠지만, 빈 공간 위반은 7.6%로 WiLoR 1.6%보다 많았습니다. MANO 결과는 아래의 메시 표면 지표로 비교합니다.
  - 각 카메라의 2D 키포인트는 나머지 카메라로 복원한 3D와 중앙값 7–14 mm 차이가 납니다. 지금 정확도를 정하는 것은 2D 모델입니다.
  - 3단계(크롭 추적)는 정확도를 거의 바꾸지 않고 손 모델만 돌리므로 빠릅니다.
  - `fitted`는 뼈 길이를 고정하지만, 손끝이 표면 밖으로 나가는 비율이 늘어 아직 튜닝 중입니다. 지금은 `joints`를 쓰세요.

### WiLoR와 다시점 MANO 피팅

[공식 WiLoR](https://github.com/rolpotamias/WiLoR) 체크아웃을 준비합니다. 공식 [가중치와 MANO 데모 자산](https://huggingface.co/spaces/rolpotamias/WiLoR)은 `WILOR_ASSETS` 아래에 `pretrained_models/`와 `mano_data/` 구조로 둡니다. 자산 제공처의 라이선스를 따릅니다. CUDA는 이 환경에 맞는 PyTorch 빌드를 사용합니다. `recon.wilor`는 WiLoR의 렌더러를 불러오지 않으므로 pyrender와 OpenGL(EGL·OSMesa·GLX)이 필요 없습니다. 디스플레이가 없는 서버에서도 그대로 실행됩니다.

```bash
pip install -r requirements-wilor.txt
python -m robohand.recon.wilor "$S" --source "$WILOR_SOURCE" --assets "$WILOR_ASSETS" --device cuda
python -m robohand.recon.hands3d "$S" --source wilor
python -m robohand.recon.mano_fit "$S" --mano-model "$WILOR_ASSETS/mano_data/mano/MANO_RIGHT.pkl" --device cuda
python -m robohand.recon.compare "$S" --hand-masks data/artifacts/tool-fit/seven-view-segment --out comparison.json
```

WiLoR의 2D 관절과 MANO 자세·형상은 `recon/wilor/`에 저장합니다. `hands3d --source wilor`가 기존 외부 보정과 시각 보정, 삼각측량을 사용해 `hands3d_wilor.npz`를 만듭니다. `mano_fit`은 여러 시점에서 일치한 관절을 선택하고 손마다 하나의 형상을 유지하면서, 보드 좌표계에서 MANO 자세를 3D 궤적에 맞춥니다. `hands3d_wilor_mano.npz`에 관절, 정점, 면, 로컬 관절 회전과 월드 배치를 저장합니다.

비교에 사용할 구간은 `hands2d`와 `wilor`에 같은 `--time-range START END`를 지정합니다. `compare`는 모든 결과에서 유효한 저속 관절만 대상으로 같은 프레임의 원본 깊이에서 표면 거리와 빈 공간 위반율을 계산합니다. 전체 관절 유효율도 별도로 기록합니다. 3D 관절의 기준 정답이 없어 깊이 표면 거리를 관절 정확도의 대리 지표로 사용합니다. `jitter`는 관절 2차 차분의 p95(mm/프레임²)입니다.

MANO 메시가 있는 결과는 `mesh` 항목에서 메시 표면끼리 비교합니다(`validate.check_mesh`). 깊이 점마다 가장 가까운 메시 삼각형까지의 거리를 가장 가까운 관절의 부위별로 집계합니다. 모든 결과의 메시에서 30 mm 안에 있는 점만 써서 결과끼리 같은 점으로 비교되게 하고, 빈 공간에 있는 메시 정점 비율도 함께 냅니다. `--hand-masks`에 기구 피팅 번들을 주면 그 번들의 SAM 손 마스크 안에 있는 깊이만 씁니다. 그러면 기구와 패드가 손 표면으로 섞이지 않습니다. 이 지표는 약 4 mm 강체 오차를 구분합니다. 프레임마다 무작위로 2 mm 옮긴 경우는 거의 구분하지 못합니다. `validate`에 MANO 결과를 주면 같은 메시 검사를 결과 하나에 대해 출력하며, `--hand-masks`도 똑같이 받습니다.

이 테이크의 비교 결과는 다음과 같습니다.
- WiLoR+MANO 기준: 표면 거리 중앙값 4.7 mm, 5 mm 이내 53%, 빈 공간 정점 3.65%.
- MANO를 다시점 2D 재투영에 직접 맞추거나 RTMW 2D를 추가한 경우: 메시가 1–3 mm만 움직였고 지표는 같거나 약간 나빴습니다.
- RTMW 3D에 맞춘 경우: 빈 공간 정점이 4.85%로 더 나빴습니다.
- 지금 정확도를 정하는 것은 2D 검출기입니다.

## 명령줄

```powershell
.venv\Scripts\python -m robohand.ui.studio                        # Camera Studio
.venv\Scripts\python -m robohand.replay.player [세션 폴더]          # Depth Replay 3D
.venv\Scripts\python -m robohand.calibration.viewer <스냅샷 폴더>   # Real / Sim 3D 검증
.venv\Scripts\python -m robohand.calibration.capture <폴더>        # 보정 영상 촬영만
.venv\Scripts\python -m robohand.calibration.board <폴더>/highres --square-mm 25
.venv\Scripts\python -m robohand.calibration.scale --apply         # depth 기준 보드 스케일 피팅
.venv\Scripts\python -m robohand.tools.verify_system --seconds 5   # 카메라 녹화·디코딩 종단 점검
```

## 구조

```
robohand/
├─ paths.py, settings.py      # 데이터 폴더와 설정
├─ cameras/                   # d405.py(카메라 1대), hub.py(3대 연결), recorder.py(동시 녹화)
├─ calibration/               # board.py(ChArUco 보정/검증), capture.py, scale.py, viewer.py
├─ replay/                    # reconstruction.py(깊이→포인트클라우드), player.py, web.py, omega/
├─ motion/                    # SAM 3D 물체 메시 생성, MHR 손 메시 피팅, RGB-D 재피팅
├─ devices/                   # manus.py(MANUS SDK), vive.py(libsurvive 수집기), jsonl.py
├─ ui/                        # studio.py(Camera Studio), widgets.py, theme.py
├─ sim/                       # scene.py, needle_holder.py, forceps.py, scalpel_handle.py, retractor.py, scissors.py,
│                             #   shadow.py, dg5f.py, assets.py, replay_mano.py, tool_replay.py, webcam_replay.py (MuJoCo real2sim)
├─ recon/                     # 다시점 손 복원과 기구 자세
│  ├─ session.py, hands2d.py, guided.py, triangulate.py, hands3d.py, skeleton.py, overlay.py   # 키포인트 복원
│  ├─ wilor.py, mano_fit.py, smooth_mano.py                                                     # WiLoR 2D, MANO 피팅
│  ├─ tool_silhouettes.py, smooth_tools.py                                                      # 기구 실루엣 피팅, 스무딩(공용)
│  ├─ instruments.py, instrument_masks.py, instrument_fusion.py, pad_track.py                   # 자동 기구 추적(현재 기준 "l")
│  ├─ instrument_catalog.py, vlm.py, measure_instrument.py                                      # 기구 목록, VLM, 새 기구 길이 측정
│  ├─ instrument_common.py                                                                      # 기구 추적 공용(손 메시, 튐 제거, 물리 검사, 광선)
│  ├─ track_instruments.py                                                                      # 앵커 전파 추적(이전 단계)
│  ├─ fit_tool_motion.py, refine_tool_roll.py, tool_motion_frames.py, tool_motion_masks.py,
│  │  ring_masks.py, refine_ring_masks.py                                                       # 7뷰 니들홀더 피팅(이전 단계)
│  ├─ metrics.py                                                                                # 데이터·피팅 품질 지표(METRICS.md)
│  └─ validate.py, compare.py, compare_tools.py                                                 # 깊이·홀드아웃 평가
└─ tools/verify_system.py
```

새 센서를 녹화에 추가하려면 `status()["live"]`, `begin(folder, start_monotonic)`, `end() -> summary`를 구현하세요.
그리고 `Recorder.start(..., sources={"이름": 장치})`로 넘기면 됩니다.

## 알려진 한계

- 카메라, 글러브, 트래커 사이는 하드웨어 동기화가 아니라 PC 시계 기준입니다. 각 장치에서 PC까지 오는 전송 지연은 보정하지 않았습니다.

## 서드파티

- [Noto Sans KR](https://github.com/google/fonts/tree/main/ofl/notosanskr) 한글 UI 글꼴 서브셋 (SIL OFL 1.1)
- [librealsense](https://github.com/IntelRealSense/librealsense) (Apache-2.0), OpenCV, PySide6/Qt (LGPL), pyqtgraph, FFmpeg(imageio-ffmpeg, PyAV)
- MANUS SDK는 이 저장소에 포함되어 있지 않으며, 설치된 MANUS Core의 DLL을 사용합니다.
- 시뮬레이션: [MuJoCo](https://github.com/google-deepmind/mujoco) (Apache-2.0). 로봇 손 모델은 실행할 때 내려받습니다: [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie) Shadow Hand (Apache-2.0), [tesollo_model](https://github.com/tesollodelto/tesollo_model) (BSD-3).
- 손 복원: [rtmlib](https://github.com/Tau-J/rtmlib)와 [MMPose](https://github.com/open-mmlab/mmpose)의 RTMW / RTMPose / YOLOX ONNX 모델 (Apache-2.0, 실행할 때 내려받음), ONNX Runtime (MIT), SciPy
