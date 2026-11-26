# robohand

저장소의 Python 패키지입니다. 세 부분으로 되어 있습니다.

- **캡처 도구:** Camera Studio, Depth Replay 3D
- **다시점 손 복원:** `recon/`
- **MuJoCo 시뮬레이션:** `sim/`

명령은 모두 저장소 루트에서 실행합니다. 저장소 개요는 [루트 README](../README.md)에, VIVE 트래커는 [Tracker Studio](../tracker_studio/README.md)에 있습니다.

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
├─ recordings/<세션>/      # 녹화 세션
├─ captures/<시각>/        # 스냅샷과 프레임 검증 결과
├─ calibrations/<시각>/    # 보정 촬영 원본, 오버레이, 이전 보정 백업
└─ logs/                  # camera_studio.log, depth_player.log ...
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
- **GPU:** `onnxruntime-gpu`를 설치하고 `hands2d`·`guided`에 `--device cuda`를 줍니다(작업자 수는 `--workers`).
- **속도:** M5 Mac CPU에서 8대 × 38초 테이크 기준입니다. 1단계가 약 40분, 3단계가 약 6분이고, 나머지는 1분 안팎입니다.
- **현재 정확도 (04_incision_suturing 테이크 하나, 깊이 검증):**
  - 손가락 관절과 손끝은 RealSense 4대를 합친 손 표면에서 중앙값 3–5 mm, p90 9–17 mm 떨어져 있습니다.
  - 표면에서 20 mm 넘게 벗어난 관절은 0–5%입니다. 손목은 손목 두께 때문에 15–20 mm입니다.
  - 각 카메라의 2D 키포인트는 나머지 카메라로 복원한 3D와 중앙값 7–14 mm 차이가 납니다. 지금 정확도를 정하는 것은 2D 모델입니다.
  - 3단계(크롭 추적)는 정확도를 거의 바꾸지 않고 손 모델만 돌리므로 빠릅니다.
  - `fitted`는 뼈 길이를 고정하지만, 손끝이 표면 밖으로 나가는 비율이 늘어 아직 튜닝 중입니다. 지금은 `joints`를 쓰세요.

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
├─ sim/                       # scene.py, needle_holder.py, shadow.py, dg5f.py, assets.py (MuJoCo real2sim)
├─ recon/                     # session.py, hands2d.py, guided.py, triangulate.py, hands3d.py, skeleton.py, validate.py, overlay.py (다시점 손 복원)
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
