# esp32s3-tflm-micropython

**ESP32-S3 WROOM CAM (N16R8 — 16MB Flash / 8MB Octal PSRAM)** 보드에서 **MicroPython + TensorFlow Lite Micro (`microlite`) + `ulab` + 카메라(`camera`)** 온디바이스 AI 추론을 실행하기 위한 커스텀 펌웨어 빌드 저장소입니다.

---

## 1. 빌드 환경 및 포함 모듈

- **대상 보드**: ESP32-S3-N16R8 (`BOARD=ESP32_GENERIC_S3`, `BOARD_VARIANT=SPIRAM_OCT`)
- **ESP-IDF**: `v5.2.2` (`espressif/idf:v5.2.2` Docker 컨테이너)
- **MicroPython**: `v1.24.1`
- **포함 C 모듈**:
  - `microlite` (TensorFlow Lite Micro + `esp-nn` ESP32-S3 최적화 커널)
  - `ulab` (NumPy 스타일 수치 연산)
  - `camera` (OV2640 / OV3660 카메라 드라이버)

---

## 2. 펌웨어 빌드 방법 (GitHub Actions)

로컬 PC에 ESP-IDF를 직접 설치할 필요 없이 GitHub Actions에서 자동으로 `.bin` 펌웨어를 빌드하고 Release에 배포할 수 있습니다.

### 방법 A: 태그 푸시로 자동 빌드 & 릴리스
```bash
git tag v0.1.0
git push origin v0.1.0
```
`v*` 형식의 태그를 푸시하면 `.github/workflows/build.yml`이 자동 실행되어 `esp32s3-n16r8-tflm-micropython.bin` 파일이 GitHub Releases에 업로드됩니다.

### 방법 B: GitHub 웹에서 수동 실행
1. 저장소 상단 **Actions** 탭 → **Build ESP32-S3 TFLite-Micro MicroPython** 선택
2. **Run workflow** 클릭
3. 릴리스까지 함께 만들려면 `release_tag`에 태그 이름(예: `v0.1.0`)을 입력하고 실행 (비워두면 Artifacts에만 업로드)

> **빌드 워크플로우에 적용된 호환성 패치 (참고)**
> - `espressif/tinyusb`를 `~0.18.0`으로 고정 (`0.21.0`의 `CFG_TUD_CDC_EP_BUFSIZE` 제거 대응)
> - `microlite` CMake에 `-Wno-error=stringop-overflow` 추가 (GCC 13 `-O3` 경고 대응)
> - `microlite` 소스의 `STATIC` → `static` 치환 및 `MP_DEFINE_CONST_OBJ_TYPE` 변환 (MicroPython v1.24+ API 대응)
> - `esp_nn` 커널(`conv.cc`, `depthwise_conv.cc`)의 `data_dims_t` 지정 초기화자 보정 (C++20/2b 대응)

---

## 3. 펌웨어 플래싱 방법

### Mu Editor (ESP Online Flasher)
1. GitHub Release가 발행되면 Mu Editor의 **ESP Online Flasher**에 아래 저장소 URL을 입력합니다:
   ```
   https://github.com/roboticsware/esp32s3-tflm-micropython
   ```
2. `esp32s3-n16r8-tflm-micropython.bin`을 선택해 보드에 플래싱합니다.

### esptool (터미널)
Releases에서 `esp32s3-n16r8-tflm-micropython.bin`을 내려받은 뒤 아래 명령으로 플래싱합니다 (`PORT`는 본인 환경에 맞게 변경):
```bash
esptool.py --chip esp32s3 --port /dev/cu.usbmodem* erase_flash
esptool.py --chip esp32s3 --port /dev/cu.usbmodem* --baud 460800 write_flash -z 0x0 esp32s3-n16r8-tflm-micropython.bin
```

---

## 4. 플래싱 후 단계별 테스트

### 1단계: 기본 TFLite Micro 추론 테스트 (`hello-world` 사인파 모델)

1. 테스트 모델 다운로드:
   - [model.tflite (약 2.4KB)](https://github.com/mocleiri/tensorflow-micropython-examples/raw/main/examples/hello-world/model.tflite)
2. 보드의 **루트 디렉토리(`/`)**에 `model.tflite`로 업로드합니다.
3. REPL에서 아래 코드를 실행해 `pred` 값이 `sin(x)`와 비슷하게 출력되면 성공입니다.

```python
import math
import microlite

with open("model.tflite", "rb") as f:
    model_data = bytearray(f.read())

current_x = 0.0

def input_callback(interp):
    in_tensor = interp.getInputTensor(0)
    x_q = in_tensor.quantizeFloatToInt8(current_x)
    in_tensor.setValue(0, x_q)

def output_callback(interp):
    out_tensor = interp.getOutputTensor(0)
    y_q = out_tensor.getValue(0)
    y = out_tensor.quantizeInt8ToFloat(y_q)
    print(f"x={current_x:.2f}, pred={y:.3f}, sin(x)={math.sin(current_x):.3f}")

interp = microlite.interpreter(model_data, 2048, input_callback, output_callback)

for i in range(9):
    current_x = i * (2.0 * math.pi / 8.0)
    interp.invoke()
```

---

### 2단계: 카메라 동작 확인 (흑백 ASCII 미리보기 & 컬러 `RGB565`)

> **주의 (필수!)**: ESP32-S3 N16R8 보드에서는 `camera.init()` 호출 시 반드시 **`pwdn=-1, reset=-1`**을 명시해야 합니다. 생략하면 구형 ESP32-CAM의 기본 핀(`GPIO 32` 등)을 건드려 Octal PSRAM/Flash 버스와 충돌하면서 워치독 리셋(`TG1WDT_SYS_RST`)이 발생합니다.

#### ESP32-S3 WROOM CAM (OV2640 / OV3660) 표준 핀맵
| 신호 | GPIO | 신호 | GPIO |
| --- | --- | --- | --- |
| `SIOC` | 5 | `D0 (Y2)` | 11 |
| `SIOD` | 4 | `D1 (Y3)` | 9 |
| `XCLK` | 15 | `D2 (Y4)` | 8 |
| `VSYNC` | 6 | `D3 (Y5)` | 10 |
| `HREF` | 7 | `D4 (Y6)` | 12 |
| `PCLK` | 13 | `D5 (Y7)` | 18 |
| `PWDN` | -1 | `D6 (Y8)` | 17 |
| `RESET` | -1 | `D7 (Y9)` | 16 |

#### 흑백(`GRAYSCALE`) 밝기 통계 + REPL ASCII 아트 확인
```python
import time
import camera

try:
    camera.deinit()
except Exception:
    pass

ok = camera.init(
    0,
    format=camera.GRAYSCALE,
    framesize=camera.FRAME_96X96,
    xclk_freq=camera.XCLK_20MHz,
    sioc=5, siod=4, xclk=15, vsync=6, href=7, pclk=13,
    d0=11, d1=9, d2=8, d3=10, d4=12, d5=18, d6=17, d7=16,
    pwdn=-1, reset=-1,
)
print("camera.init:", ok)

chars = " .:-=+*#%@"

for n in range(5):
    buf = camera.capture()
    if not buf:
        print(f"[{n}] capture failed:", buf)
    else:
        avg = sum(buf) // len(buf)
        print(f"[{n}] bytes={len(buf)} min={min(buf)} max={max(buf)} avg={avg}")
        for y in range(0, 96, 6):
            line = ""
            for x in range(0, 96, 3):
                line += chars[buf[y * 96 + x] * len(chars) // 256]
            print(line)
    time.sleep(1)
```

#### 컬러(`RGB565`) 캡처 확인
`format=camera.RGB565`, `framesize=camera.FRAME_96X96`으로 초기화하면 `96 × 96 × 2 = 18,432`바이트의 컬러 픽셀 데이터를 정상적으로 받을 수 있습니다.

---

### 3단계: 카메라 + TFLite Micro 사람 감지 테스트 (`person_detect_model.tflite`)

1. 사람 감지 모델 다운로드 (`96x96` 흑백 입력, 약 294KB):
   - [person_detect_model.tflite](https://github.com/mocleiri/tensorflow-micropython-examples/raw/main/examples/person_detection/person_detect_model.tflite)
2. 보드 루트(`/`)에 `person_detect_model.tflite`로 업로드합니다.
3. 아래 코드를 실행하고 카메라에 얼굴/사람을 비출 때와 빈 벽을 비출 때 `person` 점수 변화를 확인합니다.

```python
import time
import camera
import microlite

try:
    camera.deinit()
except Exception:
    pass

camera.init(
    0,
    format=camera.GRAYSCALE,
    framesize=camera.FRAME_96X96,
    xclk_freq=camera.XCLK_20MHz,
    sioc=5, siod=4, xclk=15, vsync=6, href=7, pclk=13,
    d0=11, d1=9, d2=8, d3=10, d4=12, d5=18, d6=17, d7=16,
    pwdn=-1, reset=-1,
)

with open("person_detect_model.tflite", "rb") as f:
    model_data = bytearray(f.read())

img_buf = b""

def input_callback(interp):
    in_tensor = interp.getInputTensor(0)
    for i in range(96 * 96):
        in_tensor.setValue(i, img_buf[i] - 128)

def output_callback(interp):
    out_tensor = interp.getOutputTensor(0)
    not_person = out_tensor.getValue(0)
    person = out_tensor.getValue(1)
    print(f"not_person={not_person:4d} | person={person:4d} -> {'PERSON!' if person > not_person else 'no'}")

interp = microlite.interpreter(model_data, 136 * 1024, input_callback, output_callback)

for _ in range(20):
    img_buf = camera.capture()
    if img_buf:
        interp.invoke()
    time.sleep(0.5)
```

---

## 5. 자주 겪는 문제 해결 (Troubleshooting)

- **`rst:0x8 (TG1WDT_SYS_RST)` 재부팅 발생**
  - `camera.init(...)`에 `pwdn=-1, reset=-1`이 빠져 Octal PSRAM 핀과 충돌한 경우입니다. 반드시 두 옵션을 추가하세요.
- **`OSError: Camera Init Failed`**
  - 이전 실행에서 카메라가 해제되지 않았을 수 있습니다. 보드의 `RST(EN)` 버튼을 누르거나 `camera.deinit()` 후 다시 초기화하세요.
- **`JPEG` 모드에서 `cam_hal: FB-OVF` 발생**
  - 내장 `modcamera.c`의 `fb_count=1` 제한으로 인해 고화질 JPEG에서 버퍼 오버플로가 발생할 수 있습니다. TFLite Micro 비전 추론에는 압축되지 않은 **`GRAYSCALE`**(흑백) 또는 **`RGB565`**(컬러) 포맷을 그대로 사용하는 것을 권장합니다.
