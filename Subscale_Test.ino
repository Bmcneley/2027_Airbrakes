#include <Arduino.h>
#include <Wire.h>
#include <cstdint>
#include <atomic>
#include <array>
#include <esp_attr.h>
#include <freertos/FreeRTOS.h>
#include <freertos/task.h>
#include <cmath>
#include <ESP32Servo.h>
#include <Preferences.h>
#include <LittleFS.h>

Servo myServo;
const int servoPin = 5; // Any PWM-capable GPIO on ESP32-S3

// ESP32-S3 Feather interrupt pins (verify against your Feather variant's free GPIOs)
constexpr int BNO_INT_PIN_OUT = 9;
constexpr int BMP_INT_PIN_OUT = 6;

// Daisy-chained I2C slave addresses (confirm no address conflict)
constexpr uint8_t BNO_ADDR = 0x28; // 0x28 default, 0x29 if ADR/COM3 HIGH
constexpr uint8_t BMP_ADDR = 0x47; // 0x47 default, 0x46 if SDO tied to GND

// --- State-check filtering ---
// The flight state machine reads a filtered accel norm and relative altitude
// instead of single raw samples. MOVING_AVERAGE needs no tuning; switch to
// LOW_PASS once alphas have been determined.
enum class FilterMode : uint8_t { MOVING_AVERAGE, LOW_PASS };
constexpr FilterMode FILTER_MODE = FilterMode::MOVING_AVERAGE;

constexpr size_t ACC_AVG_WINDOW = 16; // BNO055 @ 100 Hz -> ~0.075 s lag
constexpr size_t ALT_AVG_WINDOW = 8;  // BMP581 @ 50 Hz  -> ~0.07 s lag

// LOW_PASS alphas. Defaults are the moving-average equivalents, 2 / (N + 1).
constexpr float ACC_LPF_ALPHA = 2.0f / (ACC_AVG_WINDOW + 1);
constexpr float ALT_LPF_ALPHA = 2.0f / (ALT_AVG_WINDOW + 1);

// --- Flight timing ---
// Sensor checks drive the state machine. Each FAILSAFE forces its transition if the
// sensors have not triggered it by that many seconds after takeoff detection.
constexpr float ARM_LOCKOUT_S      = 6.0f;  // No TAKEOFF in the first 6 s after boot
constexpr float BURNOUT_FAILSAFE_S = 2.3f;  // OpenRocket burnout: 2.158 s after ignition
constexpr float DESCENT_FAILSAFE_S = 15.0f; // OpenRocket apogee: 13.6 s (retract after apogee)
constexpr float LANDED_FAILSAFE_S  = 80.0f; // OpenRocket ground hit: 69.6 s

// Barometric vertical velocity: change in filtered altitude across the window.
// Used for the landing check (integrated accel drifts too far over a full flight).
constexpr size_t BARO_VEL_WINDOW      = 50;   // 1 s of BMP581 samples @ 50 Hz
constexpr float  LANDED_MAX_SPEED_MPS = 1.0f; // |baro velocity| below this counts as landed (main: ~6.5 m/s)

// Takeoff fallback when the BNO055 is missing (BMP581 only)
constexpr float BARO_TAKEOFF_ALT_M   = 20.0f; // Filtered altitude that counts as takeoff
constexpr float BARO_TAKEOFF_DELAY_S = 0.72f; // OpenRocket: time to climb 20 m; take_off_time is back-dated by this

// Unit conversions
constexpr float GRAVITY_MPS2     = 9.80665f;
constexpr float GYRO_TO_RADIANPS = 0.0174532925f;
constexpr float BNO_ACC_SCALE    = 0.01f;           // 1 m/s^2 = 100 LSB
constexpr float BNO_GYRO_SCALE   = 1.0f / 16.0f;    // 1 dps = 16 LSB
constexpr float BNO_QUAT_SCALE   = 1.0f / 16384.0f; // 1.0 = 2^14 LSB
constexpr float BMP_TEMP_SCALE   = 1.0f / 65536.0f; // 24-bit signed / 2^16 deg C
constexpr float BMP_PRESS_SCALE  = 1.0f / 64.0f;    // 24-bit unsigned / 64 Pa

// BNO055 registers (Page 0)
constexpr uint8_t BNO_REG_CHIP_ID      = 0x00; // Expected 0xA0
constexpr uint8_t BNO_REG_ACC_DATA_X_L = 0x08; // 6 bytes: X, Y, Z LSB/MSB
constexpr uint8_t BNO_REG_GYR_DATA_X_L = 0x14; // 6 bytes: X, Y, Z LSB/MSB
constexpr uint8_t BNO_REG_QUA_DATA_W_L = 0x20; // 8 bytes: W, X, Y, Z LSB/MSB
constexpr uint8_t BNO_REG_CALIB_STAT   = 0x35; // [7:6] SYS, [5:4] GYR, [3:2] ACC, [1:0] MAG
constexpr uint8_t BNO_REG_SYS_TRIGGER  = 0x3F; // Bit 5 = RST_SYS
constexpr uint8_t BNO_REG_PWR_MODE     = 0x3E; // 0x00 = Normal
constexpr uint8_t BNO_REG_OPR_MODE     = 0x3D; // 0x00 = Config, 0x0C = NDOF

constexpr uint8_t BNO_OPR_CONFIG = 0x00;
constexpr uint8_t BNO_OPR_NDOF   = 0x0C;

// BMP581 registers
constexpr uint8_t BMP_REG_CHIP_ID       = 0x01; // Expected 0x50
constexpr uint8_t BMP_REG_TEMP_DATA_XL  = 0x1D; // 3 bytes: XLSB, LSB, MSB
constexpr uint8_t BMP_REG_PRESS_DATA_XL = 0x20; // 3 bytes: XLSB, LSB, MSB
constexpr uint8_t BMP_REG_OSR_CONFIG    = 0x36; // Oversampling config
constexpr uint8_t BMP_REG_ODR_CONFIG    = 0x37; // ODR + power mode
constexpr uint8_t BMP_REG_CMD           = 0x7E; // 0xB6 = soft reset

// --- Enums & Structs ---

enum class FLIGHT_ENVELOPE : uint8_t {
  IDLE    = 0,
  TAKEOFF = 1,
  BURNOUT = 2,
  DESCENT = 3,
  LANDED = 4
};

struct GeneralVector {
  float x = 0.0f;
  float y = 0.0f;
  float z = 0.0f;
};

struct Quaternion : GeneralVector {
  float w = 1.0f;
};

struct RAW_BNO_DATA {
  int16_t ax_raw = 0, ay_raw = 0, az_raw = 0;
  int16_t gx_raw = 0, gy_raw = 0, gz_raw = 0;
  int16_t qw_raw = 16384, qx_raw = 0, qy_raw = 0, qz_raw = 0;
  uint8_t calib_stat = 0;
  uint32_t time_micros = 0;
};

struct PROC_BNO_DATA {
  float ax_mps2 = 0.0f, ay_mps2 = 0.0f, az_mps2 = 0.0f;
  float ax_g = 0.0f, ay_g = 0.0f, az_g = 0.0f;
  float gx_radps = 0.0f, gy_radps = 0.0f, gz_radps = 0.0f;
  Quaternion quat{0.0f, 0.0f, 0.0f, 1.0f};
  uint8_t calib_stat = 0;
};

struct RAW_BMP_DATA {
  int32_t temp_raw = 0;
  uint32_t press_raw = 0;
  uint32_t time_micros = 0;
};

struct PROC_BMP_DATA {
  float temp_C = 0.0f;
  float pressure_Pa = 0.0f;
  float altitude_m = 0.0f;
};

struct LowPassFilter3D {
  Quaternion quat{0.0f, 0.0f, 0.0f, 1.0f};
  float alpha = 1.0f;
  float x = 0.0f, y = 0.0f, z = 0.0f;
  bool initialized = false;

  void reset() { initialized = false; }

  void update(float in_x, float in_y, float in_z) {
    if (!initialized) {
      x = in_x;
      y = in_y;
      z = in_z;
      initialized = true;
      return;
    }
    x += alpha * (in_x - x);
    y += alpha * (in_y - y);
    z += alpha * (in_z - z);
  }
};

struct PadCalibration {
  GeneralVector lin_acc_bias_mps2{0.0f, 0.0f, 0.0f};
  GeneralVector gyro_bias_radps{0.0f, 0.0f, 0.0f};
  bool valid = false;
};

static PadCalibration PAD_CAL{};

// Sliding-window mean of the last N samples: fixed ring buffer + running sum (O(1), no heap)
template <size_t N>
class MovingAverage {
  static_assert(N > 0, "Window must be non-empty");
public:
  float update(float v) {
    if (count_ == N) {
      sum_ -= buf_[idx_];
    } else {
      ++count_;
    }
    buf_[idx_] = v;
    sum_ += v;
    idx_ = (idx_ + 1) % N;
    return value();
  }
  float value() const { return count_ ? static_cast<float>(sum_ / static_cast<double>(count_)) : 0.0f; }
  bool full() const { return count_ == N; }

private:
  std::array<float, N> buf_{};
  double sum_ = 0.0; // double so add/subtract round-off does not build up over a long flight
  size_t idx_ = 0;
  size_t count_ = 0;
};

// Single-pole exponential low-pass
struct LowPass1D {
  float alpha = 1.0f;
  float y = 0.0f;
  bool initialized = false;

  float update(float v) {
    if (!initialized) {
      y = v;
      initialized = true;
    } else {
      y += alpha * (v - y);
    }
    return y;
  }
  float value() const { return y; }
};

// Filter used for state checks; FILTER_MODE picks the implementation
template <size_t N>
class CheckFilter {
public:
  explicit CheckFilter(float lpf_alpha) { lpf_.alpha = lpf_alpha; }
  float update(float v) {
    return (FILTER_MODE == FilterMode::MOVING_AVERAGE) ? avg_.update(v) : lpf_.update(v);
  }
  float value() const {
    return (FILTER_MODE == FilterMode::MOVING_AVERAGE) ? avg_.value() : lpf_.value();
  }

private:
  MovingAverage<N> avg_{};
  LowPass1D lpf_{};
};

// Accel is filtered per body axis and the norm taken afterwards: noise on each
// axis averages toward zero, whereas averaging an already-computed norm keeps
// the noise as a positive bias (|noise| > 0).
struct AccelCheckFilter {
  CheckFilter<ACC_AVG_WINDOW> x{ACC_LPF_ALPHA};
  CheckFilter<ACC_AVG_WINDOW> y{ACC_LPF_ALPHA};
  CheckFilter<ACC_AVG_WINDOW> z{ACC_LPF_ALPHA};

  void update(float ax, float ay, float az) {
    x.update(ax);
    y.update(ay);
    z.update(az);
  }
  float norm() const {
    const float fx = x.value(), fy = y.value(), fz = z.value();
    return std::sqrt(fx * fx + fy * fy + fz * fz);
  }
};

static AccelCheckFilter ACC_FILTER{};
static CheckFilter<ALT_AVG_WINDOW> REL_ALT_FILTER{ALT_LPF_ALPHA};

// Vertical velocity from the change in altitude between the oldest and newest
// samples of a sliding window (timestamps used, so uneven sample spacing is fine)
template <size_t N>
class BaroVelocity {
  static_assert(N >= 2, "Window needs at least two samples");
public:
  void update(float alt_m, uint32_t time_us) {
    alt_[idx_] = alt_m;
    t_us_[idx_] = time_us;
    idx_ = (idx_ + 1) % N;
    if (count_ < N) ++count_;
  }
  float value() const {
    if (count_ < 2) return 0.0f;
    const size_t newest = (idx_ + N - 1) % N;
    const size_t oldest = (count_ < N) ? 0 : idx_;
    const float dt = static_cast<float>(t_us_[newest] - t_us_[oldest]) * 1e-6f;
    return (dt > 0.0f) ? (alt_[newest] - alt_[oldest]) / dt : 0.0f;
  }
  bool valid() const { return count_ == N; } // Full window (fills on the pad)

private:
  std::array<float, N> alt_{};
  std::array<uint32_t, N> t_us_{};
  size_t idx_ = 0;
  size_t count_ = 0;
};

static BaroVelocity<BARO_VEL_WINDOW> BARO_VEL{};

struct LOG_RECORD {
  uint32_t time_us = 0;
  uint8_t  state = 0;
  uint8_t  calib = 0;
  float    qw = 1.0f, qx = 0.0f, qy = 0.0f, qz = 0.0f;
  float    ax_g = 0.0f, ay_g = 0.0f, az_g = 0.0f;
  float    acc_norm_g = 0.0f;
  float    gx_radps = 0.0f, gy_radps = 0.0f, gz_radps = 0.0f;
  float    pressure_Pa = 0.0f;
  float    temp_C = 0.0f;
  float    rel_alt_m = 0.0f;
  float    vx = 0.0f, vy = 0.0f, vz = 0.0f;
  uint16_t servo_us = 0;
  float    acc_norm_filt_g = 0.0f;
  float    rel_alt_filt_m = 0.0f;
  float    baro_vz_mps = 0.0f;
};

template <typename T, size_t Capacity>
class Ring_Buffer {
  static_assert(Capacity > 0 && (Capacity & (Capacity - 1)) == 0, "Capacity must be a power of 2");
public:
  bool push(const T& item) {
    const size_t current_head = head_.load(std::memory_order_relaxed);
    const size_t next_head = (current_head + 1) & (Capacity - 1);
    if (next_head == tail_.load(std::memory_order_acquire)) {
      return false;
    }
    buffer_[current_head] = item;
    head_.store(next_head, std::memory_order_release);
    return true;
  }

  bool pop(T& item) {
    const size_t current_tail = tail_.load(std::memory_order_relaxed);
    if (current_tail == head_.load(std::memory_order_acquire)) {
      return false;
    }
    item = buffer_[current_tail];
    tail_.store((current_tail + 1) & (Capacity - 1), std::memory_order_release);
    return true;
  }

private:
  std::array<T, Capacity> buffer_{};
  std::atomic<size_t> head_{0};
  std::atomic<size_t> tail_{0};
};

// --- Math & Conversion Helpers ---

constexpr float getAlpha(float cutoff_hz, float dt_sec) {
  const float rc = 1.0f / (6.2831853f * cutoff_hz);
  return dt_sec / (rc + dt_sec);
}

inline float getNorm(const Quaternion& item) {
  return std::sqrt(item.x * item.x + item.y * item.y + item.z * item.z + item.w * item.w);
}

inline constexpr Quaternion GetConjugateQuaternion(const Quaternion& q) {
  return Quaternion{{-q.x, -q.y, -q.z}, q.w};
}

inline constexpr Quaternion multiplyQuat(const Quaternion& a, const Quaternion& b) {
  Quaternion out{};
  out.w = a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z;
  out.x = a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y;
  out.y = a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x;
  out.z = a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w;
  return out;
}

inline GeneralVector rotateWorldToBody(const Quaternion& q, float wx, float wy, float wz) {
  Quaternion v_w{wx, wy, wz, 0.0f};
  Quaternion q_conj = GetConjugateQuaternion(q);
  Quaternion tmp    = multiplyQuat(q_conj, v_w);
  Quaternion v_b    = multiplyQuat(tmp, q);
  return GeneralVector{v_b.x, v_b.y, v_b.z};
}

inline GeneralVector rotateBodyToWorld(const Quaternion& q, float bx, float by, float bz) {
  Quaternion v_b{bx, by, bz, 0.0f};
  Quaternion q_conj = GetConjugateQuaternion(q);
  Quaternion tmp    = multiplyQuat(q, v_b);
  Quaternion v_w    = multiplyQuat(tmp, q_conj);
  return GeneralVector{v_w.x, v_w.y, v_w.z};
}

inline float pressureToAltitudeM(float pressure_Pa, float sea_level_Pa = 101325.0f) {
  if (pressure_Pa <= 0.0f || sea_level_Pa <= 0.0f) return 0.0f;
  return 44330.0f * (1.0f - std::pow(pressure_Pa / sea_level_Pa, 0.19029496f));
}

void enableFeatherI2CPower() {
#if defined(PIN_I2C_POWER)
  pinMode(PIN_I2C_POWER, OUTPUT);
  digitalWrite(PIN_I2C_POWER, HIGH);
  vTaskDelay(pdMS_TO_TICKS(10));
#elif defined(TFT_I2C_POWER)
  pinMode(TFT_I2C_POWER, OUTPUT);
  digitalWrite(TFT_I2C_POWER, HIGH);
  vTaskDelay(pdMS_TO_TICKS(10));
#endif
}

// --- Globals & ISRs ---

static Ring_Buffer<RAW_BNO_DATA, 512> BNO_Buffer;
static Ring_Buffer<RAW_BMP_DATA, 512> BMP_Buffer;
static Ring_Buffer<LOG_RECORD, 512> LOG_Buffer;
static volatile bool logging_active = true;

static portMUX_TYPE isr_mux = portMUX_INITIALIZER_UNLOCKED;
volatile bool bno_drdy_flag = false;
volatile bool bmp_drdy_flag = false;
volatile uint32_t bno_drdy_us = 0;
volatile uint32_t bmp_drdy_us = 0;

static FLIGHT_ENVELOPE ROCKET_STATE = FLIGHT_ENVELOPE::IDLE;
static float ground_altitude_m = 0.0f;
static bool ground_alt_set = false;

// Sensor presence, set in setup(). With one sensor missing, flight continues:
// sensor checks that need it are disabled and the failsafe timers take over.
static bool bno_ok = false;
static bool bmp_ok = false;

void printSensorStatus() {
  Serial.printf("Sensors: BNO055 %s | BMP581 %s%s\n", bno_ok ? "OK" : "MISSING", bmp_ok ? "OK" : "MISSING",
                (bno_ok && bmp_ok) ? "" : " -> sensor checks disabled, using failsafe timers");
}

void IRAM_ATTR BNO_DataReady_ISR() {
  const uint32_t ts = micros();
  portENTER_CRITICAL_ISR(&isr_mux);
  bno_drdy_us = ts;
  bno_drdy_flag = true;
  portEXIT_CRITICAL_ISR(&isr_mux);
}

void IRAM_ATTR BMP_DataReady_ISR() {
  const uint32_t ts = micros();
  portENTER_CRITICAL_ISR(&isr_mux);
  bmp_drdy_us = ts;
  bmp_drdy_flag = true;
  portEXIT_CRITICAL_ISR(&isr_mux);
}

// --- Daisy-Chained I2C Helpers ---

bool runPadCalibration(PadCalibration& out_cal, uint16_t num_samples = 150, uint16_t sample_delay_ms = 10) {
  if (num_samples == 0) return false;

  double sum_ax_lin = 0.0, sum_ay_lin = 0.0, sum_az_lin = 0.0;
  double sum_gx = 0.0, sum_gy = 0.0, sum_gz = 0.0;

  uint16_t collected = 0;
  uint16_t attempts = 0;
  const uint16_t max_attempts = static_cast<uint16_t>(num_samples * 3);

  while (collected < num_samples && attempts < max_attempts) {
    ++attempts;

    uint8_t accBuf[6]{}, gyrBuf[6]{}, quaBuf[8]{};
    uint8_t calStat = 0;

    if (burstReadRegisters(BNO_ADDR, BNO_REG_ACC_DATA_X_L, accBuf, sizeof(accBuf)) &&
        burstReadRegisters(BNO_ADDR, BNO_REG_GYR_DATA_X_L, gyrBuf, sizeof(gyrBuf)) &&
        burstReadRegisters(BNO_ADDR, BNO_REG_QUA_DATA_W_L, quaBuf, sizeof(quaBuf))) {
      readRegister(BNO_ADDR, BNO_REG_CALIB_STAT, calStat);

      RAW_BNO_DATA raw{};
      raw.ax_raw = le16ToInt16(accBuf[0], accBuf[1]);
      raw.ay_raw = le16ToInt16(accBuf[2], accBuf[3]);
      raw.az_raw = le16ToInt16(accBuf[4], accBuf[5]);
      raw.gx_raw = le16ToInt16(gyrBuf[0], gyrBuf[1]);
      raw.gy_raw = le16ToInt16(gyrBuf[2], gyrBuf[3]);
      raw.gz_raw = le16ToInt16(gyrBuf[4], gyrBuf[5]);
      raw.qw_raw = le16ToInt16(quaBuf[0], quaBuf[1]);
      raw.qx_raw = le16ToInt16(quaBuf[2], quaBuf[3]);
      raw.qy_raw = le16ToInt16(quaBuf[4], quaBuf[5]);
      raw.qz_raw = le16ToInt16(quaBuf[6], quaBuf[7]);
      raw.calib_stat = calStat;
      raw.time_micros = micros();

      PROC_BNO_DATA proc{};
      processBNO(raw, proc);

      const GeneralVector g_body_mps2 = rotateWorldToBody(proc.quat, 0.0f, 0.0f, GRAVITY_MPS2);

      sum_ax_lin += static_cast<double>(proc.ax_mps2 - g_body_mps2.x);
      sum_ay_lin += static_cast<double>(proc.ay_mps2 - g_body_mps2.y);
      sum_az_lin += static_cast<double>(proc.az_mps2 - g_body_mps2.z);

      sum_gx += static_cast<double>(proc.gx_radps);
      sum_gy += static_cast<double>(proc.gy_radps);
      sum_gz += static_cast<double>(proc.gz_radps);

      ++collected;
    }
    vTaskDelay(pdMS_TO_TICKS(sample_delay_ms));
  }

  if (collected < (num_samples / 2)) {
    out_cal.valid = false;
    return false;
  }

  const double inv_n = 1.0 / static_cast<double>(collected);
  out_cal.lin_acc_bias_mps2.x = static_cast<float>(sum_ax_lin * inv_n);
  out_cal.lin_acc_bias_mps2.y = static_cast<float>(sum_ay_lin * inv_n);
  out_cal.lin_acc_bias_mps2.z = static_cast<float>(sum_az_lin * inv_n);
  out_cal.gyro_bias_radps.x   = static_cast<float>(sum_gx * inv_n);
  out_cal.gyro_bias_radps.y   = static_cast<float>(sum_gy * inv_n);
  out_cal.gyro_bias_radps.z   = static_cast<float>(sum_gz * inv_n);
  out_cal.valid = true;
  return true;
}

bool writeRegister(uint8_t sensorAddress, uint8_t reg, uint8_t value) {
  Wire.beginTransmission(sensorAddress);
  Wire.write(reg);
  Wire.write(value);
  return (Wire.endTransmission(true) == 0);
}

bool readRegister(uint8_t sensorAddress, uint8_t reg, uint8_t& out) {
  Wire.beginTransmission(sensorAddress);
  if (Wire.write(reg) != 1U || Wire.endTransmission(false) != 0) {
    return false;
  }
  if (Wire.requestFrom(sensorAddress, static_cast<uint8_t>(1U), static_cast<uint8_t>(true)) != 1U) {
    return false;
  }
  if (Wire.available() < 1) return false;
  out = static_cast<uint8_t>(Wire.read());
  return true;
}

bool writeAndVerifyRegister(uint8_t sensorAddress, uint8_t reg, uint8_t expected_value) {
  if (!writeRegister(sensorAddress, reg, expected_value)) {
    return false;
  }
  vTaskDelay(pdMS_TO_TICKS(10));
  uint8_t actual = 0;
  return readRegister(sensorAddress, reg, actual) && (actual == expected_value);
}

bool burstReadRegisters(uint8_t sensorAddress, uint8_t startReg, uint8_t* dest, uint8_t length) {
  if (dest == nullptr || length == 0) return false;
  Wire.beginTransmission(sensorAddress);
  if (Wire.write(startReg) != 1U || Wire.endTransmission(false) != 0) {
    return false;
  }
  if (Wire.requestFrom(sensorAddress, length, static_cast<uint8_t>(true)) != length) {
    return false;
  }
  for (uint8_t i = 0; i < length; ++i) {
    dest[i] = static_cast<uint8_t>(Wire.read());
  }
  return true;
}

inline int16_t le16ToInt16(uint8_t lsb, uint8_t msb) {
  return static_cast<int16_t>((static_cast<uint16_t>(msb) << 8U) | static_cast<uint16_t>(lsb));
}

void processBNO(const RAW_BNO_DATA& raw, PROC_BNO_DATA& out) {
  out.ax_mps2 = static_cast<float>(raw.ax_raw) * BNO_ACC_SCALE;
  out.ay_mps2 = static_cast<float>(raw.ay_raw) * BNO_ACC_SCALE;
  out.az_mps2 = static_cast<float>(raw.az_raw) * BNO_ACC_SCALE;

  out.ax_g = out.ax_mps2 / GRAVITY_MPS2;
  out.ay_g = out.ay_mps2 / GRAVITY_MPS2;
  out.az_g = out.az_mps2 / GRAVITY_MPS2;

  out.gx_radps = (static_cast<float>(raw.gx_raw) * BNO_GYRO_SCALE) * GYRO_TO_RADIANPS;
  out.gy_radps = (static_cast<float>(raw.gy_raw) * BNO_GYRO_SCALE) * GYRO_TO_RADIANPS;
  out.gz_radps = (static_cast<float>(raw.gz_raw) * BNO_GYRO_SCALE) * GYRO_TO_RADIANPS;

  out.quat.w = static_cast<float>(raw.qw_raw) * BNO_QUAT_SCALE;
  out.quat.x = static_cast<float>(raw.qx_raw) * BNO_QUAT_SCALE;
  out.quat.y = static_cast<float>(raw.qy_raw) * BNO_QUAT_SCALE;
  out.quat.z = static_cast<float>(raw.qz_raw) * BNO_QUAT_SCALE;

  const float n = getNorm(out.quat);
  if (n > 1e-6f) {
    out.quat.w /= n;
    out.quat.x /= n;
    out.quat.y /= n;
    out.quat.z /= n;
  }
  out.calib_stat = raw.calib_stat;
} 

void processBMP(const RAW_BMP_DATA& raw, PROC_BMP_DATA& out) {
  out.temp_C = static_cast<float>(raw.temp_raw) * BMP_TEMP_SCALE;
  out.pressure_Pa = static_cast<float>(raw.press_raw) * BMP_PRESS_SCALE;
  out.altitude_m = pressureToAltitudeM(out.pressure_Pa);
}

static void loggerTask(void* pvParameters) {
  (void)pvParameters;
  File logFile;
  bool header_written = false;
  uint16_t rows_since_flush = 0;

  // Pick a non-colliding log filename on boot
  char path[32];
  uint16_t idx = 0;
  do {
    snprintf(path, sizeof(path), "/flight_%03u.csv", idx++);
  } while (LittleFS.exists(path) && idx < 999);

  logFile = LittleFS.open(path, FILE_WRITE);
  if (logFile) {
    logFile.println("time_us,state,calib,qw,qx,qy,qz,ax_g,ay_g,az_g,acc_norm_g,gx_radps,gy_radps,gz_radps,pressure_Pa,temp_C,rel_alt_m,vx,vy,vz,servo_us,acc_norm_filt_g,rel_alt_filt_m,baro_vz_mps");
    logFile.flush();
    header_written = true;
  }

  LOG_RECORD rec{};
  char line[280];

  for (;;) {
    bool wrote_any = false;
    while (LOG_Buffer.pop(rec)) {
      if (logFile && header_written && logging_active) {
        int len = snprintf(
            line, sizeof(line),
            "%lu,%u,%u,%.4f,%.4f,%.4f,%.4f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.2f,%.2f,%.2f,%.3f,%.3f,%.3f,%u,%.3f,%.2f,%.3f\n",
            static_cast<unsigned long>(rec.time_us),
            static_cast<unsigned>(rec.state),
            static_cast<unsigned>(rec.calib),
            rec.qw, rec.qx, rec.qy, rec.qz,
            rec.ax_g, rec.ay_g, rec.az_g, rec.acc_norm_g,
            rec.gx_radps, rec.gy_radps, rec.gz_radps,
            rec.pressure_Pa, rec.temp_C, rec.rel_alt_m,
            rec.vx, rec.vy, rec.vz,
            static_cast<unsigned>(rec.servo_us),
            rec.acc_norm_filt_g, rec.rel_alt_filt_m, rec.baro_vz_mps);
        if (len > 0) {
          logFile.write(reinterpret_cast<const uint8_t*>(line), static_cast<size_t>(len));
          wrote_any = true;
          ++rows_since_flush;
        }
      }
    }

    // Flush every 25 samples (~250 ms at 100 Hz) to balance safety vs. flash wear
    if (wrote_any && rows_since_flush >= 25 && logFile) {
      logFile.flush();
      rows_since_flush = 0;
    }

    vTaskDelay(pdMS_TO_TICKS(20));
  }
}

String getLatestLogPath() {
  String latest = "";
  File root = LittleFS.open("/");
  if (!root || !root.isDirectory()) return latest;

  File file = root.openNextFile();
  while (file) {
    String name = String(file.name());
    if (!name.startsWith("/")) name = "/" + name;
    if (name.startsWith("/flight_") && name.endsWith(".csv")) {
      if (latest == "" || name > latest) {
        latest = name;
      }
    }
    file = root.openNextFile();
  }
  return latest;
}

void listLogFiles() {
  Serial.println("--- LittleFS Log Files ---");
  File root = LittleFS.open("/");
  if (!root || !root.isDirectory()) {
    Serial.println("Failed to open root directory");
    return;
  }
  File file = root.openNextFile();
  while (file) {
    Serial.printf("  %s (%u bytes)\n", file.name(), static_cast<unsigned>(file.size()));
    file = root.openNextFile();
  }
  Serial.printf("Total bytes: %u | Used bytes: %u\n",
  static_cast<unsigned>(LittleFS.totalBytes()),
  static_cast<unsigned>(LittleFS.usedBytes()));
  Serial.println("--------------------------");
}

void dumpLatestLogCSV() {
  const String path = getLatestLogPath();
  if (path == "") {
    Serial.println("No /flight_*.csv file found in LittleFS.");
    return;
  }

  File f = LittleFS.open(path, FILE_READ);
  if (!f) {
    Serial.printf("Failed to open %s for reading.\n", path.c_str());
    return;
  }

  // Pause logging while reading so file state stays consistent
  logging_active = false;
  vTaskDelay(pdMS_TO_TICKS(50));

  Serial.printf("\n=== CSV_START:%s ===\n", path.c_str());
  while (f.available()) {
    Serial.write(f.read());
  }
  Serial.printf("=== CSV_END:%s ===\n\n", path.c_str());
  f.close();
  logging_active = true;
}



// --- Sensor Init ---
// These return false (and say why) instead of halting, so flight can continue on the other sensor.

bool initBNO055() {
  uint8_t bno_id = 0;
  if (!readRegister(BNO_ADDR, BNO_REG_CHIP_ID, bno_id) || bno_id != 0xA0) {
    Serial.printf("WARN: BNO055 not found at 0x%02X (ID=0x%02X); continuing without it\n", BNO_ADDR, bno_id);
    return false;
  }

  writeRegister(BNO_ADDR, BNO_REG_OPR_MODE, BNO_OPR_CONFIG);
  vTaskDelay(pdMS_TO_TICKS(25));
  writeRegister(BNO_ADDR, BNO_REG_SYS_TRIGGER, 0x20);
  vTaskDelay(pdMS_TO_TICKS(650));

  if (!writeAndVerifyRegister(BNO_ADDR, BNO_REG_PWR_MODE, 0x00) || !writeAndVerifyRegister(BNO_ADDR, BNO_REG_OPR_MODE, BNO_OPR_NDOF)) {
    Serial.println("WARN: BNO055 NDOF mode configuration failed; continuing without it");
    return false;
  }
  return true;
}

bool initBMP581() {
  uint8_t bmp_id = 0;
  if (!readRegister(BMP_ADDR, BMP_REG_CHIP_ID, bmp_id) || bmp_id != 0x50) {
    Serial.printf("WARN: BMP581 not found at 0x%02X (ID=0x%02X); continuing without it\n", BMP_ADDR, bmp_id);
    return false;
  }

  writeRegister(BMP_ADDR, BMP_REG_CMD, 0xB6);
  vTaskDelay(pdMS_TO_TICKS(10));

  if (!writeAndVerifyRegister(BMP_ADDR, BMP_REG_OSR_CONFIG, 0x61) ||
      !writeAndVerifyRegister(BMP_ADDR, BMP_REG_ODR_CONFIG, 0x31)) {
    Serial.println("WARN: BMP581 OSR/ODR configuration failed; continuing without it");
    return false;
  }
  return true;
}

// --- Setup & Loop ---

void setup() {
  Serial.begin(115200);
  
  const uint32_t usb_wait_start = millis();
  while (!Serial && (millis() - usb_wait_start) < 3000UL) {
    vTaskDelay(pdMS_TO_TICKS(10));
  }
  Serial.println("1. Serial online on Feather ESP32-S3");
  vTaskDelay(pdMS_TO_TICKS(200));

  if (BNO_ADDR == BMP_ADDR) {
    Serial.println("FAULT: BNO055 and BMP581 share the same I2C address");
    while (true) {}
  }
  
  enableFeatherI2CPower();
  Wire.begin(SDA, SCL);
  Wire.setClock(400000); // Lower to 100000 if daisy-chain wire length/capacitance causes NACKs
  Wire.setTimeOut(50);   // Allow headroom for BNO055 I2C clock stretching
  
  
  // Servo first so the airbrakes are held retracted whatever happens below
  myServo.attach(servoPin, 500, 2500);
  myServo.writeMicroseconds(500);

  // 1/2. Initialize BNO055 and BMP581 on the shared bus; one missing is survivable
  bno_ok = initBNO055();
  bmp_ok = initBMP581();
  if (!bno_ok && !bmp_ok) {
    Serial.println("FAULT: neither BNO055 nor BMP581 available; cannot detect flight");
    while (true) { vTaskDelay(pdMS_TO_TICKS(1000)); }
  }

  if (bno_ok) {
    pinMode(BNO_INT_PIN_OUT, INPUT);
    attachInterrupt(digitalPinToInterrupt(BNO_INT_PIN_OUT), BNO_DataReady_ISR, RISING);
  }
  if (bmp_ok) {
    pinMode(BMP_INT_PIN_OUT, INPUT);
    attachInterrupt(digitalPinToInterrupt(BMP_INT_PIN_OUT), BMP_DataReady_ISR, RISING);
  }

  vTaskDelay(pdMS_TO_TICKS(100));
  printSensorStatus();

  if (!LittleFS.begin(true)) {
    Serial.println("WARN: LittleFS mount failed; datalogging disabled");
  } else {
    xTaskCreatePinnedToCore(loggerTask, "LoggerTask", 4096, nullptr, 1, nullptr, 0);
    Serial.println("Datalogger task started on LittleFS");
  }
  
  Serial.println("Hold rocket stationary on pad for calibration...");
  Serial.flush();
  vTaskDelay(pdMS_TO_TICKS(500));

  if (!bno_ok) {
    Serial.println("Skipping pad calibration: no BNO055");
  } else if (runPadCalibration(PAD_CAL, 150, 10)) {
    Serial.printf("Pad cal complete | AccBias (m/s^2): [%.4f, %.4f, %.4f] | GyroBias (rad/s): [%.5f, %.5f, %.5f]\n",
    PAD_CAL.lin_acc_bias_mps2.x,
    PAD_CAL.lin_acc_bias_mps2.y,
    PAD_CAL.lin_acc_bias_mps2.z,
    PAD_CAL.gyro_bias_radps.x,
    PAD_CAL.gyro_bias_radps.y,
    PAD_CAL.gyro_bias_radps.z);
  } else {
    Serial.println("WARN: Pad calibration collected too few samples; using zero bias.");
  }
  vTaskDelay(pdMS_TO_TICKS(650));
}

void loop() {
  if (Serial.available() > 0) {
  const char cmd = static_cast<char>(Serial.read());
  if (cmd == 'r' || cmd == 'R') {
    Serial.println("Restarting ESP32-S3...");
    Serial.flush();
    delay(50);
    ESP.restart();
  } else if (cmd == 'l' || cmd == 'L') {
    listLogFiles();
  } else if (cmd == 'd' || cmd == 'D') {
    dumpLatestLogCSV();
  } else if (cmd == 'c' || cmd == 'C') {
    logging_active = false;
    vTaskDelay(pdMS_TO_TICKS(50));
    LittleFS.format();
    Serial.println("LittleFS formatted; old logs cleared.");
    logging_active = true;
  }
  
  }
  
  constexpr uint32_t BNO_POLL_US = 10000; // 100 Hz
  constexpr uint32_t BMP_POLL_US = 20000; // 50 Hz
  constexpr uint32_t PRINT_MS    = 200;

  static uint32_t last_bno_poll_us = 0;
  static uint32_t last_bmp_poll_us = 0;
  static uint32_t last_print_ms    = 0;

  static PROC_BNO_DATA bno_proc{};
  static PROC_BMP_DATA bmp_proc{};
  static GeneralVector velocity{};

  static LowPassFilter3D ACC_LPF{{}, getAlpha(15.0f, 0.01f)};
  static LowPassFilter3D GYRO_LPF{{}, getAlpha(15.0f, 0.01f)};

  // Builds a log row from the latest processed data. Called per BNO055 sample,
  // or per BMP581 sample when there is no BNO055.
  auto pushLogRecord = [&](uint32_t time_us) {
    if (ROCKET_STATE != FLIGHT_ENVELOPE::IDLE && ROCKET_STATE != FLIGHT_ENVELOPE::LANDED) {
      const float current_rel_alt_m = ground_alt_set ? (bmp_proc.altitude_m - ground_altitude_m) : 0.0f;
      const float current_acc_norm_g = std::sqrt(
      bno_proc.ax_g * bno_proc.ax_g +
      bno_proc.ay_g * bno_proc.ay_g +
      bno_proc.az_g * bno_proc.az_g);
      const uint16_t current_servo_us = (ROCKET_STATE == FLIGHT_ENVELOPE::BURNOUT) ? 2000U : 500U;

      LOG_RECORD rec{};
      rec.time_us     = time_us;
      rec.state       = static_cast<uint8_t>(ROCKET_STATE);
      rec.calib       = bno_proc.calib_stat;
      rec.qw          = bno_proc.quat.w;
      rec.qx          = bno_proc.quat.x;
      rec.qy          = bno_proc.quat.y;
      rec.qz          = bno_proc.quat.z;
      rec.ax_g        = bno_proc.ax_g;
      rec.ay_g        = bno_proc.ay_g;
      rec.az_g        = bno_proc.az_g;
      rec.acc_norm_g  = current_acc_norm_g;
      rec.gx_radps    = bno_proc.gx_radps;
      rec.gy_radps    = bno_proc.gy_radps;
      rec.gz_radps    = bno_proc.gz_radps;
      rec.pressure_Pa = bmp_proc.pressure_Pa;
      rec.temp_C      = bmp_proc.temp_C;
      rec.rel_alt_m   = current_rel_alt_m;
      rec.vx          = velocity.x;
      rec.vy          = velocity.y;
      rec.vz          = velocity.z;
      rec.servo_us    = current_servo_us;
      rec.acc_norm_filt_g = ACC_FILTER.norm();
      rec.rel_alt_filt_m  = REL_ALT_FILTER.value();
      rec.baro_vz_mps     = BARO_VEL.value();
      LOG_Buffer.push(rec);
    }
  };

  const uint32_t now_us = micros();

  bool bno_ready = false;
  uint32_t bno_ts = now_us;
  portENTER_CRITICAL(&isr_mux);
  if (bno_drdy_flag) {
    bno_ready = true;
    bno_ts = bno_drdy_us;
    bno_drdy_flag = false;
  }
  portEXIT_CRITICAL(&isr_mux);

  if (bno_ok && (bno_ready || ((now_us - last_bno_poll_us) >= BNO_POLL_US))) {
    last_bno_poll_us = now_us;
    uint8_t accBuf[6]{};
    uint8_t gyrBuf[6]{};
    uint8_t quaBuf[8]{};
    uint8_t calStat = 0;

    if (burstReadRegisters(BNO_ADDR, BNO_REG_ACC_DATA_X_L, accBuf, sizeof(accBuf)) 
    && burstReadRegisters(BNO_ADDR, BNO_REG_GYR_DATA_X_L, gyrBuf, sizeof(gyrBuf)) 
    && burstReadRegisters(BNO_ADDR, BNO_REG_QUA_DATA_W_L, quaBuf, sizeof(quaBuf))) {
      readRegister(BNO_ADDR, BNO_REG_CALIB_STAT, calStat);

      RAW_BNO_DATA raw{};
      raw.ax_raw = le16ToInt16(accBuf[0], accBuf[1]);
      raw.ay_raw = le16ToInt16(accBuf[2], accBuf[3]);
      raw.az_raw = le16ToInt16(accBuf[4], accBuf[5]);

      raw.gx_raw = le16ToInt16(gyrBuf[0], gyrBuf[1]);
      raw.gy_raw = le16ToInt16(gyrBuf[2], gyrBuf[3]);
      raw.gz_raw = le16ToInt16(gyrBuf[4], gyrBuf[5]);

      raw.qw_raw = le16ToInt16(quaBuf[0], quaBuf[1]);
      raw.qx_raw = le16ToInt16(quaBuf[2], quaBuf[3]);
      raw.qy_raw = le16ToInt16(quaBuf[4], quaBuf[5]);
      raw.qz_raw = le16ToInt16(quaBuf[6], quaBuf[7]);

      raw.calib_stat = calStat;
      raw.time_micros = bno_ts;
      BNO_Buffer.push(raw);
    }
  }
  static uint32_t last_bno_sample_us = 0;
  RAW_BNO_DATA popped_bno{};
  bool new_bno_sample = false;

  while (BNO_Buffer.pop(popped_bno)) {
    processBNO(popped_bno, bno_proc);
    ACC_LPF.update(bno_proc.ax_g, bno_proc.ay_g, bno_proc.az_g);
    GYRO_LPF.update(bno_proc.gx_radps, bno_proc.gy_radps, bno_proc.gz_radps);
    ACC_FILTER.update(bno_proc.ax_g, bno_proc.ay_g, bno_proc.az_g);
    new_bno_sample = true;

    if (last_bno_sample_us != 0) {
      const float dt_sec = static_cast<float>(popped_bno.time_micros - last_bno_sample_us) * 1e-6f;

      // Guard against timer glitches or long pauses
      if (dt_sec > 0.0f && dt_sec < 0.1f) {
        // 1. Subtract gravity in the body frame using unfiltered sync'd quaternion
        const GeneralVector g_body_mps2 = rotateWorldToBody(bno_proc.quat, 0.0f, 0.0f, GRAVITY_MPS2);

        // 2. Subtract pad-calibrated residual bias (using raw m/s^2 so there is no LPF phase lag against quat!)
        float ax_lin = bno_proc.ax_mps2 - g_body_mps2.x - (PAD_CAL.valid ? PAD_CAL.lin_acc_bias_mps2.x : 0.0f);
        float ay_lin = bno_proc.ay_mps2 - g_body_mps2.y - (PAD_CAL.valid ? PAD_CAL.lin_acc_bias_mps2.y : 0.0f);
        float az_lin = bno_proc.az_mps2 - g_body_mps2.z - (PAD_CAL.valid ? PAD_CAL.lin_acc_bias_mps2.z : 0.0f);

        // 3. Deadband tiny stationary noise
        constexpr float ACC_DEADBAND_MPS2 = 0.08f;
        if (std::fabs(ax_lin) < ACC_DEADBAND_MPS2) ax_lin = 0.0f;
        if (std::fabs(ay_lin) < ACC_DEADBAND_MPS2) ay_lin = 0.0f;
        if (std::fabs(az_lin) < ACC_DEADBAND_MPS2) az_lin = 0.0f;

        // 4. Rotate body linear acceleration into World (Earth) Frame before integrating
        const GeneralVector world_acc = rotateBodyToWorld(bno_proc.quat, ax_lin, ay_lin, az_lin);

        if (ROCKET_STATE != FLIGHT_ENVELOPE::IDLE) {
          velocity.x += world_acc.x * dt_sec;
          velocity.y += world_acc.y * dt_sec;
          velocity.z += world_acc.z * dt_sec; // True vertical velocity (Up = +Z)
        } else {
          velocity = {};
        }

        pushLogRecord(popped_bno.time_micros);
      }
    }
    last_bno_sample_us = popped_bno.time_micros;
  }

  bool bmp_ready = false;
  uint32_t bmp_ts = now_us;
  portENTER_CRITICAL(&isr_mux);
  if (bmp_drdy_flag) {
    bmp_ready = true;
    bmp_ts = bmp_drdy_us;
    bmp_drdy_flag = false;
  }
  portEXIT_CRITICAL(&isr_mux);

  if (bmp_ok && (bmp_ready || ((now_us - last_bmp_poll_us) >= BMP_POLL_US))) {
    last_bmp_poll_us = now_us;
    uint8_t bmpBuf[6]{};
    if (burstReadRegisters(BMP_ADDR, BMP_REG_TEMP_DATA_XL, bmpBuf, sizeof(bmpBuf))) {
      const int32_t t_unsigned = static_cast<int32_t>((static_cast<uint32_t>(bmpBuf[2]) << 16U) | (static_cast<uint32_t>(bmpBuf[1]) << 8U)  | static_cast<uint32_t>(bmpBuf[0]));
      const int32_t t_signed = (t_unsigned & 0x800000) ? (t_unsigned | ~0xFFFFFF) : t_unsigned;
      const uint32_t p_unsigned = (static_cast<uint32_t>(bmpBuf[5]) << 16U) | (static_cast<uint32_t>(bmpBuf[4]) << 8U)  | static_cast<uint32_t>(bmpBuf[3]);
      BMP_Buffer.push(RAW_BMP_DATA{t_signed, p_unsigned, bmp_ts});
    }
  }


  RAW_BMP_DATA popped_bmp{};
  bool new_bmp_sample = false;
  
  while (BMP_Buffer.pop(popped_bmp)) {
    processBMP(popped_bmp, bmp_proc);
    if (!ground_alt_set && millis() > 1500UL) {
      ground_altitude_m = bmp_proc.altitude_m;
      ground_alt_set = true;
    }
    REL_ALT_FILTER.update(ground_alt_set ? (bmp_proc.altitude_m - ground_altitude_m) : 0.0f);
    BARO_VEL.update(REL_ALT_FILTER.value(), popped_bmp.time_micros);
    new_bmp_sample = true;
    if (!bno_ok) pushLogRecord(popped_bmp.time_micros);
  }

  const float acc_norm_g = std::sqrt(
      bno_proc.ax_g * bno_proc.ax_g +
      bno_proc.ay_g * bno_proc.ay_g +
      bno_proc.az_g * bno_proc.az_g);

  const GeneralVector g_body = rotateWorldToBody(bno_proc.quat, 0.0f, 0.0f, 1.0f);
  ACC_LPF.quat = bno_proc.quat;
  const GeneralVector LPF_g_body = rotateWorldToBody(ACC_LPF.quat, 0.0f, 0.0f, 1.0f);
  const float along_g = (bno_proc.ax_g * g_body.x) + (bno_proc.ay_g * g_body.y) + (bno_proc.az_g * g_body.z);

  const uint32_t now_ms = millis();
  const float runtime_sec = static_cast<float>(now_ms) / 1000.0f; // Tracking the duration of the flight envelope
  static float take_off_time = 0.0f; // runtime_sec at TAKEOFF detection

  // State checks use filtered signals (see FILTER_MODE)
  const float check_acc_g = ACC_FILTER.norm();
  const float check_alt_m = REL_ALT_FILTER.value();

  if ((now_ms - last_print_ms) >= PRINT_MS) {

    last_print_ms = now_ms;
    const float rel_alt_m = ground_alt_set ? (bmp_proc.altitude_m - ground_altitude_m) : 0.0f;

    Serial.print("\033[2J\033[H");
    Serial.printf("Quat w: %.4f x: %.4f y: %.4f z: %.4f | Cal: 0x%02X\n", 
    bno_proc.quat.w, bno_proc.quat.x, bno_proc.quat.y, bno_proc.quat.z, bno_proc.calib_stat);
    Serial.printf("Acc (g) X: %.3f Y: %.3f Z: %.3f | Norm: %.3f | AlongG: %.3f\n",
    bno_proc.ax_g, bno_proc.ay_g, bno_proc.az_g, acc_norm_g, along_g);
    Serial.printf("Gyro (rad/s) X: %.3f Y: %.3f Z: %.3f\n",
    bno_proc.gx_radps, bno_proc.gy_radps, bno_proc.gz_radps);
    Serial.printf("BMP581 P: %.2f Pa | T: %.2f C | RelAlt: %.2f m\n",
    bmp_proc.pressure_Pa, bmp_proc.temp_C, rel_alt_m);
    Serial.printf("Filtered (%s) AccNorm: %.3f g | RelAlt: %.2f m | BaroVz: %.2f m/s\n",
    FILTER_MODE == FilterMode::MOVING_AVERAGE ? "avg" : "lpf", check_acc_g, check_alt_m, BARO_VEL.value());
    Serial.printf("Vel (m/s) X: %.3f Y: %.3f Z: %.3f\n", velocity.x, velocity.y, velocity.z);
    Serial.printf("Time Elapsed: %.3f \n\n", now_ms/1000.0f);

    if (ROCKET_STATE == FLIGHT_ENVELOPE::IDLE) {
      myServo.writeMicroseconds(500); // Default to retracted state at IDLE
      velocity = {};
    }

    
  }

  // State checks run on every new BNO sample (100 Hz), not at the 5 Hz print rate,
  // so a transition is acted on within ~10 ms of the filtered signal crossing a threshold.
  if (new_bno_sample || new_bmp_sample) {
    // Seconds since TAKEOFF was detected (take_off_time is set at that moment)
    const float flight_sec = (ROCKET_STATE == FLIGHT_ENVELOPE::IDLE) ? 0.0f : (runtime_sec - take_off_time);
    // Sensor checks need both accel and altitude; with either sensor missing, only the failsafe timers act
    const bool have_both = bno_ok && bmp_ok;

    if (ROCKET_STATE == FLIGHT_ENVELOPE::IDLE) {
      // Accel detects takeoff; without a BNO055 fall back to the baro, back-dated by its climb time
      const bool accel_takeoff = bno_ok && check_acc_g >= 5.0f;
      const bool baro_takeoff  = !bno_ok && bmp_ok && check_alt_m >= BARO_TAKEOFF_ALT_M;
      if ((accel_takeoff || baro_takeoff) && runtime_sec >= ARM_LOCKOUT_S) {
        ROCKET_STATE = FLIGHT_ENVELOPE::TAKEOFF;
        take_off_time = runtime_sec - (baro_takeoff ? BARO_TAKEOFF_DELAY_S : 0.0f);
        Serial.printf("| TAKEOFF DETECTED at %.3f s (%s) | STATE: %d |\n", runtime_sec,
                      accel_takeoff ? "accel" : "baro", static_cast<int>(ROCKET_STATE));
      }
    } else if (ROCKET_STATE == FLIGHT_ENVELOPE::TAKEOFF) {
      const bool sensor_burnout = have_both && check_acc_g <= 2.0f && check_alt_m >= 212.0f && velocity.z >= 13.7f;
      if (sensor_burnout || flight_sec >= BURNOUT_FAILSAFE_S) {
        ROCKET_STATE = FLIGHT_ENVELOPE::BURNOUT;
        Serial.printf("| BURNOUT DETECTED at %.3f s (flight %.3f s, %s) | STATE %d |\n", runtime_sec, flight_sec,
                      sensor_burnout ? "sensors" : "FAILSAFE", static_cast<int>(ROCKET_STATE));
        myServo.writeMicroseconds(2000);
      }
    } else if (ROCKET_STATE == FLIGHT_ENVELOPE::BURNOUT) {
      const bool sensor_apogee = have_both && check_acc_g <= 2.0f && check_alt_m >= 545.0f && velocity.z <= 0.0f;
      if (sensor_apogee || flight_sec >= DESCENT_FAILSAFE_S) {
        ROCKET_STATE = FLIGHT_ENVELOPE::DESCENT;
        Serial.printf("| DESCENT DETECTED at %.3f s (flight %.3f s, %s) | STATE %d |\n", runtime_sec, flight_sec,
                      sensor_apogee ? "sensors" : "FAILSAFE", static_cast<int>(ROCKET_STATE));
        myServo.writeMicroseconds(500);
      }
    } else if (ROCKET_STATE == FLIGHT_ENVELOPE::DESCENT) {
      const bool sensor_landed = have_both && check_acc_g <= 2.0f && check_alt_m <= 15.0f &&
                                              BARO_VEL.valid() && std::fabs(BARO_VEL.value()) < LANDED_MAX_SPEED_MPS;
      if (sensor_landed || flight_sec >= LANDED_FAILSAFE_S) {
        ROCKET_STATE = FLIGHT_ENVELOPE::LANDED;
        Serial.printf("| LANDED DETECTED at %.3f s (flight %.3f s, %s) | STATE %d |\n", runtime_sec, flight_sec,
                      sensor_landed ? "sensors" : "FAILSAFE", static_cast<int>(ROCKET_STATE));
      }
    }
  }
  
}

