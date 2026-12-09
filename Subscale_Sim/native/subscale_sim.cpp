// subscale_sim.cpp
// Desktop (native C++) clone of Subscale_Test.ino.
//
// Replays an OpenRocket CSV export through the same sensor processing, filtering,
// velocity integration and flight state machine as the flight sketch, on a
// simulated clock (runs in well under a second).
//
// Build:  make            (or: c++ -std=c++17 -O2 -o subscale_sim subscale_sim.cpp)
// Run:    ./subscale_sim <openrocket.csv> [options]   (see --help)
//
// Everything between the "BEGIN FLIGHT LOGIC" / "END FLIGHT LOGIC" markers is
// kept line-for-line in step with Subscale_Test.ino; only the sensor reads are
// replaced by synthesized data and the LittleFS logger by a host file.

#include "arduino_shim.h"

#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <regex>
#include <sstream>
#include <string>
#include <vector>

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

// ============================================================================
// Simulation config (set from the command line)
// ============================================================================

struct SimConfig {
  std::string csv_path;
  std::string log_path     = "sim_log.csv";
  std::string summary_path;           // optional JSON summary
  uint32_t auto_launch_ms  = 10000;   // Launch this long after boot (sketch needs >6 s for TAKEOFF)
  uint32_t step_us         = 1000;    // Simulated time per loop() call
  float ground_alt_msl_m   = 0.0f;
  float sea_level_Pa       = 101325.0f;
  float temp_C             = 20.0f;
  float acc_noise_mps2     = 0.0f;    // Uniform +/- noise on accel
  float alt_noise_m        = 0.0f;    // Uniform +/- noise on baro altitude
  uint32_t seed            = 12345;
  bool no_bno              = false;   // Simulate BNO055 missing on I2C
  bool no_bmp              = false;   // Simulate BMP581 missing on I2C
  bool baro_stuck          = false;   // Baro reports ground level all flight (tests failsafes)
  bool verbose             = false;   // Print the 5 Hz status dump like the sketch does
};
static SimConfig CFG;

// ============================================================================
// OpenRocket CSV loading
// ============================================================================

struct FlightSample { float t_s; float alt_m; float vel_mps; float acc_mps2; };

static std::vector<FlightSample> PROFILE;
static std::map<std::string, float> PROFILE_EVENTS; // OpenRocket event name -> first time (s)

static std::string trim(const std::string& s) {
  const size_t a = s.find_first_not_of(" \t\r\n");
  if (a == std::string::npos) return "";
  const size_t b = s.find_last_not_of(" \t\r\n");
  return s.substr(a, b - a + 1);
}

static std::vector<std::string> splitCSV(const std::string& line) {
  std::vector<std::string> out;
  std::stringstream ss(line);
  std::string cell;
  while (std::getline(ss, cell, ',')) out.push_back(trim(cell));
  return out;
}

static bool loadOpenRocketCSV(const std::string& path, std::string& err) {
  std::ifstream f(path);
  if (!f) { err = "cannot open " + path; return false; }

  // Column index and scale-to-SI for time, altitude, vertical velocity, vertical acceleration
  const char* wanted[4] = {"time", "altitude", "vertical velocity", "vertical acceleration"};
  int idx[4] = {-1, -1, -1, -1};
  float scale[4] = {1, 1, 1, 1};
  bool have_header = false;

  const std::regex col_re(R"(^\s*(.+?)\s*\(([^)]*)\)\s*$)");
  const std::regex evt_re(R"(Event\s+(\w+)\s+occurred at t=([-+0-9.eE]+))");

  std::string line;
  while (std::getline(f, line)) {
    line = trim(line);
    if (line.empty()) continue;

    if (line[0] == '#') {
      std::smatch m;
      if (std::regex_search(line, m, evt_re)) {
        const std::string name = m[1];
        if (!PROFILE_EVENTS.count(name)) PROFILE_EVENTS[name] = std::stof(m[2]);
      } else if (!have_header && line.find("Time") != std::string::npos && line.find(',') != std::string::npos) {
        const auto cols = splitCSV(line.substr(1));
        for (size_t c = 0; c < cols.size(); ++c) {
          std::string name = cols[c], unit;
          if (std::regex_match(cols[c], m, col_re)) { name = m[1]; unit = m[2]; }
          for (char& ch : name) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
          for (int k = 0; k < 4; ++k) {
            if (name == wanted[k]) {
              idx[k] = static_cast<int>(c);
              scale[k] = (unit.rfind("ft", 0) == 0) ? 0.3048f : 1.0f;
            }
          }
        }
        have_header = true;
      }
      continue;
    }

    if (!have_header) { err = "no '# Time (s),Altitude (ft),...' header line before data"; return false; }
    for (int k = 0; k < 4; ++k) {
      if (idx[k] < 0) { err = std::string("CSV is missing column: ") + wanted[k]; return false; }
    }
    const auto cells = splitCSV(line);
    float v[4];
    for (int k = 0; k < 4; ++k) {
      if (idx[k] >= static_cast<int>(cells.size())) { err = "short row: " + line; return false; }
      v[k] = std::strtof(cells[idx[k]].c_str(), nullptr) * scale[k];
    }
    PROFILE.push_back({v[0], v[1], v[2], v[3]});
  }

  if (PROFILE.size() < 2) { err = "need at least two data rows"; return false; }
  return true;
}

// ============================================================================
// BEGIN FLIGHT LOGIC (mirrors Subscale_Test.ino)
// ============================================================================

Servo myServo;
const int servoPin = 5;

// Unit conversions
constexpr float GRAVITY_MPS2     = 9.80665f;
constexpr float GYRO_TO_RADIANPS = 0.0174532925f;
constexpr float BNO_ACC_SCALE    = 0.01f;           // 1 m/s^2 = 100 LSB
constexpr float BNO_GYRO_SCALE   = 1.0f / 16.0f;    // 1 dps = 16 LSB
constexpr float BNO_QUAT_SCALE   = 1.0f / 16384.0f; // 1.0 = 2^14 LSB
constexpr float BMP_TEMP_SCALE   = 1.0f / 65536.0f; // 24-bit signed / 2^16 deg C
constexpr float BMP_PRESS_SCALE  = 1.0f / 64.0f;    // 24-bit unsigned / 64 Pa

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

// --- Globals ---

static Ring_Buffer<RAW_BNO_DATA, 512> BNO_Buffer;
static Ring_Buffer<RAW_BMP_DATA, 512> BMP_Buffer;
static Ring_Buffer<LOG_RECORD, 512> LOG_Buffer;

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

// --- Simulated sensors (replace the I2C reads) ---

static uint32_t sim_launch_us = 0;
static bool     sim_launched  = false;

void simLaunch() {
  sim_launch_us = micros();
  sim_launched  = true;
  Serial.printf("| SIM LAUNCH at %.3f s (boot) | profile %.2f s, %zu samples |\n",
                millis() / 1000.0f, PROFILE.back().t_s, PROFILE.size());
}

// Seconds since simulated launch; negative while sitting on the pad
float simTimeSec(uint32_t now_us) {
  if (!sim_launched) return -1.0f;
  return static_cast<float>(now_us - sim_launch_us) * 1e-6f;
}

// Linearly interpolate the profile at time t. Before launch = pad, after end = last sample.
FlightSample simSample(float t) {
  if (t < 0.0f) return FlightSample{t, 0.0f, 0.0f, 0.0f};
  const FlightSample& last = PROFILE.back();
  if (t >= last.t_s) return FlightSample{t, last.alt_m, 0.0f, 0.0f};

  static size_t i = 0; // Cursor; reads are monotonic in time so this stays O(1)
  const size_t n = PROFILE.size();
  if (i >= n - 1 || PROFILE[i].t_s > t) i = 0;
  while (i < n - 2 && PROFILE[i + 1].t_s <= t) ++i;

  const FlightSample& a = PROFILE[i];
  const FlightSample& b = PROFILE[i + 1];
  const float span = b.t_s - a.t_s;
  const float f = (span > 1e-6f) ? (t - a.t_s) / span : 0.0f;
  return FlightSample{
      t,
      a.alt_m    + f * (b.alt_m    - a.alt_m),
      a.vel_mps  + f * (b.vel_mps  - a.vel_mps),
      a.acc_mps2 + f * (b.acc_mps2 - a.acc_mps2)};
}

inline float simNoise(float amplitude) {
  if (amplitude <= 0.0f) return 0.0f;
  return amplitude * (static_cast<float>(random(-10000, 10001)) / 10000.0f);
}

inline int16_t clampInt16(float v) {
  if (v > 32767.0f) return 32767;
  if (v < -32768.0f) return -32768;
  return static_cast<int16_t>(std::lround(v));
}

inline float altitudeToPressurePa(float altitude_m, float sea_level_Pa = 101325.0f) {
  return sea_level_Pa * std::pow(1.0f - altitude_m / 44330.0f, 1.0f / 0.19029496f);
}

// Fake BNO055: rocket perfectly vertical, body +Z up, so quaternion = identity and
// the accelerometer reads specific force (kinematic accel + 1 g) on Z.
void simReadBNO(RAW_BNO_DATA& raw, uint32_t ts_us) {
  const FlightSample s = simSample(simTimeSec(ts_us));
  const float az_mps2 = s.acc_mps2 + GRAVITY_MPS2 + simNoise(CFG.acc_noise_mps2);
  const float ax_mps2 = simNoise(CFG.acc_noise_mps2);
  const float ay_mps2 = simNoise(CFG.acc_noise_mps2);

  raw.ax_raw = clampInt16(ax_mps2 / BNO_ACC_SCALE);
  raw.ay_raw = clampInt16(ay_mps2 / BNO_ACC_SCALE);
  raw.az_raw = clampInt16(az_mps2 / BNO_ACC_SCALE);
  raw.gx_raw = raw.gy_raw = raw.gz_raw = 0;
  raw.qw_raw = 16384;
  raw.qx_raw = raw.qy_raw = raw.qz_raw = 0;
  raw.calib_stat = 0xFF;
  raw.time_micros = ts_us;
}

// Fake BMP581: profile altitude -> standard-atmosphere pressure -> raw counts
void simReadBMP(RAW_BMP_DATA& raw, uint32_t ts_us) {
  const FlightSample s = simSample(simTimeSec(ts_us));
  const float alt_msl = CFG.ground_alt_msl_m + (CFG.baro_stuck ? 0.0f : s.alt_m) + simNoise(CFG.alt_noise_m);
  const float press_Pa = altitudeToPressurePa(alt_msl, CFG.sea_level_Pa);
  raw.press_raw = static_cast<uint32_t>(std::lround(press_Pa / BMP_PRESS_SCALE)) & 0xFFFFFFU;
  raw.temp_raw  = static_cast<int32_t>(std::lround(CFG.temp_C / BMP_TEMP_SCALE));
  raw.time_micros = ts_us;
}

// --- Sensor Processing ---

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

bool runPadCalibration(PadCalibration& out_cal, uint16_t num_samples = 150, uint16_t sample_delay_ms = 10) {
  if (num_samples == 0) return false;

  double sum_ax_lin = 0.0, sum_ay_lin = 0.0, sum_az_lin = 0.0;
  double sum_gx = 0.0, sum_gy = 0.0, sum_gz = 0.0;

  uint16_t collected = 0;

  while (collected < num_samples) {
    RAW_BNO_DATA raw{};
    simReadBNO(raw, micros());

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
    vTaskDelay(pdMS_TO_TICKS(sample_delay_ms));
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

// --- Setup & Loop ---

void setup() {
  randomSeed(CFG.seed);
  myServo.attach(servoPin, 500, 2500);

  // Simulated sensor presence (flight sketch: detected on I2C)
  bno_ok = !CFG.no_bno;
  bmp_ok = !CFG.no_bmp;
  if (!bno_ok && !bmp_ok) {
    Serial.println("FAULT: neither BNO055 nor BMP581 available; cannot detect flight");
    std::exit(1);
  }
  printSensorStatus();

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
  }
  vTaskDelay(pdMS_TO_TICKS(650));
}

void loop() {
  if (!sim_launched && CFG.auto_launch_ms > 0 && millis() >= CFG.auto_launch_ms) {
    simLaunch();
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

  // Simulated BNO055 sample (replaces the I2C burst reads)
  if (bno_ok && (now_us - last_bno_poll_us) >= BNO_POLL_US) {
    last_bno_poll_us = now_us;
    RAW_BNO_DATA raw{};
    simReadBNO(raw, now_us);
    BNO_Buffer.push(raw);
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

  // Simulated BMP581 sample (replaces the I2C burst read)
  if (bmp_ok && (now_us - last_bmp_poll_us) >= BMP_POLL_US) {
    last_bmp_poll_us = now_us;
    RAW_BMP_DATA raw{};
    simReadBMP(raw, now_us);
    BMP_Buffer.push(raw);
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
  (void)LPF_g_body;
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

    if (CFG.verbose) {
      const float sim_t = simTimeSec(now_us);
      const FlightSample truth = simSample(sim_t);
      Serial.printf("--- boot %.3f s | SIM t %.3f s | State %d ---\n", now_ms / 1000.0f, sim_t, static_cast<int>(ROCKET_STATE));
      Serial.printf("Truth Alt: %.2f m Vel: %.2f m/s Acc: %.2f m/s^2\n", truth.alt_m, truth.vel_mps, truth.acc_mps2);
      Serial.printf("Acc (g) X: %.3f Y: %.3f Z: %.3f | Norm: %.3f | AlongG: %.3f\n",
      bno_proc.ax_g, bno_proc.ay_g, bno_proc.az_g, acc_norm_g, along_g);
      Serial.printf("BMP581 P: %.2f Pa | T: %.2f C | RelAlt: %.2f m\n",
      bmp_proc.pressure_Pa, bmp_proc.temp_C, rel_alt_m);
      Serial.printf("Filtered (%s) AccNorm: %.3f g | RelAlt: %.2f m | BaroVz: %.2f m/s\n",
      FILTER_MODE == FilterMode::MOVING_AVERAGE ? "avg" : "lpf", check_acc_g, check_alt_m, BARO_VEL.value());
      Serial.printf("Vel (m/s) X: %.3f Y: %.3f Z: %.3f\n\n", velocity.x, velocity.y, velocity.z);
    }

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

// ============================================================================
// END FLIGHT LOGIC
// ============================================================================

// --- Host-side logger (replaces the LittleFS loggerTask) ---

static void drainLog(std::FILE* f) {
  LOG_RECORD rec{};
  while (LOG_Buffer.pop(rec)) {
    if (!f) continue;
    const float sim_t = simTimeSec(rec.time_us);
    const FlightSample truth = simSample(sim_t);
    std::fprintf(f,
        "%lu,%u,%u,%.4f,%.4f,%.4f,%.4f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.2f,%.2f,%.2f,%.3f,%.3f,%.3f,%u,%.3f,%.2f,%.3f,"
        "%.4f,%.3f,%.3f,%.3f\n",
        static_cast<unsigned long>(rec.time_us),
        static_cast<unsigned>(rec.state),
        static_cast<unsigned>(rec.calib),
        rec.qw, rec.qx, rec.qy, rec.qz,
        rec.ax_g, rec.ay_g, rec.az_g, rec.acc_norm_g,
        rec.gx_radps, rec.gy_radps, rec.gz_radps,
        rec.pressure_Pa, rec.temp_C, rec.rel_alt_m,
        rec.vx, rec.vy, rec.vz,
        static_cast<unsigned>(rec.servo_us),
        rec.acc_norm_filt_g, rec.rel_alt_filt_m, rec.baro_vz_mps,
        sim_t, truth.alt_m, truth.vel_mps, truth.acc_mps2);
  }
}

// --- Main ---

struct Transition { int state; float boot_s; float flight_s; };

static const char* stateName(int s) {
  static const char* names[] = {"IDLE", "TAKEOFF", "BURNOUT", "DESCENT", "LANDED"};
  return (s >= 0 && s <= 4) ? names[s] : "?";
}

static void usage(const char* argv0) {
  std::printf(
      "Usage: %s <openrocket.csv> [options]\n"
      "  --log PATH          per-sample log CSV (default sim_log.csv, 'none' to disable)\n"
      "  --summary PATH      write a JSON summary of state transitions / servo events\n"
      "  --launch-ms N       simulated launch time after boot in ms (default 10000)\n"
      "  --step-us N         simulated time per loop() call (default 1000)\n"
      "  --ground-alt M      launch site elevation MSL in m (default 0)\n"
      "  --acc-noise A       uniform +/- accel noise in m/s^2 (default 0)\n"
      "  --alt-noise A       uniform +/- baro altitude noise in m (default 0)\n"
      "  --seed N            RNG seed for noise (default 12345)\n"
      "  --baro-stuck        barometer reads ground level all flight (exercises failsafes)\n"
      "  --no-bno            simulate the BNO055 missing on I2C\n"
      "  --no-bmp            simulate the BMP581 missing on I2C\n"
      "  -v, --verbose       print the 5 Hz status dump\n"
      "Exit code: 0 if the state machine reached LANDED, 1 otherwise, 2 on bad input.\n",
      argv0);
}

int main(int argc, char** argv) {
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    auto next = [&](const char* name) -> const char* {
      if (i + 1 >= argc) { std::fprintf(stderr, "%s needs a value\n", name); std::exit(2); }
      return argv[++i];
    };
    if (a == "-h" || a == "--help") { usage(argv[0]); return 0; }
    else if (a == "--log") CFG.log_path = next("--log");
    else if (a == "--summary") CFG.summary_path = next("--summary");
    else if (a == "--launch-ms") CFG.auto_launch_ms = static_cast<uint32_t>(std::stoul(next("--launch-ms")));
    else if (a == "--step-us") CFG.step_us = static_cast<uint32_t>(std::stoul(next("--step-us")));
    else if (a == "--ground-alt") CFG.ground_alt_msl_m = std::stof(next("--ground-alt"));
    else if (a == "--acc-noise") CFG.acc_noise_mps2 = std::stof(next("--acc-noise"));
    else if (a == "--alt-noise") CFG.alt_noise_m = std::stof(next("--alt-noise"));
    else if (a == "--seed") CFG.seed = static_cast<uint32_t>(std::stoul(next("--seed")));
    else if (a == "--baro-stuck") CFG.baro_stuck = true;
    else if (a == "--no-bno") CFG.no_bno = true;
    else if (a == "--no-bmp") CFG.no_bmp = true;
    else if (a == "-v" || a == "--verbose") CFG.verbose = true;
    else if (!a.empty() && a[0] == '-') { std::fprintf(stderr, "unknown option %s\n", a.c_str()); return 2; }
    else CFG.csv_path = a;
  }
  if (CFG.csv_path.empty()) { usage(argv[0]); return 2; }
  if (CFG.step_us == 0 || CFG.auto_launch_ms == 0) { std::fprintf(stderr, "--step-us and --launch-ms must be > 0\n"); return 2; }

  std::string err;
  if (!loadOpenRocketCSV(CFG.csv_path, err)) {
    std::fprintf(stderr, "Failed to load %s: %s\n", CFG.csv_path.c_str(), err.c_str());
    return 2;
  }
  const FlightSample* apogee = &PROFILE[0];
  for (const auto& s : PROFILE) if (s.alt_m > apogee->alt_m) apogee = &s;
  std::printf("Filter: %s (acc window %zu, alt window %zu | LPF alpha acc %.3f, alt %.3f)\n",
              FILTER_MODE == FilterMode::MOVING_AVERAGE ? "MOVING_AVERAGE" : "LOW_PASS",
              ACC_AVG_WINDOW, ALT_AVG_WINDOW, ACC_LPF_ALPHA, ALT_LPF_ALPHA);
  std::printf("Loaded %zu samples, %.2f s flight, apogee %.1f m at t=%.2f s\n",
              PROFILE.size(), PROFILE.back().t_s, apogee->alt_m, apogee->t_s);

  std::FILE* log = nullptr;
  if (CFG.log_path != "none") {
    log = std::fopen(CFG.log_path.c_str(), "w");
    if (!log) { std::fprintf(stderr, "cannot write %s\n", CFG.log_path.c_str()); return 2; }
    std::fprintf(log, "time_us,state,calib,qw,qx,qy,qz,ax_g,ay_g,az_g,acc_norm_g,gx_radps,gy_radps,gz_radps,"
                      "pressure_Pa,temp_C,rel_alt_m,vx,vy,vz,servo_us,acc_norm_filt_g,rel_alt_filt_m,baro_vz_mps,sim_t_s,truth_alt_m,truth_vel_mps,truth_acc_mps2\n");
  }

  setup();

  std::vector<Transition> transitions;
  int prev_state = static_cast<int>(ROCKET_STATE);
  float max_rel_alt = 0.0f; // not used by the logic; for the summary
  const uint64_t end_us = static_cast<uint64_t>(CFG.auto_launch_ms) * 1000ULL +
                          static_cast<uint64_t>((PROFILE.back().t_s + 20.0f) * 1e6f);

  while (g_now_us < end_us) {
    loop();
    drainLog(log);

    const int st = static_cast<int>(ROCKET_STATE);
    if (st != prev_state) {
      transitions.push_back({st, millis() / 1000.0f, simTimeSec(micros())});
      prev_state = st;
    }
    max_rel_alt = std::fmax(max_rel_alt, simSample(simTimeSec(micros())).alt_m);
    if (ROCKET_STATE == FLIGHT_ENVELOPE::LANDED) break;
    g_now_us += CFG.step_us;
  }
  if (log) std::fclose(log);

  // --- Summary ---
  std::printf("\n=== Summary ===\n");
  std::printf("OpenRocket events (flight s):");
  for (const auto& kv : PROFILE_EVENTS) std::printf(" %s=%.3f", kv.first.c_str(), kv.second);
  std::printf("\nState transitions:\n");
  for (const auto& t : transitions)
    std::printf("  %-8s boot %8.3f s | flight %8.3f s\n", stateName(t.state), t.boot_s, t.flight_s);
  std::printf("Servo commands:\n");
  for (const auto& e : myServo.history)
    std::printf("  %4d us at flight %8.3f s\n", e.pulse_us,
                sim_launched && e.time_us >= sim_launch_us ? (e.time_us - sim_launch_us) * 1e-6 : -1.0);
  std::printf("Final state: %s\n", stateName(static_cast<int>(ROCKET_STATE)));
  if (log) std::printf("Log written to %s\n", CFG.log_path.c_str());

  if (!CFG.summary_path.empty()) {
    std::FILE* js = std::fopen(CFG.summary_path.c_str(), "w");
    if (!js) { std::fprintf(stderr, "cannot write %s\n", CFG.summary_path.c_str()); return 2; }
    std::fprintf(js, "{\n  \"csv\": \"%s\",\n  \"final_state\": \"%s\",\n  \"filter\": \"%s\",\n",
                 CFG.csv_path.c_str(), stateName(static_cast<int>(ROCKET_STATE)),
                 FILTER_MODE == FilterMode::MOVING_AVERAGE ? "MOVING_AVERAGE" : "LOW_PASS");
    std::fprintf(js, "  \"profile\": {\"samples\": %zu, \"duration_s\": %.4f, \"apogee_m\": %.3f, \"apogee_t_s\": %.4f},\n",
                 PROFILE.size(), PROFILE.back().t_s, apogee->alt_m, apogee->t_s);
    std::fprintf(js, "  \"openrocket_events\": {");
    bool first = true;
    for (const auto& kv : PROFILE_EVENTS) {
      std::fprintf(js, "%s\"%s\": %.4f", first ? "" : ", ", kv.first.c_str(), kv.second);
      first = false;
    }
    std::fprintf(js, "},\n  \"transitions\": [");
    for (size_t i = 0; i < transitions.size(); ++i)
      std::fprintf(js, "%s\n    {\"state\": \"%s\", \"boot_s\": %.4f, \"flight_s\": %.4f}", i ? "," : "",
                   stateName(transitions[i].state), transitions[i].boot_s, transitions[i].flight_s);
    std::fprintf(js, "\n  ],\n  \"servo\": [");
    for (size_t i = 0; i < myServo.history.size(); ++i) {
      const auto& e = myServo.history[i];
      const double ft = sim_launched && e.time_us >= sim_launch_us ? (e.time_us - sim_launch_us) * 1e-6 : -1.0;
      std::fprintf(js, "%s\n    {\"pulse_us\": %d, \"flight_s\": %.4f}", i ? "," : "", e.pulse_us, ft);
    }
    std::fprintf(js, "\n  ]\n}\n");
    std::fclose(js);
  }

  return (ROCKET_STATE == FLIGHT_ENVELOPE::LANDED) ? 0 : 1;
}
