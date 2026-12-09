// arduino_shim.h
// Minimal stand-ins for the Arduino / ESP32 / FreeRTOS APIs used by the
// Subscale flight code, so the same logic can run as a desktop program.
//
// Time is fully simulated: micros()/millis() read a global clock that the
// host program advances, and delay()/vTaskDelay() advance it directly.
#pragma once

#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <random>
#include <vector>

// --- Simulated clock ---
inline uint64_t g_now_us = 0;

inline uint32_t micros() { return static_cast<uint32_t>(g_now_us); }
inline uint32_t millis() { return static_cast<uint32_t>(g_now_us / 1000ULL); }
inline void delay(uint32_t ms) { g_now_us += static_cast<uint64_t>(ms) * 1000ULL; }

#define pdMS_TO_TICKS(ms) (ms)
inline void vTaskDelay(uint32_t ticks_ms) { delay(ticks_ms); }

// --- Random ---
inline std::mt19937& shimRng() {
  static std::mt19937 rng{12345u};
  return rng;
}
inline void randomSeed(uint32_t seed) { shimRng().seed(seed); }
inline long random(long lo, long hi) { // Arduino semantics: [lo, hi)
  if (hi <= lo) return lo;
  return std::uniform_int_distribution<long>(lo, hi - 1)(shimRng());
}

// --- Serial -> stdout ---
struct SerialShim {
  void printf(const char* fmt, ...) __attribute__((format(printf, 2, 3))) {
    va_list args;
    va_start(args, fmt);
    std::vprintf(fmt, args);
    va_end(args);
  }
  void println(const char* s) { std::puts(s); }
  void print(const char* s) { std::fputs(s, stdout); }
  void flush() { std::fflush(stdout); }
};
inline SerialShim Serial;

// --- Servo: records every change of command so tests can inspect it ---
struct ServoEvent {
  uint64_t time_us;
  int pulse_us;
};

class Servo {
public:
  void attach(int pin, int /*min_us*/ = 500, int /*max_us*/ = 2500) { pin_ = pin; }
  void writeMicroseconds(int us) {
    if (us != current_us_) {
      current_us_ = us;
      history.push_back({g_now_us, us});
    }
  }
  int read_us() const { return current_us_; }
  std::vector<ServoEvent> history;

private:
  int pin_ = -1;
  int current_us_ = -1;
};
