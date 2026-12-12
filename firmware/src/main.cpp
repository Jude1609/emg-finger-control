#include <Arduino.h>

#define PIN_CH0 A0
#define PIN_CH1 A1
#define PIN_CH2 A2
#define FS 250

void setup() {
  Serial.begin(115200);
  analogReadResolution(12);
  delay(200);
}

void loop() {
  static uint32_t next = 0;
  if (next == 0) next = micros();

  int a = analogRead(PIN_CH0);
  int b = analogRead(PIN_CH1);
  int c = analogRead(PIN_CH2);

  char line[32];
  int n = snprintf(line, sizeof(line), "%d,%d,%d\n", a, b, c);
  Serial.write((uint8_t *)line, n);

  next += 1000000UL / FS;
  int32_t wait = (int32_t)(next - micros());
  if (wait > 0) delayMicroseconds(wait);
  else next = micros();
}
