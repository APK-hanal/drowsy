// Drowsiness alarm + data-collection cues on one passive buzzer.
// The laptop sends single characters over USB serial:
//   '1' = alarm on (siren)       '0' = alarm off
//   'H' = high beep (cue: open your eyes)
//   'L' = low beep  (cue: close your eyes)
//
// Wiring:
//   Passive buzzer: signal (S or +) -> pin 8, GND (-) -> GND
//   (3-pin module: also connect VCC to 5V)

const int BUZZER_PIN = 8;
const unsigned long TIMEOUT_MS = 2000;   // laptop stopped sending -> alarm goes silent

bool alarmOn = false;
unsigned long lastMsg = 0;
unsigned long beepUntil = 0;             // a one-off cue beep is playing until this time

void cue(unsigned int freq, unsigned long ms) {
  tone(BUZZER_PIN, freq, ms);            // non-blocking: stops by itself after ms
  beepUntil = millis() + ms;
}

void setup() {
  Serial.begin(9600);
  pinMode(BUZZER_PIN, OUTPUT);

  // Startup chirp: confirms the buzzer is wired correctly.
  // (The Arduino restarts whenever the laptop connects, so you hear this each run.)
  tone(BUZZER_PIN, 1500, 150);
  delay(200);
}

void loop() {
  // Read commands from the laptop
  while (Serial.available()) {
    char c = Serial.read();
    if (c == '1') { alarmOn = true;  lastMsg = millis(); }
    if (c == '0') { alarmOn = false; lastMsg = millis(); }
    if (c == 'H') cue(2000, 150);        // open your eyes: short, high
    if (c == 'L') cue(1800, 400);         // close your eyes: longer, low
  }

  // Safety: if the Python script crashed, don't leave the alarm stuck on
  if (alarmOn && millis() - lastMsg > TIMEOUT_MS) alarmOn = false;

  if (alarmOn) {
    bool phase = (millis() / 250) % 2;      // flips every 250 ms
    tone(BUZZER_PIN, phase ? 2800 : 2000);  // two-tone siren
  } else if (millis() >= beepUntil) {
    noTone(BUZZER_PIN);                     // don't cut a cue beep short
  }
}