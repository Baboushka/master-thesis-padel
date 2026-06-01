/*
  Context: MSc. thesis 25-26 EPL
  Date: 2 MAR 2026
  Sketch name: imu-data-logger

  Components: 
  - XIAO ESP32S3
  - Adafruit LSM6DSO32 (I2C with STEMMA QT)
    - 3V3
    - D4 SDA (I2C data)
    - D5 SCL (I2C clock)
  - µSD card extension 'Sense' for XIAO ESP32S3 (SPI)
    - 3V3
    - GPIO 21 CS (same as BUILTIN LED thus led activity when sd writes)
    - GPIO 7 CLK (SPI clock)
    - GPIO 8 MISO (SPI Data)
    - GPIO 9 MOSI (SPI Data)

  Settings:
  - Enable Tools>PSRAM in Arduino tools

  Logging format:
  - Raw LSM6DSO32 FIFO stream
  - FIFO word = TAG(1) + DATA(6) = 7 bytes
  - Accel range = +-32g
  - Gyro range = +-2000dps
  - Accel ODR = 833Hz
  - Gyro ODR = 833Hz
  - Timestamp batching enabled
  - FIFO watermark = 384 words
  - SD write chunk = 4096 bytes
  - PSRAM ring buffer = 2 MiB

  File setup:
  - SD must contain prefilled FAT32 files: PRE0001.BIN, PRE0002.BIN, etc. 
  - On start, logger:
      - finds next available PRE####.BIN
      - renames it to LOG####.BIN
      - opens it and overwrites from byte 0
      - writes a text header
      - records binary payload after header
  - On stop, logger:
      - drains remaining FIFO data into ring buffer
      - flushes remaining ring data to file
      - writes text footer after last valid payload byte
      - truncates file

  Header example:
    LSM6DSO32_FIFO_RAW
    TIMESTAMP_LSB_US_NOMINAL=25
    INTERNAL_FREQ_FINE=...
    TIMESTAMP_EN=1
    DEC_TS_BATCH=32
    ACCEL_FS_G=32
    GYRO_FS_DPS=2000
    ODR_HZ=833
    FIFO_WORD=TAG(1)+DATA(6)
    RING_BYTES=2097152
    TEMPLATE_FILE_BYTES=...
    ENDHDR

  Footer example:
    FOOTER
    fifo_overruns=...
    ring_overflows=...
    sd_write_failures=...
    i2c_read_failures=...
    total_fifo_words=...
    payload_bytes_written=...
    total_bytes_written=...
    STATUS=OK|BAD
  
  Button behavior:
  - from IDLE hold 3s to START
  - from RECORDING hold 3s to STOP
  - from ERROR hold 3s to clear then IDLE

  Note: cannot use builtin LED as it has same GPIO as SDCS on Xiao board

  references and IA usage: 
  This firmware was developed by the author for the MSc thesis project.
  Some part of the code has been inspired by Arduino IDE examples and official hardware
  documentation and examples provided in their official repo. :
  - https://github.com/STMicroelectronics/STMems_Standard_C_drivers
  - https://wiki.seeedstudio.com/xiao_esp32s3_getting_started/
  AI tools were used to explain some parts of the doc, to support debugging and throubleshoot,
  refactoring, and exploration of relevant libraries or tools.
  All code was reviewed and verified by the author
*/

#include <Wire.h>
#include <SPI.h>
#define DISABLE_FS_H_WARNING
#include "SdFat.h"
#include <Adafruit_LSM6DSO32.h>

SPIClass sdSPI(FSPI);
SdFat32 sd;
File32 logFile;

//cf. xiao esp32s3 pin map
constexpr int PIN_BTN = 0;
constexpr int PIN_IMU_SDA = 5;
constexpr int PIN_IMU_SCL = 6;
constexpr int PIN_SD_CS = 21;
constexpr int PIN_SD_SCK = 7;
constexpr int PIN_SD_MISO = 8;
constexpr int PIN_SD_MOSI = 9;

//settings
static const uint32_t BUTTON_HOLD_MS = 3000;
static const uint32_t HEARTBEAT_MS = 5000;

static const size_t RING_BYTES = 2 * 1024 * 1024; //against SD latency

//ST datasheet: FIFO size = 512 words of 7 bytes: 3584 bytes (3072 payload)

static const size_t FIFO_WORD_BYTES = 7; //cf. ST datasheet: 7 byte (1 TAG + 6 DATA): accel/gyro(x,y,z) = 3x 16-bit 
static const uint16_t FIFO_BURST_WORDS = 64; //max nb of FIFO words to get in one I2C burst 
static const size_t FIFO_BURST_BYTES = FIFO_BURST_WORDS * FIFO_WORD_BYTES; //size of each raw FIFO burst (to fit Wire.setBufferSize(512))
static const uint16_t FIFO_WTM_WORDS = 256; //threshold for FIFO reading: half of FIFO occupied (384 is stable too)

static const uint32_t SD_SPI_HZ = 8000000; //stable
static const size_t SD_CHUNK_BYTES = 4096;
static const uint16_t FLUSH_EVERY_CHUNKS = 16; //sync every 16*4096=65536 bytes (5.5s at current stream rate)
static const uint32_t TEMPLATE_FILE_BYTES = 128UL * 1024UL * 1024UL; //enough for 2h sessions
static const uint32_t MAX_FOOTER_BYTES = 1024;
uint32_t maxPayloadBytes = 0;
uint32_t dataStartPos = 0; //file offset where binary payload begins


//LSM6DSO32 registers
static const uint8_t IMU_ADDR = 0x6A;
static const uint8_t REG_WHO_AM_I = 0x0F;
static const uint8_t REG_CTRL3_C = 0x12; 
static const uint8_t REG_FIFO_CTRL1 = 0x07; //watermark threshold
static const uint8_t REG_FIFO_CTRL2 = 0x08; //watermark threshold
static const uint8_t REG_FIFO_CTRL3 = 0x09; //batch rates for gyro and accel (0111 = 833Hz)
static const uint8_t REG_FIFO_CTRL4 = 0x0A; //timestamp and FIFO mode bits (DEC_TS_BATCH=11 = /32; FIFO_MODE=110 = continuous)
static const uint8_t REG_FIFO_STATUS1 = 0x3A;
static const uint8_t REG_FIFO_STATUS2 = 0x3B;
static const uint8_t REG_FIFO_DATA_OUT_TAG = 0x78; //start adr. of FIFO output stream

//timestamp registers according to datasheet
static const uint8_t REG_CTRL10_C = 0x19;
static const uint8_t CTRL10_C_TIMESTAMP_EN = (1 << 5); //25 µs per LSB
static const uint8_t DEC_TS_BATCH_1 = (1 << 6);
static const uint8_t DEC_TS_BATCH_8 = (2 << 6);
static const uint8_t DEC_TS_BATCH_32 = (3 << 6); //cf. ST datasheet: timestamp rate = max(accel rate, gyro rate)/32.
// static const uint8_t REG_TIMESTAMP2 = 0x42;
static const uint8_t REG_INTERNAL_FREQ_FINE = 0x63; //report diff in % between said ODR/timestamp rate and typical one (0.15% steps)
static const uint8_t CTRL3_C_BDU = (1 << 6);
static const uint8_t CTRL3_C_IF_INC = (1 << 2);
static const uint8_t FS2_OVR_IA = (1 << 6); //FIFO flag when FIFO filled
static const uint8_t FIFO_MODE_BYPASS = 0x00;
static const uint8_t FIFO_MODE_CONTINUOUS = 0x06;
static const uint8_t BDR_833 = 0x07;

//state
Adafruit_LSM6DSO32 so32;

enum Mode { MODE_IDLE, MODE_RECORDING, MODE_ERROR };
Mode mode = MODE_IDLE;

//ring buffer in PSRAM
uint8_t* ringBuf = nullptr;
size_t ringHead = 0;
size_t ringTail = 0;
size_t ringUsed = 0;

//SD chunk buffer
static uint8_t sdChunk[SD_CHUNK_BYTES];
static uint8_t fifoBurst[FIFO_BURST_BYTES];

//error counters
uint32_t fifoOverruns = 0;
uint32_t ringOverflows = 0;
uint32_t sdWriteFailures = 0;
uint32_t i2cReadFailures = 0;
uint64_t totalFifoWords = 0;
uint64_t totalBytesWritten = 0;

//button state
bool btnDown = false;
bool btnFired = false;
uint32_t btnT0 = 0;

//timestamp
uint8_t freqFine = 0;

enum ErrorReason {
  ERR_NONE,
  ERR_I2C_READ,
  ERR_SD_WRITE,
  ERR_RING_OVERFLOW,
  ERR_FIFO_OVERRUN,
  ERR_SD_INIT,
  ERR_IMU_INIT,
  ERR_PREALLOC_FULL
};

ErrorReason lastError = ERR_NONE;

uint16_t chunksSinceFlush = 0;

//button helper ---
static bool btnPressed() {
  return digitalRead(PIN_BTN) == LOW;
}

static bool buttonHoldEvent(uint32_t holdMs) {
  if (btnPressed()) {
    if (!btnDown) {
      btnDown = true;
      btnFired = false;
      btnT0 = millis();
    } else if (!btnFired && (millis() - btnT0 >= holdMs)) {
      btnFired = true;
      return true;
    }
  } else {
    btnDown = false;
    btnFired = false;
  }
  return false;
}

//ring helpers ---
static size_t ringFree() {
  return RING_BYTES - ringUsed;
}

static bool ringPush(const uint8_t* data, size_t n) {
  if (n > ringFree()) return false;

  size_t first = min(n, RING_BYTES - ringHead);
  memcpy(ringBuf + ringHead, data, first);
  memcpy(ringBuf, data + first, n - first);

  ringHead = (ringHead + n) % RING_BYTES;
  ringUsed += n;
  return true;
}

static size_t ringPop(uint8_t* out, size_t n) {
  n = min(n, ringUsed);

  size_t first = min(n, RING_BYTES - ringTail);
  memcpy(out, ringBuf + ringTail, first);
  memcpy(out + first, ringBuf, n - first);

  ringTail = (ringTail + n) % RING_BYTES;
  ringUsed -= n;
  return n;
}

// ---------------- IMU helpers ----------------
static bool imuWrite(uint8_t reg, uint8_t val) {
  Wire.beginTransmission(IMU_ADDR);
  Wire.write(reg);
  Wire.write(val);
  return (Wire.endTransmission() == 0);
}

static bool imuRead(uint8_t reg, uint8_t* dst, size_t n) {
  Wire.beginTransmission(IMU_ADDR);
  Wire.write(reg);
  if (Wire.endTransmission(false) != 0) return false;

  size_t got = Wire.requestFrom((int)IMU_ADDR, (int)n);
  if (got != n) return false;

  for (size_t i = 0; i < n; i++) dst[i] = Wire.read();
  return true;
}

static bool imuReadRetry(uint8_t reg, uint8_t* dst, size_t n, int tries = 5) {
  for (int k = 0; k < tries; k++) {
    if (imuRead(reg, dst, n)) return true;
    delay(2);
  }
  return false;
}

static uint16_t fifoWordsAvailable(uint8_t* status2_out = nullptr) {
  /*
  cf. ST datasheet: DIFF_FIFO across REG_FIFO_STATUS1 and REG_FIFO_STATUS2 gives number of unread FIFO words.
  */
  uint8_t s[2] = {0, 0};
  if (!imuReadRetry(REG_FIFO_STATUS1, s, 2)) {
    i2cReadFailures++;
    lastError = ERR_I2C_READ;
  // Serial.println("WARN: fifoWordsAvailable I2C read failed");
    return 0;
  }
  if (status2_out) *status2_out = s[1];
  return ((uint16_t)(s[1] & 0x03) << 8) | s[0];
}

static bool configureImuFifo833() {
  uint8_t who = 0;
  if (!imuReadRetry(REG_WHO_AM_I, &who, 1)) return false;
  if (who != 0x6C) return false;

  uint8_t c3 = 0;
  if (!imuReadRetry(REG_CTRL3_C, &c3, 1)) return false;
  c3 |= (CTRL3_C_BDU | CTRL3_C_IF_INC);
  if (!imuWrite(REG_CTRL3_C, c3)) return false;

  //timestamp
  uint8_t c10 = 0;
  if (!imuReadRetry(REG_CTRL10_C, &c10, 1)) return false;
  c10 |= CTRL10_C_TIMESTAMP_EN;
  if (!imuWrite(REG_CTRL10_C, c10)) return false;

  if (!imuWrite(REG_FIFO_CTRL1, (uint8_t)(FIFO_WTM_WORDS & 0xFF))) return false;
  if (!imuWrite(REG_FIFO_CTRL2, (uint8_t)((FIFO_WTM_WORDS >> 8) & 0x01))) return false;

  uint8_t fifo_ctrl3 = (BDR_833 << 4) | (BDR_833);
  if (!imuWrite(REG_FIFO_CTRL3, fifo_ctrl3)) return false;

  //enable timestamp batching every 32 sample period
  if (!imuWrite(REG_FIFO_CTRL4, DEC_TS_BATCH_32 | FIFO_MODE_CONTINUOUS)) return false;

  return true;
}

//keep timestamp batching configured after FIFO reset
static void fifoResetHard() {
  /*
  Standard FIFO reset by ST ('Bypass mode is also used to reset the FIFO when in FIFO mode.')
  */
  imuWrite(REG_FIFO_CTRL4, DEC_TS_BATCH_32 | FIFO_MODE_BYPASS);
  delay(5);
  imuWrite(REG_FIFO_CTRL4, DEC_TS_BATCH_32 | FIFO_MODE_CONTINUOUS);
  delay(5);
}

static void stopImuGeneration() {
  so32.setAccelDataRate(LSM6DS_RATE_SHUTDOWN);
  so32.setGyroDataRate(LSM6DS_RATE_SHUTDOWN);
  imuWrite(REG_FIFO_CTRL3, 0x00);
  delay(5);
}

// ---------------- SD helpers ----------------
static void printU64(File32& f, uint64_t v) {
  char buf[32];
  snprintf(buf, sizeof(buf), "%llu", (unsigned long long)v);
  f.print(buf);
}

static bool mountSD() {
  pinMode(PIN_SD_CS, OUTPUT);
  digitalWrite(PIN_SD_CS, HIGH);

  sdSPI.begin(PIN_SD_SCK, PIN_SD_MISO, PIN_SD_MOSI, PIN_SD_CS);

  SdSpiConfig cfg(
    PIN_SD_CS,
    DEDICATED_SPI,
    SD_SCK_MHZ(SD_SPI_HZ / 1000000),
    &sdSPI
  );

  return sd.begin(cfg);
}

static uint16_t nextPrefillIndex() {
  char fname[20];
  for (uint16_t n = 1; n < 65535; n++) {
    snprintf(fname, sizeof(fname), "PRE%04u.BIN", n);
    if (sd.exists(fname)) return n;
  }
  return 0;
}

static uint16_t nextLogIndex() {
  char fname[20];
  for (uint16_t n = 1; n < 65535; n++) {
    snprintf(fname, sizeof(fname), "LOG%04u.BIN", n);
    if (!sd.exists(fname)) return n;
  }
  return 0;
}

static bool writeExact(const uint8_t* data, size_t n) {
  size_t off = 0;
  int retries = 0;

  while (off < n && retries < 10) {
    size_t req = n - off;
    size_t w = logFile.write(data + off, req);

    if (w > 0) {
      off += w;
      retries = 0;
    } else {
      retries++;
      delay(5);
    }
  }

  if (off != n) {
    return false;
  }

  return true;
}



static bool writePayloadChunk(const uint8_t* data, size_t n) {
  if (totalBytesWritten + n > maxPayloadBytes) {
    // Serial.println("reserved payload area is full");
    lastError = ERR_PREALLOC_FULL;
    return false;
  }
  
  if (!writeExact(data, n)) {
    lastError = ERR_SD_WRITE;
    return false;
  }

  totalBytesWritten += n;

  chunksSinceFlush++;
  if (chunksSinceFlush >= FLUSH_EVERY_CHUNKS) {
    if (!logFile.sync()) {
      // Serial.println("sync failed");
      lastError = ERR_SD_WRITE;
      return false;
    }
    chunksSinceFlush = 0;
  }

  return true;
}


// ---------------- Error / status ----------------

static void abortRecordingToError() {
  stopImuGeneration();

  if (logFile.isOpen()) {
    logFile.sync();
    logFile.close();
  }

  mode = MODE_ERROR;
}

// ---------------- Start / stop ----------------
static bool startRecording() {
  //mount SD
  if (!mountSD()) {
  lastError = ERR_SD_INIT;
  return false;
}

  //init IMU
  Wire.begin(PIN_IMU_SDA, PIN_IMU_SCL);
  Wire.setClock(400000); //max
  Wire.setBufferSize(512);

  if (!so32.begin_I2C(IMU_ADDR)) {
  lastError = ERR_IMU_INIT;
  return false;
}

  so32.setAccelRange(LSM6DSO32_ACCEL_RANGE_32_G);
  so32.setGyroRange(LSM6DS_GYRO_RANGE_2000_DPS);
  so32.setAccelDataRate(LSM6DS_RATE_833_HZ);
  so32.setGyroDataRate(LSM6DS_RATE_833_HZ);

  //configure fifo
  if (!configureImuFifo833()) {
  lastError = ERR_IMU_INIT;
  return false;
}
  if (!imuReadRetry(REG_INTERNAL_FREQ_FINE, &freqFine, 1)) {
  lastError = ERR_IMU_INIT;
  return false;
}

// reset session state
ringHead = ringTail = ringUsed = 0;
fifoOverruns = 0;
ringOverflows = 0;
sdWriteFailures = 0;
i2cReadFailures = 0;
totalFifoWords = 0;
totalBytesWritten = 0;
chunksSinceFlush = 0;
dataStartPos = 0;

// find a prefilled file
uint16_t preIdx = nextPrefillIndex();
if (preIdx == 0) {
  // Serial.println("No PRExxxx.BIN file available");
  lastError = ERR_SD_INIT;
  return false;
}

char preName[20];
snprintf(preName, sizeof(preName), "PRE%04u.BIN", preIdx);

//choose next log name
uint16_t logIdx = nextLogIndex();
if (logIdx == 0) {
  // Serial.println("No LOG filename available");
  lastError = ERR_SD_INIT;
  return false;
}

char logName[20];
snprintf(logName, sizeof(logName), "LOG%04u.BIN", logIdx);

// rename PRExxxx.BIN -> LOGxxxx.BIN
if (!sd.rename(preName, logName)) {
  // Serial.println("rename PRE -> LOG failed");
  lastError = ERR_SD_WRITE;
  return false;
}

//open the renamed file without truncating
if (!logFile.open(logName, O_RDWR)) {
  // Serial.println("Failed to open renamed log file");
  lastError = ERR_SD_INIT;
  return false;
}

//sanity check: make sure it really is the expected prefilled size
uint64_t fsize = logFile.fileSize();
if (fsize != TEMPLATE_FILE_BYTES) {
  // Serial.print("Unexpected template file size");
  lastError = ERR_SD_WRITE;
  return false;
}

// overwrite from start
if (!logFile.seekSet(0)) {
  // Serial.println("seekSet(0) failed");
  lastError = ERR_SD_WRITE;
  return false;
}

// write header
logFile.println("LSM6DSO32_FIFO_RAW");
logFile.println("TIMESTAMP_LSB_US_NOMINAL=25");
logFile.print("INTERNAL_FREQ_FINE="); logFile.println((int8_t)freqFine);
logFile.println("TIMESTAMP_EN=1");
logFile.println("DEC_TS_BATCH=32");
logFile.println("ACCEL_FS_G=32");
logFile.println("GYRO_FS_DPS=2000");
logFile.println("ODR_HZ=833");
logFile.println("FIFO_WORD=TAG(1)+DATA(6)");
logFile.print("RING_BYTES="); logFile.println((uint32_t)RING_BYTES);
logFile.print("TEMPLATE_FILE_BYTES="); logFile.println((uint32_t)TEMPLATE_FILE_BYTES);
logFile.println("ENDHDR");

if (!logFile.sync()) {
  // Serial.println("header sync failed");
  lastError = ERR_SD_WRITE;
  return false;
}

dataStartPos = (uint32_t)logFile.position();

if (dataStartPos + MAX_FOOTER_BYTES >= TEMPLATE_FILE_BYTES) {
  lastError = ERR_SD_WRITE;
  return false;
}

maxPayloadBytes = TEMPLATE_FILE_BYTES - dataStartPos - MAX_FOOTER_BYTES;

  fifoResetHard();
  mode = MODE_RECORDING;
  return true;
}

static void stopRecording() {
  stopImuGeneration();

  uint32_t t0 = millis();
  while (millis() - t0 < 1000) {
    uint8_t s2 = 0;
    uint16_t words = fifoWordsAvailable(&s2);
    if (s2 & FS2_OVR_IA) fifoOverruns++;  //check for overwritten unread data
    if (words == 0) break;

    uint16_t n = min<uint16_t>(words, FIFO_BURST_WORDS);
    size_t bytes = (size_t)n * FIFO_WORD_BYTES;

    if (!imuReadRetry(REG_FIFO_DATA_OUT_TAG, fifoBurst, bytes)) {
      i2cReadFailures++;
      break;
    }

    totalFifoWords += n;

    if (!ringPush(fifoBurst, bytes)) {
      ringOverflows++;
      break;
    }
  }

  while (ringUsed > 0) {
    size_t got = ringPop(sdChunk, min((size_t)SD_CHUNK_BYTES, ringUsed));
    if (!writePayloadChunk(sdChunk, got)) {
      sdWriteFailures++;
      break;
    }
  }

// position for Footer after the last data byte
  uint32_t footerPos = dataStartPos + (uint32_t)totalBytesWritten;
  if (!logFile.seekSet(footerPos)) {
    Serial.println("Seek to footer failed");
  }

  logFile.println();
  logFile.println("FOOTER");
  logFile.print("fifo_overruns=");     logFile.println(fifoOverruns);
  logFile.print("ring_overflows=");    logFile.println(ringOverflows);
  logFile.print("sd_write_failures="); logFile.println(sdWriteFailures);
  logFile.print("i2c_read_failures="); logFile.println(i2cReadFailures);
  logFile.print("total_fifo_words=");  
  printU64(logFile, totalFifoWords);
  logFile.println();
    logFile.print("payload_bytes_written=");
  printU64(logFile, totalBytesWritten);
  logFile.println();

  logFile.print("total_bytes_written="); 
  printU64(logFile, totalBytesWritten);
  logFile.println();

bool ok =
  (fifoOverruns == 0) &&
  (ringOverflows == 0) &&
  (sdWriteFailures == 0) &&
  (i2cReadFailures == 0);

logFile.print("STATUS="); logFile.println(ok ? "OK" : "BAD");

//TRUNCATE and SYNC
  logFile.sync(); 
  logFile.close();

  if (ok) {
    mode = MODE_IDLE;
  } else {
    abortRecordingToError();
  }
}

// ---------------- Service loop ----------------
static void serviceRecording() {
  while (true) { //continuous polling
    uint8_t s2 = 0;
    uint16_t words = fifoWordsAvailable(&s2); //check how many unread wait in FIFO

    if (s2 & FS2_OVR_IA) { //check for everwritten unread
  fifoOverruns++;
  lastError = ERR_FIFO_OVERRUN;
}
    if (words == 0) break;

    uint16_t n = min<uint16_t>(words, FIFO_BURST_WORDS);
    size_t bytes = (size_t)n * FIFO_WORD_BYTES; //to read

    if (ringFree() < bytes) break;

    if (!imuReadRetry(REG_FIFO_DATA_OUT_TAG, fifoBurst, bytes)) { //reads up to FIFO_BURST_WORDS
      i2cReadFailures++;
      lastError = ERR_I2C_READ;
      abortRecordingToError();
      return;
    }

    totalFifoWords += n;

    if (!ringPush(fifoBurst, bytes)) {  //push raw data to ring buffer
      ringOverflows++;
      lastError = ERR_RING_OVERFLOW;
      break;
    }
  }

  while (ringUsed >= SD_CHUNK_BYTES) {  //if enough data in ring, pops 4 KiB to write in SD
    size_t got = ringPop(sdChunk, SD_CHUNK_BYTES);
    if (!writePayloadChunk(sdChunk, got)) {
      sdWriteFailures++;
      abortRecordingToError();
      return;
    }
  }
}

void setup() {
  ringBuf = (uint8_t*)ps_malloc(RING_BYTES);
  if (!ringBuf) {
    // Serial.println("ERROR: ps_malloc failed");
    lastError = ERR_RING_OVERFLOW;
    abortRecordingToError();
    return;
  }
  mode = MODE_IDLE;
}

void loop() {
  if (mode == MODE_ERROR) {
    if (buttonHoldEvent(BUTTON_HOLD_MS)) {
      mode = MODE_IDLE;
    }
    delay(10);
    return;
  }

  if (buttonHoldEvent(BUTTON_HOLD_MS)) {
    if (mode == MODE_IDLE) {
      if (!startRecording()) {
        abortRecordingToError();
      }
    } else if (mode == MODE_RECORDING) {
      stopRecording();
    }
  }

  if (mode == MODE_RECORDING) {
    serviceRecording();
    if (mode == MODE_ERROR) return;
  } 
}