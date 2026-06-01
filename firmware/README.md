# IMU Data Logger

This folder contains the firmware and SDcard preparation script used for the racket-mounted imu logger developed for this thesis.
The logger records the raw FIFO stream of an Adafruit LSM6DSO32 IMU using a XIAO ESP32S3 and a microSD card.
The data is written as .BIN payload inside preallocated files.

## Hardware

* Seeed Studio XIAO ESP32S3
* Adafruit LSM6DSO32 IMU, connected over I2C
* XIAO ESP32S3 Sense microSD extension, connected over SPI
* Hama microSD 32 GB (U1 / V10 / 100 MB/s)

## Preallocate SD files

Direct SD writing without preallocated files caused write failures during preliminary exp.
Even with retry logic, some SD writes returned 0 bytes and logger threw error.
The workaround used here is to fill the SD card in advance with zero-filled template files.
During recording, the logger renames one template file and overwrites it from the beginning.

## Workflow

Before recording, run this to create recording template:
```bash
python template_gen.py /sd_card
```
By default, script creates 100 files of 128 MiB.
Upload arduino sketch to XIAO ESP32S3.
In Arduino IDE, enable:
```text
Tools > PSRAM
```
The logger expects the SD card to already contain `PRE####.BIN` files.

On start, the logger:
1. finds the next available `PRE####.BIN` file
2. renames it to the next available `LOG####.BIN`
3. opens it without truncating
4. writes a text header
5. records raw LSM6DSO32 FIFO stream as bin payload

On stop, the logger:
1. stops IMU generation
2. drains remaining FIFO data
3. flushes ring buffer to SD
4. writes a text footer
5. closes the file

To start recording:
* Hold button for 3 seconds in `IDLE` mode: start recording
* Hold button for 3 seconds in `RECORDING` mode: stop recording
If error:
* Hold button for 3 seconds in `ERROR` mode: clear error and return to `IDLE`

## Data format

The file starts with a text header, followed by raw binary FIFO data, followed by a text footer.
The binary payload is the raw LSM6DSO32 FIFO stream:
```text
FIFO word = TAG(1 byte) + DATA(6 bytes)
```

Logger settings:
```text
Accelerometer range: +-32 g
Gyroscope range: +-2000 dps
Accelerometer ODR: 833 Hz
Gyroscope ODR: 833 Hz
Timestamp batching: enabled /32
FIFO word size: 7 bytes
SD write chunk: 4096 bytes
PSRAM ring buffer: 2 MiB
```

Example header:
```text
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
TEMPLATE_FILE_BYTES=134217728
ENDHDR
```

Example footer:
```text
FOOTER
fifo_overruns=...
ring_overflows=...
sd_write_failures=...
i2c_read_failures=...
total_fifo_words=...
payload_bytes_written=...
total_bytes_written=...
STATUS=OK
```
After recording, the sd card contains LOG000x.BIN.

## Notes
* built-in LED is not used because it shares same GPIO as SD card chip select pin on XIAO ESP32S3 Sense board
* recorded files must be decoded by a script mentioned in root README
