"""
Prefills the SD card with xCOUNT zero filled SIZE_MIB files.
    
This code is part of fix for following error: 
    When writing data to SD without preallocation, logger got write failures, 
        even with retry logic (10 retries). SD writes returned 0 bytes and launched ERROR mode.
    Note: exFAT + SdFat preAllocate() didn't seem to work on this card. 
    - SD card used: Hama µSD 32GB (U1 V10 100MB/s)

    use: python template_gen.py /path/sd_card

    output: The SD card is filled with COUNT preallocated file
            of size SIZE_MB ready to be used in recordings
"""


from pathlib import Path
import argparse

COUNT = 100
SIZE_MIB = 128
CHUNK_MIB = 1

def generate(path):
    size_bytes = SIZE_MIB * 1024 * 1024
    chunk = b"\x00" * (CHUNK_MIB * 1024 * 1024)

    path.mkdir(parents=True, exist_ok=True)

    for i in range(1, COUNT + 1):
        fname = Path(path) / f"PRE{i:04d}.BIN"
        print(f"Creating {fname} ({SIZE_MIB} MiB)")
        with open(fname, "wb") as f:
            written = 0
            while written < size_bytes:
                n = min(len(chunk), size_bytes - written)
                f.write(chunk[:n])
                written += n

    print("Done")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("path", type=str, help="path to the SD card")
    args = ap.parse_args()

    generate(Path(args.path))

if __name__ == "__main__":
    main()