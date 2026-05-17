#!/usr/bin/env python3
"""
Split consolidated xnas-itch OHLCV data into separate files per ETF symbol.
- Input is a CSV where the last column is the ETF symbol (header expected).
- Output one CSV per symbol named <SYMBOL>.csv, with the same columns except the symbol column.
- Streams the input and writes per-symbol outputs lazily to minimize memory use.
- Robustly handles occasional broken lines by accumulating until expected comma count is reached.
"""
from __future__ import annotations
import csv
import os
import sys
from typing import Dict, IO, List, Tuple

INPUT_DEFAULT = os.path.join("raw", "xnas", "xnas-itch-20240111-20250731.ohlcv-1m.csv")
DEST_DIR = os.path.join("raw", "etf", "utc_1m")


def sanitize_symbol(symbol: str) -> str:
    # Keep it simple: alnum, dash and underscore only
    return "".join(ch for ch in symbol if ch.isalnum() or ch in ("-", "_")).strip()


def open_writer(path: str, header_minus_symbol: List[str]) -> Tuple[IO[str], csv.writer]:
    f: IO[str] = open(path, "w", newline="", encoding="utf-8")
    w = csv.writer(f)
    if header_minus_symbol:
        w.writerow(header_minus_symbol)
    return f, w


def close_writers(writers: Dict[str, Tuple[IO[str], csv.writer]]) -> None:
    for fh, _w in writers.values():
        try:
            fh.flush()
            fh.close()
        except Exception:
            pass


def split_file(input_path: str) -> int:
    if not os.path.exists(input_path):
        print(f"ERROR: Input file not found: {input_path}", file=sys.stderr)
        return 2

    writers: Dict[str, Tuple[IO[str], csv.writer]] = {}
    counts: Dict[str, int] = {}

    with open(input_path, "r", newline="", encoding="utf-8") as f:
        # Read header raw and determine expected columns
        header_line = f.readline()
        if not header_line:
            print("ERROR: Empty input file", file=sys.stderr)
            return 3
        header = [h.strip() for h in header_line.rstrip("\r\n").split(",")]
        if len(header) < 2:
            print("ERROR: Could not parse header as CSV", file=sys.stderr)
            return 4
        expected_commas = len(header) - 1
        # Validate last column name
        last_col = header[-1].lower()
        if last_col != "symbol":
            print(
                f"WARNING: Last column is '{header[-1]}', expected 'symbol'. Proceeding anyway.",
                file=sys.stderr,
            )
        header_minus_symbol = header[:-1]

        # Stream rows, repairing occasional broken lines if present
        buffer = ""
        line_num = 1  # already read header
        for raw_line in f:
            line_num += 1
            raw_line = raw_line.rstrip("\r\n")
            if not raw_line:
                continue
            # Accumulate until we have the expected number of commas
            if buffer:
                buffer += "\n" + raw_line
            else:
                buffer = raw_line

            comma_count = buffer.count(",")
            if comma_count < expected_commas:
                # Need more lines to complete this record
                continue
            # If there are more commas than expected, we'll still split and take first N columns
            row = [c for c in buffer.split(",")]
            buffer = ""  # reset for the next record

            if len(row) < len(header):
                # Try to keep accumulating if possible (very unlikely to hit here given check above)
                # Skip malformed row
                print(
                    f"WARN: Malformed row at input line ~{line_num}, got {len(row)} cols, expected {len(header)}. Skipping.",
                    file=sys.stderr,
                )
                continue
            # Trim to header length if there are extras
            if len(row) > len(header):
                row = row[: len(header)]

            symbol = row[-1].strip()
            if not symbol:
                print(
                    f"WARN: Empty symbol at input line ~{line_num}. Skipping row.",
                    file=sys.stderr,
                )
                continue
            sym_file = sanitize_symbol(symbol)
            if not sym_file:
                print(
                    f"WARN: Non-sanitizable symbol '{symbol}' at line ~{line_num}. Skipping row.",
                    file=sys.stderr,
                )
                continue

            if sym_file not in writers:
                os.makedirs(DEST_DIR, exist_ok=True)
                out_path = os.path.join(DEST_DIR, f"{sym_file}.csv")
                # Avoid overwriting an open writer for the same symbol
                writers[sym_file] = open_writer(out_path, header_minus_symbol)
                counts[sym_file] = 0

            # Write row minus symbol
            writers[sym_file][1].writerow([col.strip() for col in row[:-1]])
            counts[sym_file] += 1

        # If buffer is left over (rare), try to flush it if valid
        if buffer:
            row = [c for c in buffer.split(",")]
            if len(row) >= len(header):
                symbol = row[-1].strip()
                sym_file = sanitize_symbol(symbol)
                if sym_file:
                    if sym_file not in writers:
                        os.makedirs(DEST_DIR, exist_ok=True)
                        out_path = os.path.join(DEST_DIR, f"{sym_file}.csv")
                        writers[sym_file] = open_writer(out_path, header_minus_symbol)
                        counts[sym_file] = 0
                    writers[sym_file][1].writerow([col.strip() for col in row[:-1]])
                    counts[sym_file] += 1
        # Close all writers
        close_writers(writers)

    # Summary
    if counts:
        syms_sorted = sorted(counts.items(), key=lambda x: x[0])
        print("Created files:")
        for sym, n in syms_sorted:
            print(f"  {sym}.csv  ({n} rows)")
        print(f"Total symbols: {len(counts)}")
        return 0
    else:
        print("No rows written; check input file format.", file=sys.stderr)
        return 5


def main(argv: List[str]) -> int:
    input_path = argv[1] if len(argv) > 1 else INPUT_DEFAULT
    return split_file(input_path)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))

