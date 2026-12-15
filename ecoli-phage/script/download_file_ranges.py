#!/usr/bin/env python3
"""Download a file via HTTP range requests with parallel resume support."""

import argparse
import math
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Tuple


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Download a URL with parallel ranged requests and resume incomplete parts."
    )
    p.add_argument("--url", required=True, help="Source URL")
    p.add_argument("--output", required=True, help="Final output file")
    p.add_argument("--size", required=True, type=int, help="Expected total byte size")
    p.add_argument("--offset", type=int, default=0, help="Global byte offset for the requested range")
    p.add_argument("--parts", type=int, default=8, help="Parallel part count")
    p.add_argument("--max-rounds", type=int, default=20, help="Maximum resume rounds")
    p.add_argument("--insecure", action="store_true", help="Pass -k to curl")
    return p.parse_args()


def expected_ranges(total_size: int, parts: int) -> List[Tuple[int, int]]:
    chunk = math.ceil(total_size / parts)
    ranges: List[Tuple[int, int]] = []
    for i in range(parts):
        start = i * chunk
        end = min(total_size - 1, (i + 1) * chunk - 1)
        ranges.append((start, end))
    return ranges


def part_complete(path: Path, expected_size: int) -> bool:
    return path.exists() and path.stat().st_size == expected_size


def assemble(parts_dir: Path, output_path: Path, parts: int) -> None:
    tmp_output = output_path.with_suffix(output_path.suffix + ".partial")
    with tmp_output.open("wb") as out_handle:
        for i in range(parts):
            part_path = parts_dir / f"part_{i:02d}"
            with part_path.open("rb") as in_handle:
                shutil.copyfileobj(in_handle, out_handle, length=1024 * 1024)
    tmp_output.replace(output_path)


def main() -> int:
    args = parse_args()

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    parts_dir = output_path.parent / f"{output_path.name}.parts"
    parts_dir.mkdir(parents=True, exist_ok=True)

    ranges = expected_ranges(args.size, args.parts)

    for round_idx in range(1, args.max_rounds + 1):
        procs: List[Tuple[int, int, int, Path, object, object]] = []
        started = 0
        for i, (start, end) in enumerate(ranges):
            expected_size = end - start + 1
            part_path = parts_dir / f"part_{i:02d}"
            current_size = part_path.stat().st_size if part_path.exists() else 0
            if current_size > expected_size:
                part_path.unlink()
                current_size = 0
            if current_size == expected_size:
                continue

            resume_start = args.offset + start + current_size
            resume_end = args.offset + end
            file_handle = part_path.open("ab")
            cmd = ["curl"]
            if args.insecure:
                cmd.append("-k")
            cmd.extend(
                [
                    "-L",
                    "--fail",
                    "-sS",
                    "--connect-timeout",
                    "30",
                    "--speed-limit",
                    "1024",
                    "--speed-time",
                    "60",
                    "-r",
                    f"{resume_start}-{resume_end}",
                    args.url,
                ]
            )
            print(
                f"round {round_idx}: start part {i+1}/{args.parts} "
                f"global={resume_start}-{resume_end} current={current_size} expected={expected_size}",
                flush=True,
            )
            proc = subprocess.Popen(cmd, stdout=file_handle, stderr=subprocess.PIPE)
            procs.append((i, current_size, expected_size, part_path, proc, file_handle))
            started += 1

        if started == 0:
            break

        progressed = False
        failures = 0
        for i, before_size, expected_size, part_path, proc, file_handle in procs:
            stderr = proc.communicate()[1].decode("utf-8", errors="replace").strip()
            file_handle.close()
            after_size = part_path.stat().st_size if part_path.exists() else 0
            if after_size > expected_size:
                part_path.unlink(missing_ok=True)
                after_size = 0
                stderr = f"{stderr}\nDownloaded more than expected; discarded oversized part.".strip()
            delta = after_size - before_size
            progressed = progressed or delta > 0
            if proc.returncode != 0 and after_size != expected_size:
                failures += 1
            print(
                f"round {round_idx}: finish part {i+1}/{args.parts} "
                f"rc={proc.returncode} size={after_size}/{expected_size}",
                flush=True,
            )
            if stderr:
                print(f"round {round_idx}: stderr part {i+1}: {stderr}", flush=True)

        complete = sum(
            1
            for i, (start, end) in enumerate(ranges)
            if part_complete(parts_dir / f"part_{i:02d}", end - start + 1)
        )
        print(f"round {round_idx}: completed parts {complete}/{args.parts}", flush=True)

        if complete == args.parts:
            break
        if not progressed and failures:
            print("No forward progress in this round; aborting.", file=sys.stderr)
            return 1

    for i, (start, end) in enumerate(ranges):
        expected_size = end - start + 1
        part_path = parts_dir / f"part_{i:02d}"
        if not part_complete(part_path, expected_size):
            print(
                f"Part {i+1}/{args.parts} incomplete: "
                f"{part_path.stat().st_size if part_path.exists() else 0}/{expected_size}",
                file=sys.stderr,
            )
            return 1

    assemble(parts_dir, output_path, args.parts)
    final_size = output_path.stat().st_size
    print(f"assembled {output_path} size={final_size}", flush=True)
    if final_size != args.size:
        print(f"Final size mismatch: expected {args.size}, got {final_size}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
