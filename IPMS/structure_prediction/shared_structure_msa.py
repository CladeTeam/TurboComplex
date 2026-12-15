"""Validated, immutable per-complex MSA cache. Standard library only."""
from __future__ import annotations

import contextlib
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile

VERSION = 1


def atomic_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + f".{os.getpid()}.tmp")
    temp.write_text(json.dumps(data, indent=2) + "\n")
    os.replace(temp, path)


@contextlib.contextmanager
def locked(path, blocking=True):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | (0 if blocking else fcntl.LOCK_NB))
        yield


def sequences(pair_dir):
    data = json.loads((pair_dir / "af3" / f"{pair_dir.name}.json").read_text())
    seqs = [entry["protein"]["sequence"] for entry in data["sequences"]]
    if len(seqs) != 2 or seqs[0] == seqs[1]:
        raise ValueError("This pipeline expects two distinct protein sequences")
    return seqs


def records(path):
    header, parts = None, []
    with Path(path).open() as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            if "\x00" in line:
                raise ValueError(f"MMseqs intermediate, not a text A3M: {path}")
            if line.startswith(">"):
                if header is not None:
                    if not parts:
                        raise ValueError(f"Empty A3M record: {path}")
                    yield header, "".join(parts)
                header, parts = line[1:], []
            elif header is None:
                raise ValueError(f"Not FASTA/A3M: {path}")
            else:
                parts.append(line)
        if header is not None:
            if not parts:
                raise ValueError(f"Truncated A3M: {path}")
            yield header, "".join(parts)


def aligned(seq):
    return "".join(c for c in seq if not c.islower())


def validate(path, sequence):
    count = 0
    for _, seq in records(path):
        if count == 0 and seq != sequence:
            raise ValueError(f"Query sequence mismatch: {path}")
        if len(aligned(seq)) != len(sequence) or any(not (c.isascii() and (c.isalpha() or c == "-")) for c in seq):
            raise ValueError(f"Invalid alignment width/characters: {path}")
        count += 1
    if not count:
        raise ValueError(f"Empty alignment: {path}")
    return count


def validate_bundle(directory, seqs, paired):
    counts = []
    for i, sequence in enumerate(seqs):
        validate(directory / str(i) / "non_pairing.a3m", sequence)
        if paired:
            counts.append(validate(directory / str(i) / "pairing.a3m", sequence))
    if paired and len(set(counts)) != 1:
        raise ValueError(f"Paired alignment rows differ: {directory}")


def split_multimer(source, dest, seqs):
    """Split ColabFold's combined alignment, retaining synchronized paired rows."""
    first = Path(source).open().readline().strip()
    expected = "#" + ",".join(str(len(s)) for s in seqs) + "\t1,1"
    if first != expected:
        raise ValueError(f"Unexpected multimer header {first!r}; expected {expected!r}")
    lengths = [len(s) for s in seqs]
    with contextlib.ExitStack() as stack:
        unpaired, paired = [], []
        for i, sequence in enumerate(seqs):
            (dest / str(i)).mkdir(parents=True, exist_ok=True)
            for handles, name in [(unpaired, "non_pairing"), (paired, "pairing")]:
                f = stack.enter_context((dest / str(i) / f"{name}.a3m").open("w"))
                f.write(f">query\n{sequence}\n")
                handles.append(f)
        section = None
        count = 0
        for row, (header, seq) in enumerate(records(source)):
            if row == 0 and seq != "".join(seqs):
                raise ValueError(f"Multimer query mismatch: {source}")
            if len(aligned(seq)) != sum(lengths):
                raise ValueError(f"Multimer alignment width mismatch: {source}")
            # Lowercase insertions belong to the preceding aligned column.
            chunks = [[], []]
            col = 0
            for char in seq:
                if not char.islower():
                    col += 1
                idx = 0 if col <= lengths[0] else 1
                chunks[idx].append(char)
            chunks = ["".join(x) for x in chunks]
            if header in ("101", "102"):
                section = int(header) - 101
                if aligned(chunks[section]) != seqs[section]:
                    raise ValueError(f"Unpaired query mismatch: {source}")
                continue
            if row == 0:
                continue
            if section is None:
                tokens = header.split()
                if len(tokens) != 2:
                    raise ValueError(f"Invalid paired header: {header}")
                for i, f in enumerate(paired):
                    # Same row suffix on both chains, as in Protenix's converter.
                    f.write(f">UniRef100_{tokens[i]}_{row}\n{chunks[i]}\n")
            else:
                unpaired[section].write(f">{header}\n{chunks[section]}\n")
            count += 1
    validate_bundle(dest, seqs, True)


class SharedMSA:
    def __init__(self, runner):
        self.runner = runner
        self.args = runner.args
        self.root = Path(self.args.shared_msa_root or (runner.root / "shared_msa"))
        roots = [runner.result_root, *sorted(runner.root.glob("structure_results*"))]
        roots += [Path(x) for x in self.args.msa_reuse_root]
        self.reuse_roots = list(dict.fromkeys(roots))

    def directory(self, pair):
        seqs = sequences(pair)
        key = hashlib.sha256(json.dumps([VERSION, seqs, self.args.msa_db_root,
                self.args.msa_db1, self.args.msa_db3]).encode()).hexdigest()[:20]
        return self.root / pair.name / key

    def existing(self, folder, seqs, need_paired):
        for name in (["paired", "unpaired"] if not need_paired else ["paired"]):
            ready = folder / name / "ready.json"
            try:
                info = json.loads(ready.read_text())
                if info["sequences"] != seqs:
                    continue
                validate_bundle(ready.parent, seqs, info["paired"])
                return ready.parent
            except (OSError, ValueError, KeyError):
                pass
        return None

    def import_old(self, pair, seqs, dest, need_paired):
        # Prefer the complete Protenix multimer, which also has unpaired MSAs.
        for root in self.reuse_roots:
            base = root / "protenix" / pair.name / "msa"
            for chain0 in sorted(base.glob("**/0/non_pairing.a3m")):
                source = chain0.parent.parent
                try:
                    validate_bundle(source, seqs, True)
                except (OSError, ValueError):
                    continue
                for i in range(2):
                    (dest / str(i)).mkdir(exist_ok=True)
                    for name in ["non_pairing.a3m", "pairing.a3m"]:
                        shutil.copy2(source / str(i) / name, dest / str(i) / name)
                return True, str(source)
            # Recover a completed search interrupted before splitting.
            for source in base.glob(f"**/{pair.name}.a3m"):
                try:
                    split_multimer(source, dest, seqs)
                    return True, str(source)
                except (OSError, ValueError):
                    continue
        if need_paired:
            return None
        found = {}
        for root in self.reuse_roots:
            for model in ("boltz", "chai1", "af3", "openfold3", "protenix"):
                base = root / model / pair.name / "msa"
                for source in base.glob("**/*.a3m"):
                    if source.name == "pairing.a3m":
                        continue
                    try:
                        query = next(records(source))[1]
                        if query not in seqs:
                            continue
                        i = seqs.index(query)
                        if i in found:
                            continue
                        validate(source, query)
                        found[i] = source
                    except (OSError, ValueError, StopIteration):
                        continue
                    if len(found) == len(seqs):
                        for i, path in found.items():
                            (dest / str(i)).mkdir(exist_ok=True)
                            shutil.copy2(path, dest / str(i) / "non_pairing.a3m")
                        return False, [str(found[i]) for i in range(2)]
        return None

    def ensure(self, pair, gpu, need_paired):
        seqs = sequences(pair)
        folder = self.directory(pair)
        with locked(folder / ".lock"):
            cached = self.existing(folder, seqs, need_paired)
            if cached:
                print(f"[msa reused] {pair.name}: {cached}", flush=True)
                return cached
            staging = Path(tempfile.mkdtemp(prefix="import-", dir=folder))
            imported = self.import_old(pair, seqs, staging, need_paired)
            if imported:
                paired, source = imported
                print(f"[msa imported] {pair.name}: {source}", flush=True)
            else:
                if self.args.no_search_msa:
                    raise RuntimeError(f"No validated {'paired ' if need_paired else ''}MSA for {pair.name}; search disabled")
                # A successful prior search can survive an interrupted conversion.
                successes = sorted(folder.glob("search-*/search.ok"))
                if successes:
                    search_dir = successes[-1].parent
                else:
                    search_dir = Path(tempfile.mkdtemp(prefix="search-", dir=folder))
                    fasta = search_dir / "query.fasta"
                    fasta.write_text(f">{pair.name}\n{':'.join(seqs)}\n")
                    cmd = self.runner.colabfold_prefix() + [str(fasta), self.args.msa_db_root,
                        str(search_dir / "raw"), "--db1", self.args.msa_db1,
                        "--db3", self.args.msa_db3, "--db-load-mode", "2",
                        "--threads", str(self.args.msa_threads)]
                    if self.args.use_msa_gpu:
                        cmd += ["--gpu", "1"]
                    print(f"[msa search] {pair.name} gpu={gpu} (one multimer search for all pending models)", flush=True)
                    rc = self.runner.run_logged(cmd, self.runner.env_for(gpu), search_dir / "search.log")
                    if rc:
                        raise RuntimeError(f"ColabFold failed ({rc}); see {search_dir / 'search.log'}")
                    (search_dir / "search.ok").write_text("0\n")
                raw = search_dir / "raw"
                candidates = list(raw.glob(f"{pair.name}.a3m")) or list(raw.glob("*.a3m"))
                errors = []
                for source in candidates:
                    try:
                        split_multimer(source, staging, seqs)
                        break
                    except (OSError, ValueError) as exc:
                        errors.append(str(exc))
                else:
                    # Keep raw files, but do not let invalid search output poison resume.
                    (search_dir / "search.ok").rename(search_dir / "search.invalid")
                    raise RuntimeError(f"No valid multimer A3M in {raw}: {errors}")
                paired, source = True, str(source)
            validate_bundle(staging, seqs, paired)
            atomic_json(staging / "ready.json", {"version": VERSION, "sequences": seqs,
                        "paired": paired, "source": source})
            destination = folder / ("paired" if paired else "unpaired")
            if destination.exists():
                destination.rename(folder / (destination.name + ".invalid-" + staging.name))
            staging.rename(destination)
            return destination
