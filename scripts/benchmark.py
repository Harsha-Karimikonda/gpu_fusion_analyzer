"""Measure tensor fusion in one CUDA container."""
import argparse
import csv
import hashlib
import json
import os
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter_ns

import torch
import torch.distributed as dist

SIZES = tuple(2**power for power in range(12, 25))
COUNTS = (2, 4, 8, 16, 32)
STRATEGIES = ("separate", "packed", "contiguous")
EXAMPLE = (64 * 1024, 8)
PHASES = ("pack", "communication", "unpack")


class Workload:
    def __init__(self, size, count, strategy, mode, rank, device):
        self.mode = mode
        self.strategy = strategy
        self.device = device
        self.elements = size // 4
        shape = (count, self.elements)
        h2d = mode == "h2d"
        source_args = {"pin_memory": True} if h2d else {"device": device}
        if strategy == "contiguous":
            source = torch.empty(shape, **source_args)
            destination = torch.empty(shape, device=device) if h2d else source
            self.flat_source = source.flatten()
            self.flat_destination = destination.flatten()
            self.source = list(source.unbind())
            self.destination = list(destination.unbind())
        else:
            self.source = [torch.empty(self.elements, **source_args) for _ in range(count)]
            self.destination = (
                [torch.empty(self.elements, device=device) for _ in range(count)]
                if h2d else self.source
            )
        if h2d and strategy == "packed":
            self.host_staging = torch.empty(count * self.elements, pin_memory=True)
            self.device_staging = torch.empty(count * self.elements, device=device)
        element = torch.arange(self.elements, device=device, dtype=torch.int32).remainder_(31)
        self.pattern = element.to(torch.float32)
        self.rank = rank

    def reset(self):
        for index, tensor in enumerate(self.source):
            tensor.copy_(self.pattern + 37 * index + 5 * self.rank)

    def verify(self):
        for index, tensor in enumerate(self.destination):
            expected = self.pattern + 37 * index
            if self.mode == "nccl":
                expected = expected * 2 + 5
            if not torch.equal(tensor, expected):
                return False
        return True

    def execute(self, instrument=False):
        phases = {}

        def boundary(name=None):
            torch.cuda.synchronize(self.device)
            now = perf_counter_ns()
            if name:
                phases[name] = (now - start) / 1000
            return now

        if instrument:
            start = boundary()
        if self.strategy == "packed":
            if self.mode == "nccl":
                packed = torch.cat(self.source)
            else:
                torch.cat(self.source, out=self.host_staging)
                packed = self.device_staging
            if instrument:
                start = boundary("pack")
        if self.mode == "nccl":
            if self.strategy == "separate":
                buffers = self.source
            elif self.strategy == "packed":
                buffers = (packed,)
            else:
                buffers = (self.flat_source,)
            pending = [dist.all_reduce(tensor, async_op=True) for tensor in buffers]
            for work in pending:
                work.wait()
        elif self.strategy == "separate":
            for dst, src in zip(self.destination, self.source):
                dst.copy_(src, non_blocking=True)
        elif self.strategy == "packed":
            packed.copy_(self.host_staging, non_blocking=True)
        else:
            self.flat_destination.copy_(self.flat_source, non_blocking=True)
        if instrument:
            start = boundary("communication")
        if self.strategy == "packed":
            for dst, src in zip(self.destination, packed.split(self.elements)):
                dst.copy_(src, non_blocking=True)
            if instrument:
                boundary("unpack")
        return phases


def run_case(size, count, mode, rank, device, warmups, samples):
    nccl = mode == "nccl"
    workloads = {
        strategy: Workload(size, count, strategy, mode, rank, device)
        for strategy in STRATEGIES
    }
    for strategy, workload in workloads.items():
        workload.reset()
        workload.execute()
        verified = torch.tensor(int(workload.verify()), device=device)
        if nccl:
            dist.all_reduce(verified, op=dist.ReduceOp.MIN)
        if not verified.item():
            raise RuntimeError(f"Incorrect result for {strategy} at {size} bytes x {count}")

    times = {strategy: [] for strategy in STRATEGIES}
    passes = ((False, warmups + samples), (True, min(30, samples)))
    for instrument, rounds in passes:
        for iteration in range(rounds):
            rotation = iteration % len(STRATEGIES)
            for strategy in STRATEGIES[rotation:] + STRATEGIES[:rotation]:
                workload = workloads[strategy]
                if nccl:
                    workload.reset()
                    torch.cuda.synchronize(device)
                    dist.barrier(device_ids=[device.index])
                    torch.cuda.synchronize(device)
                start = perf_counter_ns()
                phases = workload.execute(instrument)
                torch.cuda.synchronize(device)
                elapsed = (perf_counter_ns() - start) / 1000
                if instrument:
                    times[strategy].append([0, *(phases.get(phase, 0) for phase in PHASES)])
                elif iteration >= warmups:
                    times[strategy].append([elapsed, 0, 0, 0])
    rows = []
    for strategy, observations in times.items():
        metrics = torch.tensor(observations, dtype=torch.float64, device=device)
        if nccl:
            dist.all_reduce(metrics, op=dist.ReduceOp.MAX)
        for index, (elapsed, pack, communication, unpack) in enumerate(metrics.tolist()):
            phase_sample = index >= samples
            rows.append({
                "mode": mode, "tensor_bytes": size, "tensor_count": count,
                "logical_bytes": size * count, "strategy": strategy,
                "pass": "phase" if phase_sample else "end_to_end",
                "sample": index - samples if phase_sample else index,
                "latency_us": "" if phase_sample else elapsed,
                "pack_us": pack if phase_sample else "",
                "communication_us": communication if phase_sample else "",
                "unpack_us": unpack if phase_sample else "",
            })
    return rows


def capture(*args):
    try:
        return subprocess.check_output(args, text=True, stderr=subprocess.STDOUT).strip()
    except (OSError, subprocess.CalledProcessError) as exc:
        return str(exc)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("nccl", "h2d"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    nccl = args.mode == "nccl"
    world = int(os.environ.get("WORLD_SIZE", "1"))
    if world != (2 if nccl else 1) or torch.cuda.device_count() < world:
        parser.error("NCCL requires two local CUDA ranks. H2D requires one CUDA GPU.")
    rank = int(os.environ.get("LOCAL_RANK", "0"))
    device = torch.device("cuda", rank)
    torch.cuda.set_device(device)
    torch.set_num_threads(2)
    if nccl:
        dist.init_process_group("nccl", device_id=device)

    warmups, samples = (3, 9) if args.smoke else (20, 100)
    configs = [EXAMPLE]
    if not args.smoke:
        configs.extend((size, count) for size in SIZES for count in COUNTS if (size, count) != EXAMPLE)
    rows = []
    try:
        if rank == 0:
            args.output.mkdir(parents=True, exist_ok=True)
            metadata = {
                "started_utc": datetime.now(timezone.utc).isoformat(),
                "mode": args.mode, "smoke": args.smoke, "dtype": "float32", "world_size": world,
                "warmups": warmups, "samples": samples, "phase_samples": min(30, samples),
                "benchmark_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                "torch": torch.__version__, "cuda": torch.version.cuda,
                "nccl": torch.cuda.nccl.version() if nccl else None,
                "gpu_names": [torch.cuda.get_device_name(i) for i in range(world)],
                "nvidia_smi": capture("nvidia-smi"), "topology": capture("nvidia-smi", "topo", "-m"),
                "nccl_env": {key: value for key, value in os.environ.items() if key.startswith("NCCL_")},
            }
        for number, (size, count) in enumerate(configs, 1):
            rows.extend(run_case(size, count, args.mode, rank, device, warmups, samples))
            if rank == 0:
                print(f"[{number}/{len(configs)}] {count} x {size} bytes verified", flush=True)
        if rank == 0:
            with (args.output / "raw.csv").open("w", newline="") as file:
                writer = csv.DictWriter(file, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
            metadata["correctness"] = "passed"
            (args.output / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    finally:
        if nccl:
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
