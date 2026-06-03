"""Benchmark suite for llm-quantizer."""
import torch
import json
from llm_quantizer import Pipeline, Config

def run_benchmarks():
    config = Config(enable_profiling=True)
    pipeline = Pipeline(config=config)
    info = torch.cuda.get_device_properties(0) if torch.cuda.is_available() else None
    print(f"Device: {info.name if info else 'CPU'}")
    results = pipeline.benchmark(sizes=[256, 512, 1024])
    for r in results:
        print(f"{r.operation} | {r.dtype} | {r.latency_ms:.2f}ms")
    with open("benchmark_results.json", "w") as f:
        json.dump([{"op": r.operation, "ms": r.latency_ms} for r in f], indent=2)

if __name__ == "__main__":
    run_benchmarks()
