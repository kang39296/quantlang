import collections
import contextlib
import fcntl
import gc
import importlib.metadata
import os
import signal
import subprocess
import threading
import time
import traceback
import uuid

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForCausalLM, BitsAndBytesConfig

from . import ROOT, PROTOCOL
from .environment import command
from .io import ShardStore, atomic_json, digest, event, load_json, record_key
from .prompts import tokenizer_for


@contextlib.contextmanager
def gpu_lock():
    with open(ROOT / "results/logs/gpu.lock", "a") as f:
        try:
            fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("Another quantlang GPU process is active")
        try:
            yield
        finally:
            fcntl.flock(f.fileno(), fcntl.LOCK_UN)


class Monitor:
    def __init__(self, log):
        self.log, self.stop = log, threading.Event()
        self.thread = threading.Thread(target=self.loop, daemon=True)

    def loop(self):
        while not self.stop.is_set():
            result = command(["nvidia-smi", "--query-gpu=timestamp,memory.used,memory.free,utilization.gpu,temperature.gpu,power.draw", "--format=csv,noheader,nounits"])
            event(self.log, kind="gpu_sample", **result)
            self.stop.wait(2)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *args):
        self.stop.set()
        self.thread.join(timeout=5)


def load_model(model_id, precision):
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU unavailable; no silent CPU/reference precision substitution")
    torch.manual_seed(42)
    np.random.seed(42)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    rev = load_json(ROOT / "manifests/access.json")["models"][model_id]["revision"]
    quant = None
    if precision != "fp16":
        quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type=precision,
                                   bnb_4bit_compute_dtype=torch.float16,
                                   bnb_4bit_use_double_quant=False)
    kwargs = dict(revision=rev, torch_dtype=torch.float16, device_map={"": 0},
                  attn_implementation="sdpa", trust_remote_code=False,
                  local_files_only=True, use_safetensors=True, low_cpu_mem_usage=True)
    if quant is not None:
        kwargs["quantization_config"] = quant
    model = AutoModelForCausalLM.from_pretrained(model_id, **kwargs).eval()
    model.config.use_cache = False
    if any(p.requires_grad for p in model.parameters()):
        model.requires_grad_(False)
    dtypes = collections.Counter(str(p.dtype) for p in model.parameters())
    devices = collections.Counter(str(p.device) for p in model.parameters())
    if precision == "fp16" and set(dtypes) != {"torch.float16"}:
        raise RuntimeError(f"Unexpected reference parameter dtype: {dtypes}")
    if set(devices) != {"cuda:0"}:
        raise RuntimeError(f"Unexpected device placement: {devices}")
    modules = [{"name": n, "class": type(m).__name__,
                "weight_dtype": str(m.weight.dtype) if hasattr(m, "weight") and m.weight is not None else None,
                "compute_dtype": str(getattr(m, "compute_dtype", None)),
                "quant_type": getattr(getattr(m, "weight", None), "quant_type", None)}
               for n, m in model.named_modules() if hasattr(m, "weight")]
    return model, {"model": model_id, "revision": rev, "precision": precision,
                   "parameter_dtypes": dict(dtypes), "parameter_devices": dict(devices),
                   "modules": modules, "quantization": quant.to_dict() if quant else None,
                   "model_memory_bytes": model.get_memory_footprint(),
                   "attention": model.config._attn_implementation, "use_cache": False,
                   "reference_compute_dtype": "float16", "tf32": False}


def inputs_for(rows, pad_id):
    lengths = [len(r["input_ids"]) for r in rows]
    longest = max(lengths)
    ids = torch.full((len(rows), longest), pad_id, dtype=torch.long, device="cuda")
    mask = torch.zeros_like(ids)
    for i, (row, length) in enumerate(zip(rows, lengths)):
        ids[i, -length:] = torch.tensor(np.array(row["input_ids"], copy=True), device="cuda")
        mask[i, -length:] = 1
    pos = mask.cumsum(-1) - 1
    pos.masked_fill_(mask == 0, 0)
    return {"input_ids": ids, "attention_mask": mask, "position_ids": pos}


@torch.inference_mode()
def forward(model, rows, pad_id, full=False):
    inputs = inputs_for(rows, pad_id)
    output = model(**inputs, use_cache=False, logits_to_keep=0 if full else 1,
                   output_hidden_states=False, return_dict=True)
    last = output.logits[:, -1, :]
    candidates = torch.tensor(np.stack([r["candidate_ids"] for r in rows]), device="cuda", dtype=torch.long)
    scores = torch.gather(last, 1, candidates).float().cpu().numpy()
    if not np.isfinite(scores).all():
        raise FloatingPointError("Nonfinite candidate logits")
    return scores


def prompt_path(model, context=False):
    name = model.split("/")[-1]
    kind = "paraphrase" if context == "paraphrase" else ("context" if context else "original")
    return ROOT / f"manifests/prompts-{name}-{kind}.parquet"


def selected_prompts(args):
    if args.split == "paraphrase":
        from .interventions import validate_frozen_paraphrase
        validate_frozen_paraphrase(args.model)
    splits = load_json(ROOT / "manifests/splits.json")
    context = "paraphrase" if args.split == "paraphrase" else args.split in ("context", "second_context")
    frame = pd.read_parquet(prompt_path(args.model, context))
    frame = frame[frame.sample_id.isin(splits[args.split])].copy()
    # Deterministic length buckets improve throughput. Completeness is checked against ID manifests.
    frame = frame.sort_values(["input_tokens", "sample_id", "language", "condition", "template_id"])
    if args.limit:
        frame = frame.head(args.limit)
    return frame


def smoke(args):
    saved = ROOT / f"manifests/smoke-{args.model.split('/')[-1]}-{args.precision}.json"
    if saved.exists() and not getattr(args, "force_smoke", False):
        prior = load_json(saved)
        revision = load_json(ROOT / "manifests/access.json")["models"][args.model]["revision"]
        if (prior.get("status") == "passed_single_item_path" and
            prior["metadata"]["revision"] == revision and prior.get("protocol_version", "quantlang-v1") == PROTOCOL):
            print("Reusing passed scoring/memory smoke:", saved.name, flush=True)
            return
    with gpu_lock():
        model, metadata = load_model(args.model, args.precision)
        tok, _ = tokenizer_for(args.model)
        frame = selected_prompts(args)
        # Pilot only, with shortest/median/longest inputs and languages represented.
        idx = sorted(set([0, len(frame)//2, len(frame)-1] +
                         [int(frame.index.get_loc(g.index[0])) for _, g in frame.groupby("language")]))
        rows = frame.iloc[idx].to_dict("records")
        comparisons = []
        singles = []
        for row in rows:
            single = forward(model, [row], tok.pad_token_id)
            full = forward(model, [row], tok.pad_token_id, full=True)
            diff = float(np.abs(single-full).max())
            if diff > 0.01:
                raise AssertionError(f"Final vs full logits disagree: {diff}")
            singles.append(single[0])
            comparisons.append({"sample_id": row["sample_id"], "language": row["language"],
                                "tokens": row["input_tokens"], "full_final_max_abs": diff})
        paired = forward(model, [rows[0], rows[-1]], tok.pad_token_id)
        selected_singles = np.array([singles[0], singles[-1]])
        delta = float(np.abs(paired - selected_singles).max())
        batching_approved = delta <= 0.0625 and np.array_equal(paired.argmax(1), selected_singles.argmax(1))
        benchmarks = []
        longest = rows[-1]
        baseline = torch.cuda.memory_allocated()
        unit_delta = None
        for b in [1, 2, 4, 8]:
            free, _ = torch.cuda.mem_get_info()
            # Extrapolate from observed b=1 activation before increasing; keep 256MiB safety.
            if b > 1 and unit_delta is not None and b * unit_delta + 256*2**20 > free:
                benchmarks.append({"batch_size": b, "status": "skipped_memory_forecast"})
                break
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            try:
                forward(model, [longest]*b, tok.pad_token_id)
                torch.cuda.synchronize()
                start = time.perf_counter()
                for _ in range(3):
                    forward(model, [longest]*b, tok.pad_token_id)
                torch.cuda.synchronize()
                seconds = (time.perf_counter()-start)/3
                peak = torch.cuda.max_memory_allocated()
                if b == 1:
                    unit_delta = max(peak-baseline, 32*2**20)
                benchmarks.append({"batch_size": b, "status": "ok", "tokens": longest["input_tokens"],
                                   "seconds": seconds, "prompts_per_second": b/seconds,
                                   "peak_allocated": peak, "peak_reserved": torch.cuda.max_memory_reserved()})
            except torch.cuda.OutOfMemoryError:
                benchmarks.append({"batch_size": b, "status": "oom"})
                gc.collect()
                torch.cuda.empty_cache()
                break
        result = {"protocol_version": PROTOCOL, "metadata": metadata, "comparisons": comparisons, "padding_batch_max_abs": delta,
                  "batching_approved": bool(batching_approved), "experimental_batch_size": 1,
                  "tolerance_batch": 0.0625, "benchmarks": benchmarks,
                  "status": "passed_single_item_path", "sample_source": "pilot_only"}
        atomic_json(ROOT / f"manifests/smoke-{args.model.split('/')[-1]}-{args.precision}.json", result)
        print({k:v for k,v in result.items() if k != "metadata"}, flush=True)


def run(args):
    env = load_json(ROOT / "manifests/environment-initial.json")
    for package in ["torch", "transformers", "bitsandbytes", "accelerate", "numpy", "huggingface-hub"]:
        recorded = env["packages"].get(package) or env["packages"].get(package.replace("-", "_"))
        if recorded is not None and importlib.metadata.version(package) != recorded:
            raise RuntimeError(f"Environment drift for {package}; preserve frozen environment or declare a new protocol")
    if args.batch_size != 1:
        raise RuntimeError("Protocol fixes batch size 1 after NF4 batching disagreement; use batch 1")
    smoke_file = ROOT / f"manifests/smoke-{args.model.split('/')[-1]}-{args.precision}.json"
    if not smoke_file.exists() or load_json(smoke_file)["status"] != "passed_single_item_path":
        raise RuntimeError("Single-item scoring smoke verification required before inference")
    if args.split != "pilot" and not (ROOT / "configs/main.frozen.json").exists():
        raise RuntimeError("Main configuration must be frozen before nonpilot inference")
    if args.split != "pilot":
        cfg = load_json(ROOT / "configs/main.frozen.json")
        if cfg["protocol_version"] != PROTOCOL:
            raise RuntimeError("Frozen protocol mismatch")
        if digest(load_json(ROOT / "manifests/splits.json")) != cfg["split_hash"]:
            raise RuntimeError("Frozen splits changed")
    run_id = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()) + "-" + uuid.uuid4().hex[:6]
    log = ROOT / f"results/logs/{run_id}.jsonl"
    with gpu_lock(), Monitor(log):
        frame = selected_prompts(args)
        store = ShardStore(ROOT / "results/raw" / args.model.split("/")[-1] / args.precision,validate_tokens=True)
        rows = frame.to_dict("records")
        for r in rows:
            r["precision"] = args.precision
        pending = [r for r in rows if not store.already_complete(r)]
        event(log, kind="start", args=vars(args), expected=len(rows), pending=len(pending),
              skipped=len(rows)-len(pending), protocol=PROTOCOL,
              git=command(["git", "rev-parse", "HEAD"]))
        if not pending:
            print("All matching inference already complete:", len(rows), flush=True)
            return
        model, metadata = load_model(args.model, args.precision)
        if {r["model_revision"] for r in pending} != {metadata["revision"]}:
            raise RuntimeError("Loaded checkpoint revision differs from prompt manifest")
        if args.split != "pilot" and args.model == cfg["model"]:
            if metadata["revision"] != cfg["model_revision"] or {r["dataset_revision"] for r in pending} != {cfg["dataset_revision"]}:
                raise RuntimeError("Model/data revision differs from frozen protocol")
        tok, _ = tokenizer_for(args.model)
        config_max = getattr(model.config, "max_position_embeddings", 32768)
        if max(r["input_tokens"] for r in pending) > config_max:
            raise ValueError("Input exceeds model capacity; refusing silent truncation")
        atomic_json(ROOT / f"results/logs/{run_id}-metadata.json", {
            **metadata, "run_id": run_id, "args": vars(args),
            "packages": command([os.sys.executable, "-m", "pip", "freeze"]),
            "smoke_file": str(ROOT / f"manifests/smoke-{args.model.split('/')[-1]}-{args.precision}.json")})
        stop = {"requested": False}
        def terminate(signum, frame):
            stop["requested"] = True
        signal.signal(signal.SIGTERM, terminate)
        signal.signal(signal.SIGINT, terminate)
        started, completed, index = time.perf_counter(), 0, 0
        batch_size = args.batch_size
        try:
            while index < len(pending) and not stop["requested"]:
                batch = pending[index:index+batch_size]
                torch.cuda.reset_peak_memory_stats()
                torch.cuda.synchronize()
                start = time.perf_counter()
                try:
                    scores = forward(model, batch, tok.pad_token_id)
                except torch.cuda.OutOfMemoryError as e:
                    event(log, kind="oom", batch_size=batch_size,
                          tokens=[r["input_tokens"] for r in batch], error=str(e))
                    gc.collect()
                    torch.cuda.empty_cache()
                    if batch_size == 1:
                        raise RuntimeError("GPU-only batch=1 OOM. Explicitly validate FP16 offload before retry; no automatic precision change") from e
                    batch_size = max(1, batch_size//2)
                    continue
                torch.cuda.synchronize()
                elapsed = time.perf_counter()-start
                peak_alloc, peak_res = torch.cuda.max_memory_allocated(), torch.cuda.max_memory_reserved()
                records = []
                for row, z in zip(batch, scores):
                    records.append({k:v for k,v in row.items() if k not in ["input_ids", "candidate_ids", "context_text"]} | {
                        "score_a": float(z[0]), "score_b": float(z[1]), "score_c": float(z[2]), "score_d": float(z[3]),
                        "prediction": "ABCD"[int(np.argmax(z))], "correct": "ABCD"[int(np.argmax(z))] == row["answer"],
                        "dtype": "float16", "device": "cuda:0", "quant_type": args.precision if args.precision != "fp16" else "none",
                        "double_quant": False, "scoring": "single_token_candidate_logits", "runtime_seconds_per_prompt_amortized": elapsed/len(batch),
                        "batch_runtime_seconds": elapsed, "batch_size": len(batch), "peak_allocated_bytes": peak_alloc,
                        "peak_reserved_bytes": peak_res, "run_id": run_id, "split_at_execution": args.split})
                store.write(records)  # Durable after each batch; do not repeat saved prompts.
                index += len(batch)
                completed += len(batch)
                if completed % 100 < len(batch) or index == len(pending):
                    print(f"{args.precision} {args.split}: {completed}/{len(pending)}; {completed/(time.perf_counter()-started):.2f} prompts/s; peak {peak_alloc/2**30:.2f} GiB", flush=True)
                    event(log, kind="progress", completed=completed, pending=len(pending),
                          peak_allocated=peak_alloc, peak_reserved=peak_res)
        except Exception as e:
            event(log, kind="error", error_type=type(e).__name__, error=str(e), traceback=traceback.format_exc())
            raise
        finally:
            event(log, kind="finish", completed=completed, expected_pending=len(pending),
                  stopped=stop["requested"], elapsed_seconds=time.perf_counter()-started)

