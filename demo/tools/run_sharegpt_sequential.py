#!/usr/bin/env python3
import argparse
import json
import math
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple
from urllib import error, request


ROLE_MAP = {
    "human": "user",
    "user": "user",
    "gpt": "assistant",
    "assistant": "assistant",
    "system": "system",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Replay ShareGPT conversations sequentially against a vLLM OpenAI-compatible endpoint."
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path("dataset/ShareGPT_V3_unfiltered_cleaned_split.json"),
        help="Path to the ShareGPT dataset JSON file.",
    )
    parser.add_argument(
        "--base-url",
        type=str,
        default="http://127.0.0.1:8001",
        help="Base URL for the vLLM OpenAI-compatible service.",
    )
    parser.add_argument(
        "--num-requests",
        type=int,
        default=1000,
        help="Number of sequential requests to send.",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=300,
        help="HTTP timeout in seconds per request.",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.0,
        help="Sampling temperature.",
    )
    parser.add_argument(
        "--max-tokens-cap",
        type=int,
        default=256,
        help="Upper bound for estimated max_tokens per request.",
    )
    parser.add_argument(
        "--min-tokens",
        type=int,
        default=16,
        help="Lower bound for estimated max_tokens per request.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="",
        help="Override the model ID. If omitted, query /v1/models automatically.",
    )
    return parser.parse_args()


def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def normalize_role(raw_role: Any) -> Optional[str]:
    if raw_role is None:
        return None
    return ROLE_MAP.get(str(raw_role).strip().lower())


def normalize_text(raw_text: Any) -> Optional[str]:
    if raw_text is None:
        return None
    text = str(raw_text).strip()
    return text if text else None


def iter_raw_messages(sample: Dict[str, Any]) -> Iterable[Dict[str, Any]]:
    for key in ("conversations", "conversation", "messages"):
        value = sample.get(key)
        if isinstance(value, list):
            for item in value:
                if isinstance(item, dict):
                    yield item
            return


def estimate_tokens(text: str) -> int:
    # A lightweight approximation that is good enough for request sizing.
    return max(1, math.ceil(len(text) / 4))


def build_prompt_and_target(
    sample: Dict[str, Any], min_tokens: int, max_tokens_cap: int
) -> Optional[Tuple[List[Dict[str, str]], int]]:
    normalized: List[Dict[str, str]] = []
    for item in iter_raw_messages(sample):
        role = normalize_role(item.get("from") or item.get("role") or item.get("speaker"))
        content = normalize_text(item.get("value") or item.get("content") or item.get("text"))
        if role is None or content is None:
            continue
        normalized.append({"role": role, "content": content})

    if not normalized:
        return None

    last_user_index = None
    for index in range(len(normalized) - 1, -1, -1):
        if normalized[index]["role"] == "user":
            last_user_index = index
            break

    if last_user_index is None:
        return None

    prompt_messages = normalized[: last_user_index + 1]
    if not prompt_messages or prompt_messages[-1]["role"] != "user":
        return None

    if not any(message["role"] == "user" for message in prompt_messages):
        return None

    reference_reply = ""
    if last_user_index + 1 < len(normalized) and normalized[last_user_index + 1]["role"] == "assistant":
        reference_reply = normalized[last_user_index + 1]["content"]

    estimated = estimate_tokens(reference_reply) if reference_reply else min_tokens
    max_tokens = max(min_tokens, min(max_tokens_cap, estimated))
    return prompt_messages, max_tokens


def prepare_requests(
    dataset: List[Dict[str, Any]], num_requests: int, min_tokens: int, max_tokens_cap: int
) -> List[Tuple[List[Dict[str, str]], int]]:
    prepared: List[Tuple[List[Dict[str, str]], int]] = []
    for sample in dataset:
        if not isinstance(sample, dict):
            continue
        item = build_prompt_and_target(sample, min_tokens=min_tokens, max_tokens_cap=max_tokens_cap)
        if item is None:
            continue
        prepared.append(item)
        if len(prepared) >= num_requests:
            return prepared
    return prepared


def http_json(url: str, timeout: int, payload: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    data = None
    method = "GET"
    if payload is not None:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        method = "POST"
    req = request.Request(
        url,
        data=data,
        method=method,
        headers={"Content-Type": "application/json"},
    )
    with request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def get_model_id(base_url: str, timeout: int, override_model: str) -> str:
    if override_model:
        return override_model
    models = http_json(f"{base_url}/v1/models", timeout=timeout)
    data = models.get("data") or []
    if not data:
        raise RuntimeError("No models returned by /v1/models")
    model_id = data[0].get("id")
    if not model_id:
        raise RuntimeError("Model response missing id")
    return model_id


def main() -> int:
    args = parse_args()

    if not args.dataset.exists():
        print(f"dataset not found: {args.dataset}", file=sys.stderr)
        return 1

    raw_dataset = load_json(args.dataset)
    if not isinstance(raw_dataset, list):
        print("dataset JSON root is not a list", file=sys.stderr)
        return 1

    requests_to_send = prepare_requests(
        raw_dataset,
        num_requests=args.num_requests,
        min_tokens=args.min_tokens,
        max_tokens_cap=args.max_tokens_cap,
    )
    if len(requests_to_send) < args.num_requests:
        print(
            f"only prepared {len(requests_to_send)} valid requests from dataset, fewer than requested {args.num_requests}",
            file=sys.stderr,
        )
        return 1

    model_id = get_model_id(args.base_url.rstrip("/"), timeout=args.timeout, override_model=args.model)
    print(f"model={model_id}", flush=True)
    print(f"dataset={args.dataset}", flush=True)
    print(f"requests={len(requests_to_send)}", flush=True)

    latencies: List[float] = []
    success = 0
    failures = 0
    start_all = time.time()

    for index, (messages, max_tokens) in enumerate(requests_to_send, start=1):
        payload = {
            "model": model_id,
            "messages": messages,
            "temperature": args.temperature,
            "max_tokens": max_tokens,
            "stream": False,
        }
        t0 = time.time()
        try:
            body = http_json(
                f"{args.base_url.rstrip('/')}/v1/chat/completions",
                timeout=args.timeout,
                payload=payload,
            )
            dt = time.time() - t0
            latencies.append(dt)
            success += 1
            content = (
                body.get("choices", [{}])[0]
                .get("message", {})
                .get("content", "")
                .replace("\n", " ")
                .strip()
            )
            prompt_chars = sum(len(message["content"]) for message in messages)
            print(
                f"[{index}/{len(requests_to_send)}] ok {dt:.3f}s prompt_chars={prompt_chars} max_tokens={max_tokens} reply={content[:120]}",
                flush=True,
            )
        except error.HTTPError as exc:
            failures += 1
            dt = time.time() - t0
            detail = exc.read().decode("utf-8", errors="replace")
            print(
                f"[{index}/{len(requests_to_send)}] fail {dt:.3f}s HTTPError {exc.code}: {detail[:200]}",
                flush=True,
            )
        except Exception as exc:
            failures += 1
            dt = time.time() - t0
            print(
                f"[{index}/{len(requests_to_send)}] fail {dt:.3f}s {type(exc).__name__}: {exc}",
                flush=True,
            )

    elapsed = time.time() - start_all
    summary = {
        "model": model_id,
        "dataset": str(args.dataset),
        "total": len(requests_to_send),
        "success": success,
        "failures": failures,
        "elapsed_sec": round(elapsed, 3),
        "avg_sec": round(statistics.mean(latencies), 3) if latencies else 0.0,
        "p50_sec": round(statistics.median(latencies), 3) if latencies else 0.0,
        "p95_sec": round(sorted(latencies)[max(0, math.ceil(len(latencies) * 0.95) - 1)], 3)
        if latencies
        else 0.0,
    }
    print("SUMMARY " + json.dumps(summary, ensure_ascii=False), flush=True)
    return 0 if failures == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())
