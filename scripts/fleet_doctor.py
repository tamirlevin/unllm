#!/usr/bin/env python3
"""Check the local bare-metal build, Tailscale, and configured fleet endpoints."""

import argparse
import json
import os
import subprocess
import time
from pathlib import Path
from urllib.error import URLError
from urllib.parse import urlsplit
from urllib.request import ProxyHandler, build_opener


ROOT = Path(__file__).resolve().parent.parent
FLEET = (
    ("A", "2019 Intel iMac · 32 GB Omarchy/KVM"),
    ("B", "2020 Intel iMac · 64 GB macOS/HVF"),
    ("C", "M1 Pro · 16 GB Omarchy M"),
)


def tailscale_status():
    try:
        result = subprocess.run(
            ["tailscale", "status", "--json"],
            capture_output=True, text=True, timeout=5, check=False,
        )
        payload = json.loads(result.stdout)
        state = payload.get("BackendState", "Unknown")
        return {"state": state, "addresses": payload.get("TailscaleIPs") or []}
    except FileNotFoundError:
        return {"state": "missing", "detail": "tailscale is not on PATH"}
    except subprocess.TimeoutExpired:
        return {"state": "unavailable", "detail": "tailscale status timed out"}
    except (OSError, ValueError, AttributeError):
        return {"state": "unavailable", "detail": "could not read Tailscale status"}


def probe(base_url):
    try:
        url = urlsplit(base_url)
        if (
            url.scheme not in ("http", "https") or not url.hostname
            or url.path.rstrip("/") != "/v1" or url.query or url.fragment or url.username
        ):
            raise ValueError("expected http(s)://host:port/v1")
        start = time.monotonic()
        # Private tailnet/loopback addresses should be reached directly.
        opener = build_opener(ProxyHandler({}))
        with opener.open(base_url.rstrip("/") + "/models", timeout=3) as response:
            payload = json.loads(response.read(1024 * 1024))
        models = [item["id"] for item in payload["data"] if isinstance(item["id"], str)]
        if not models:
            raise ValueError("endpoint reported no models")
        return {
            "state": "online",
            "latency_ms": round((time.monotonic() - start) * 1000, 1),
            "models": models,
        }
    except (URLError, OSError, ValueError, KeyError, TypeError) as exc:
        return {"state": "unreachable", "detail": str(exc)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="emit a machine-readable report")
    parser.add_argument("--require-all", action="store_true", help="require KVM, Tailscale and all three endpoints")
    args = parser.parse_args()
    kernel = ROOT / "build" / "asm-llm-os.elf"
    local = {"kvm_accessible": os.access("/dev/kvm", os.R_OK | os.W_OK), "kernel_built": kernel.is_file()}
    tailscale = tailscale_status()
    nodes = []
    for slot, hardware in FLEET:
        setting = f"UNLLM_NODE_{slot}_URL"
        url = os.environ.get(setting, "").strip()
        health = probe(url) if url else {"state": "unconfigured"}
        nodes.append({"slot": slot, "hardware": hardware, "setting": setting, **health})

    if args.json:
        print(json.dumps({"local": local, "tailscale": tailscale, "nodes": nodes}, indent=2))
    else:
        print(f"Local KVM: {'accessible' if local['kvm_accessible'] else 'unavailable'}")
        print(f"Kernel:    {'built' if local['kernel_built'] else 'missing'} ({kernel})")
        print(f"Tailscale: {tailscale['state']} ({', '.join(tailscale.get('addresses', [])) or tailscale.get('detail', 'no addresses')})")
        for node in nodes:
            if node["state"] == "online":
                detail = f"{node['latency_ms']} ms, {', '.join(node['models'])}"
            else:
                detail = node.get("detail", f"set {node['setting']}")
            print(f"{node['slot']}  {node['hardware']}: {node['state']} ({detail})")

    if args.require_all:
        return int(
            not all(local.values()) or tailscale["state"] != "Running"
            or any(node["state"] != "online" for node in nodes)
        )
    return int(any(node["state"] == "unreachable" for node in nodes))


if __name__ == "__main__":
    raise SystemExit(main())
