#!/usr/bin/env python3
"""Expose the local bare-metal QEMU session over MCP stdio."""

import json
import os
import sys
from dataclasses import asdict
from pathlib import Path
from threading import Lock

from baremetal_ai import BareMetalSession, TASK_PROMPTS, find_repo_root


PROTOCOL_VERSIONS = ("2025-11-25", "2025-06-18", "2025-03-26", "2024-11-05")
PREFIX = "unllm_baremetal_"
TOOLS = [
    {
        "name": PREFIX + "ask",
        "description": "Ask local Qwen3 a question (up to 1000 UTF-8 bytes). Preserves chat context until reset.",
        "inputSchema": {
            "type": "object",
            "properties": {"prompt": {"type": "string", "minLength": 1}},
            "required": ["prompt"],
            "additionalProperties": False,
        },
    },
    {
        "name": PREFIX + "triage",
        "description": "Clear the current chat, then summarize or triage supplied text in the bare-metal VM.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "text": {"type": "string", "minLength": 1},
                "task": {"type": "string", "enum": sorted(TASK_PROMPTS), "default": "log"},
                "instruction": {"type": "string", "minLength": 1},
            },
            "required": ["text"],
            "additionalProperties": False,
        },
    },
    *(
        {
            "name": PREFIX + name,
            "description": description,
            "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
        }
        for name, description in (
            ("status", "Report the configured local model and VM state without booting the VM."),
            ("reset", "Stop the VM and discard chat context. The next ask starts a fresh session."),
        )
    ),
]
TOOL_SCHEMAS = {tool["name"]: tool["inputSchema"] for tool in TOOLS}


class BareMetalTools:
    def __init__(self):
        self.root = find_repo_root()
        large_model = self.root / "models" / "qwen3-4b-q4_0.asmbin"
        small_model = self.root / "models" / "qwen3-0.6b-q8_0.asmbin"
        default = large_model if large_model.is_file() else small_model
        self.model = Path(os.environ.get("ASM_LLM_MODEL", default)).expanduser().resolve()
        self.kernel = self.root / "build" / "asm-llm-os.elf"
        large = self.model.is_file() and self.model.stat().st_size > 0x78000000
        self.ram = os.environ.get("ASM_LLM_RAM", "3G" if large else "2G")
        self.session = None
        self.lock = Lock()

    def _close_session(self):
        session, self.session = self.session, None
        if session is not None:
            session.close()

    def close(self):
        with self.lock:
            self._close_session()

    def _running(self):
        return (
            self.session is not None
            and self.session.proc is not None
            and self.session.proc.poll() is None
        )

    def call(self, name, arguments):
        with self.lock:
            if name == PREFIX + "status":
                return {
                    "running": self._running(),
                    "model": str(self.model),
                    "model_exists": self.model.is_file(),
                    "kernel_exists": self.kernel.is_file(),
                    "ram": self.ram,
                }
            if name == PREFIX + "reset":
                self._close_session()
                return {"running": False}
            if not self._running():
                self._close_session()
                self.session = BareMetalSession(
                    repo_root=self.root, kernel=self.kernel, model=self.model, ram=self.ram,
                ).__enter__()
            if name == PREFIX + "ask":
                return asdict(self.session.ask(arguments["prompt"]))
            task = arguments.get("task", "log")
            instruction = arguments.get("instruction", TASK_PROMPTS[task])
            self.session.clear()
            try:
                return asdict(self.session.analyze_text(arguments["text"], instruction))
            finally:
                # Keep triage input out of subsequent chat turns.
                if self._running():
                    self.session.clear()


class RpcError(Exception):
    def __init__(self, code, message):
        super().__init__(message)
        self.code = code


def tool_response(server, params):
    name = params.get("name")
    schema = TOOL_SCHEMAS.get(name) if isinstance(name, str) else None
    arguments = params.get("arguments", {})
    if schema is None:
        raise RpcError(-32602, "Unknown tool")
    properties = schema["properties"]
    if (
        not isinstance(arguments, dict)
        or arguments.keys() - properties.keys()
        or set(schema.get("required", [])) - arguments.keys()
    ):
        raise RpcError(-32602, "Invalid tool arguments")
    for key, value in arguments.items():
        if not isinstance(value, str) or not value.strip():
            raise RpcError(-32602, f"{key} must be a nonempty string")
        if "enum" in properties[key] and value not in properties[key]["enum"]:
            raise RpcError(-32602, f"Invalid {key}")

    try:
        result = server.call(name, arguments)
    except (EOFError, OSError, RuntimeError, ValueError) as exc:
        return {"content": [{"type": "text", "text": str(exc)}], "isError": True}
    return {
        "content": [{"type": "text", "text": json.dumps(result, ensure_ascii=False)}],
        "structuredContent": result,
    }


def dispatch(server, method, params):
    if method == "initialize":
        version = params.get("protocolVersion")
        return {
            "protocolVersion": version if version in PROTOCOL_VERSIONS else PROTOCOL_VERSIONS[0],
            "capabilities": {"tools": {}},
            "serverInfo": {"name": "unllm-baremetal", "version": "0.1.0"},
        }
    if method == "ping":
        return {}
    if method == "tools/list":
        return {"tools": TOOLS}
    if method == "tools/call":
        return tool_response(server, params)
    raise RpcError(-32601, "Method not found")


def error_response(request_id, code, message):
    return {"jsonrpc": "2.0", "id": request_id, "error": {"code": code, "message": message}}


def handle_line(server, line):
    try:
        request = json.loads(line)
    except (ValueError, RecursionError):
        return error_response(None, -32700, "Parse error")
    if (
        not isinstance(request, dict)
        or request.get("jsonrpc") != "2.0"
        or not isinstance(request.get("method"), str)
    ):
        return error_response(None, -32600, "Invalid request")
    if "id" not in request:
        return None
    request_id = request["id"]
    if type(request_id) not in (str, int, type(None)):
        return error_response(None, -32600, "Invalid request ID")
    params = request.get("params", {})
    if not isinstance(params, dict):
        return error_response(request_id, -32602, "Invalid params")
    try:
        result = dispatch(server, request["method"], params)
    except RpcError as exc:
        return error_response(request_id, exc.code, str(exc))
    return {"jsonrpc": "2.0", "id": request_id, "result": result}


def main():
    server = BareMetalTools()
    try:
        for line in sys.stdin.buffer:
            response = handle_line(server, line)
            if response is not None:
                print(json.dumps(response, allow_nan=False), flush=True)
    finally:
        server.close()


if __name__ == "__main__":
    main()
