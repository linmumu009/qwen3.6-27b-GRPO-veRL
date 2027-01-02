"""Instrument private veRL sources after the physical request/abort patches."""
from __future__ import annotations

import argparse
from pathlib import Path


AGENT = "experimental/agent_loop/agent_loop.py"
CLIENT = "workers/rollout/llm_server.py"
SERVER = "workers/rollout/vllm_rollout/vllm_async_server.py"


def patched(path, text, directory, train_directory=None):
    train_arg = f", train_directory={str(train_directory)!r}" if train_directory else ""
    run = "            output: AgentLoopOutput = await agent_loop.run(sampling_params, **kwargs)\n"
    request = "            physical_request_id = uuid4().hex\n"
    if "physical_request_id = self._vllm_request_id(request_id)" in text:
        request = "            physical_request_id = self._vllm_request_id(request_id)\n"
    returned = '                global_steps = output.extra_fields.get("global_steps")\n'
    signature = "        kv_transfer_params: Optional[dict] = None,\n    ) -> TokenOutput:\n"
    stream = """            async for output in generator:
                final_res = output
"""
    changes = {
        AGENT: [(run, "            from llin_verl.pi_v8_diagnostics import validation_scope\n"
                 f"            with validation_scope(trajectory, kwargs, {str(directory)!r}{train_arg}):\n"
                 "    " + run)],
        CLIENT: [
            (request, request + """            from llin_verl.pi_v8_diagnostics import dispatch, received
            pi_trace = dispatch(request_id, physical_request_id)
            if pi_trace is not None:
                kwargs["pi_trace"] = pi_trace
"""),
            (returned, "                received(pi_trace)\n" + returned),
        ],
        SERVER: [
            (signature, signature.replace("    ) ->", "        pi_trace: Optional[dict] = None,\n    ) ->")),
            (stream, """            from llin_verl.pi_v8_diagnostics import track_stream
            with track_stream(pi_trace, sampling_params, self.global_steps) as progress:
                async for output in generator:
                    final_res = output
                    if progress is not None:
                        progress.update(output)
"""),
        ],
    }
    applied = "from llin_verl.pi_v8_diagnostics import " in text
    for anchor, replacement in changes[path]:
        if applied and path == AGENT and train_arg:
            # Upgrade only an exact, same-directory validation-only installation.
            previous = replacement.replace(train_arg, "")
            if text.count(previous) == 1 and replacement not in text:
                text = text.replace(previous, replacement, 1)
        if text.count(replacement if applied else anchor) != 1:
            raise RuntimeError(f"unexpected PI validation trace source in {path}")
        if not applied:
            text = text.replace(anchor, replacement, 1)
    compile(text, path, "exec")
    return text


def install(root, directory, train_directory=None):
    directory = directory.resolve()
    directory.mkdir(parents=True, mode=0o700, exist_ok=True)
    if train_directory is not None:
        train_directory = train_directory.resolve()
        if train_directory == directory:
            raise ValueError("training and validation traces must be separate")
        train_directory.mkdir(parents=True, mode=0o700, exist_ok=True)
    updates = {}
    for name in (AGENT, CLIENT, SERVER):
        path = root / name
        source = path.read_text(encoding="utf-8")
        result = patched(name, source, directory, train_directory)
        if result != source:
            updates[path] = result
    for path, result in updates.items():
        path.write_text(result, encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--train-directory", type=Path)
    args = parser.parse_args()
    install(args.root, args.directory, args.train_directory)
