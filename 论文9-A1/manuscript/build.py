"""Typeset the anonymous manuscript. No research data or model access required."""
import base64
import hashlib
import json
import shutil
import subprocess
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BUILD = ROOT / "build"
OUT = ROOT / "output" / "pdf" / "paper9-A1.pdf"
REV = "d5adc823ff0f80f98c80405ca0ab66c68e684409"
FILES = {
    "acl.sty": "19dfeddc2c0e448f3926a0bef048a9db3f3611b46265b760caabd7ada4f361de",
    "acl_natbib.bst": "6fbb306202290f4b68e74ac1460a8b27398500cb6dfeb4492e74c457eae7cd1e",
}


def style(name, expected):
    target = BUILD / name
    if target.exists():
        blob = target.read_bytes()
    else:
        url = f"https://api.github.com/repos/acl-org/acl-style-files/contents/{name}?ref={REV}"
        with urllib.request.urlopen(url, timeout=60) as request:
            blob = base64.b64decode(json.load(request)["content"])
    if hashlib.sha256(blob).hexdigest() != expected:
        raise ValueError(f"Unexpected contents of {name} for {REV}")
    if not target.exists():
        target.write_bytes(blob)


def run(command, log):
    with (BUILD / log).open("wb") as stream:
        result = subprocess.run(command, cwd=BUILD, stdout=stream, stderr=subprocess.STDOUT)
    if result.returncode:
        print((BUILD / log).read_text(encoding="utf-8", errors="replace")[-2200:])
        raise SystemExit(f"Typesetting failed. See build/{log}")


def main():
    BUILD.mkdir(exist_ok=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    for name, digest in FILES.items():
        style(name, digest)
    for name in ("main.tex", "references.bib"):
        shutil.copyfile(ROOT / name, BUILD / name)
    tex = ["xelatex", "-interaction=nonstopmode", "-halt-on-error",
           "-no-shell-escape", "-file-line-error", "main.tex"]
    if b"MiKTeX" in subprocess.check_output(["xelatex", "--version"], cwd=BUILD):
        tex.insert(1, "--disable-installer")
    run(tex, "pass1.txt")
    run(["bibtex", "main"], "bibtex.txt")
    run(tex, "pass2.txt")
    run(tex, "pass3.txt")
    transcript = (BUILD / "main.log").read_text(encoding="utf-8", errors="replace")
    for turn in range(4, 8):
        if "rerun to get" not in transcript.lower() and "re-run to get" not in transcript.lower():
            break
        run(tex, f"pass{turn}.txt")
        transcript = (BUILD / "main.log").read_text(encoding="utf-8", errors="replace")
    if any(w in transcript.lower() for w in ("rerun to get", "re-run to get", "undefined references",
                                              "undefined citations", "missing character:")):
        raise SystemExit("Unresolved references or missing glyphs. Check build/main.log")
    for line in transcript.splitlines():
        if any(tag in line for tag in ("Overfull", "Warning", "Missing character", "Output written")):
            print(line)
    shutil.copyfile(BUILD / "main.pdf", OUT)
    print(OUT)


if __name__ == "__main__":
    main()
