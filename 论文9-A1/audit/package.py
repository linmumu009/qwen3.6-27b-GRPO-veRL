"""Build or check the anonymous supplementary ZIP without adding host metadata."""

import argparse
import hashlib
import io
import subprocess
import sys
import tempfile
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

PAPER = Path(__file__).resolve().parents[1]
INPUT = PAPER / "evidence"
OUTPUT = PAPER / "output" / "supplement.zip"
NAMES = (
    "README.md", "views.py", "views.csv", "steps.csv", "segments.csv", "terminal.jsonl",
    "paired.csv", "free_signals.jsonl", "views.json", "responses.csv", "short_run.csv", "control.json", "layout.csv", "overlap.csv",
)


def members():
    # Canonical LF also works on Windows checkouts with core.autocrlf enabled.
    files = {name: (INPUT / name).read_text(encoding="utf-8").encode() for name in NAMES}
    files["SHA256SUMS"] = "".join(
        f"{hashlib.sha256(data).hexdigest()}  {name}\n" for name, data in files.items()
    ).encode()
    return files


def verify(data, files):
    with ZipFile(io.BytesIO(data)) as archive, tempfile.TemporaryDirectory() as folder:
        if archive.namelist() != list(files) or archive.testzip() is not None:
            raise ValueError("Unexpected archive entries or integrity error")
        for name, content in files.items():
            if archive.read(name) != content:
                raise ValueError(f"Content mismatch for {name}")
            (Path(folder) / name).write_bytes(content)
        command = [sys.executable, "-I", "-B", "-X", "utf8", "views.py"]
        options = dict(cwd=folder, capture_output=True, text=True, encoding="utf-8", check=True)
        result = subprocess.run(command, **options)
        if result.stderr or any(s not in result.stdout for s in (
            "All 170 223 29 148 336 137 104 1380057 97856",
            "All 1282 546 153 404 295 3556 679 200 8 0.2953578515",
            "All 1008.798648 162.122271 190.7275647 221.2496994",
            "Percentages, labels / positions / mean R 7.44% 7.09% 29.54%",
            "Nominal shares 16.07% 18.91% 21.93%",
            "A17 FFPFFFFF 11111111 [(1, 7)] 7 7 1 1 -",
            "C38 PPPFPPFP 12221212 [(2, 1), (4, 1)] 6 12 2 44/45 2",
            "Tail active / conflicts / same / errors / repeated / mean R 50 23 112 35 84 30.99%",
            "Text active / conflicts / same / errors / repeated / mean R 80 13 29 15 38 8.04%",
            "exact All 736 336 1282 137 679 200 7 76 0 253 29.5358% 59.7789% 34.5932%",
            "layout All 736 336 993 147 1033 228 64 33 0 239 34.5728% 72.0663% 37.8948%",
            "SQL both S exact 113 481 39 160 56 0 19 0 94 23.2897% 53.4766% 28.3116%",
            "SQL both S layout 113 347 44 318 69 20 9 0 84 30.5279% 70.4172% 33.4937%",
            "Structured 336 75 24.343350788 29.5357851% 30.3424036% 34.5931922% 31.6545345% 32.7471662% 33.5325383% 33.5573856% three",
            "Free 80 2 0.954616703 8.0406746% 9.1057540% 11.1036751% 10.1329658% 10.6568954% 9.6438521% 9.6674738% grid",
            "Structured-paired 35 9 2.861917724 37.0845481% 37.7884030% 42.5447264% 39.2833858% 40.5245831% 41.5460305% 41.5745103% three",
            "Free-paired 35 1 0.466666667 13.1405896% 15.3709751% 18.5758708% 17.1270065% 18.0843785% 15.5491055% 15.5928571% grid",
            "Structured-complete 26 7 2.341096109 41.4896215% 42.0952381% 47.6206398% 43.8010993% 45.2271002% 46.7221585% 46.7562482% three",
            "Free-complete 26 1 0.466666667 17.6892552% 20.6916972% 25.0059799% 23.0555857% 24.3443557% 20.9314882% 20.9903845% grid",
            "Archive checks complete.",
        )):
            raise ValueError("Inspect the isolated recount")
        detail = subprocess.run(command+["--groups"], **options)
        rows = detail.stdout.splitlines()
        if detail.stderr or len(rows) != 1085 or not rows[0].startswith("key,scope,batch,prompt,task,"):
            raise ValueError("Missing group-level output")
        print(f"Verified {len(files)} ZIP entries, isolated recount and {len(rows)-1} group rows.")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--write", action="store_true", help="Rebuild the ZIP from evidence/")
    args = cli.parse_args()
    files = members()
    if args.write:
        stream = io.BytesIO()
        with ZipFile(stream, "w") as archive:
            for name, content in files.items():
                entry = ZipInfo(name)
                entry.create_system = 3
                entry.external_attr = 0o100644 << 16
                archive.writestr(entry, content, compress_type=ZIP_DEFLATED, compresslevel=9)
        verify(stream.getvalue(), files)
        OUTPUT.parent.mkdir(exist_ok=True)
        OUTPUT.write_bytes(stream.getvalue())
    else:
        verify(OUTPUT.read_bytes(), files)
    print("Supplement SHA-256", hashlib.sha256(OUTPUT.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
