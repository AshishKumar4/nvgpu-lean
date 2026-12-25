"""The model's values for calibration cases (`lake exe calibrate --simulate`) on Modal CPU containers, off the GitHub
runners Dew's trains share (BIBLE §8):

    modal run tools/modal/simulate.py --sha SHA --items '[{"only": "b300/modal/out/mioq.txt", "env": ""}, ...]' --out DIR

One container builds `lake build calibrate` at SHA into a Modal volume (kept per SHA, so a later run at the same SHA
starts at once); then each item runs `env ENV lake exe calibrate --simulate --only ONLY` in its own container, at
once. Each item's output comes back as DIR/<i>.txt, its item on the first line."""
import json
import os
import subprocess
import time

import modal

image = (modal.Image.from_registry("ubuntu:24.04", add_python="3.12")
         .apt_install("git", "curl", "ca-certificates", "build-essential", "xz-utils", "zstd")
         .run_commands("curl -sSfL https://github.com/leanprover/elan/releases/download/v4.2.4/"
                       "elan-x86_64-unknown-linux-gnu.tar.gz | tar xz -C /tmp "
                       "&& /tmp/elan-init -y --no-modify-path --default-toolchain none"))
app = modal.App("nvgpu-lean-simulate")
vol = modal.Volume.from_name("nvgpu-lean-calibrate", create_if_missing=True)
ENV = {"PATH": "/root/.elan/bin:/root/cuda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"}


def sh(c, cwd=None):
    return subprocess.run(c, shell=True, cwd=cwd, capture_output=True, text=True, env=dict(os.environ, **ENV))


@app.function(image=image, cpu=16, memory=65536, timeout=2 * 3600, volumes={"/v": vol})
def build(sha: str) -> str:
    d = f"/v/{sha}"
    if os.path.exists(f"{d}/.built"):
        return "cached"
    t0 = time.time()
    r = sh(f"rm -rf {d} && git clone -q https://github.com/AshishKumar4/nvgpu-lean.git {d} && cd {d} && "
           f"git checkout -q {sha} && sh tools/cuda/install.sh /root/cuda >/dev/null && cp -r /root/cuda {d}/.cuda && "
           "(lake build calibrate > /tmp/b.log 2>&1 || (tail -40 /tmp/b.log; exit 1))")
    if r.returncode != 0:
        return "failed: " + r.stdout[-3000:] + r.stderr[-3000:]
    open(f"{d}/.built", "w").write(str(time.time() - t0))
    vol.commit()
    return f"built in {time.time() - t0:.0f} s"


@app.function(image=image, cpu=4, memory=16384, timeout=3 * 3600, volumes={"/v": vol})
def simulate(sha: str, only: str, env: str) -> str:
    t0 = time.time()
    r = sh(f"cp -a /v/{sha} /w && cd /w && cp -r .cuda /root/cuda && env {env} lake exe calibrate --simulate --only '{only}'")
    return f"{r.stdout}{r.stderr[-3000:]}\nwall {time.time() - t0:.0f} s exit {r.returncode}\n"


@app.local_entrypoint()
def main(sha: str, items: str, out: str):
    b = build.remote(sha)
    print(b)
    if b.startswith("failed"):
        raise SystemExit(1)
    xs = json.loads(items)
    os.makedirs(out, exist_ok=True)
    for i, text in enumerate(simulate.starmap([(sha, x["only"], x.get("env", "")) for x in xs])):
        open(os.path.join(out, f"{i}.txt"), "w").write(f"{json.dumps(xs[i])}\n{text}")
    print(json.dumps({"items": len(xs)}))
