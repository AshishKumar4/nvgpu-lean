"""One held-out cell on a Modal CPU container, off the GitHub runners Dew's trains share (BIBLE §8):

    modal run validation/heldout/modal_cell.py --cell rms --clock 2032 --timed rms_norm --gpu b300 --tsim 1 \
        --nvgpu SHA --bundle bundle-<sha12> --out DIR [--dew SHA] [--jax 0.12.2.post31] [--keep VOLUME]

Dew's checkout at `--dew` (private: the caller's `gh auth token` reaches the container for the run only) and its
environment, nvgpu-lean at `--nvgpu` and its release bundle, then `run.sh` (heldout.py's cell, its named kernels
timed at `--clock`). heldout.log, rust.log and the run's output come back as files under `--out`, whatever the run's
end; with `--keep`, a tsim run's recordings go to that Modal volume as `<gpu>-<cell>/`."""
import json
import os
import subprocess
import time

import modal

image = (modal.Image.from_registry("ubuntu:24.04", add_python="3.12")
         .apt_install("git", "curl", "ca-certificates", "build-essential", "pkg-config", "xz-utils", "zstd", "procps")
         .run_commands("curl -LsSf https://astral.sh/uv/0.13.4/install.sh | env UV_INSTALL_DIR=/usr/local/bin UV_NO_MODIFY_PATH=1 sh",
                       "curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal --default-toolchain stable"))
app = modal.App("nvgpu-lean-heldout")
KEEP = os.environ.get("NVGPU_LEAN_KEEP_VOLUME", "nvgpu-lean-tsim")
vol = modal.Volume.from_name(KEEP, create_if_missing=True)
REPO = "https://github.com/AshishKumar4/nvgpu-lean"


@app.function(image=image, cpu=16, memory=98304, timeout=6 * 3600, volumes={"/keepvol": vol})
def run_cell(item: dict, nvgpu: str, dew: str, jax: str, bundle: str, token: str, keep: bool) -> dict:
    env = dict(os.environ, GH_TOKEN=token, PATH="/root/.cargo/bin:" + os.environ["PATH"])

    def sh(cmd, **kw):
        return subprocess.run(cmd, shell=True, cwd="/w", env=env, capture_output=True, text=True, **kw)

    os.makedirs("/w", exist_ok=True)
    t0 = time.time()
    steps = [
        f"git clone -q {REPO}.git nvgpu-lean && cd nvgpu-lean && git checkout -q {nvgpu}",
        f"git clone -q https://x-access-token:$GH_TOKEN@github.com/AshishKumar4/dew.git && cd dew && git checkout -q {dew}",
        "cd dew && uv venv -q --python 3.12 .venv && . .venv/bin/activate && "
        f"python3 ../nvgpu-lean/validation/heldout/relock.py locks/cuda13.txt {jax} https://pypi.dewml.dev/simple "
        "> locks/heldout.txt && sh tools/install_environment.sh heldout",
        # The bundle unpacks to ./nvgpu-lean, the checkout's name: it goes beside it instead.
        f"curl -fsSL -o b.tgz {REPO}/releases/download/{bundle}/nvgpu-lean-bundle.tar.gz && "
        f"curl -fsSL -o b.tgz.sha256 {REPO}/releases/download/{bundle}/nvgpu-lean-bundle.tar.gz.sha256 && "
        "sed -i 's/nvgpu-lean-bundle.tar.gz/b.tgz/' b.tgz.sha256 && sha256sum -c b.tgz.sha256 && "
        "mkdir -p bdir && tar xzf b.tgz -C bdir && mv bdir/nvgpu-lean bundle",
    ]
    log = []
    for s in steps:
        r = sh(s)
        log.append(f"$ {s.split('&&')[0][:120]}\nexit {r.returncode} at {time.time() - t0:.0f} s\n"
                   f"{r.stdout[-2000:]}{r.stderr[-3000:]}")
        if r.returncode != 0:
            return {"setup.log": "\n".join(log)}
    setup = time.time() - t0
    run = (". dew/.venv/bin/activate && export VIRTUAL_ENV=/w/dew/.venv NVGPU_LEAN_HOME=/w/bundle && "
           f"CELL={item['cell']} CLOCK={item['clock']} TIMED={item['timed']} GPU={item.get('gpu', 'b300')} "
           f"TSIM={item.get('tsim', '')} TSIM_KEEP=/w/keep DEW=/w/dew bash nvgpu-lean/validation/heldout/run.sh")
    t1 = time.time()
    # A run past its time still gives back what it logged and kept.
    try:
        r = sh(run, timeout=int(5.8 * 3600))
        stdout, stderr, code = r.stdout, r.stderr, r.returncode
    except subprocess.TimeoutExpired as e:
        stdout = e.stdout.decode(errors="replace") if isinstance(e.stdout, bytes) else (e.stdout or "")
        stderr, code = "timed out", -9
    out = {"setup.log": "\n".join(log), "run.out": stdout + "\n" + stderr[-5000:],
           "times.json": json.dumps({"setup_s": round(setup), "run_s": round(time.time() - t1), "exit": code})}
    if keep and os.path.isdir("/w/keep"):
        name = f"{item.get('gpu', 'b300')}-{item['cell']}"
        out["keep.txt"] = "\n".join(f"{f} {os.path.getsize('/w/keep/' + f)}" for f in sorted(os.listdir("/w/keep")))
        sh(f"mkdir -p /keepvol/{name} && cp /w/keep/*.tsim /keepvol/{name}/")
        vol.commit()
    for f in ("heldout.log", "rust.log"):
        p = f"/w/nvgpu-lean/validation/heldout/{f}"
        if os.path.exists(p):
            out[f] = open(p, errors="replace").read()[-2_000_000:]
    return out


@app.local_entrypoint()
def main(cell: str, clock: str, timed: str, nvgpu: str, bundle: str, out: str, gpu: str = "b300", tsim: str = "",
         dew: str = "8f18825969b652937f5ebe5688e821fe6349c7b2", jax: str = "0.12.2.post31", keep: bool = False):
    token = subprocess.run(["gh", "auth", "token"], capture_output=True, text=True).stdout.strip()
    item = {"cell": cell, "clock": clock, "timed": timed, "gpu": gpu, "tsim": tsim}
    t0 = time.time()
    res = run_cell.remote(item, nvgpu, dew, jax, bundle, token, keep)
    os.makedirs(out, exist_ok=True)
    for k, v in res.items():
        open(os.path.join(out, k), "w").write(v)
    print(json.dumps({**item, "wall_s": round(time.time() - t0), "files": sorted(res)}))
