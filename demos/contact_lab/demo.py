"""Replay one frozen confirmation layout with the native learned policy and controls."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

PIN = "98479a3ae8e05a0b0d898cb29efb4d160ba4a02d"
CHECKPOINT = "a872a854572c33b7caaa2dae631f3175395d1d28d16ea596183a66be561b3a2e"


def check_result(result, kind):
    expected = kind in ("teacher", "full")
    if bool(result["success"]) != expected or all(result["checks"].values()) != expected:
        raise ValueError(f"{kind}: unexpected requested-goal outcome")
    if bool(result["shown_success"]) != (kind != "blank"):
        raise ValueError(f"{kind}: unexpected presented-goal outcome")
    if bool(result["capped"]) != (kind == "blank"):
        raise ValueError(f"{kind}: unexpected stopping outcome")


def run(source, out):
    os.environ.update(MUJOCO_GL="egl", LIBGL_ALWAYS_SOFTWARE="1", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
    sys.dont_write_bytecode = True
    os.chdir(source)
    ancestry = subprocess.run(
        ["git", "--no-replace-objects", "-C", source, "merge-base", "--is-ancestor", PIN, "HEAD"]
    )
    if ancestry.returncode:
        raise ValueError("cannot verify descent from pinned scientific base")
    pinned = {
        "contact/frozen.sha256": "2f696c7802b1372db1b804c18f5ff235fc2c47af3799485bbd955ab1193f47b0",
        "contact_policy/frozen.sha256": "b3eec4636414f32b0081098893e8538f97c82a4f7c80bce7b8a0d962bff266ad",
        "env.py": "a105fcddce2425bd8f87bccc48fbc7570b03a6cdfff9398e398b8f8f0b982c45",
        "policy.py": "fb8f0bb6bf330bbb71f960c5f93773adec99c5fd02398c7c067b0e473fd14a7c",
    }
    for path, expected in pinned.items():
        if hashlib.sha256(Path(path).read_bytes()).hexdigest() != expected:
            raise ValueError(f"changed scientific input: {path}")
    subprocess.run(["git", "diff", "--exit-code", "HEAD", "--", "*.py", "*.npz", "*.sha256"], check=True)
    for path in ("contact_policy/frozen.sha256", "contact/frozen.sha256"):
        subprocess.run(["sha256sum", "--check", "--status", path], check=True)
    if hashlib.sha256(Path("contact_policy/model.npz").read_bytes()).hexdigest() != CHECKPOINT:
        raise ValueError("wrong learned checkpoint")
    sys.path[:0] = [str(source / "contact_policy"), str(source / "contact"), str(source)]
    from eval import episode
    from learn import Learner
    from env import TEST, phrase, seed
    from sim import Physical, config
    from PIL import Image

    if out.exists():
        raise FileExistsError(out)
    target = TEST[0]
    rows = []
    physics = Physical(render=True)
    cfg = config("vla-confirm-v1", 0)
    try:
        for kind in ("teacher", "full", "shuffle", "blank"):
            shown = TEST[1] if kind == "shuffle" else target
            result = episode(physics, Learner(), cfg, 0, target, shown, "nominal", kind, 2)
            check_result(result, kind)
            rows.append(dict(policy=kind, requested=phrase(*target, 2), presented=phrase(*shown, 2),
                             policy_rgb_reads=len(result["render_ms"]),
                             **{k: result[k] for k in ("checks", "success", "shown_success", "steps", "capped",
                                                      "lift_m", "carry_m", "error_m", "contact_samples")}))
            if kind == "full":
                original_actions = result["actions"]
        # Native movie mode refreshes camera every decision. Validate it independently.
        frames = []
        movie = episode(physics, Learner(), cfg, 0, target, target, "nominal", "full", 2, frames)
        check_result(movie, "full")
        if movie["actions"] != original_actions:
            raise ValueError("rendered trajectory differs from scored policy actions")
        frames.append(physics.rgb())
    finally:
        if physics.renderer is not None:
            physics.renderer.close()
    out.mkdir(parents=True)
    images = [Image.fromarray(f).resize((320, 320), Image.Resampling.NEAREST) for f in frames[::2]]
    images.append(Image.fromarray(frames[-1]).resize((320, 320), Image.Resampling.NEAREST))
    images[0].save(out / "replay.gif", save_all=True, append_images=images[1:], duration=100, loop=0)
    report = dict(source=PIN, checkpoint_sha256=CHECKPOINT, layout=0, split="vla-confirm-v1",
                  layout_seed=seed("contact-vla-confirm-v1", 0),
                  physics_seed=seed("contact-physical-vla-confirm-v1", 0),
                  condition="nominal", template_index=2, movie_actions_match=True, episodes=rows)
    (out / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, nargs="?", default=Path(__file__).resolve().parents[2])
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.source.resolve(), args.output.resolve())
