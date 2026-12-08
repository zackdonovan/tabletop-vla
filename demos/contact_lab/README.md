# Replay one simulated pick and place

Use a trusted full Git checkout on Linux with Python 3.12, Git, sha256sum and Mesa software EGL. From the repository root in a virtual environment:

    python -m pip install -r demos/contact_lab/requirements.txt
    python -I -B demos/contact_lab/demo.py /absolute/new-result

Open replay.gif for the learned run and metrics.json for all four conditions. The replay checks the packaged checkpoint and simulator files before running nominal confirmation layout 0. It compares the learned policy with a privileged teacher and repeats the learned run with a wrong instruction or blank camera. Both requested and presented goals are scored. The movie's actions must match the scored learned episode. Use a new output directory for each run.

These are four matched conditions on one reused simulated layout. The replay uses existing weights and measures neither new-layout robustness nor physical performance.
