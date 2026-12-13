# VP-STO: Via-point-based Stochastic Trajectory Optimization (ICRA 2023), CPU-only, headless.
#
# Build:
#   docker build --progress=plain -t osrr/jujankowski__vp-sto:demo .
# Run the demo (runs the repository's example notebooks headless and checks the results,
# ends with "[demo] RESULT: PASS|FAIL"; about 2 minutes on a desktop CPU):
#   docker run --rm --name osrr_vpsto -e NVIDIA_VISIBLE_DEVICES=void osrr/jujankowski__vp-sto:demo
# Keep the figures (PNG of every notebook plot) on the host:
#   mkdir -p out && docker run --rm --name osrr_vpsto -e NVIDIA_VISIBLE_DEVICES=void \
#     -e DEMO_OUT=/out -v "$PWD/out:/out" --user "$(id -u):$(id -g)" osrr/jujankowski__vp-sto:demo
# Other options: -e DEMO_SEED=<int> (default 0), -e DEMO_TRIALS=<n> (runs of each stochastic
# 2D collision-avoidance example, default 10), -e MPC_EPISODES=<n> (default 10).
#
# The code needs no GPU. The NVIDIA_VISIBLE_DEVICES=void flag only matters on hosts whose
# default Docker runtime is nvidia.
FROM python:3.11-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    MPLBACKEND=Agg

# Versions of the code's era (Python 3.11 is what the notebooks were last saved with).
RUN pip install numpy==1.26.4 cma==3.3.0 matplotlib==3.8.2 shapely==2.0.2

WORKDIR /opt/vp-sto
COPY setup.py README.md ./
COPY vpsto ./vpsto
RUN pip install --no-deps .
COPY examples ./examples
COPY docker/run_demo.py ./docker/run_demo.py

RUN useradd --create-home --uid 1000 vpsto
USER vpsto
CMD ["python", "/opt/vp-sto/docker/run_demo.py"]
