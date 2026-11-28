FROM python:3.10-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 libgl1 && \
    rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
RUN python -m pip install --no-cache-dir -r requirements.txt

COPY src/ src/
COPY scripts/demo_mamba_video.py scripts/demo_mamba_video.py
COPY paired_test/config.json paired_test/config.json
COPY echonet_ef_full/best.pt echonet_ef_full/best.pt
COPY outputs/mamba_full/best.pt outputs/mamba_full/best.pt

# A Git LFS pointer is a small text file, not a usable checkpoint.
RUN python -c "from pathlib import Path; paths = [Path('echonet_ef_full/best.pt'), Path('outputs/mamba_full/best.pt')]; assert all(p.stat().st_size > 100_000_000 for p in paths), 'Run git lfs pull before docker build'"

ENTRYPOINT ["python", "scripts/demo_mamba_video.py"]
