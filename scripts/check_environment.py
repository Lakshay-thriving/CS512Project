"""
check_environment.py
--------------------
Environment verification script for the echonet-mamba project.

Checks:
  1. Python and PyTorch versions
  2. Best available device (CUDA / MPS / CPU)
  3. Tensor creation on the selected device
  4. Matrix multiplication (basic compute sanity check)
  5. Tiny neural network forward pass
  6. Loss calculation
  7. Backward propagation
  8. Optimizer parameter update

Run from the project root:
    python scripts/check_environment.py
"""

import sys
import time

# ── stdlib / third-party imports ─────────────────────────────────────────────
try:
    import torch
    import torch.nn as nn
except ImportError as exc:
    print(f"[FAIL] Could not import PyTorch: {exc}")
    print("       Install with:  pip install torch torchvision")
    sys.exit(1)

# Add project root to path so `src` is importable when running from any CWD
import pathlib
PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.device import get_device, device_summary  # noqa: E402


# ── helpers ───────────────────────────────────────────────────────────────────

def section(title: str) -> None:
    """Print a formatted section header."""
    print(f"\n{'=' * 60}")
    print(f"  {title}")
    print(f"{'=' * 60}")


def check(label: str, ok: bool, detail: str = "") -> bool:
    """Print a pass/fail line and return the ok flag."""
    status = "[PASS]" if ok else "[FAIL]"
    line = f"  [{status}]  {label}"
    if detail:
        line += f"  ->  {detail}"
    print(line)
    return ok


# ── main verification routine ─────────────────────────────────────────────────

def main() -> None:
    all_passed = True

    # ── 1. Versions ──────────────────────────────────────────────────────────
    section("1. Version Information")

    py_ver = sys.version.split()[0]
    pt_ver = torch.__version__

    all_passed &= check("Python version", True, py_ver)
    all_passed &= check("PyTorch version", True, pt_ver)

    # ── 2. Device detection ──────────────────────────────────────────────────
    section("2. Device Detection")

    summary = device_summary()
    device = torch.device(summary["device"])

    all_passed &= check("Device selected", True, summary["device"])
    all_passed &= check("CUDA available", True, str(summary["cuda_available"]))
    all_passed &= check("MPS  available", True, str(summary["mps_available"]))

    if summary["cuda_available"]:
        all_passed &= check(
            "CUDA device name",
            True,
            summary.get("cuda_device_name", "unknown"),
        )
        all_passed &= check(
            "CUDA compute capability",
            True,
            str(summary.get("cuda_capability", "unknown")),
        )

    # ── 3. Tensor creation ───────────────────────────────────────────────────
    section("3. Tensor Creation on Device")

    try:
        t = torch.randn(4, 4, device=device)
        ok = t.device.type == device.type
        all_passed &= check("Create 4x4 tensor", ok, f"shape={list(t.shape)}, device={t.device}")
    except Exception as exc:
        all_passed &= check("Create 4x4 tensor", False, str(exc))

    # ── 4. Matrix multiplication ─────────────────────────────────────────────
    section("4. Matrix Multiplication")

    try:
        a = torch.randn(64, 128, device=device)
        b = torch.randn(128, 64, device=device)
        t0 = time.perf_counter()
        c = torch.matmul(a, b)
        elapsed = (time.perf_counter() - t0) * 1000
        ok = c.shape == torch.Size([64, 64])
        all_passed &= check(
            "matmul(64x128, 128x64)",
            ok,
            f"output shape={list(c.shape)}, time={elapsed:.2f} ms",
        )
    except Exception as exc:
        all_passed &= check("matmul", False, str(exc))

    # ── 5. Tiny neural network ───────────────────────────────────────────────
    section("5. Neural Network Forward Pass")

    try:
        class TinyNet(nn.Module):
            """A minimal MLP: 16 -> 32 -> 8 -> 1."""

            def __init__(self) -> None:
                super().__init__()
                self.net = nn.Sequential(
                    nn.Linear(16, 32),
                    nn.ReLU(),
                    nn.Linear(32, 8),
                    nn.ReLU(),
                    nn.Linear(8, 1),
                )

            def forward(self, x: torch.Tensor) -> torch.Tensor:  # noqa: D102
                return self.net(x)

        model = TinyNet().to(device)
        param_count = sum(p.numel() for p in model.parameters())
        all_passed &= check("Build TinyNet", True, f"parameters={param_count:,}")

        x = torch.randn(8, 16, device=device)          # batch=8, features=16
        y_pred = model(x)
        ok = y_pred.shape == torch.Size([8, 1])
        all_passed &= check(
            "Forward pass (batch=8)",
            ok,
            f"output shape={list(y_pred.shape)}",
        )
    except Exception as exc:
        all_passed &= check("Forward pass", False, str(exc))

    # ── 6. Loss calculation ──────────────────────────────────────────────────
    section("6. Loss Calculation")

    try:
        y_true = torch.randn(8, 1, device=device)
        criterion = nn.MSELoss()
        loss = criterion(y_pred, y_true)
        ok = loss.ndim == 0 and not torch.isnan(loss)
        all_passed &= check("MSE loss", ok, f"loss={loss.item():.6f}")
    except Exception as exc:
        all_passed &= check("MSE loss", False, str(exc))

    # ── 7. Backward propagation ──────────────────────────────────────────────
    section("7. Backward Propagation")

    try:
        loss.backward()
        # Check that at least one parameter has a gradient
        has_grad = any(
            p.grad is not None and not torch.all(p.grad == 0)
            for p in model.parameters()
        )
        all_passed &= check("Gradients computed", has_grad)
    except Exception as exc:
        all_passed &= check("Backward pass", False, str(exc))

    # ── 8. Optimizer update ──────────────────────────────────────────────────
    section("8. Optimizer Parameter Update")

    try:
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

        # Record weights before step
        before = [p.data.clone() for p in model.parameters()]

        optimizer.step()

        # Verify at least one parameter changed
        changed = any(
            not torch.equal(p.data, b)
            for p, b in zip(model.parameters(), before)
        )
        all_passed &= check("Adam step updates weights", changed)
    except Exception as exc:
        all_passed &= check("Optimizer step", False, str(exc))

    # ── Summary ──────────────────────────────────────────────────────────────
    section("Summary")

    if all_passed:
        print("  +================================================+")
        print("  |  PASS: Environment is READY for deep learning  |")
        print("  +================================================+")
        sys.exit(0)
    else:
        print("  +================================================+")
        print("  |  FAIL: One or more checks failed               |")
        print("  +================================================+")
        sys.exit(1)


if __name__ == "__main__":
    main()
