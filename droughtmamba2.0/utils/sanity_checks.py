# utils/sanity_checks.py

"""
Mandatory Sanity Checks.
1. Identity mapping -- model can learn to predict last input frame
2. One-pixel shift sensitivity -- shifted input -> different output
3. High-frequency preservation -- output retains spectral content
"""
from __future__ import annotations

import torch
import torch.nn as nn
from typing import Dict


def identity_mapping_test(model: nn.Module, cfg, device: str = "cpu",
                          n_steps: int = 200, lr: float = 1e-3) -> Dict[str, float]:
    """
    Train the model briefly to predict the last input timestep (channel 0).
    If final MSE is very low, the architecture can in principle learn identity.
    """
    model = model.to(device).train()
    B, C, T, H, W = 2, cfg.total_in_channels, cfg.seq_len, cfg.spatial_h, cfg.spatial_w

    x = torch.randn(B, C, T, H, W, device=device)
    # Target = first feature channel of the last timestep, expanded to (B,1,H,W)
    target = x[:, 0:1, -1, :, :]

    opt = torch.optim.Adam(model.parameters(), lr=lr)
    initial_loss = final_loss = 0.0

    for step in range(n_steps):
        opt.zero_grad()
        out = model(x)["pred"]
        loss = nn.functional.mse_loss(out, target)
        if step == 0:
            initial_loss = loss.item()
        loss.backward()
        opt.step()
        final_loss = loss.item()

    return {"initial_loss": initial_loss, "final_loss": final_loss,
            "converged": final_loss < initial_loss * 0.1}


def shift_sensitivity_test(model: nn.Module, cfg, device: str = "cpu") -> Dict[str, float]:
    """
    Assert that shifting the input by 1 pixel changes the output.
    If the model is spatially aware, a shifted input must produce a shifted output.
    """
    model = model.to(device).eval()
    B, C, T, H, W = 1, cfg.total_in_channels, cfg.seq_len, cfg.spatial_h, cfg.spatial_w

    x = torch.randn(B, C, T, H, W, device=device)
    x_shifted = torch.roll(x, shifts=1, dims=-1)  # shift along W by 1 pixel

    with torch.no_grad():
        out_orig = model(x)["pred"]
        out_shift = model(x_shifted)["pred"]

    diff = (out_orig - out_shift).abs().mean().item()
    return {"mean_abs_diff": diff, "sensitive": diff > 1e-6}


def highfreq_preservation_test(model: nn.Module, cfg,
                               device: str = "cpu") -> Dict[str, float]:
    """
    Feed high-frequency checkerboard input; check if output retains
    non-trivial high-frequency content (spectrum not collapsed to DC).
    """
    model = model.to(device).eval()
    B, C, T, H, W = 1, cfg.total_in_channels, cfg.seq_len, cfg.spatial_h, cfg.spatial_w

    # Checkerboard pattern across all channels/timesteps
    checker = torch.zeros(1, 1, 1, H, W, device=device)
    for i in range(H):
        for j in range(W):
            checker[0, 0, 0, i, j] = 1.0 if (i + j) % 2 == 0 else -1.0
    x = checker.expand(B, C, T, H, W).clone()

    with torch.no_grad():
        out = model(x)["pred"]  # (B, 1, H, W)

    # 2D FFT of output
    fft = torch.fft.fft2(out[0, 0].float())
    power = torch.abs(fft) ** 2
    total_power = power.sum().item()
    dc_power = power[0, 0].item()
    hf_ratio = 1.0 - dc_power / (total_power + 1e-12)

    return {"hf_ratio": hf_ratio, "preserves_hf": hf_ratio > 0.01}


def run_all_sanity_checks(model: nn.Module, cfg, device: str = "cpu") -> Dict:
    """Run all three checks and print a summary."""
    results = {}

    print("=" * 60)
    print("SANITY CHECKS")
    print("=" * 60)

    print("\n[1] Identity Mapping Test...")
    r1 = identity_mapping_test(model, cfg, device)
    results["identity"] = r1
    print(f"    Initial loss: {r1['initial_loss']:.6f}  Final: {r1['final_loss']:.6f}  "
          f"Converged: {r1['converged']}")

    print("\n[2] Pixel Shift Sensitivity Test...")
    r2 = shift_sensitivity_test(model, cfg, device)
    results["shift"] = r2
    print(f"    Mean abs diff: {r2['mean_abs_diff']:.8f}  Sensitive: {r2['sensitive']}")

    print("\n[3] High-Frequency Preservation Test...")
    r3 = highfreq_preservation_test(model, cfg, device)
    results["highfreq"] = r3
    print(f"    HF ratio: {r3['hf_ratio']:.6f}  Preserves: {r3['preserves_hf']}")

    print("=" * 60)
    all_pass = r1["converged"] and r2["sensitive"] and r3["preserves_hf"]
    print(f"ALL PASSED: {all_pass}")
    return results
