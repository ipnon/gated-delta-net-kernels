"""
Standalone Modal test for GDN decode kernel.
Bypasses flashinfer_bench — carries kernel source and reference inline.

Usage: modal run scripts/test_decode.py
"""

import modal

app = modal.App("gdn-decode-test")

image = (
    modal.Image.from_registry("nvidia/cuda:12.8.1-devel-ubuntu24.04", add_python="3.12")
    .pip_install("torch")
    .add_local_file("solution/cuda/kernel.cu", remote_path="/app/kernel.cu")
)


@app.function(image=image, gpu="L4", timeout=300)
def test_decode():
    import math
    import subprocess
    import ctypes
    import torch
    import torch.nn.functional as F

    # Compile the CUDA kernel
    print("Compiling kernel.cu ...")
    subprocess.run([
        "nvcc", "--shared", "-o", "/app/kernel.so",
        "--compiler-options", "-fPIC",
        "-arch=sm_89",  # L4 = Ada Lovelace
        "/app/kernel.cu",
    ], check=True)
    print("Compiled.\n")

    lib = ctypes.CDLL("/app/kernel.so")
    lib.launch_gdn_decode.restype = None
    lib.launch_gdn_decode.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_float, ctypes.c_int,
    ]

    def launch(out, ns, q, k, v, state, A_log, a, dt_bias, b, scale):
        lib.launch_gdn_decode(
            ctypes.c_void_p(out.data_ptr()),
            ctypes.c_void_p(ns.data_ptr()),
            ctypes.c_void_p(q.data_ptr()),
            ctypes.c_void_p(k.data_ptr()),
            ctypes.c_void_p(v.data_ptr()),
            ctypes.c_void_p(state.data_ptr()),
            ctypes.c_void_p(A_log.data_ptr()),
            ctypes.c_void_p(a.data_ptr()),
            ctypes.c_void_p(dt_bias.data_ptr()),
            ctypes.c_void_p(b.data_ptr()),
            ctypes.c_float(scale),
            ctypes.c_int(q.shape[0]),
        )
        torch.cuda.synchronize()

    # --- Reference implementation (from contest) ---
    def reference(q, k, v, state, A_log, a, dt_bias, b, scale):
        B, T, num_q_heads, K = q.shape
        num_v_heads = v.shape[2]
        V = v.shape[3]

        if scale is None or scale == 0.0:
            scale = 1.0 / math.sqrt(K)

        x = a.float() + dt_bias.float()
        g = torch.exp(-torch.exp(A_log.float()) * F.softplus(x))
        beta = torch.sigmoid(b.float())

        q_f32 = q.squeeze(1).float()
        k_f32 = k.squeeze(1).float()
        v_f32 = v.squeeze(1).float()
        g_f32 = g.squeeze(1).float()
        beta_f32 = beta.squeeze(1).float()

        if state is not None:
            state_f32 = state.float()
        else:
            state_f32 = torch.zeros(B, num_v_heads, V, K, dtype=torch.float32, device=q.device)

        q_exp = q_f32.repeat_interleave(num_v_heads // num_q_heads, dim=1)
        k_exp = k_f32.repeat_interleave(num_v_heads // num_q_heads, dim=1)

        new_state = torch.zeros_like(state_f32)
        output = torch.zeros(B, num_v_heads, V, dtype=torch.float32, device=q.device)

        for b_idx in range(B):
            for h_idx in range(num_v_heads):
                q_h = q_exp[b_idx, h_idx]
                k_h = k_exp[b_idx, h_idx]
                v_h = v_f32[b_idx, h_idx]
                h_state = state_f32[b_idx, h_idx].clone().transpose(-1, -2)
                g_val = g_f32[b_idx, h_idx]
                beta_val = beta_f32[b_idx, h_idx]

                old_state = g_val * h_state
                old_v = k_h @ old_state
                new_v = beta_val * v_h + (1 - beta_val) * old_v
                state_remove = k_h.unsqueeze(1) @ old_v.unsqueeze(0)
                state_update = k_h.unsqueeze(1) @ new_v.unsqueeze(0)
                h_state = old_state - state_remove + state_update

                output[b_idx, h_idx] = scale * (q_h @ h_state)
                new_state[b_idx, h_idx] = h_state.transpose(-1, -2)

        output = output.unsqueeze(1).to(torch.bfloat16)
        return output, new_state

    # --- Test across batch sizes ---
    print("GDN Decode Kernel — Correctness Test")
    print("=" * 60)

    torch.manual_seed(42)
    device = "cuda"
    all_pass = True

    for B in [1, 2, 4, 8]:
        q = torch.randn(B, 1, 16, 128, device=device, dtype=torch.bfloat16)
        k = torch.randn(B, 1, 16, 128, device=device, dtype=torch.bfloat16)
        v = torch.randn(B, 1, 32, 128, device=device, dtype=torch.bfloat16)
        state = torch.randn(B, 32, 128, 128, device=device, dtype=torch.float32)
        A_log = torch.randn(32, device=device, dtype=torch.float32)
        a = torch.randn(B, 1, 32, device=device, dtype=torch.bfloat16)
        dt_bias = torch.randn(32, device=device, dtype=torch.float32)
        b = torch.randn(B, 1, 32, device=device, dtype=torch.bfloat16)
        scale = 1.0 / math.sqrt(128)

        ref_out, ref_state = reference(q, k, v, state, A_log, a, dt_bias, b, scale)

        our_out = torch.empty_like(ref_out)
        our_state = torch.empty_like(ref_state)
        launch(our_out, our_state, q, k, v, state, A_log, a, dt_bias, b, scale)

        # Contest tolerance: atol=1e-2, rtol=1e-2
        out_ok = torch.allclose(ref_out.float(), our_out.float(), atol=1e-2, rtol=1e-2)
        state_ok = torch.allclose(ref_state, our_state, atol=1e-2, rtol=1e-2)
        out_abs = (ref_out.float() - our_out.float()).abs().max().item()
        state_abs = (ref_state - our_state).abs().max().item()
        passed = out_ok and state_ok

        status = "PASS" if passed else "FAIL"
        print(f"  B={B}: {status}  |  output maxabs={out_abs:.2e}  state maxabs={state_abs:.2e}")
        if not passed:
            all_pass = False

    print()
    if all_pass:
        print("ALL TESTS PASSED")
    else:
        print("SOME TESTS FAILED")

    # --- Profiling ---
    print()
    print("Profiling (B=1)")
    print("=" * 60)

    B = 1
    q = torch.randn(B, 1, 16, 128, device=device, dtype=torch.bfloat16)
    k = torch.randn(B, 1, 16, 128, device=device, dtype=torch.bfloat16)
    v = torch.randn(B, 1, 32, 128, device=device, dtype=torch.bfloat16)
    state = torch.randn(B, 32, 128, 128, device=device, dtype=torch.float32)
    A_log = torch.randn(32, device=device, dtype=torch.float32)
    a = torch.randn(B, 1, 32, device=device, dtype=torch.bfloat16)
    dt_bias = torch.randn(32, device=device, dtype=torch.float32)
    b = torch.randn(B, 1, 32, device=device, dtype=torch.bfloat16)
    scale = 1.0 / math.sqrt(128)

    out = torch.empty(B, 1, 32, 128, device=device, dtype=torch.bfloat16)
    ns = torch.empty(B, 32, 128, 128, device=device, dtype=torch.float32)

    # Warmup
    for _ in range(10):
        launch(out, ns, q, k, v, state, A_log, a, dt_bias, b, scale)

    # Benchmark
    import time
    torch.cuda.synchronize()
    start = time.perf_counter()
    N_ITERS = 1000
    for _ in range(N_ITERS):
        launch(out, ns, q, k, v, state, A_log, a, dt_bias, b, scale)
    elapsed = time.perf_counter() - start

    us_per_call = elapsed / N_ITERS * 1e6
    print(f"  {us_per_call:.1f} us/call  ({N_ITERS} iters)")

    state_bytes = B * 32 * 128 * 128 * 4
    total_mem = state_bytes * 2
    bw_gbs = total_mem / (us_per_call * 1e-6) / 1e9
    print(f"  State I/O: {total_mem / 1024:.0f} KB (read + write)")
    print(f"  Effective bandwidth: {bw_gbs:.1f} GB/s")


@app.local_entrypoint()
def main():
    test_decode.remote()
