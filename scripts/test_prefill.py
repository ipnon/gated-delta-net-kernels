"""
Standalone Modal test for GDN prefill kernel.

Usage: modal run scripts/test_prefill.py
"""

import modal

app = modal.App("gdn-prefill-test")

image = (
    modal.Image.from_registry("nvidia/cuda:12.8.1-devel-ubuntu24.04", add_python="3.12")
    .pip_install("torch")
    .add_local_file("solution/cuda/kernel.cu", remote_path="/app/kernel.cu")
)


@app.function(image=image, gpu="L4", timeout=300)
def test_prefill():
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
        "-arch=sm_89",
        "/app/kernel.cu",
    ], check=True)
    print("Compiled.\n")

    lib = ctypes.CDLL("/app/kernel.so")
    lib.launch_gdn_prefill.restype = None
    lib.launch_gdn_prefill.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_float, ctypes.c_int,
    ]

    def launch(out, ns, q, k, v, state, A_log, a, dt_bias, b, cu_seqlens, scale, num_seqs):
        lib.launch_gdn_prefill(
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
            ctypes.c_void_p(cu_seqlens.data_ptr()),
            ctypes.c_float(scale),
            ctypes.c_int(num_seqs),
        )
        torch.cuda.synchronize()

    # --- Reference implementation (from contest) ---
    def reference(q, k, v, state, A_log, a, dt_bias, b, cu_seqlens, scale):
        total_seq_len, num_q_heads, head_size = q.shape
        num_v_heads = v.shape[1]
        num_k_heads = k.shape[1]
        num_sab_heads = max(num_q_heads, num_v_heads)
        num_seqs = cu_seqlens.size(0) - 1
        device = q.device

        if scale is None or scale == 0.0:
            scale = 1.0 / math.sqrt(head_size)

        x = a.float() + dt_bias.float()
        g = torch.exp(-torch.exp(A_log.float()) * F.softplus(x))
        beta = torch.sigmoid(b.float())

        q_exp = q.repeat_interleave(num_v_heads // num_q_heads, dim=1)
        k_exp = k.repeat_interleave(num_v_heads // num_k_heads, dim=1)

        output = torch.zeros(
            (total_seq_len, num_sab_heads, head_size), dtype=torch.bfloat16, device=device
        )
        new_state = torch.zeros(
            (num_seqs, num_sab_heads, head_size, head_size), dtype=torch.float32, device=device
        )

        for seq_idx in range(num_seqs):
            seq_start = int(cu_seqlens[seq_idx].item())
            seq_end = int(cu_seqlens[seq_idx + 1].item())
            seq_len = seq_end - seq_start

            if seq_len <= 0:
                continue

            if state is not None:
                state_HKV = state[seq_idx].clone().float().transpose(-1, -2)
            else:
                state_HKV = torch.zeros(
                    (num_sab_heads, head_size, head_size), dtype=torch.float32, device=device
                )

            for i in range(seq_len):
                t = seq_start + i
                q_H1K = q_exp[t].unsqueeze(1).float()
                k_H1K = k_exp[t].unsqueeze(1).float()
                v_H1V = v[t].unsqueeze(1).float()
                g_H11 = g[t].unsqueeze(1).unsqueeze(2)
                beta_H11 = beta[t].unsqueeze(1).unsqueeze(2)

                old_state_HKV = g_H11 * state_HKV
                old_v_H1V = k_H1K.float() @ old_state_HKV.float()
                new_v_H1V = beta_H11 * v_H1V + (1 - beta_H11) * old_v_H1V
                state_remove = torch.einsum('hkl,hlv->hkv', k_H1K.transpose(-1, -2), old_v_H1V)
                state_update = torch.einsum('hkl,hlv->hkv', k_H1K.transpose(-1, -2), new_v_H1V)
                state_HKV = old_state_HKV - state_remove + state_update

                o_H1V = scale * (q_H1K.float() @ state_HKV.float())
                output[t] = o_H1V.squeeze(1).to(torch.bfloat16)

            new_state[seq_idx] = state_HKV.transpose(-1, -2)

        return output, new_state

    # --- Tests ---
    print("GDN Prefill Kernel — Correctness Test")
    print("=" * 60)

    torch.manual_seed(42)
    device = "cuda"
    all_pass = True

    test_cases = [
        # (num_seqs, seq_lengths, state_scale)
        # state_scale=0 means zero initial state (realistic prefill)
        (1, [1],          1.0),   # single token, random state
        (1, [4],          1.0),   # short, random state
        (1, [16],         0.0),   # medium, zero state (realistic)
        (1, [64],         0.0),   # long, zero state
        (2, [4, 8],       0.0),   # multi-seq, zero state
        (4, [1, 2, 4, 8], 0.0),  # mixed lengths, zero state
        (2, [4, 8],       1.0),   # multi-seq, random state (may diverge)
        (1, [16],         1.0),   # medium, random state (unstable — for reference)
    ]

    for num_seqs, seq_lens, state_scale in test_cases:
        total_seq_len = sum(seq_lens)
        cu_seqlens = torch.zeros(num_seqs + 1, dtype=torch.int64, device=device)
        for i, sl in enumerate(seq_lens):
            cu_seqlens[i + 1] = cu_seqlens[i] + sl

        q = torch.randn(total_seq_len, 16, 128, device=device, dtype=torch.bfloat16)
        k = torch.randn(total_seq_len, 16, 128, device=device, dtype=torch.bfloat16)
        v = torch.randn(total_seq_len, 32, 128, device=device, dtype=torch.bfloat16)
        state = torch.randn(num_seqs, 32, 128, 128, device=device, dtype=torch.float32) * state_scale
        A_log = torch.randn(32, device=device, dtype=torch.float32)
        a = torch.randn(total_seq_len, 32, device=device, dtype=torch.bfloat16)
        dt_bias = torch.randn(32, device=device, dtype=torch.float32)
        b = torch.randn(total_seq_len, 32, device=device, dtype=torch.bfloat16)
        scale = 1.0 / math.sqrt(128)

        ref_out, ref_state = reference(q, k, v, state, A_log, a, dt_bias, b, cu_seqlens, scale)

        our_out = torch.empty_like(ref_out)
        our_state = torch.empty_like(ref_state)
        launch(our_out, our_state, q, k, v, state, A_log, a, dt_bias, b, cu_seqlens, scale, num_seqs)

        # Contest tolerance: atol=1e-2, rtol=1e-2
        out_ok = torch.allclose(ref_out.float(), our_out.float(), atol=1e-2, rtol=1e-2)
        state_ok = torch.allclose(ref_state, our_state, atol=1e-2, rtol=1e-2)
        out_abs = (ref_out.float() - our_out.float()).abs().max().item()
        state_abs = (ref_state - our_state).abs().max().item()
        passed = out_ok and state_ok

        ref_state_mag = ref_state.abs().max().item()
        ref_out_mag = ref_out.float().abs().max().item()
        label = f"seqs={num_seqs} lens={seq_lens} s={state_scale}"
        status = "PASS" if passed else "FAIL"
        print(f"  {label:30s} {status}")
        print(f"    output:  err={out_abs:.2e}  ref_mag={ref_out_mag:.2e}  allclose={out_ok}")
        print(f"    state:   err={state_abs:.2e}  ref_mag={ref_state_mag:.2e}  allclose={state_ok}")
        if not passed:
            all_pass = False

    print()
    if all_pass:
        print("ALL TESTS PASSED")
    else:
        print("SOME TESTS FAILED")


@app.local_entrypoint()
def main():
    test_prefill.remote()
