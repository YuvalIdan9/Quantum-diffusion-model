import subprocess
import torch


def run_cmd(cmd):
    try:
        out = subprocess.check_output(cmd, shell=True, text=True)
        return out.strip()
    except Exception as e:
        return f"Error running command '{cmd}': {e}"


def print_gpu_info():
    print("="*70)
    print("🔍 GPU DEVICE CAPABILITY CHECK")
    print("="*70)

    if not torch.cuda.is_available():
        print("❌ CUDA not available — PyTorch cannot see any GPU.")
    else:
        n = torch.cuda.device_count()
        print(f"✅ PyTorch sees {n} CUDA device(s).")

        for i in range(n):
            props = torch.cuda.get_device_properties(i)
            print(f"\n🟩 GPU {i}: {props.name}")
            print(f"   Total VRAM: {props.total_memory / 1024**3:.2f} GB")
            print(f"   Multiprocessors: {props.multi_processor_count}")
            print(f"   Compute Capability: {props.major}.{props.minor}")
            print(f"   CUDA Cores (approx): {props.multi_processor_count * 128}")
            print(f"   Device Capability Flags: {props}")

            try:
                torch.cuda.set_device(i)
                x = torch.rand((1024, 1024), device=f"cuda:{i}")
                del x
                torch.cuda.synchronize()
                print("   ✅ CUDA memory allocation test succeeded.")
            except Exception as e:
                print(f"   ❌ Allocation failed: {e}")

    print("\n" + "="*70)
    print("🧩 MIG MODE / DRIVER INFO")
    print("="*70)
    mig_info = run_cmd("nvidia-smi -L")
    if "MIG" in mig_info:
        print("⚠️ MIG mode detected! The GPU may be partitioned:")
    else:
        print("✅ No MIG partitions detected (full GPUs).")