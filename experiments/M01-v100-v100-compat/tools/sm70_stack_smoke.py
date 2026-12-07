import torch
import triton
import triton.language as tl


@triton.jit
def add_kernel(x, y, out, n: tl.constexpr):
    i = tl.program_id(0) * 256 + tl.arange(0, 256)
    tl.store(out + i, tl.load(x + i, i < n, 0) + tl.load(y + i, i < n, 0), i < n)


def main():
    print(
        {
            "torch": torch.__version__,
            "torch_cuda": torch.version.cuda,
            "triton": triton.__version__,
            "device": torch.cuda.get_device_name(),
            "capability": torch.cuda.get_device_capability(),
            "arch_list": torch.cuda.get_arch_list(),
        }
    )
    n = 4096
    x = torch.arange(n, device="cuda", dtype=torch.float16)
    y = x * 2
    out = torch.empty_like(x)
    add_kernel[(triton.cdiv(n, 256),)](x, y, out, n)
    torch.cuda.synchronize()
    torch.testing.assert_close(out, x + y)
    print("triton_sm70=PASS")

    static_x = torch.randn(128, device="cuda")
    static_out = torch.empty_like(static_x)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        static_out.copy_(static_x * 3)
    graph.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(static_out, static_x * 3)
    print("cuda_graph_replay=PASS")


if __name__ == "__main__":
    main()
