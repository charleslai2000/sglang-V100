import torch, tilelang, tilelang.language as T
@tilelang.jit(out_idx=[1])
def addk(n):
    @T.prim_func
    def main(A: T.Tensor((n,), "float16"), B: T.Tensor((n,), "float16")):
        with T.Kernel(T.ceildiv(n, 256), threads=256) as bx:
            for i in T.Parallel(256):
                B[bx*256+i] = A[bx*256+i] + 1.0
    return main
n=1024
a=torch.randn(n, device="cuda", dtype=torch.float16)
b=addk(n)(a)
print("tilelang gpu ok:", torch.allclose(b, a+1, atol=1e-3), b.dtype)
