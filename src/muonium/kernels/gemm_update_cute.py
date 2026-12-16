"""Optional CuTeDSL residual and cautious Muon update epilogues."""

from cutlass import BFloat16, Float32
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T
from quack.epilogue import F2, gemm_epilogue


def _rounded_scale(x, beta):
    # Contracting this multiply with the accumulator add changes the BF16 iterate.
    if isinstance(x, F2):
        return F2(_rounded_scale(x.lo, beta), _rounded_scale(x.hi, beta))
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Float32(x).ir_value(), Float32(beta).ir_value()],
            "mul.rn.f32 $0, $1, $2;",
            "=f,f,f",
            has_side_effects=False,
            is_align_stack=False,
        )
    )


@gemm_epilogue(vectorize=False)
def _residual(acc, c, beta):
    return {"D": acc + _rounded_scale(c, beta)}


def _apply_lane(u, p, lr, wd):
    y = Float32(BFloat16(u))
    return p - (y * lr + wd * p * Float32(y * p > 0.0))


@gemm_epilogue(vectorize=False)
def _apply(acc, c, x, beta, lr, wd):
    u = acc + _rounded_scale(x, beta)
    if isinstance(u, F2):
        return {"D": F2(_apply_lane(u.lo, c.lo, lr, wd), _apply_lane(u.hi, c.hi, lr, wd))}
    return {"D": _apply_lane(u, c, lr, wd)}
