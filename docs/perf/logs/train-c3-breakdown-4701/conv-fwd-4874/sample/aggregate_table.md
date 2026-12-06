| 指標 | after_cpu（n=3） | after_metal（n=3） |
| --- | --- | --- |
| busy | 33981（33551–33985） | 4417（4328–4434） |
| busy:gemm(cpu) | 48.5（48.3–49.2） | 0.0（0.0–0.0） |
| busy:contiguous | 1.3（1.3–1.3） | 21.5（21.4–22.6） |
| busy:im2col/col2im | 15.7（15.1–16.2） | 0.0（0.0–0.0） |
| busy:memmove/bzero/memset | 6.8（6.6–6.9） | 46.4（46.0–47.1） |
| busy:elementwise(cpu) | 11.8（10.0–12.8） | 0.0（0.0–0.0） |
| busy:alloc | 4.8（4.8–4.8） | 0.3（0.3–0.3） |
| busy:Tensor::get | 0.0（0.0–0.0） | 0.0（0.0–0.0） |
| busy:iokit | 0.0（0.0–0.0） | 19.2（17.8–20.2） |
| busy:other | 11.1（10.9–11.6） | 12.2（12.0–12.6） |
| main | 6661（6652–6713） | 10079（10072–10096） |
| main:wait | 55.8（55.7–55.9） | 64.7（64.7–64.9） |
| main:contiguous | 6.7（6.6–6.7） | 9.4（9.4–9.7） |
| main:memmove/bzero/memset | 5.8（5.5–5.9） | 20.2（20.2–20.3） |
| main:contiguous bwd gemm_batched | 0.0（0.0–0.0） | 0.0（0.0–0.0） |
| main:contiguous bwd other | 3.8（3.8–3.8） | 2.1（2.1–2.1） |
| main:contiguous fwd gemm_batched | 0.0（0.0–0.0） | 0.0（0.0–0.0） |
| main:contiguous fwd other | 2.9（2.8–2.9） | 7.3（7.3–7.6） |
| main:waitUntilCompleted(incl) | 0.0（0.0–0.0） | 64.8（64.7–64.9） |
| main:im2col/col2im(incl) | 10.8（10.7–11.0） | 5.9（5.8–5.9） |
| main:Var::max materialize(incl) | 1.8（1.6–1.9） | 7.4（7.4–7.5） |
