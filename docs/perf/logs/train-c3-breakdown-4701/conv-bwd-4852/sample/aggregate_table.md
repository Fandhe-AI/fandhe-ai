| 指標 | after_cpu（n=3） | after_metal（n=3） |
| --- | --- | --- |
| busy | 22127（21442–22271） | 4377（4287–4515） |
| busy:gemm(cpu) | 47.5（46.5–47.7） | 0.0（0.0–0.0） |
| busy:contiguous | 0.8（0.8–0.9） | 21.6（21.4–22.3） |
| busy:im2col/col2im | 9.7（9.7–9.9） | 0.0（0.0–0.0） |
| busy:memmove/bzero/memset | 11.6（11.5–11.8） | 46.7（45.1–46.9） |
| busy:elementwise(cpu) | 14.4（14.2–14.4） | 0.0（0.0–0.0） |
| busy:alloc | 6.3（6.1–6.5） | 0.3（0.3–0.5） |
| busy:Tensor::get | 0.0（0.0–0.0） | 0.0（0.0–0.0） |
| busy:iokit | 0.0（0.0–0.0） | 18.8（17.7–21.1） |
| busy:other | 9.9（9.8–10.0） | 12.7（11.7–13.0） |
| main | 6710（6625–6734） | 10054（10012–10057） |
| main:wait | 46.8（46.4–46.9） | 64.7（64.4–64.7） |
| main:contiguous | 2.8（2.6–2.8） | 9.5（9.3–9.7） |
| main:memmove/bzero/memset | 2.1（2.0–2.2） | 20.2（20.0–20.3） |
| main:contiguous bwd gemm_batched | 0.0（0.0–0.0） | 0.0（0.0–0.0） |
| main:contiguous bwd other | 1.5（1.5–1.5） | 2.1（2.0–2.2） |
| main:contiguous fwd gemm_batched | 0.0（0.0–0.0） | 0.0（0.0–0.0） |
| main:contiguous fwd other | 1.3（1.2–1.3） | 7.4（7.3–7.6） |
| main:waitUntilCompleted(incl) | 0.0（0.0–0.0） | 64.7（64.4–64.7） |
| main:im2col/col2im(incl) | 14.1（14.0–14.2） | 5.8（5.8–6.0） |
| main:Var::max materialize(incl) | 11.1（10.9–11.1） | 7.4（7.3–7.6） |
