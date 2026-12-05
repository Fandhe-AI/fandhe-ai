## 改善後 821b9ef5（#4839・3 回）

| 指標 | after_cpu（n=3） | after_metal（n=3） |
| --- | --- | --- |
| busy | 18586（18353–18612） | 5563（5497–5617） |
| busy:gemm(cpu) | 46.1（45.1–47.2） | 0.0（0.0–0.0） |
| busy:contiguous | 5.8（5.7–5.9） | 34.4（34.3–36.0） |
| busy:im2col/col2im | 6.6（6.6–6.9） | 0.0（0.0–0.0） |
| busy:memmove/bzero/memset | 11.3（10.8–12.0） | 41.6（41.5–41.9） |
| busy:elementwise(cpu) | 13.9（13.0–14.9） | 0.0（0.0–0.0） |
| busy:alloc | 6.2（6.1–6.6） | 0.4（0.2–0.4） |
| busy:Tensor::get | 0.0（0.0–0.0） | 0.0（0.0–0.0） |
| busy:iokit | 0.0（0.0–0.0） | 11.2（10.9–12.6） |
| busy:other | 9.7（9.6–10.1） | 11.4（11.1–12.1） |
| main | 7167（7029–7246） | 9768（9733–9790） |
| main:wait | 33.9（33.3–34.3） | 49.6（49.6–50.2） |
| main:contiguous | 15.1（14.9–15.2） | 19.8（19.4–20.4） |
| main:memmove/bzero/memset | 2.4（2.1–2.6） | 23.6（23.5–23.9） |
| main:contiguous bwd gemm_batched | 0.0（0.0–0.0） | 0.0（0.0–0.0） |
| main:contiguous bwd other | 10.3（10.3–10.5） | 13.9（13.8–14.0） |
| main:contiguous fwd gemm_batched | 0.0（0.0–0.0） | 0.0（0.0–0.0） |
| main:contiguous fwd other | 4.7（4.6–4.8） | 5.8（5.5–6.6） |
| main:waitUntilCompleted(incl) | 0.0（0.0–0.0） | 49.7（49.6–50.2） |
| main:im2col/col2im(incl) | 17.8（17.7–18.1） | 14.1（13.2–14.2） |
| main:Var::max materialize(incl) | 9.1（9.0–9.1） | 7.9（7.8–8.2） |

## 参考: §9 の改善後 da974e00（#4833・3 回）

| 指標 | after_cpu（n=3） | after_metal（n=3） |
| --- | --- | --- |
| busy | 18342（18127–18381） | 5352（5317–5370） |
| busy:gemm(cpu) | 43.9（43.9–44.2） | 0.0（0.0–0.0） |
| busy:contiguous | 5.5（5.5–5.6） | 33.4（33.3–34.1） |
| busy:im2col/col2im | 6.1（6.1–6.3） | 0.0（0.0–0.0） |
| busy:memmove/bzero/memset | 11.3（11.2–11.6） | 41.5（41.2–41.7） |
| busy:elementwise(cpu) | 12.9（12.8–13.4） | 0.0（0.0–0.0） |
| busy:alloc | 8.3（8.3–8.4） | 0.4（0.4–0.5） |
| busy:Tensor::get | 0.0（0.0–0.0） | 0.0（0.0–0.0） |
| busy:iokit | 0.0（0.0–0.0） | 12.1（11.8–12.2） |
| busy:other | 11.6（11.2–11.8） | 12.4（12.1–12.9） |
| main | 7499（7489–7504） | 9950（9944–9969） |
| main:wait | 30.9（30.3–31.2） | 52.8（52.7–52.9） |
| main:contiguous | 13.6（13.3–13.6） | 18.0（18.0–18.2） |
| main:memmove/bzero/memset | 2.2（2.0–2.4） | 22.1（22.1–22.4） |
| main:contiguous bwd gemm_batched | 0.0（0.0–0.0） | 0.0（0.0–0.0） |
| main:contiguous bwd other | 9.2（9.1–9.4） | 12.2（12.2–12.5） |
| main:contiguous fwd gemm_batched | 0.0（0.0–0.0） | 0.0（0.0–0.0） |
| main:contiguous fwd other | 4.2（4.2–4.4） | 5.7（5.7–5.8） |
| main:waitUntilCompleted(incl) | 0.0（0.0–0.0） | 52.8（52.7–53.0） |
| main:im2col/col2im(incl) | 15.4（15.4–15.7） | 12.6（12.5–12.8） |
| main:Var::max materialize(incl) | 8.2（8.2–8.2） | 6.2（6.2–6.4） |
