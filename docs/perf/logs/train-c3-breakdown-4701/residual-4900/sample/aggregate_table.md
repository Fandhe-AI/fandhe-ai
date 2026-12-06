| 指標 | after_cpu（n=3） | after_metal（n=3） |
| --- | --- | --- |
| busy | 36241（35845–36816） | 4704（4643–4775） |
| busy:gemm(cpu) | 53.6（53.2–53.8） | 0.0（0.0–0.0） |
| busy:contiguous | 1.4（1.4–1.5） | 17.0（16.6–17.0） |
| busy:im2col/col2im | 13.6（13.4–13.7） | 0.0（0.0–0.0） |
| busy:memmove/bzero/memset | 7.5（7.3–7.6） | 47.9（47.7–48.0） |
| busy:elementwise(cpu) | 10.7（10.1–10.8） | 0.0（0.0–0.0） |
| busy:alloc | 3.1（2.9–3.3） | 0.4（0.4–0.4） |
| busy:Tensor::get | 0.0（0.0–0.0） | 0.0（0.0–0.0） |
| busy:iokit | 0.0（0.0–0.0） | 11.6（11.6–12.8） |
| busy:other | 10.3（10.0–10.5） | 23.1（22.1–23.2） |
| main | 6204（6191–6226） | 9775（9760–9814） |
| main:wait | 66.8（66.0–66.8） | 57.6（57.3–58.0） |
| main:contiguous | 8.5（8.3–8.7） | 8.1（8.1–8.2） |
| main:memmove/bzero/memset | 6.3（5.9–6.4） | 23.0（22.6–23.5） |
| main:contiguous bwd gemm_batched | 0.0（0.0–0.0） | 0.0（0.0–0.0） |
| main:contiguous bwd other | 4.7（4.7–4.9） | 2.8（2.7–2.8） |
| main:contiguous fwd gemm_batched | 0.0（0.0–0.0） | 0.0（0.0–0.0） |
| main:contiguous fwd other | 3.7（3.6–3.8） | 5.3（5.3–5.5） |
| main:waitUntilCompleted(incl) | 0.0（0.0–0.0） | 57.7（57.4–58.0） |
| main:im2col/col2im(incl) | 10.1（9.8–10.1） | 7.9（7.9–8.0） |
| main:Var::max materialize(incl) | 0.0（0.0–0.0） | 0.0（0.0–0.0） |
