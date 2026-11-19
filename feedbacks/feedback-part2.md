Here I have written the feedback on part 2.

- **Pipelining**: this is not going to be a good option, because all pipeline stages need to have the same latency, and we have a huge workload imbalance between system1 and system2. New models just reuse the KV-cache, they are built for working with two different latencies. For example we may reuse the same output of system2 for 3 action chunks, for this reason for example in GR00T N1.7 the state is in the action expert instead of the vision part.
- **Quantization**: I should see how it is modeled, it doesn't happen by magic. we perform the GEMM in int8, than what happens, we accumulate in fp16/bf16? other operations like the softmax are applied over the 16-bit format. we need a mechanism that quantize and de-quantize our values and we need to consider that. And usually this task is done by the vector unit. Instead what it concern the accuracy of the quantized models, it's not our problem as HW designer, we can just see some work, and it is quite generally approved that DNNs works reasonably well with quantized data.
- **Presentation**: I should spend much more time on a slide, and have at most one concept per slide. I should have all the plots for myself somewhere else for completeness, but then the presentation shouldn't be too overwhelming (I can't present a slide with an image in a few minutes). For example, if 3 slides show the same thing and I have many plots, I should just simplify it.

NEXT STEPS:

1. See how quantization is handled (see above)
2. switch from pi0.7 to pi0.5 that is a released and simpler model.
3. Mapping (HW-SW codesign), how to handle the tiling of GEMM operations. Our aim here is to efficiently hide data movement, and we can do it in many ways, for example by playing also with the spad memory and the memory hierarchy. So we need to search the best config of a NPU that satisfy system1, and one that satisfy system2. What we have imagined is that we have a NPU per system, and then we need a way for passing data in a efficient way.

OTHER CONSIDERATIONS:

- (about point 3.): we imagined from our experience to have two different NPUs, since the "design" of the VLA models, but we may be up to changes, we can encourage creativity. One should always expand it's own state of the art. So I should spend some time on searching and studying papers of DNNs accelerators (VLM, DiT) and take inspiration (learn ideas and then reuse). Since the VLA is just a transformers, what makes it _special_ is just the decoupling between the two systems and the time constraint.
- A problem of doing this analysis in general (for example studying the quantization and dequantization is not supported by pytorchsim) is that the simulator can't do anything that it's allowed. For the moment we should stick to the simulator. Then once we have a clear idea and we will go to the design of the accelerator, we will think about going to RTL level or using HLS systems.
