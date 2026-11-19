Here the feedback from my professor on part1, and on what we should do next:

1. Understand well the differences between pytorchsim and scalesim, we must make the results compatible if we want to combine them. this is related to @figures/plots/p1/scalesim_check.png where we get completely different results between the two.
2. Mapping: how are this kernels mapped, independelty of the HW? which is mostly related to tiling for NPUs. It's important for understanding the mapping and keeping it consistent otherwise comparisons are meaningless. Weight stationary, input stationary, output stationary, row stationary...
3. See also models pi_0.7 and GR00T 1.7
4. go to a lower level (closer to the HW): change the precision, mapping; find the best for each phase. And this should let us see if we need similar architectures for different components of the model, or if each component needs an ad-hoc architecture.
5. Set a constraint on execution time (the robot is just frozen if the latency is too high)
6. Use different frequencies for the VLM/Vision encoder and the action expert

pi_0.7 and GR00T 1.7: in this models we see that we have two different systems. The first one is used for doing heavy computations, like processing context. The second system instead computes the actions at an higher frequencies (this is perfectly in line with what we have seen, the vision is compute bound while the action expert does very little computations but we need to apply it 10 times). Highlight that different phases have different temporal constraints. Frequence and execution time should be knobs that we can modify (that we need to tune)

Read paper "Real-Time Execution of Action Chunking Flow Policies".
