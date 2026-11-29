# SRAM buffer plan for PyTorchSim (env SRAM_BUFFER_PLAN_PATH, read by PyTorchSimFrontend/extension_config.py) that names
# no real buffer. Without a plan, Inductor's wrapper marks every graph input and intermediate buffer as L2-cacheable
# (sram_plan_prefix); with this one it marks nothing, and src/p3_mem/check_l2.py marks the pinned weights itself.
plan = ['__check_l2_marks_weights_by_hand__']
