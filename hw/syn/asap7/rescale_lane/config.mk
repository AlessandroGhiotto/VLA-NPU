# ORFS config for one rescale lane on ASAP7 (src/p4_rtl/syn_run.py mounts hw/ at /work/hw).
export PLATFORM           = asap7
export DESIGN_NAME        = rescale_lane
export DESIGN_NICKNAME    = rescale_lane
export HW                 = /work/hw
export VERILOG_FILES      = $(HW)/rtl/rescale.sv $(HW)/syn/asap7/rescale_lane.sv
export SDC_FILE           = $(HW)/syn/asap7/rescale_lane/constraint.sdc
export SYNTH_HDL_FRONTEND = slang
export CORE_UTILIZATION   = 40
export PLACE_DENSITY      = 0.60
export TNS_END_PERCENT    = 100
