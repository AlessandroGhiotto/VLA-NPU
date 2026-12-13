# ORFS config for ws_core on ASAP7 (src/p4_rtl/syn_run.py sets TILE_N and mounts hw/ at /work/hw).
export PLATFORM           = asap7
export DESIGN_NAME        = ws_core
export DESIGN_NICKNAME    = ws_core
export HW                 = /work/hw
export VERILOG_FILES      = $(HW)/rtl/pe.sv $(HW)/rtl/skew.sv $(HW)/rtl/ws_array.sv $(HW)/rtl/ws_core.sv \
                            $(HW)/syn/asap7/acc_buf_regfile.sv $(HW)/syn/asap7/fakeregfile_64x64.sv
export SDC_FILE           = $(HW)/syn/asap7/ws_core/constraint.sdc
export SYNTH_HDL_FRONTEND = slang
export VERILOG_TOP_PARAMS = N $(TILE_N)
# keep the PE, the array and the buffer as modules, so the synthesis report gives their areas
export SYNTH_HIERARCHICAL = 1
export SYNTH_KEEP_MODULES = pe ws_array acc_buf
export ADDITIONAL_LEFS    = $(PLATFORM_DIR)/lef/fakeregfile_64x64.lef
export ADDITIONAL_LIBS    = $(PLATFORM_DIR)/lib/NLDM/fakeregfile_64x64.lib
export CORE_UTILIZATION   = 40
export PLACE_DENSITY      = 0.60
export MACRO_PLACE_HALO   = 2 2
export TNS_END_PERCENT    = 100
# the fake macro has no layout (GDS) cell; allow it to stay empty in the final merge
export GDS_ALLOW_EMPTY    = fakeregfile_64x64
