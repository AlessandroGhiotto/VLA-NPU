# 1 GHz target (the DSE's clock); inputs and outputs get 20 % of the period, as in the ORFS ASAP7 examples.
current_design rescale_lane
set clk_period 1000
set clk_io_pct 0.2
set clk_port [get_ports clk]
create_clock -name core_clock -period $clk_period $clk_port
set non_clock_inputs [all_inputs -no_clocks]
set_input_delay [expr $clk_period * $clk_io_pct] -clock core_clock $non_clock_inputs
set_output_delay [expr $clk_period * $clk_io_pct] -clock core_clock [all_outputs]
