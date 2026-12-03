// One processing element (PE) of the weight-stationary array. Task 3: written by the student.
//
// Behaviour (checked by hw/tb/test_pe.py):
//   - w_reg holds one int8 weight; when w_load = 1, w_reg <= w_in at the clock edge. w_out = w_reg.
//   - a_out <= a_in                      (activation passes to the PE on the right, one cycle later)
//   - p_out <= p_in + a_in * w_reg       (partial sum passes to the PE below, one cycle later)
//   - all registers in one always_ff, active-low synchronous reset; int32 sum wraps (no saturation).
//
// STARTER FILE: only the ports are given and every output is tied to 0, so the tests compile and fail.
// Replace everything between the two "STARTER" lines with the real logic, and delete the lint_off line.

module pe #(
    parameter int ACC_W = 32
) (
    input  logic                    clk,
    input  logic                    rst_n,
    input  logic signed [7:0]       a_in,
    output logic signed [7:0]       a_out,
    input  logic signed [ACC_W-1:0] p_in,
    output logic signed [ACC_W-1:0] p_out,
    input  logic signed [7:0]       w_in,
    input  logic                    w_load,
    output logic signed [7:0]       w_out
);
  // STARTER begin
  /* verilator lint_off UNUSEDSIGNAL */
  assign a_out = '0;
  assign p_out = '0;
  assign w_out = '0;
  // STARTER end
endmodule
