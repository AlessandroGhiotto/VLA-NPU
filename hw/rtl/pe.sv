// One processing element (PE) of the weight-stationary array.
//
// Behaviour (checked by hw/tb/test_pe.py):
//   - w_reg holds one int8 weight; when w_load = 1, w_reg <= w_in at the clock edge. w_out = w_reg.
//   - a_out <= a_in                      (activation passes to the PE on the right, one cycle later)
//   - p_out <= p_in + a_in * w_reg       (partial sum passes to the PE below, one cycle later)
//   - all registers in one always_ff, active-low synchronous reset; the int32 sum wraps (no saturation).
//
// State registers are named (w_reg, a_reg, p_reg) so a cocotb test can overwrite one of them for one cycle
// (fault injection, spec A7).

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
  logic signed [7:0]       w_reg;
  logic signed [7:0]       a_reg;
  logic signed [ACC_W-1:0] p_reg;
  logic signed [15:0]      prod;

  assign prod = a_in * w_reg;            // signed 8 x 8 -> 16 bits, exact

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      w_reg <= '0;
      a_reg <= '0;
      p_reg <= '0;
    end else begin
      if (w_load) w_reg <= w_in;
      a_reg <= a_in;
      p_reg <= p_in + ACC_W'(prod);      // sign-extended to ACC_W, wraps
    end
  end

  assign a_out = a_reg;
  assign p_out = p_reg;
  assign w_out = w_reg;
endmodule
