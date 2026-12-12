// One processing element (PE) of the weight-stationary array, with double-buffered weights.
//
// Three weight registers:
//   w_pipe    the load chain: when w_load = 1, w_pipe <= w_in (w_in comes from the PE above, or the column input);
//             w_out = w_pipe feeds the PE below.
//   w_shadow  the next fold's weight: when w_commit = 1, w_shadow <= the value w_pipe takes at this edge.
//   w_reg     the active weight.
// When a_first = 1 (the first activation of a new fold reaches this PE), the MAC uses w_shadow and w_reg <= w_shadow.
// Why three: if the shadow registers themselves formed the shift chain, loading the next fold would overwrite a PE's
// shadow before that PE has switched to it (the swap moves diagonally through the array, the chain shifts a whole
// column at once), and folds could start only every ~2N cycles instead of every max(M, N) cycles.
//
//   a_out <= a_in, a_first_out <= a_first        (to the PE on the right, one cycle later)
//   p_out <= p_in + a_in * w                     (to the PE below, one cycle later; int32 wraps, no saturation)
// en = 0 holds every register (the core's stall). All registers in one always_ff, active-low synchronous reset.
// State registers are named (w_pipe, w_shadow, w_reg, a_reg, f_reg, p_reg) so a cocotb test can overwrite one of
// them for one cycle (fault injection, spec A7).

module pe #(
    parameter int ACC_W = 32
) (
    input  logic                    clk,
    input  logic                    rst_n,
    input  logic                    en,
    input  logic signed [7:0]       a_in,
    input  logic                    a_first,
    output logic signed [7:0]       a_out,
    output logic                    a_first_out,
    input  logic signed [ACC_W-1:0] p_in,
    output logic signed [ACC_W-1:0] p_out,
    input  logic signed [7:0]       w_in,
    input  logic                    w_load,
    input  logic                    w_commit,
    output logic signed [7:0]       w_out
);
  logic signed [7:0]       w_pipe, w_shadow, w_reg;
  logic signed [7:0]       a_reg;
  logic                    f_reg;
  logic signed [ACC_W-1:0] p_reg;
  logic signed [7:0]       w_use, pipe_next;
  logic signed [15:0]      prod;

  assign w_use     = a_first ? w_shadow : w_reg;
  assign pipe_next = w_load ? w_in : w_pipe;
  assign prod      = a_in * w_use;                // signed 8 x 8 -> 16 bits, exact

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      w_pipe   <= '0;
      w_shadow <= '0;
      w_reg    <= '0;
      a_reg    <= '0;
      f_reg    <= 1'b0;
      p_reg    <= '0;
    end else if (en) begin
      w_pipe <= pipe_next;
      if (w_commit) w_shadow <= pipe_next;
      if (a_first) w_reg <= w_shadow;
      a_reg <= a_in;
      f_reg <= a_first;
      p_reg <= p_in + ACC_W'(prod);               // sign-extended to ACC_W, wraps
    end
  end

  assign a_out       = a_reg;
  assign a_first_out = f_reg;
  assign p_out       = p_reg;
  assign w_out       = w_pipe;
endmodule
