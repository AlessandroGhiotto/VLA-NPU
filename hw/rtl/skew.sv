// Per-lane delay lines: lane i is delayed by i cycles (REVERSE = 0, input skew of the array rows) or by
// N-1-i cycles (REVERSE = 1, output de-skew of the array columns). A lane with delay 0 is a wire.
// Ports are packed arrays: lane i in bits [i*W +: W]. en = 0 holds the delay registers (stall).

module skew #(
    parameter int N = 4,
    parameter int W = 8,
    parameter bit REVERSE = 0
) (
    input  logic                clk,
    input  logic                rst_n,
    input  logic                en,
    input  logic [N-1:0][W-1:0] din,
    output logic [N-1:0][W-1:0] dout
);
  for (genvar i = 0; i < N; i++) begin : g_lane
    localparam int D = REVERSE ? N - 1 - i : i;
    if (D == 0) begin : g_wire
      assign dout[i] = din[i];
    end else begin : g_delay
      logic [D-1:0][W-1:0] dly;            // dly[0] is the newest value, dly[D-1] the oldest
      always_ff @(posedge clk) begin
        if (!rst_n) dly <= '0;
        else if (en) begin
          dly[0] <= din[i];
          for (int j = 1; j < D; j++) dly[j] <= dly[j-1];
        end
      end
      assign dout[i] = dly[D-1];
    end
  end
endmodule
