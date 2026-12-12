// N x N weight-stationary PE grid. Row r holds K index r, column c holds N index c.
//   - activations enter row r from the left (a_in[r], already skewed) and move right;
//   - partial sums enter the top row as 0, move down, and leave column c at the bottom (p_out[c]);
//   - weights shift down each column while w_load = 1 (the top row takes w_in[c]); with w_load high for N
//     cycles, the row presented in cycle t ends in array row N-1-t.

module ws_array #(
    parameter int N = 4,
    parameter int ACC_W = 32
) (
    input  logic                    clk,
    input  logic                    rst_n,
    input  logic [N-1:0][7:0]       a_in,
    input  logic [N-1:0][7:0]       w_in,
    input  logic                    w_load,
    output logic [N-1:0][ACC_W-1:0] p_out
);
  // a_h[r][c]: activation entering PE (r, c) from the left; a_h[r][N] leaves the right edge (unused).
  // p_v[r][c]: partial sum entering PE (r, c) from above; p_v[N][c] leaves the bottom.
  // w_v[r][c]: weight entering PE (r, c) from above.
  /* verilator lint_off UNUSEDSIGNAL */   // a_h[r][N] (right edge) is not read
  logic signed [7:0]       a_h [N][N+1];
  /* verilator lint_on UNUSEDSIGNAL */
  logic signed [ACC_W-1:0] p_v [N+1][N];
  logic signed [7:0]       w_v [N+1][N];

  for (genvar r = 0; r < N; r++) begin : g_row
    assign a_h[r][0] = a_in[r];
  end
  for (genvar c = 0; c < N; c++) begin : g_col
    assign p_v[0][c] = '0;
    assign w_v[0][c] = w_in[c];
    assign p_out[c]  = p_v[N][c];
  end

  for (genvar r = 0; r < N; r++) begin : g_r
    for (genvar c = 0; c < N; c++) begin : g_c
      pe #(.ACC_W(ACC_W)) u_pe (
          .clk   (clk),
          .rst_n (rst_n),
          .a_in  (a_h[r][c]),
          .a_out (a_h[r][c+1]),
          .p_in  (p_v[r][c]),
          .p_out (p_v[r+1][c]),
          .w_in  (w_v[r][c]),
          .w_load(w_load),
          .w_out (w_v[r+1][c])
      );
    end
  end
endmodule
