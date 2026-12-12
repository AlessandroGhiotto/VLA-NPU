// N x N weight-stationary PE grid. Row r holds K index r, column c holds N index c.
//   - activations enter row r from the left (a_in[r], skewed by the caller) with a_first[r] marking the first row
//     of a fold, and move right;
//   - partial sums enter the top row as 0, move down, and leave column c at the bottom (p_out[c]);
//   - the next fold's weights shift down column c's load chain while w_load[c] = 1 (the top row takes w_in[c]);
//     after N shifts the row presented in shift j sits in array row N-1-j; w_commit[c] (in the last shift cycle)
//     copies the chain into the shadow registers; each PE switches to its shadow weight when a_first reaches it.
//     w_in, w_load and w_commit of column c are skewed by c cycles (see hw/tb/test_ws_array.py for the schedule).
//   - en = 0 holds every PE register (stall).

module ws_array #(
    parameter int N = 4,
    parameter int ACC_W = 32
) (
    input  logic                    clk,
    input  logic                    rst_n,
    input  logic                    en,
    input  logic [N-1:0][7:0]       a_in,
    input  logic [N-1:0]            a_first,
    input  logic [N-1:0][7:0]       w_in,
    input  logic [N-1:0]            w_load,
    input  logic [N-1:0]            w_commit,
    output logic [N-1:0][ACC_W-1:0] p_out
);
  // a_h[r][c]: activation entering PE (r, c) from the left; a_h[r][N] leaves the right edge (unused).
  // p_v[r][c]: partial sum entering PE (r, c) from above; p_v[N][c] leaves the bottom.
  // w_v[r][c]: weight entering PE (r, c) from above.
  /* verilator lint_off UNUSEDSIGNAL */   // a_h[r][N] (right edge) is not read
  logic signed [7:0]       a_h [N][N+1];
  logic                    f_h [N][N+1];
  /* verilator lint_on UNUSEDSIGNAL */
  logic signed [ACC_W-1:0] p_v [N+1][N];
  logic signed [7:0]       w_v [N+1][N];

  for (genvar r = 0; r < N; r++) begin : g_row
    assign a_h[r][0] = a_in[r];
    assign f_h[r][0] = a_first[r];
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
          .en    (en),
          .a_in       (a_h[r][c]),
          .a_first    (f_h[r][c]),
          .a_out      (a_h[r][c+1]),
          .a_first_out(f_h[r][c+1]),
          .p_in  (p_v[r][c]),
          .p_out (p_v[r+1][c]),
          .w_in  (w_v[r][c]),
          .w_load(w_load[c]),
          .w_commit(w_commit[c]),
          .w_out (w_v[r+1][c])
      );
    end
  end
endmodule
