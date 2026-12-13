// Array core: weight-stationary N x N array, input skew, output de-skew, fold schedule and K-fold accumulation.
// Stream formats: see hw/tb/test_ws_core.py.
//
// Schedule (t = advancing cycles since start; P = max(cfg_m, N); folds in order nb outer, kb inner):
//   fold f streams its cfg_m activation rows in cycles T_f .. T_f + cfg_m - 1, T_f = N + f * P;
//   fold f's weights load in N cycles starting at E_0 = 0, E_f = T_{f-1} (f >= 1), commit in the last of them.
// A token (row address, first / last K block, last row, last fold) enters a delay line with each activation row
// and leaves it 2N cycles later (input register + skews + array), when the de-skewed partial sums of that row leave
// the output skew. Two cycles before (the buffer's read latency), the token reads the row's accumulator (unless it
// is the first K block); when it leaves, the core writes acc + psum back (K blocks before the last) or sends it on
// the result stream (last K block).
// The streams pass one input register before the skews; busy_cycles counts from the cycle the first weight enters
// the array, so the input register is a fixed latency outside it (like the rescale stages of ws_tile).
// Stall: one advance signal `adv` enables every register; it is low while a needed input stream is not valid or a
// pending result row is not accepted. s_valid is high only when the inputs allow the core to advance, so a row is
// sent exactly once (s_valid && s_ready). Then the last partial sum leaves the array at
// t = (F - 1) * P + 3N + cfg_m - 2 = mapping.ws_cycles (busy_cycles).

module ws_core #(
    parameter int N = 4,
    parameter int M_MAX = 64,
    parameter int ACC_W = 32,
    localparam int AW = $clog2(M_MAX),
    localparam int MW = $clog2(M_MAX + 1)
) (
    input  logic                    clk,
    input  logic                    rst_n,
    input  logic                    start,
    input  logic [MW-1:0]           cfg_m,
    input  logic [15:0]             cfg_kb,
    input  logic [15:0]             cfg_nb,
    input  logic                    w_valid,
    output logic                    w_ready,
    input  logic [N-1:0][7:0]       w_data,
    input  logic                    x_valid,
    output logic                    x_ready,
    input  logic [N-1:0][7:0]       x_data,
    output logic                    s_valid,
    input  logic                    s_ready,
    output logic [N-1:0][ACC_W-1:0] s_data,
    output logic                    s_last_row,
    output logic                    done,
    output logic [31:0]             busy_cycles
);
  // the accumulator of row m is read 2 cycles before fold f's row leaves and written when fold f-1's row left, P
  // cycles earlier: the read sees the write only if P = max(M, N) >= 3
  if (N < 3) begin : g_check
    $error("ws_core needs N >= 3 (accumulator read latency 2)");
  end
  localparam int TOK_W = AW + 5;               // {last_fold, last_row, last_k, first_k, valid, addr}
  localparam int D_OUT = 2 * N;                // token delay to the de-skewed output row (incl. the input register)

  // ------------------------------------------------------------------ configuration and timeline
  logic          running;
  logic [MW-1:0] m_cfg;
  logic [15:0]   kb_cfg, nb_cfg;
  logic [31:0]   period;                       // P = max(cfg_m, N)
  logic [31:0]   t;
  logic          adv;

  // weight sequencer
  logic        w_left;                         // folds still to load
  logic [31:0] tw_start;
  logic [15:0] w_kb, w_nb;
  logic        w_first_fold;
  logic [31:0] dw;
  logic        w_act;
  logic        w_commit_now;

  // activation sequencer
  logic        x_left;
  logic [31:0] tx_start;
  logic [15:0] x_kb, x_nb;
  logic [31:0] dx;
  logic        x_act;
  logic [AW-1:0] xm;

  assign dw    = t - tw_start;
  assign w_act = running && w_left && (t >= tw_start) && (dw < 32'(N));
  assign w_commit_now = w_act && (dw == 32'(N - 1));
  assign dx    = t - tx_start;
  assign x_act = running && x_left && (t >= tx_start) && (dx < 32'(m_cfg));
  assign xm    = AW'(dx);

  // ------------------------------------------------------------------ tokens
  logic [TOK_W-1:0] tok_in;
  logic [TOK_W-1:0] tok_line [D_OUT];          // tok_line[i] = token injected i + 1 advancing cycles ago
  logic [TOK_W-1:0] tok_rd, tok_out;
  logic x_first_k, x_last_k, x_last_row, x_last_nb;

  assign x_first_k  = (x_kb == 16'd0);
  assign x_last_k   = (x_kb == kb_cfg - 16'd1);
  assign x_last_row = (32'(xm) == 32'(m_cfg) - 32'd1);
  assign x_last_nb  = (x_nb == nb_cfg - 16'd1);
  assign tok_in = {x_last_k && x_last_nb && x_last_row, x_last_row, x_last_k, x_first_k, x_act, xm};
  assign tok_rd  = tok_line[D_OUT-3];          // read issued 2 advancing cycles before the row leaves
  assign tok_out = tok_line[D_OUT-1];

  logic out_valid, out_first_k, out_last_k, out_last_row, out_last_fold;
  logic [AW-1:0] out_addr;
  assign {out_last_fold, out_last_row, out_last_k, out_first_k, out_valid, out_addr} = tok_out;
  logic rd_valid, rd_first_k;
  logic [AW-1:0] rd_addr;
  assign rd_valid   = tok_rd[AW];
  assign rd_first_k = tok_rd[AW+1];
  assign rd_addr    = tok_rd[AW-1:0];

  // ------------------------------------------------------------------ stall
  logic s_pending, in_ok;
  assign s_pending = running && out_valid && out_last_k;
  assign in_ok = (!w_act || w_valid) && (!x_act || x_valid);
  assign adv = !running || (in_ok && (!s_pending || s_ready));
  assign w_ready = w_act && adv;
  assign x_ready = x_act && adv;

  // ------------------------------------------------------------------ data path
  logic [N-1:0][7:0]       a_vec, w_vec, a_q, w_q;
  logic [N-1:0]            f_vec, l_vec, c_vec, f_q, l_q, c_q;
  logic [N-1:0][7:0]       a_sk, w_sk;
  logic [N-1:0][0:0]       f_sk, l_sk, c_sk;
  logic [N-1:0][ACC_W-1:0] p_raw, p_row;

  assign a_vec = x_act ? x_data : '0;
  assign f_vec = {N{x_act && (xm == '0)}};
  assign w_vec = w_act ? w_data : '0;
  assign l_vec = {N{w_act}};
  assign c_vec = {N{w_commit_now}};

  // input register: the sequencer's outputs are registered before the skews, so no path runs from the 32-bit
  // timeline comparators into the array (lane 0 of each skew is a wire)
  always_ff @(posedge clk) begin
    if (!rst_n) {a_q, w_q, f_q, l_q, c_q} <= '0;
    else if (adv) {a_q, w_q, f_q, l_q, c_q} <= {a_vec, w_vec, f_vec, l_vec, c_vec};
  end

  skew #(.N(N), .W(8))  u_skew_a (.clk, .rst_n, .en(adv), .din(a_q), .dout(a_sk));
  skew #(.N(N), .W(1))  u_skew_f (.clk, .rst_n, .en(adv), .din(f_q), .dout(f_sk));
  skew #(.N(N), .W(8))  u_skew_w (.clk, .rst_n, .en(adv), .din(w_q), .dout(w_sk));
  skew #(.N(N), .W(1))  u_skew_l (.clk, .rst_n, .en(adv), .din(l_q), .dout(l_sk));
  skew #(.N(N), .W(1))  u_skew_c (.clk, .rst_n, .en(adv), .din(c_q), .dout(c_sk));

  ws_array #(.N(N), .ACC_W(ACC_W)) u_array (
      .clk, .rst_n, .en(adv),
      .a_in(a_sk), .a_first(f_sk), .w_in(w_sk), .w_load(l_sk), .w_commit(c_sk), .p_out(p_raw));

  skew #(.N(N), .W(ACC_W), .REVERSE(1)) u_deskew (.clk, .rst_n, .en(adv), .din(p_raw), .dout(p_row));

  // ------------------------------------------------------------------ accumulator
  logic [N-1:0][ACC_W-1:0] acc_rd, sum;
  acc_buf #(.N(N), .M_MAX(M_MAX), .ACC_W(ACC_W)) u_acc (
      .clk,
      .rd_en  (adv && rd_valid && !rd_first_k),
      .out_en (adv),
      .rd_addr(rd_addr),
      .rd_data(acc_rd),
      .wr_en  (adv && out_valid && !out_last_k),
      .wr_addr(out_addr),
      .wr_data(sum));

  for (genvar c = 0; c < N; c++) begin : g_sum
    assign sum[c] = out_first_k ? p_row[c] : acc_rd[c] + p_row[c];
  end

  assign s_valid    = s_pending && in_ok;      // a row is offered only in a cycle the core can advance (never
                                               // depends on s_ready); taken when s_valid && s_ready
  assign s_data     = sum;
  assign s_last_row = out_last_row;

  // ------------------------------------------------------------------ sequential control
  always_ff @(posedge clk) begin
    if (!rst_n) begin
      running <= 1'b0;
      done <= 1'b0;
      busy_cycles <= '0;
      t <= '0;
      for (int i = 0; i < D_OUT; i++) tok_line[i] <= '0;
      {w_left, x_left, w_first_fold} <= '0;
      {tw_start, tx_start, period} <= '0;
      {w_kb, w_nb, x_kb, x_nb, kb_cfg, nb_cfg} <= '0;
      m_cfg <= '0;
    end else begin
      done <= 1'b0;
      if (!running) begin
        if (start) begin
          running <= 1'b1;
          m_cfg <= cfg_m;
          kb_cfg <= cfg_kb;
          nb_cfg <= cfg_nb;
          period <= (32'(cfg_m) > 32'(N)) ? 32'(cfg_m) : 32'(N);
          t <= '0;
          w_left <= 1'b1;
          x_left <= 1'b1;
          w_first_fold <= 1'b1;
          tw_start <= '0;
          tx_start <= 32'(N);
          {w_kb, w_nb, x_kb, x_nb} <= '0;
          for (int i = 0; i < D_OUT; i++) tok_line[i] <= '0;
        end
      end else if (adv) begin
        t <= t + 32'd1;
        tok_line[0] <= tok_in;
        for (int i = 1; i < D_OUT; i++) tok_line[i] <= tok_line[i-1];
        if (w_commit_now) begin                // last row of a weight fold accepted
          tw_start <= w_first_fold ? 32'(N) : tw_start + period;
          w_first_fold <= 1'b0;
          if (w_kb == kb_cfg - 16'd1) begin
            w_kb <= '0;
            if (w_nb == nb_cfg - 16'd1) w_left <= 1'b0;
            else w_nb <= w_nb + 16'd1;
          end else w_kb <= w_kb + 16'd1;
        end
        if (x_act && x_last_row) begin         // last row of an activation fold accepted
          tx_start <= tx_start + period;
          if (x_last_k) begin
            x_kb <= '0;
            if (x_last_nb) x_left <= 1'b0;
            else x_nb <= x_nb + 16'd1;
          end else x_kb <= x_kb + 16'd1;
        end
        if (out_valid && out_last_fold) begin  // last result row leaves: the last psum just left the array
          busy_cycles <= t - 32'd1;          // minus the input register: the array's busy cycles
          running <= 1'b0;
          done <= 1'b1;
        end
      end
    end
  end
endmodule
