// Full tile: ws_core (array, skews, fold schedule, accumulator buffer) followed by one rescale lane per column
// and the per-column scale registers. Stream formats and ports: see hw/tb/test_ws_tile.py.
//
// - Scales: written one output column per cycle (sc_valid, sc_idx) while the tile is idle; column j of the GEMM
//   uses entry j, so cfg_nb * N <= NOUT_MAX. One scale for every column gives per-tensor quantization. They are
//   stored in N banks of NOUT_MAX / N entries: lane c's bank holds columns c, c + N, c + 2N, ... and is read at the
//   current N block's index, so each lane has its own small memory (no copy of the whole table per lane).
// - Per-row scales (dynamic per-token quantization, B1's accuracy gate): written one row per cycle (rs_valid,
//   rs_idx) while idle; with cfg_row_scale = 1, output row m is also multiplied by entry m (bf16 path), otherwise
//   by 1.0.
// - start is accepted only when the tile is idle (the previous GEMM's last row has left y); cfg_out_bf16 and
//   cfg_zp are sampled with it.
// - Output: the rescale lanes and a flag pipeline of the same depth (RESCALE_LAT) advance together when the output
//   register is empty or accepted (pipe_en = y_ready || !y_valid); ws_core sees s_ready = pipe_en, so y_ready low
//   stalls the whole tile without losing a row.

module ws_tile #(
    parameter int N = 4,
    parameter int M_MAX = 64,
    parameter int ACC_W = 32,
    parameter int NOUT_MAX = 64,
    localparam int MW = $clog2(M_MAX + 1),
    localparam int SW = $clog2(NOUT_MAX),
    localparam int AW = $clog2(M_MAX),
    localparam int BD = NOUT_MAX / N,          // scale bank depth
    localparam int BW = (BD > 1) ? $clog2(BD) : 1
) (
    input  logic                    clk,
    input  logic                    rst_n,
    input  logic                    start,
    input  logic [MW-1:0]           cfg_m,
    input  logic [15:0]             cfg_kb,
    input  logic [15:0]             cfg_nb,
    input  logic                    cfg_out_bf16,
    input  logic signed [7:0]       cfg_zp,
    input  logic                    cfg_row_scale,
    input  logic                    sc_valid,
    input  logic [SW-1:0]           sc_idx,
    input  logic [30:0]             sc_m0,
    input  logic [5:0]              sc_shift,
    input  logic [15:0]             sc_scale_bf16,
    input  logic                    rs_valid,
    input  logic [AW-1:0]           rs_idx,
    input  logic [15:0]             rs_scale_bf16,
    input  logic                    w_valid,
    output logic                    w_ready,
    input  logic [N-1:0][7:0]       w_data,
    input  logic                    x_valid,
    output logic                    x_ready,
    input  logic [N-1:0][7:0]       x_data,
    output logic                    y_valid,
    input  logic                    y_ready,
    output logic [N-1:0][7:0]       y_data_i8,
    output logic [N-1:0][15:0]      y_data_bf,
    output logic                    y_last_row,
    output logic                    done,
    output logic [31:0]             busy_cycles
);
  localparam int RESCALE_LAT = 5;               // must equal rescale.sv's RESCALE_LAT (checked by an assertion)

  // NOUT_MAX = N would need a 0-bit bank address, and SW'(N) below would truncate to 0
  if (NOUT_MAX % N != 0 || NOUT_MAX < 2 * N) begin : g_check
    $error("ws_tile: NOUT_MAX must be a multiple of N and at least 2 N (one scale bank per lane)");
  end

  // ------------------------------------------------------------------ per-row scales
  logic [15:0] rs_r [M_MAX];
  always_ff @(posedge clk) if (rs_valid) rs_r[rs_idx] <= rs_scale_bf16;

  // ------------------------------------------------------------------ control
  logic          busy;
  logic          go;
  logic          out_bf16_q, row_scale_q;
  logic [AW-1:0] m_cnt;                         // row index of the current result row within its N block
  logic [15:0]   row_scale;
  logic signed [7:0] zp_q;
  logic [15:0]   nb_q, nb_cnt;                  // number of N blocks, index of the current one
  logic          pipe_en;

  assign go = start && !busy;
  assign row_scale = row_scale_q ? rs_r[m_cnt] : 16'h3F80;

  // ------------------------------------------------------------------ core
  logic                    s_valid, s_last_row, core_done;
  logic [N-1:0][ACC_W-1:0] s_data;

  ws_core #(.N(N), .M_MAX(M_MAX), .ACC_W(ACC_W)) u_core (
      .clk, .rst_n,
      .start(go), .cfg_m, .cfg_kb, .cfg_nb,
      .w_valid, .w_ready, .w_data,
      .x_valid, .x_ready, .x_data,
      .s_valid, .s_ready(pipe_en), .s_data, .s_last_row,
      .done(core_done), .busy_cycles);

  // ------------------------------------------------------------------ rescale lanes
  /* verilator lint_off UNUSEDSIGNAL */
  logic [N-1:0] rv;                             // every lane's out_valid is the same; lane 0 drives y_valid
  /* verilator lint_on UNUSEDSIGNAL */

  for (genvar c = 0; c < N; c++) begin : g_lane
    // this lane's scale bank: columns c, c + N, c + 2N, ...
    logic [30:0]   m0_b [BD];
    logic [5:0]    sh_b [BD];
    logic [15:0]   bf_b [BD];
    logic [BW-1:0] wa, ra;
    assign wa = BW'(sc_idx / SW'(N));
    assign ra = BW'(nb_cnt);
    always_ff @(posedge clk) begin
      if (sc_valid && (sc_idx % SW'(N)) == SW'(c)) begin
        m0_b[wa] <= sc_m0;
        sh_b[wa] <= sc_shift;
        bf_b[wa] <= sc_scale_bf16;
      end
    end
    rescale #(.ACC_W(ACC_W)) u_rs (
        .clk, .rst_n, .en(pipe_en),
        .in_valid(s_valid), .acc(s_data[c]),
        .m0(m0_b[ra]), .shift(sh_b[ra]), .zp(zp_q), .scale_bf16(bf_b[ra]), .scale_row_bf16(row_scale),
        .out_bf16(out_bf16_q),
        .out_valid(rv[c]), .out_i8(y_data_i8[c]), .out_bf(y_data_bf[c]));
  end

  assign y_valid = rv[0];
  assign pipe_en = y_ready || !y_valid;

  // flags travelling with the rows through the rescale stages
  logic [RESCALE_LAT-1:0] f_v, f_last_row, f_last_all;
  logic last_block;
  assign last_block = (nb_cnt == nb_q - 16'd1);
  assign y_last_row = f_last_row[RESCALE_LAT-1];

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      busy <= 1'b0;
      done <= 1'b0;
      out_bf16_q <= 1'b0;
      row_scale_q <= 1'b0;
      m_cnt <= '0;
      zp_q <= '0;
      nb_q <= '0;
      nb_cnt <= '0;
      {f_v, f_last_row, f_last_all} <= '0;
    end else begin
      done <= 1'b0;
      if (go) begin
        busy <= 1'b1;
        out_bf16_q <= cfg_out_bf16;
        row_scale_q <= cfg_row_scale;
        m_cnt <= '0;
        zp_q <= cfg_zp;
        nb_q <= cfg_nb;
        nb_cnt <= '0;
      end
      if (pipe_en) begin
        f_v        <= {f_v[RESCALE_LAT-2:0], s_valid};
        f_last_row <= {f_last_row[RESCALE_LAT-2:0], s_valid && s_last_row};
        f_last_all <= {f_last_all[RESCALE_LAT-2:0], s_valid && s_last_row && last_block};
        if (s_valid && s_last_row) begin        // last row of an N block accepted: next block's scales
          nb_cnt <= nb_cnt + 16'd1;
          m_cnt <= '0;
        end else if (s_valid) begin
          m_cnt <= m_cnt + AW'(1);
        end
      end
      if (y_valid && y_ready && f_last_all[RESCALE_LAT-1]) begin
        busy <= 1'b0;
        done <= 1'b1;
      end
    end
  end

  // the flag pipeline and the rescale lanes must stay aligned
  always_ff @(posedge clk) begin
    if (rst_n) assert (f_v[RESCALE_LAT-1] == rv[0]) else $error("ws_tile: RESCALE_LAT does not match rescale.sv");
  end

  /* verilator lint_off UNUSEDSIGNAL */
  logic unused_core_done;
  assign unused_core_done = core_done;          // the tile's done comes after the rescale stages
  /* verilator lint_on UNUSEDSIGNAL */
endmodule
