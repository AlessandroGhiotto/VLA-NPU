// Pin-limited wrapper for FPGA area and timing estimates (no board): a serial-in shift register drives every
// input of the design under test; its outputs are registered, XOR-folded in groups of 16 into a second register
// row, and the XOR of that row is registered onto one pin. All logic of the design stays (each output reaches the
// pin), every path starts and ends at a register, and the fold adds no path longer than a 16-input XOR.
// DESIGN = 0: ws_core, 1: ws_tile.

module fpga_wrap #(
    parameter int N = 4,
    parameter int M_MAX = 64,
    parameter int DESIGN = 0
) (
    input  logic clk,
    input  logic rst_n,
    input  logic sin,
    output logic sout
);
  localparam int MW = $clog2(M_MAX + 1);
  localparam int AW = $clog2(M_MAX);
  localparam int NOUT_MAX = 32 * N;             // tile scales for 32 column blocks per call
  localparam int SW = $clog2(NOUT_MAX);
  // ctl fields: 0 start, 1 w_valid, 2 x_valid, 3 ready, 4 out_bf16, 12:5 zp, 13 row_scale, 14 sc_valid, then
  // sc_idx (SW), sc_m0 (31), sc_shift (6), sc_scale_bf16 (16), rs_valid (1), rs_idx (AW), rs_scale_bf16 (16)
  localparam int O_SI = 15;
  localparam int O_M0 = O_SI + SW;
  localparam int O_SH = O_M0 + 31;
  localparam int O_BF = O_SH + 6;
  localparam int O_RV = O_BF + 16;
  localparam int O_RI = O_RV + 1;
  localparam int O_RS = O_RI + AW;
  localparam int CW = O_RS + 16;
  localparam int IW = 16 * N + 32 + CW;
  logic [IW-1:0] sr;
  always_ff @(posedge clk) sr <= {sr[IW-2:0], sin};

  logic [N-1:0][7:0] w_data, x_data;
  assign w_data = sr[8*N-1:0];
  assign x_data = sr[16*N-1:8*N];
  logic [31:0] cfg;
  assign cfg = sr[16*N+31:16*N];
  /* verilator lint_off UNUSEDSIGNAL */      // ws_core uses only ctl[3:0]
  logic [CW-1:0] ctl;
  /* verilator lint_on UNUSEDSIGNAL */
  assign ctl = sr[IW-1:16*N+32];

  localparam int OW = DESIGN == 0 ? 5 + 32 * N + 32 : 5 + 24 * N + 32;
  logic [OW-1:0] outs, outs_q;
  if (DESIGN == 0) begin : g_core
    logic w_ready, x_ready, s_valid, s_last_row, done;
    logic [N-1:0][31:0] s_data;
    logic [31:0] busy_cycles;
    ws_core #(.N(N), .M_MAX(M_MAX)) u_dut (
        .clk, .rst_n, .start(ctl[0]), .cfg_m(cfg[MW-1:0]), .cfg_kb(cfg[15:0]), .cfg_nb(cfg[31:16]),
        .w_valid(ctl[1]), .w_ready, .w_data, .x_valid(ctl[2]), .x_ready, .x_data,
        .s_valid, .s_ready(ctl[3]), .s_data, .s_last_row, .done, .busy_cycles);
    assign outs = {w_ready, x_ready, s_valid, s_last_row, done, s_data, busy_cycles};
  end else begin : g_tile
    logic w_ready, x_ready, y_valid, y_last_row, done;
    logic [N-1:0][7:0] y_i8;
    logic [N-1:0][15:0] y_bf;
    logic [31:0] busy_cycles;
    ws_tile #(.N(N), .M_MAX(M_MAX), .NOUT_MAX(NOUT_MAX)) u_dut (
        .clk, .rst_n, .start(ctl[0]), .cfg_m(cfg[MW-1:0]), .cfg_kb(cfg[15:0]), .cfg_nb(cfg[31:16]),
        .cfg_out_bf16(ctl[4]), .cfg_zp(ctl[12:5]), .cfg_row_scale(ctl[13]),
        .sc_valid(ctl[14]), .sc_idx(ctl[O_M0-1:O_SI]), .sc_m0(ctl[O_SH-1:O_M0]), .sc_shift(ctl[O_BF-1:O_SH]),
        .sc_scale_bf16(ctl[O_RV-1:O_BF]), .rs_valid(ctl[O_RV]), .rs_idx(ctl[O_RS-1:O_RI]),
        .rs_scale_bf16(ctl[CW-1:O_RS]),
        .w_valid(ctl[1]), .w_ready, .w_data, .x_valid(ctl[2]), .x_ready, .x_data,
        .y_valid, .y_ready(ctl[3]), .y_data_i8(y_i8), .y_data_bf(y_bf), .y_last_row, .done, .busy_cycles);
    assign outs = {w_ready, x_ready, y_valid, y_last_row, done, y_i8, y_bf, busy_cycles};
  end

  localparam int G = (OW + 15) / 16;
  logic [G*16-1:0] padded;
  logic [G-1:0] grp;
  assign padded = (G * 16)'(outs_q);
  always_ff @(posedge clk) begin
    outs_q <= outs;
    for (int g = 0; g < G; g++) grp[g] <= ^padded[g*16 +: 16];
    sout <= ^grp;
  end
endmodule
