// Replay testbench of ws_core for the gate-level power simulation (src/p4_rtl/power.py; Icarus Verilog).
// One GEMM of M rows, KB K blocks and NB N blocks (plusargs +M= +KB= +NB=): w.hex / x.hex hold the weight and activation rows in the core's
// stream order (hw/tb/test_ws_core.py::streams), y.hex the expected result rows; the streams stay valid and s_ready
// high, as in test_ws_core.py. Every net of the core is dumped to act.vcd from the start pulse to done.
`timescale 1ns/1ps
module core_tb;
  parameter N = 4;
  localparam DW = 4096, DX = 16384, DY = 1024;          // memory depths (the largest GEMM a run can replay)
  integer M = 64, KB = 8, NB = 4, NW, NX, NY;
  reg clk = 1'b0, rst_n = 1'b0, start = 1'b0, w_valid = 1'b0, x_valid = 1'b0, s_ready = 1'b1;
  reg [6:0] cfg_m = 0;
  reg [15:0] cfg_kb = 0, cfg_nb = 0;
  reg [8*N-1:0] w_data = 0, x_data = 0;
  wire w_ready, x_ready, s_valid, s_last_row, done;
  wire [32*N-1:0] s_data;
  wire [31:0] busy_cycles;
  reg [8*N-1:0] wmem [0:DW-1];
  reg [8*N-1:0] xmem [0:DX-1];
  reg [32*N-1:0] ymem [0:DY-1];
  integer iw = 0, ix = 0, iy = 0, errors = 0, cycles = 0;
  reg wacc, xacc, fin;
  reg dbg = 1'b0;

  ws_core dut (.clk(clk), .rst_n(rst_n), .start(start), .cfg_m(cfg_m), .cfg_kb(cfg_kb), .cfg_nb(cfg_nb),
               .w_valid(w_valid), .w_ready(w_ready), .w_data(w_data), .x_valid(x_valid), .x_ready(x_ready),
               .x_data(x_data), .s_valid(s_valid), .s_ready(s_ready), .s_data(s_data), .s_last_row(s_last_row),
               .done(done), .busy_cycles(busy_cycles));

  always #0.5 clk = ~clk;

  initial begin
    if ($test$plusargs("debug")) dbg = 1'b1;
    if ($value$plusargs("M=%d", M)) ;
    if ($value$plusargs("KB=%d", KB)) ;
    if ($value$plusargs("NB=%d", NB)) ;
    NW = NB * KB * N;
    NX = NB * KB * M;
    NY = NB * M;
    cfg_m = M;
    cfg_kb = KB;
    cfg_nb = NB;
    $readmemh("w.hex", wmem);
    $readmemh("x.hex", xmem);
    $readmemh("y.hex", ymem);
    repeat (3) @(posedge clk);
    @(negedge clk) rst_n = 1'b1;
    @(negedge clk);
    $dumpfile("act.vcd");
    $dumpvars(0, dut);
    start = 1'b1;
    @(negedge clk) start = 1'b0;
    fin = 1'b0;
    while (!fin) begin
      w_valid = (iw < NW);
      w_data = (iw < NW) ? wmem[iw] : 0;
      x_valid = (ix < NX);
      x_data = (ix < NX) ? xmem[ix] : 0;
      #0.25;
      wacc = w_valid & (w_ready === 1'b1);
      xacc = x_valid & (x_ready === 1'b1);
      if (s_valid !== 1'b0) begin
        if (iy >= NY || s_data !== ymem[iy]) errors = errors + 1;
        iy = iy + 1;
      end
      fin = (done === 1'b1);
      if (dbg && cycles < 12) $display("c%0d start=%b w_ready=%b x_ready=%b s_valid=%b done=%b busy=%h", cycles,
                                         start, w_ready, x_ready, s_valid, done, busy_cycles);
      @(posedge clk);
      cycles = cycles + 1;
      iw = iw + wacc;
      ix = ix + xacc;
      if (cycles > 200000 || (dbg && cycles > 12)) fin = 1'b1;
      @(negedge clk);
    end
    $dumpflush;
    $display("RESULT rows=%0d errors=%0d iw=%0d ix=%0d busy=%0d cycles=%0d", iy, errors, iw, ix, busy_cycles, cycles);
    $finish;
  end
endmodule
