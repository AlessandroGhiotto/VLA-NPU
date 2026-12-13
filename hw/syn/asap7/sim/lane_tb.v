// Replay testbench of one rescale lane (rescale_lane) for the gate-level power simulation (src/p4_rtl/power.py).
// in.hex holds one input per line {out_bf16, zp[7:0], shift[5:0], m0[30:0], scale_row[15:0], scale[15:0], acc[31:0]}
// (110 bits), exp.hex the expected {out_i8[7:0], out_bf[15:0]} (24 bits; the unused output is compared as 0 for
// bf16 inputs' out_i8 and not compared otherwise). One input per cycle (en = 1); act.vcd covers the NI inputs.
`timescale 1ns/1ps
module lane_tb;
  localparam DI = 4096;                 // memory depth (plusarg +NI= inputs, at most DI)
  integer NI = 2000;
  reg clk = 1'b0, rst_n = 1'b0, en = 1'b1, in_valid = 1'b0, out_bf16 = 1'b0;
  reg signed [31:0] acc = 0;
  reg [30:0] m0 = 0;
  reg [5:0] shift = 0;
  reg signed [7:0] zp = 0;
  reg [15:0] scale_bf16 = 0, scale_row_bf16 = 0;
  wire out_valid;
  wire signed [7:0] out_i8;
  wire [15:0] out_bf;
  reg [109:0] imem [0:DI-1];
  reg [23:0] emem [0:DI-1];
  reg mode [0:DI-1];
  integer i = 0, io = 0, errors = 0, cycles = 0;

  rescale_lane dut (.clk(clk), .rst_n(rst_n), .en(en), .in_valid(in_valid), .acc(acc), .m0(m0), .shift(shift),
                    .zp(zp), .scale_bf16(scale_bf16), .scale_row_bf16(scale_row_bf16), .out_bf16(out_bf16),
                    .out_valid(out_valid), .out_i8(out_i8), .out_bf(out_bf));

  always #0.5 clk = ~clk;

  initial begin
    if ($value$plusargs("NI=%d", NI)) ;
    $readmemh("in.hex", imem);
    $readmemh("exp.hex", emem);
    repeat (3) @(posedge clk);
    @(negedge clk) rst_n = 1'b1;
    @(negedge clk);
    $dumpfile("act.vcd");
    $dumpvars(0, dut);
    while (io < NI && cycles < NI + 20) begin
      if (i < NI) begin
        {out_bf16, zp, shift, m0, scale_row_bf16, scale_bf16, acc} = imem[i];
        mode[i] = imem[i][109];
        in_valid = 1'b1;
        i = i + 1;
      end else in_valid = 1'b0;
      #0.25;
      if (out_valid !== 1'b0) begin
        if (mode[io] ? (out_bf !== emem[io][15:0]) : (out_i8 !== emem[io][23:16])) errors = errors + 1;
        io = io + 1;
      end
      @(posedge clk);
      cycles = cycles + 1;
      @(negedge clk);
    end
    $dumpflush;
    $display("RESULT rows=%0d errors=%0d cycles=%0d", io, errors, cycles);
    $finish;
  end
endmodule
