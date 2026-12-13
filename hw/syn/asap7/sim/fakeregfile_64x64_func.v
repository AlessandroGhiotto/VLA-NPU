// Functional model of the ORFS ASAP7 fakeregfile_64x64 macro with the pins of its LEF and liberty views (the
// platform's own Verilog model has other ports): one write port (wclk, masked) and one registered read port
// (rclk; a read in the same cycle as a write to the same word returns the old word, as hw/rtl/acc_buf.sv does).
// Used only by the gate-level power simulation (src/p4_rtl/power.py); the words start at zero.
module fakeregfile_64x64 (rclk, wclk, ren_in, wen_in, raddr_in, waddr_in, wdata_in, wmask_in, rdata_out);
  input rclk, wclk, ren_in, wen_in;
  input [5:0] raddr_in, waddr_in;
  input [63:0] wdata_in, wmask_in;
  output reg [63:0] rdata_out;
  reg [63:0] mem [0:63];
  integer i;
  initial begin
    for (i = 0; i < 64; i = i + 1) mem[i] = 64'd0;
    rdata_out = 64'd0;
  end
  always @(posedge wclk) if (wen_in) mem[waddr_in] <= (wdata_in & wmask_in) | (mem[waddr_in] & ~wmask_in);
  always @(posedge rclk) if (ren_in) rdata_out <= mem[raddr_in];
endmodule
