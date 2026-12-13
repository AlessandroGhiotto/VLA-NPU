// acc_buf for the ASAP7 flow: the same ports and timing as hw/rtl/acc_buf.sv, built from N * ACC_W / 64 ORFS
// fakeregfile_64x64 macros (64 words x 64 bits, one read and one write port, registered read) and the output
// register. The macros give place and route a physical memory of a plausible size; the buffer's area and energy
// for the DSE come from CACTI (plan Task 13), so syn_parse.py reports the macros apart from the logic.

module acc_buf #(
    parameter int N = 4,
    parameter int M_MAX = 64,
    parameter int ACC_W = 32,
    localparam int AW = $clog2(M_MAX)
) (
    input  logic                    clk,
    input  logic                    rd_en,
    input  logic                    out_en,
    input  logic [AW-1:0]           rd_addr,
    output logic [N-1:0][ACC_W-1:0] rd_data,
    input  logic                    wr_en,
    input  logic [AW-1:0]           wr_addr,
    input  logic [N-1:0][ACC_W-1:0] wr_data
);
  localparam int W = N * ACC_W;
  localparam int NM = (W + 63) / 64;            // macros side by side
  if (M_MAX != 64) begin : g_check
    $error("acc_buf_regfile: the fakeregfile_64x64 macro has 64 words (M_MAX = 64)");
  end

  logic [NM*64-1:0] wd, rq;
  assign wd = (NM * 64)'(wr_data);
  for (genvar i = 0; i < NM; i++) begin : g_m
    fakeregfile_64x64 u_rf (
        .rclk(clk), .wclk(clk), .ren_in(rd_en), .wen_in(wr_en),
        .raddr_in(rd_addr), .waddr_in(wr_addr),
        .wdata_in(wd[i*64 +: 64]), .wmask_in({64{1'b1}}), .rdata_out(rq[i*64 +: 64]));
  end

  always_ff @(posedge clk) if (out_en) rd_data <= rq[W-1:0];
endmodule
