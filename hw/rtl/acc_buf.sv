// int32 accumulator buffer: M_MAX words of N x ACC_W bits, one read port with latency 2 (the RAM's read register,
// loaded when rd_en = 1, then an output register loaded when out_en = 1, so a stall holds the data) and one write
// port. Behavioural memory without reset of its contents, so FPGA tools infer block RAM with its output register;
// for ASAP7 it is a blackbox and its cost comes from CACTI (plan Task 13).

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
  logic [N*ACC_W-1:0] mem [M_MAX];
  logic [N*ACC_W-1:0] rd_q;

  always_ff @(posedge clk) begin
    if (wr_en) mem[wr_addr] <= wr_data;
    if (rd_en) rd_q <= mem[rd_addr];
    if (out_en) rd_data <= rd_q;
  end
endmodule
