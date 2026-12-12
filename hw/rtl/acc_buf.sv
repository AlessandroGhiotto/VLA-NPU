// int32 accumulator buffer: M_MAX words of N x ACC_W bits, one synchronous read port (latency 1) and one write
// port. Behavioural memory without reset of its contents, so FPGA tools infer block RAM; for ASAP7 it is a blackbox
// and its cost comes from CACTI (plan Task 13).

module acc_buf #(
    parameter int N = 4,
    parameter int M_MAX = 64,
    parameter int ACC_W = 32,
    localparam int AW = $clog2(M_MAX)
) (
    input  logic                    clk,
    input  logic                    rd_en,
    input  logic [AW-1:0]           rd_addr,
    output logic [N-1:0][ACC_W-1:0] rd_data,
    input  logic                    wr_en,
    input  logic [AW-1:0]           wr_addr,
    input  logic [N-1:0][ACC_W-1:0] wr_data
);
  logic [N*ACC_W-1:0] mem [M_MAX];

  always_ff @(posedge clk) begin
    if (wr_en) mem[wr_addr] <= wr_data;
    if (rd_en) rd_data <= mem[rd_addr];
  end
endmodule
