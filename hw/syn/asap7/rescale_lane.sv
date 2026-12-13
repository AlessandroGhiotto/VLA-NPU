// One rescale lane as a top level for ASAP7 synthesis (the tile has N of them; its area and power scale with N).
module rescale_lane (
    input  logic               clk,
    input  logic               rst_n,
    input  logic               en,
    input  logic               in_valid,
    input  logic signed [31:0] acc,
    input  logic [30:0]        m0,
    input  logic [5:0]         shift,
    input  logic signed [7:0]  zp,
    input  logic [15:0]        scale_bf16,
    input  logic [15:0]        scale_row_bf16,
    input  logic               out_bf16,
    output logic               out_valid,
    output logic signed [7:0]  out_i8,
    output logic [15:0]        out_bf
);
  rescale #(.ACC_W(32)) u_rs (.*);
endmodule
