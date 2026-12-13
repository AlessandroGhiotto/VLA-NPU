// Port list of the ORFS ASAP7 fakeregfile_64x64 macro as its LEF and liberty views define it (64 words x 64 bits,
// one read and one write port). Only for elaboration: ORFS blackboxes modules that come from ADDITIONAL_LIBS, so
// synthesis and place and route use the liberty and LEF views, not this body.
module fakeregfile_64x64 (
    input  logic        rclk,
    input  logic        wclk,
    input  logic        ren_in,
    input  logic        wen_in,
    input  logic [5:0]  raddr_in,
    input  logic [5:0]  waddr_in,
    input  logic [63:0] wdata_in,
    input  logic [63:0] wmask_in,
    output logic [63:0] rdata_out
);
endmodule
