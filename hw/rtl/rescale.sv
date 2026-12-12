// One rescale lane: int32 accumulator -> int8 (requantize) or -> bf16 (dequantize), bit-exact with
// src/p4_rtl/golden.py::requant_i8 / requant_bf16. One accumulator per cycle, fixed latency RESCALE_LAT = 3.
//
// int8 path (out_bf16 = 0):  out_i8 = sat8(((acc * m0) + 2^(shift-1)) >>> shift + zp)
//   stage 1: 32 x 31-bit product (64-bit signed); stage 2: rounding add and arithmetic shift; stage 3: + zp, saturate.
// bf16 path (out_bf16 = 1):  out_bf = bf16(bf16(acc) * scale_bf16), both roundings to nearest, ties to even
//   stage 1: int -> bf16 (leading one, shift, round once); stage 2: 8 x 8-bit significand product, exponent sum;
//   stage 3: normalize and round. Scales are normal bf16 numbers (no zero, denormal, Inf or NaN scale) and the
//   product never under- or overflows the bf16 exponent range (|acc| < 2^32, scale >= 2^-90).
// Only the selected path's registers load (out_bf16 is sampled with in_valid). en = 0 holds every register (stall);
// out_valid is meaningful while en = 1.

module rescale #(
    parameter int ACC_W = 32
) (
    input  logic                    clk,
    input  logic                    rst_n,
    input  logic                    en,
    input  logic                    in_valid,
    input  logic signed [ACC_W-1:0] acc,
    input  logic [30:0]             m0,
    input  logic [5:0]              shift,
    input  logic signed [7:0]       zp,
    input  logic [15:0]             scale_bf16,
    input  logic                    out_bf16,
    output logic                    out_valid,
    output logic signed [7:0]       out_i8,
    output logic [15:0]             out_bf
);
  localparam int RESCALE_LAT = 3;
  localparam int PW = ACC_W + 32;               // product width
  localparam int EW = $clog2(ACC_W + 1);        // leading-one position width

  logic [RESCALE_LAT-1:0] vld;
  logic [RESCALE_LAT-2:0] mode;                 // path of stages 1 and 2 (stage 3 writes the output)

  // ------------------------------------------------------------------ int8 path
  logic signed [PW-1:0] p1, r2;
  logic [5:0]           sh1;
  logic signed [7:0]    zp1, zp2;
  logic signed [PW-1:0] rnd;
  logic signed [PW-1:0] s3;

  assign rnd = (PW'(1) <<< (sh1 - 6'd1));
  assign s3  = r2 + PW'(zp2);

  // ------------------------------------------------------------------ bf16 path, stage 1: int -> bf16
  logic [ACC_W-1:0] mag;
  logic [EW-1:0]    lead;
  /* verilator lint_off UNUSEDSIGNAL */      // kept[ACC_W-1:8] are zero after the shift; bit 7 of k9 / m3r is the leading one
  logic [ACC_W-1:0] kept, rem, half;
  logic [8:0]       k9;
  /* verilator lint_on UNUSEDSIGNAL */
  logic [7:0]       a_exp;
  logic [6:0]       a_man;

  assign mag = acc[ACC_W-1] ? ACC_W'(-acc) : ACC_W'(acc);
  always_comb begin
    lead = '0;
    for (int i = 0; i < ACC_W; i++) if (mag[i]) lead = EW'(i);
  end
  always_comb begin
    if (lead <= EW'(7)) begin                   // at most 8 significant bits: exact
      kept = mag << (EW'(7) - lead);
      rem  = '0;
      half = '0;
      k9   = {1'b0, kept[7:0]};
    end else begin
      kept = mag >> (lead - EW'(7));
      rem  = mag & ((ACC_W'(1) << (lead - EW'(7))) - ACC_W'(1));
      half = ACC_W'(1) << (lead - EW'(8));
      k9   = {1'b0, kept[7:0]} + 9'((rem > half) || ((rem == half) && kept[0]));
    end
    if (k9[8]) begin                            // rounding carried out of the significand: 1.0 x 2^(lead + 1)
      a_exp = 8'(lead) + 8'd128;
      a_man = '0;
    end else begin
      a_exp = 8'(lead) + 8'd127;
      a_man = k9[6:0];
    end
  end

  logic       z1, sg1;
  logic [7:0] ea1, es1;
  logic [6:0] ma1, ms1;

  // stage 2: significand product
  logic [15:0] prod2;
  logic [9:0]  e2;                              // ea + es - 127, never negative or above 254 by the contract above
  logic        z2, sg2;

  // stage 3: normalize, round
  logic [7:0] m3;
  logic       g3, st3, up3;
  /* verilator lint_off UNUSEDSIGNAL */
  logic [8:0] m3r;
  /* verilator lint_on UNUSEDSIGNAL */
  logic [9:0] e3;

  always_comb begin
    if (prod2[15]) begin
      m3  = prod2[15:8];
      g3  = prod2[7];
      st3 = |prod2[6:0];
      e3  = e2 + 10'd1;
    end else begin
      m3  = prod2[14:7];
      g3  = prod2[6];
      st3 = |prod2[5:0];
      e3  = e2;
    end
    up3 = g3 && (st3 || m3[0]);
    m3r = {1'b0, m3} + 9'(up3);
  end

  // ------------------------------------------------------------------ registers
  always_ff @(posedge clk) begin
    if (!rst_n) begin
      vld <= '0;
      mode <= '0;
      {p1, r2, sh1, zp1, zp2} <= '0;
      {z1, sg1, ea1, es1, ma1, ms1} <= '0;
      {prod2, e2, z2, sg2} <= '0;
      out_i8 <= '0;
      out_bf <= '0;
    end else if (en) begin
      vld  <= {vld[RESCALE_LAT-2:0], in_valid};
      mode <= {mode[RESCALE_LAT-3:0], out_bf16};
      // int8
      if (in_valid && !out_bf16) begin
        p1  <= PW'(acc) * PW'($signed({1'b0, m0}));       // m0 zero-extended, product fits in 63 bits
        sh1 <= shift;
        zp1 <= zp;
      end
      if (vld[0] && !mode[0]) begin
        r2  <= (p1 + rnd) >>> sh1;
        zp2 <= zp1;
      end
      if (vld[1] && !mode[1])
        out_i8 <= (s3 > PW'(127)) ? 8'sd127 : (s3 < -PW'(128)) ? -8'sd128 : 8'(s3);
      // bf16
      if (in_valid && out_bf16) begin
        z1  <= (mag == '0);
        sg1 <= acc[ACC_W-1] ^ scale_bf16[15];
        ea1 <= a_exp;
        ma1 <= a_man;
        es1 <= scale_bf16[14:7];
        ms1 <= scale_bf16[6:0];
      end
      if (vld[0] && mode[0]) begin
        prod2 <= {8'd1, ma1} * {8'd1, ms1};
        e2    <= 10'(ea1) + 10'(es1) - 10'd127;
        z2    <= z1;
        sg2   <= sg1;
      end
      if (vld[1] && mode[1]) begin
        if (z2) out_bf <= 16'h0000;
        else if (m3r[8]) out_bf <= {sg2, 8'(e3 + 10'd1), 7'd0};
        else out_bf <= {sg2, 8'(e3), m3r[6:0]};
      end
    end
  end

  assign out_valid = vld[RESCALE_LAT-1];
endmodule
