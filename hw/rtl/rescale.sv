// One rescale lane: int32 accumulator -> int8 (requantize) or -> bf16 (dequantize), bit-exact with
// src/p4_rtl/golden.py::requant_i8 / requant_bf16_rows. One accumulator per cycle, fixed latency RESCALE_LAT = 5
// (an input register, then four stages).
//
// int8 path (out_bf16 = 0):  out_i8 = sat8(((acc * m0) + 2^(shift-1)) >>> shift + zp)
//   stage 1: 32 x 31-bit product (64-bit signed); stage 2: rounding add; stage 3: arithmetic shift; stage 4: + zp,
//   saturate.
// bf16 path (out_bf16 = 1):  out_bf = bf16(bf16(acc) * scale_bf16 * scale_row_bf16), both roundings to nearest,
//   ties to even. scale_bf16 is the column's (weight) scale, scale_row_bf16 the row's (token) scale of dynamic
//   quantization, 1.0 (0x3F80) with static scales.
//   stage 1: magnitude and leading-one position of acc; stage 2: shift and round once (int -> bf16) and, in
//   parallel, the 8 x 8-bit product of the two scale significands; stage 3: 8 x 16-bit product (24 bits, exact),
//   exponent sum; stage 4: normalize and round once.
//   Scales are normal bf16 numbers (no zero, denormal, Inf or NaN) and the result stays in the normal bf16 range.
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
    input  logic [15:0]             scale_row_bf16,
    input  logic                    out_bf16,
    output logic                    out_valid,
    output logic signed [7:0]       out_i8,
    output logic [15:0]             out_bf
);
  localparam int RESCALE_LAT = 5;               // input register + 4 stages
  localparam int ST = RESCALE_LAT - 1;          // stages after the input register
  localparam int PW = ACC_W + 32;               // product width
  if (ACC_W != 32) begin : g_check
    $error("rescale: the int8 partial products assume ACC_W = 32");
  end
  localparam int EW = $clog2(ACC_W + 1);        // leading-one position width

  logic [ST-1:0] vld;
  logic [ST-2:0] mode;                 // path of stages 1 to 3 (stage 4 writes the output)

  // ------------------------------------------------------------------ input register (the accumulator arrives
  // straight from the core's adder; this keeps the int -> bf16 logic off that path)
  logic                    valid_r, mode_r;
  logic signed [ACC_W-1:0] acc_r;
  logic [30:0]             m0_r;
  logic [5:0]              shift_r;
  logic signed [7:0]       zp_r;
  logic [15:0]             sbf_r, srow_r;
  // only valid_r is reset: the data registers merge into the scale RAMs' read registers, and a reset there would
  // put a LUT between the RAM and the multipliers
  always_ff @(posedge clk) begin
    if (!rst_n) valid_r <= 1'b0;
    else if (en) valid_r <= in_valid;
  end
  always_ff @(posedge clk) begin
    if (en) begin
      if (in_valid) begin
        mode_r <= out_bf16;
        acc_r <= acc;
        m0_r <= m0;
        shift_r <= shift;
        zp_r <= zp;
        sbf_r <= scale_bf16;
        srow_r <= scale_row_bf16;
      end
    end
  end

  // ------------------------------------------------------------------ int8 path
  // stage 1: four partial products of acc = ah * 2^16 + al (ah signed, al unsigned) and m0 = mh * 2^16 + ml (both
  //          unsigned), each fits one 18 x 18 multiplier; stage 2: their sum + rounding constant; stage 3: arithmetic
  //          shift; stage 4: + zp, saturate
  logic signed [PW-1:0] q2, r3;
  logic signed [33:0]   pll, plh, phl, phh;      // al*ml, al*mh, ah*ml, ah*mh (signed, 34 bits hold each)
  logic [5:0]           sh1, sh2;
  logic signed [7:0]    zp1, zp2, zp3;
  logic signed [PW-1:0] s4;
  assign s4 = r3 + PW'(zp3);

  // ------------------------------------------------------------------ bf16 path
  // stage 1: magnitude and leading-one position of acc; the two scales are copied (they come from RAM outputs)
  logic [ACC_W-1:0] mag;
  logic [EW-1:0]    lead;
  assign mag = acc_r[ACC_W-1] ? ACC_W'(-acc_r) : ACC_W'(acc_r);
  always_comb begin
    lead = '0;
    for (int i = 0; i < ACC_W; i++) if (mag[i]) lead = EW'(i);
  end

  logic [ACC_W-1:0]   mag1;
  logic [EW-1:0]      lead1;
  logic               z1, sg1;
  logic [14:0]        sb1, sr1;                 // column and row scale without their sign bits

  // stage 2: shift left so the leading one is at bit ACC_W-1, then round once to 8 significant bits (guard bit and
  //          sticky OR at fixed positions; int -> bf16); in parallel the 8 x 8-bit product of the two scale
  //          significands and their exponent sum
  logic [ACC_W-1:0] norm;
  logic             g2, st2;
  /* verilator lint_off UNUSEDSIGNAL */      // bit 7 of k9 / m4r is the leading one
  logic [8:0]       k9;
  /* verilator lint_on UNUSEDSIGNAL */
  logic [7:0]       a_exp;
  logic [6:0]       a_man;
  assign norm = mag1 << (EW'(ACC_W - 1) - lead1);
  assign g2   = norm[ACC_W-9];
  assign st2  = |norm[ACC_W-10:0];
  assign k9   = {1'b0, norm[ACC_W-1:ACC_W-8]} + 9'(g2 && (st2 || norm[ACC_W-8]));
  always_comb begin
    if (k9[8]) begin                            // rounding carried out of the significand: 1.0 x 2^(lead + 1)
      a_exp = 8'(lead1) + 8'd128;
      a_man = '0;
    end else begin
      a_exp = 8'(lead1) + 8'd127;
      a_man = k9[6:0];
    end
  end

  logic               z2, sg2;
  logic [7:0]         ea2;
  logic [6:0]         ma2;
  logic [15:0]        sc2;                      // (1.m_col) x (1.m_row), value in [1, 4) x 2^14
  logic signed [11:0] es2;                      // e_col + e_row - 127 (biased exponent of the scale product)

  // stage 3: significand product
  logic [23:0]        prod3;                    // (1.m_acc) x sc, value in [1, 8) x 2^21
  logic signed [11:0] e3;                       // ea + es - 127
  logic               z3, sg3;

  // stage 4: normalize, round
  logic [7:0] m4;
  logic       g4, st4, up4;
  /* verilator lint_off UNUSEDSIGNAL */
  logic [8:0] m4r;
  /* verilator lint_on UNUSEDSIGNAL */
  logic signed [11:0] e4;

  always_comb begin
    if (prod3[23]) begin
      m4  = prod3[23:16];
      g4  = prod3[15];
      st4 = |prod3[14:0];
      e4  = e3 + 12'sd2;
    end else if (prod3[22]) begin
      m4  = prod3[22:15];
      g4  = prod3[14];
      st4 = |prod3[13:0];
      e4  = e3 + 12'sd1;
    end else begin
      m4  = prod3[21:14];
      g4  = prod3[13];
      st4 = |prod3[12:0];
      e4  = e3;
    end
    up4 = g4 && (st4 || m4[0]);
    m4r = {1'b0, m4} + 9'(up4);
  end

  // ------------------------------------------------------------------ registers
  always_ff @(posedge clk) begin
    if (!rst_n) begin
      vld <= '0;
      mode <= '0;
      {pll, plh, phl, phh, q2, r3, sh1, sh2, zp1, zp2, zp3} <= '0;
      {mag1, lead1, z1, sg1, sb1, sr1} <= '0;
      {z2, sg2, ea2, ma2, sc2, es2} <= '0;
      {prod3, e3, z3, sg3} <= '0;
      out_i8 <= '0;
      out_bf <= '0;
    end else if (en) begin
      vld  <= {vld[ST-2:0], valid_r};
      mode <= {mode[ST-3:0], mode_r};
      // int8
      if (valid_r && !mode_r) begin
        pll <= 34'($signed({1'b0, acc_r[15:0]}) * $signed({1'b0, m0_r[15:0]}));
        plh <= 34'($signed({1'b0, acc_r[15:0]}) * $signed({1'b0, m0_r[30:16]}));
        phl <= 34'($signed(acc_r[31:16]) * $signed({1'b0, m0_r[15:0]}));
        phh <= 34'($signed(acc_r[31:16]) * $signed({1'b0, m0_r[30:16]}));
        sh1 <= shift_r;
        zp1 <= zp_r;
      end
      if (vld[0] && !mode[0]) begin
        q2  <= (PW'(phh) <<< 32) + ((PW'(plh) + PW'(phl)) <<< 16) + PW'(pll) + (PW'(1) <<< (sh1 - 6'd1));
        sh2 <= sh1;
        zp2 <= zp1;
      end
      if (vld[1] && !mode[1]) begin
        r3  <= q2 >>> sh2;
        zp3 <= zp2;
      end
      if (vld[2] && !mode[2])
        out_i8 <= (s4 > PW'(127)) ? 8'sd127 : (s4 < -PW'(128)) ? -8'sd128 : 8'(s4);
      // bf16
      if (valid_r && mode_r) begin
        mag1  <= mag;
        lead1 <= lead;
        z1    <= (mag == '0);
        sg1   <= acc_r[ACC_W-1] ^ sbf_r[15] ^ srow_r[15];
        sb1   <= sbf_r[14:0];
        sr1   <= srow_r[14:0];
      end
      if (vld[0] && mode[0]) begin
        z2  <= z1;
        sg2 <= sg1;
        ea2 <= a_exp;
        ma2 <= a_man;
        sc2 <= {8'd1, sb1[6:0]} * {8'd1, sr1[6:0]};
        es2 <= 12'(sb1[14:7]) + 12'(sr1[14:7]) - 12'sd127;
      end
      if (vld[1] && mode[1]) begin
        prod3 <= 24'({1'b1, ma2}) * 24'(sc2);
        e3    <= 12'(ea2) + es2 - 12'sd127;
        z3    <= z2;
        sg3   <= sg2;
      end
      if (vld[2] && mode[2]) begin
        if (z3) out_bf <= 16'h0000;
        else if (m4r[8]) out_bf <= {sg3, 8'(e4 + 12'sd1), 7'd0};
        else out_bf <= {sg3, 8'(e4), m4r[6:0]};
      end
    end
  end

  assign out_valid = vld[ST-1];
endmodule
