from __future__ import annotations
import math
import functools, itertools
from tinygrad.dtype import AddrSpace, DType, dtypes
from tinygrad.renderer import Estimates
from tinygrad.uop.ops import AxisType, Invalid, KernelInfo, Ops, UOp, ParamArg
from slopkernels.src.amd_gguf import IQ1_S, IQ2_XXS, Q5_K, Q6_K, Q8_0, QUANT_SIZES

CUDA_DP4A_QUANTS = frozenset((Q8_0, Q5_K, Q6_K, IQ1_S, IQ2_XXS))
_GRID_LEN = {IQ2_XXS: 512, IQ1_S: 4096}

def _p(slot:int, shape:tuple[int, ...], dt:DType) -> UOp: return UOp.param(slot, dt, shape)
def _nat(s:str, dt:DType, *args:UOp, inline:bool=True) -> UOp:
  return UOp.native(s, shape=(), dtype=dt, fmt=True).call(*args, inline=inline)

def _dp4a(a:UOp, b:UOp, c:UOp) -> UOp:
  return _nat("__dp4a((int)({0}), (int)({1}), {2})", dtypes.int32, a, b, c)

def _shfl_xor(v:UOp, m:int) -> UOp:
  if v.dtype == dtypes.float32:
    return _nat(f"__shfl_xor_sync(0xffffffffu, {{0}}, {m})", dtypes.float32, v, inline=False)
  return _nat(f"__shfl_xor_sync(0xffffffffu, (int)({{0}}), {m})", dtypes.int32, v, inline=False).bitcast(v.dtype)

def _shfl_idx(v:UOp, src_lane:UOp) -> UOp:
  if v.dtype == dtypes.float32:
    return _nat("__shfl_sync(0xffffffffu, {0}, (int)({1}))", dtypes.float32, v, src_lane, inline=False)
  return _nat("__shfl_sync(0xffffffffu, (int)({0}), (int)({1}))", dtypes.int32, v, src_lane, inline=False).bitcast(v.dtype)

def _fmax(a:UOp, b:UOp) -> UOp: return _nat("fmaxf({0}, {1})", dtypes.float32, a, b)
def _fabs(a:UOp) -> UOp: return _nat("fabsf({0})", dtypes.float32, a)
def _fast_exp(a:UOp) -> UOp: return _nat("__expf({0})", dtypes.float32, a)
def _half_u16(v:UOp) -> UOp: return v.cast(dtypes.uint16).bitcast(dtypes.float16).float()

def _ld_u16(raw:UOp, byte_off:UOp) -> UOp:
  return _nat("(unsigned int)(*(const unsigned short*)((const unsigned char*)({0}) + (long long)({1})))", dtypes.uint32, raw, byte_off)

def _ld_u32_ua(raw:UOp, byte_off:UOp) -> UOp:
  return _nat("([&](){{ const unsigned short* _p = (const unsigned short*)((const unsigned char*)({0}) + (long long)({1})); return (unsigned int)_p[0] | ((unsigned int)_p[1] << 16); }}())", dtypes.uint32, raw, byte_off)

def _pack4_s8(v0:UOp, v1:UOp, v2:UOp, v3:UOp) -> UOp:
  return _nat(
    "([&](){{ auto _c=[](float f){{ int q=__float2int_rn(f); q=q<-127?-127:(q>127?127:q); return (unsigned int)(q&0xff); }}; "
    "return _c({0}) | (_c({1})<<8) | (_c({2})<<16) | (_c({3})<<24); }}())",
    dtypes.uint32, v0, v1, v2, v3)

def _iq_even_signs(s7:UOp) -> UOp:
  return _nat("([&](){{ unsigned int _s = (unsigned int)({0}) & 127u; return _s | ((__popc(_s) & 1u) << 7); }}())",
              dtypes.uint32, s7)

def _iq_signed_word(w:UOp, s4:UOp) -> UOp:
  # Negate byte j of w if bit j of s4 is 1 (exact match to amd_gguf._iq_signed_word)
  return _nat(
    "([&](){{ unsigned int _w = (unsigned int)({0}), _s = (unsigned int)({1}), _r = 0; "
    "for (int _j = 0; _j < 4; _j++) {{ int _b = (int)(signed char)((_w >> (_j*8)) & 0xffu); "
    "if ((_s >> _j) & 1u) _b = -_b; _r |= ((unsigned int)(_b & 0xff)) << (_j*8); }} return _r; }}())",
    dtypes.uint32, w, s4)

def _swiglu_f(g:UOp, u:UOp, limit:float) -> UOp:
  if limit > 0.0:
    lim = UOp.const(limit, dtypes.float32)
    g, u = g.minimum(lim), u.maximum(-lim).minimum(lim)
  return g * (UOp.const(1.0, dtypes.float32) + _fast_exp(-g)).reciprocal() * u

def _emit_q8_1_stores(vs:list[UOp], xq:UOp, xds:UOp, row:UOp, g_i:UOp, sub:UOp, ok:UOp) -> list[UOp]:
  # 8 consecutive lanes (sub=0..7) own 32 elements (4 floats each) -> reduce max(|v|) and sum(v) across 8 lanes
  am = _fmax(_fmax(_fabs(vs[0]), _fabs(vs[1])), _fmax(_fabs(vs[2]), _fabs(vs[3])))
  sm = vs[0] + vs[1] + vs[2] + vs[3]
  for m in (4, 2, 1):
    am = _fmax(am, _shfl_xor(am, m))
    sm = sm + _shfl_xor(sm, m)
  d = am * UOp.const(1.0 / 127.0, dtypes.float32)
  inv = (am > 0.0).where(UOp.const(127.0, dtypes.float32) * am.reciprocal(), UOp.const(0.0, dtypes.float32))
  pk = _pack4_s8(vs[0] * inv, vs[1] * inv, vs[2] * inv, vs[3] * inv)
  ok0 = ok & sub.eq(0)
  return [
    xq[ok.where(row, Invalid), g_i, sub].store(pk),
    xds[ok0.where(row, Invalid), g_i, 0].store(d),
    xds[ok0.where(row, Invalid), g_i, 1].store(sm),
  ]

@functools.cache
def cuda_quant_q8_1(rows:int, in_f:int, x_dt:DType=dtypes.float32) -> UOp:
  # Warp32 CUDA Q8_1 quantizer: 8 lanes/group -> 4 groups per warp32, 4 warps/block = 16 groups/block
  assert in_f % 32 == 0
  G = in_f // 32
  tot_g = rows * G
  n_wg = (tot_g + 15) // 16
  xq = _p(0, (rows, G, 8), dtypes.uint32)
  xds = _p(1, (rows, G, 2), dtypes.float32)
  x = _p(2, (rows, in_f), x_dt)

  gid = UOp.range(n_wg, 0, AxisType.GLOBAL)
  wid = UOp.range(4, 1, AxisType.LOCAL)
  lane = UOp.range(32, -1, AxisType.WARP)
  g_id = gid * 16 + wid * 4 + lane // 8
  sub = lane % 8
  ok = g_id < tot_g
  g_s = g_id.minimum(tot_g - 1)
  t_i, g_i = g_s // G, g_s % G
  vs = [x[t_i, g_i * 32 + sub * 4 + j].load().float() for j in range(4)]
  return UOp.group(*_emit_q8_1_stores(vs, xq, xds, t_i, g_i, sub, ok)).end(lane, wid, gid).sink(
    arg=KernelInfo(name="cuda_quant_q8_1", opts_to_apply=()))

@functools.cache
def cuda_embed_q6k(vocab_size:int, D:int, T_pad:int, raw_bytes:int) -> UOp:
  # Warp32 Q6_K embedding lookup: 1 warp32 per (tok, sb), each lane unpacks 8 elements (2 halves x 4 quarters)
  assert D % 256 == 0
  n_sb = D // 256
  row_bytes = n_sb * 210
  out = _p(0, (1, T_pad, D), dtypes.float32)
  raw = _p(1, (raw_bytes,), dtypes.uint8)
  toks = _p(2, (1, T_pad), dtypes.int32)

  gid = UOp.range(T_pad * n_sb, 0, AxisType.GLOBAL)
  lane = UOp.range(32, -1, AxisType.WARP)
  t, sb = gid // n_sb, gid % n_sb
  tok_id = toks[0, t].load().cast(dtypes.int64).maximum(0).minimum(vocab_size - 1)
  b0 = tok_id * row_bytes + sb.cast(dtypes.int64) * 210

  d_f = _half_u16(_ld_u16(raw, b0 + 208))
  is_s = lane // 16
  sts = []
  for h in range(2):
    ql0 = raw[b0 + h * 64 + lane].load().cast(dtypes.int32)
    ql1 = raw[b0 + h * 64 + lane + 32].load().cast(dtypes.int32)
    qh0 = raw[b0 + 128 + h * 32 + lane].load().cast(dtypes.int32)
    sc_base = b0 + 192 + h * 8 + is_s
    sc0 = raw[sc_base + 0].load().bitcast(dtypes.int8).float() * d_f
    sc1 = raw[sc_base + 2].load().bitcast(dtypes.int8).float() * d_f
    sc2 = raw[sc_base + 4].load().bitcast(dtypes.int8).float() * d_f
    sc3 = raw[sc_base + 6].load().bitcast(dtypes.int8).float() * d_f
    q0 = ((ql0 & 15) | (((qh0 >> 0) & 3) << 4)) - 32
    q1 = ((ql1 & 15) | (((qh0 >> 2) & 3) << 4)) - 32
    q2 = (((ql0 >> 4) & 15) | (((qh0 >> 4) & 3) << 4)) - 32
    q3 = (((ql1 >> 4) & 15) | (((qh0 >> 6) & 3) << 4)) - 32
    d_off = sb * 256 + h * 128 + lane
    sts += [
      out[0, t, d_off + 0].store(q0.float() * sc0),
      out[0, t, d_off + 32].store(q1.float() * sc1),
      out[0, t, d_off + 64].store(q2.float() * sc2),
      out[0, t, d_off + 96].store(q3.float() * sc3),
    ]
  return UOp.group(*sts).end(lane, gid).sink(arg=KernelInfo(name="cuda_embed_q6k", opts_to_apply=()))

def _dp4a_dot_group(raw:UOp, row_byte_base:UOp, grp:UOp, sub:UOp, lane:UOp, qt:int, g_use:UOp,
                    xq:list[UOp], xd:UOp, xst:UOp, dep:tuple[UOp, ...]) -> UOp:
  # Exact Q8_0 / Q6_K / IQ1_S / IQ2_XXS 32-element group dot product using CUDA __dp4a!
  # raw is uint8 flat array; row_byte_base is byte offset of this output row (including expert/group offset).
  z32i = UOp.const(0, dtypes.int32)
  raw_d = raw.after(*dep)
  sb = grp // 8
  b_sb = row_byte_base + sb.cast(dtypes.int64) * QUANT_SIZES[qt]

  if qt == Q8_0:
    # 34 bytes per 32-element group (2B fp16 d + 32B int8 qs)
    b_g = row_byte_base + grp.cast(dtypes.int64) * 34
    sc = _half_u16(_ld_u16(raw_d, b_g))
    s0 = s1 = z32i
    for j in range(4):
      s0 = _dp4a(_ld_u32_ua(raw_d, b_g + 2 + j * 4), xq[j], s0)
      s1 = _dp4a(_ld_u32_ua(raw_d, b_g + 18 + j * 4), xq[j + 4], s1)
    return (s0 + s1).float() * xd * sc

  if qt == IQ1_S:
    # 50 bytes per 256-element superblock: [0..1]=d(f16), [2..33]=qs(32B), [34..49]=qh(8x u16)
    qs_w = _ld_u32_ua(raw_d, b_sb + 2 + sub.cast(dtypes.int64) * 4)
    qh_u = _ld_u16(raw_d, b_sb + 34 + sub.cast(dtypes.int64) * 2)
    sc = (((qh_u >> 12) & 7) * 2 + 1).float() * _half_u16(_ld_u16(raw_d, b_sb))
    delta = (qh_u >> 15).eq(0).where(UOp.const(0.125, dtypes.float32), UOp.const(-0.125, dtypes.float32))
    s0 = s1 = z32i
    for p in range(4):
      g_idx = (((qs_w >> (p * 8)) & 255) | (((qh_u >> (3 * p)) & 7) << 8)) * 2
      s0 = _dp4a(g_use[g_idx].load(), xq[p * 2], s0)
      s1 = _dp4a(g_use[g_idx + 1].load(), xq[p * 2 + 1], s1)
    return ((s0 + s1).float() * xd + delta * xst) * sc

  if qt == IQ2_XXS:
    # 66 bytes per 256-element superblock: [0..1]=d(f16), [2..65]=8x (qs_u32, sg_u32)
    qs_w = _ld_u32_ua(raw_d, b_sb + 2 + sub.cast(dtypes.int64) * 8)
    sg_w = _ld_u32_ua(raw_d, b_sb + 6 + sub.cast(dtypes.int64) * 8)
    sc = _half_u16(_ld_u16(raw_d, b_sb)) * ((sg_w >> 28).float() + 0.5) * 0.25
    s0 = s1 = z32i
    for p in range(4):
      s8 = _iq_even_signs((sg_w >> (7 * p)) & 127)
      g_idx = ((qs_w >> (p * 8)) & 255) * 2
      s0 = _dp4a(_iq_signed_word(g_use[g_idx].load(), s8), xq[p * 2], s0)
      s1 = _dp4a(_iq_signed_word(g_use[g_idx + 1].load(), s8 >> 4), xq[p * 2 + 1], s1)
    return (s0 + s1).float() * xd * sc

  if qt == Q5_K:
    d_sc = _half_u16(_ld_u16(raw_d, b_sb))
    d_mn = _half_u16(_ld_u16(raw_d, b_sb + 2))
    s0_u = _ld_u32_ua(raw_d, b_sb + 4)
    s1_u = _ld_u32_ua(raw_d, b_sb + 8)
    s2_u = _ld_u32_ua(raw_d, b_sb + 12)
    is_hi = (sub >= 4)
    j_s = (sub & 3).cast(dtypes.uint32) * 8
    b0 = (s0_u >> j_s) & 255
    b1 = (s1_u >> j_s) & 255
    b2 = (s2_u >> j_s) & 255
    sc = is_hi.where((b2 & 15) | ((b0 >> 6) << 4), b0 & 63).float() * d_sc
    mn = is_hi.where((b2 >> 4) | ((b1 >> 6) << 4), b1 & 63).float() * d_mn
    pair = (sub // 2).cast(dtypes.int64)
    nib_sh = ((sub & 1) * 4).cast(dtypes.uint32)
    sub_u = sub.cast(dtypes.uint32)
    c0f = UOp.const(0x0F0F0F0F, dtypes.uint32)
    c01 = UOp.const(0x01010101, dtypes.uint32)
    s0 = s1 = z32i
    for j in range(4):
      qs0 = _ld_u32_ua(raw_d, b_sb + 48 + pair * 32 + j * 4)
      qh0 = _ld_u32_ua(raw_d, b_sb + 16 + j * 4)
      w0 = ((qs0 >> nib_sh) & c0f) | (((qh0 >> sub_u) & c01) << 4)
      s0 = _dp4a(w0, xq[j], s0)
      qs1 = _ld_u32_ua(raw_d, b_sb + 48 + pair * 32 + 16 + j * 4)
      qh1 = _ld_u32_ua(raw_d, b_sb + 32 + j * 4)
      w1 = ((qs1 >> nib_sh) & c0f) | (((qh1 >> sub_u) & c01) << 4)
      s1 = _dp4a(w1, xq[j + 4], s1)
    return (s0 + s1).float() * xd * sc - xst * mn

  assert qt == Q6_K
  # 210 bytes per 256-element superblock:
  # [0..127]=ql (2 halves x 64B), [128..191]=qh (2 halves x 32B), [192..207]=scales (16x i8), [208..209]=d (f16)
  half128 = sub // 4
  q32 = sub % 4
  ql_off = half128.cast(dtypes.int64) * 64 + (q32 % 2).cast(dtypes.int64) * 32
  qh_off = 128 + half128.cast(dtypes.int64) * 32
  ql_sh = ((q32 // 2) * 4).cast(dtypes.uint32)
  qh_sh = (q32 * 2).cast(dtypes.uint32)
  sc_w = _ld_u16(raw_d, b_sb + 192 + sub.cast(dtypes.int64) * 2)
  d_sc = _half_u16(_ld_u16(raw_d, b_sb + 208))
  sc0 = (sc_w & 255).cast(dtypes.uint8).bitcast(dtypes.int8).float() * d_sc
  sc1 = ((sc_w >> 8) & 255).cast(dtypes.uint8).bitcast(dtypes.int8).float() * d_sc
  c60, c80 = UOp.const(0x60606060, dtypes.uint32), UOp.const(0x80808080, dtypes.uint32)
  s0 = s1 = z32i
  for j in range(4):
    ql0 = _ld_u32_ua(raw_d, b_sb + ql_off + j * 4)
    ql1 = _ld_u32_ua(raw_d, b_sb + ql_off + 16 + j * 4)
    qh0 = _ld_u32_ua(raw_d, b_sb + qh_off + j * 4)
    qh1 = _ld_u32_ua(raw_d, b_sb + qh_off + 16 + j * 4)
    w0 = ((((ql0 >> ql_sh) & 0x0f0f0f0f) | (((qh0 >> qh_sh) & 0x03030303) << 4)) + c60) ^ c80
    w1 = ((((ql1 >> ql_sh) & 0x0f0f0f0f) | (((qh1 >> qh_sh) & 0x03030303) << 4)) + c60) ^ c80
    s0 = _dp4a(w0, xq[j], s0)
    s1 = _dp4a(w1, xq[j + 4], s1)
  return (s0.float() * sc0 + s1.float() * sc1) * xd

def _cuda_grid_smem(grid:UOp, qt:int, tid:UOp, threads:int) -> UOp:
  g_len = _GRID_LEN[qt]
  g_sm = UOp.alloc((g_len,), dtypes.uint32, addrspace=AddrSpace.LOCAL)
  n_it = (g_len + threads - 1) // threads
  gi = UOp.range(n_it, 4)
  idx = tid + gi * threads
  ok = idx < g_len
  return g_sm.after(g_sm[ok.where(idx, Invalid)].store(grid[idx.minimum(g_len - 1)].load()).end(gi).barrier())

def _sub_reduce_w32(v:UOp, lk:int) -> UOp:
  for m in (16, 8, 4, 2, 1):
    if m < lk: v = v + _shfl_xor(v, m)
  return v

@functools.cache
def cuda_dp4a_gemv_dec(out_f:int, in_f:int, qt:int, raw_bytes:int, *, groups:int=1, k_slots:int=1,
                      use_sel:int=0, ndev:int=1, local_experts:int=1, x_share:int=1,
                      dual_swiglu:int=0, limit:float=0.0, emit_q8:int=0) -> UOp:
  # Blackwell sm_103a warp32 __dp4a decode GEMV (Q8_0, Q6_K, IQ1_S, IQ2_XXS) with early-exit !in_sh & fused Q8_1 emit!
  assert qt in CUDA_DP4A_QUANTS and in_f % 32 == 0 and out_f % groups == 0 and (qt == Q8_0 or in_f % 256 == 0)
  out_g, gc = out_f // groups, in_f // 32
  assert not emit_q8 or (out_g % 32 == 0 and dual_swiglu)
  n_batch = groups if groups > 1 else k_slots
  x_rows = groups if groups > 1 else (k_slots // x_share)
  use_sm_grid = qt in (IQ1_S, IQ2_XXS)

  if emit_q8:
    # Exact wg_rows = 32 -> 1 Q8_1 group per block (8 warps x 4 rows/warp or 4 warps x 8 rows/warp)
    if gc % 16 == 0: lk, rpw, w_rows, waves_k = 16, 2, 8, 1
    elif gc % 8 == 0: lk, rpw, w_rows, waves_k = 8, 1, 8, 1
    else: lk, rpw, w_rows, waves_k = 32, 4, 8, 1
    opw = 32 // lk
    assert w_rows * opw * rpw == 32
  else:
    # B300 has 148 SMs: target >= 1000 blocks x 4-8 warps
    lk = 32 if (gc >= 64 and gc % 32 == 0) else (16 if gc % 16 == 0 else (8 if gc % 8 == 0 else 32))
    opw = 32 // lk
    rpw = 2 if (not dual_swiglu and out_g % (opw * 2) == 0 and (n_batch * out_g // (opw * 2)) >= 1024) else 1
    w_rows = 8 if out_g % (opw * rpw * 8) == 0 else (4 if out_g % (opw * rpw * 4) == 0 else (2 if out_g % (opw * rpw * 2) == 0 else 1))
    waves_k = 1

  wg_rows = w_rows * opw * rpw
  row_blks = out_g // wg_rows
  steps = (gc + waves_k * lk - 1) // (waves_k * lk)
  threads = w_rows * waves_k * 32

  s_i = itertools.count()
  out = out_xq = out_xds = None
  if emit_q8:
    q8_r, q8_g = (k_slots, row_blks) if use_sel else (1, groups * row_blks)
    out_xq = _p(next(s_i), (q8_r, q8_g, 8), dtypes.uint32)
    out_xds = _p(next(s_i), (q8_r, q8_g, 2), dtypes.float32)
  else:
    out_shape = (1, 1, groups, out_g) if groups > 1 else ((1, 1, k_slots, out_g) if use_sel else (1, 1, out_g))
    out = _p(next(s_i), out_shape, dtypes.float32)
  raw0 = _p(next(s_i), (raw_bytes,), dtypes.uint8)
  raw1 = _p(next(s_i), (raw_bytes,), dtypes.uint8) if dual_swiglu else None
  xq_p = _p(next(s_i), (x_rows, gc, 8), dtypes.uint32)
  xds_p = _p(next(s_i), (x_rows, gc, 2), dtypes.float32)
  sel = _p(next(s_i), (k_slots,), dtypes.int32) if use_sel else None
  grid = _p(next(s_i), (_GRID_LEN.get(qt, 1),), dtypes.uint32)

  gid = UOp.range(n_batch * row_blks, 0, AxisType.GLOBAL)
  w_row = UOp.range(w_rows, 1, AxisType.LOCAL)
  wave_k = UOp.range(waves_k, 2, AxisType.LOCAL)
  lane = UOp.range(32, -1, AxisType.WARP)
  tid = (w_row * waves_k + wave_k) * 32 + lane
  b_i, rblk = gid // row_blks, gid % row_blks
  sub_l, which = lane % lk, lane // lk
  row_base = ((rblk * w_rows + w_row) * opw + which) * rpw
  x_tok = b_i if groups > 1 else (b_i // x_share)

  if use_sel:
    assert sel is not None
    e_raw = sel[b_i].load().cast(dtypes.weakint)
    e_loc = (e_raw - UOp.range(ndev, 10, AxisType.DEVICE) * local_experts) if ndev > 1 else e_raw
    in_sh = (e_loc >= 0) & (e_loc < local_experts)
    e_safe = e_loc.maximum(0).minimum(local_experts - 1)
  else:
    in_sh = UOp.const(True, dtypes.bool)
    e_safe = UOp.const(0, dtypes.weakint)

  g_use = _cuda_grid_smem(grid, qt, tid, threads) if use_sm_grid else grid
  z = UOp.const(0.0, dtypes.float32)
  n_sides = 2 if dual_swiglu else 1
  acc = UOp.alloc((rpw, n_sides), dtypes.float32, addrspace=AddrSpace.REG)
  acc_init = UOp.group(*[acc[r, sd].store(z) for r in range(rpw) for sd in range(n_sides)])
  acc = acc.after(acc_init, g_use) if use_sm_grid else acc.after(acc_init)

  row_bytes = (in_f // 256) * QUANT_SIZES[qt] if qt != Q8_0 else (in_f // 32) * 34
  exp_bytes = out_g * row_bytes
  grp_off_bytes = (b_i.cast(dtypes.int64) * exp_bytes) if groups > 1 else (e_safe.cast(dtypes.int64) * exp_bytes if use_sel else UOp.const(0, dtypes.int64))

  # EARLY EXIT for non-local EP experts!
  s = UOp.range(in_sh.where(UOp.const(steps, dtypes.weakint), UOp.const(0, dtypes.weakint)), 5)
  grp_raw = sub_l + (wave_k + s * waves_k) * lk
  valid_g, grp = grp_raw < gc, grp_raw.minimum(gc - 1)
  xq_l = [xq_p.after(s)[x_tok, grp, j].load() for j in range(8)]
  xd = xds_p.after(s)[x_tok, grp, 0].load()
  xst = xds_p.after(s)[x_tok, grp, 1].load()

  upds = []
  for r_i in range(rpw):
    r_bytes = grp_off_bytes + (row_base + r_i).cast(dtypes.int64) * row_bytes
    dv0 = _dp4a_dot_group(raw0, r_bytes, grp, grp % 8, lane, qt, g_use, xq_l, xd, xst, (s,))
    upds.append(acc[r_i, 0].store(acc.after(s)[r_i, 0].load() + valid_g.where(dv0, z)))
    if dual_swiglu:
      assert raw1 is not None
      dv1 = _dp4a_dot_group(raw1, r_bytes, grp, grp % 8, lane, qt, g_use, xq_l, xd, xst, (s,))
      upds.append(acc[r_i, 1].store(acc.after(s)[r_i, 1].load() + valid_g.where(dv1, z)))
  acc_f = acc.after(UOp.group(*upds).end(s))

  sums = [[_sub_reduce_w32(acc_f[r, sd].load(), lk) for sd in range(n_sides)] for r in range(rpw)]
  ok_wr = sub_l.eq(0)
  vals_r = [in_sh.where(_swiglu_f(sums[r][0], sums[r][1], limit) if dual_swiglu else sums[r][0], z) for r in range(rpw)]

  if emit_q8:
    assert out_xq is not None and out_xds is not None
    o_sm = UOp.alloc((32,), dtypes.float32, addrspace=AddrSpace.LOCAL)
    loc_base = (w_row * opw + which) * rpw
    ol_r = o_sm.after(UOp.group(*(o_sm[ok_wr.where(loc_base + r, Invalid)].store(vals_r[r]) for r in range(rpw))).barrier())
    s_l = lane.minimum(7)
    vs = [ol_r[s_l * 4 + j].load() for j in range(4)]
    w0_ok = w_row.eq(0) & wave_k.eq(0)
    or_i, og_i = (b_i, rblk) if use_sel else (UOp.const(0, dtypes.weakint), gid)
    st_final = UOp.group(*_emit_q8_1_stores(vs, out_xq, out_xds, or_i, og_i, s_l, w0_ok & (lane < 8)))
    return st_final.end(lane, wave_k, w_row, gid).sink(arg=KernelInfo(name="cuda_dual_dp4a_q8_dec", optimized=True, estimates=Estimates(ops=4 * n_batch * out_g * in_f, mem=raw_bytes)))

  assert out is not None
  sts = []
  for r in range(rpw):
    row_o = ok_wr.where(row_base + r, Invalid)
    if groups > 1 or use_sel: sts.append(out[0, 0, b_i, row_o].store(vals_r[r]))
    else: sts.append(out[0, 0, row_o].store(vals_r[r]))
  return UOp.group(*sts).end(lane, wave_k, w_row, gid).sink(
    arg=KernelInfo(name="cuda_dual_dp4a_dec" if dual_swiglu else "cuda_dp4a_dec", optimized=True, estimates=Estimates(ops=2 * n_batch * out_g * in_f, mem=raw_bytes)))


def _mma_i8_acc(a0:UOp, a1:UOp, a2:UOp, a3:UOp, b0:UOp, b1:UOp, c_buf:UOp, tok:UOp, *deps:UOp) -> UOp:
  call = UOp.native(
    '([&](){{ int* _c = (int*)({6}); int d0, d1, d2, d3; '
    'asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {{%0,%1,%2,%3}}, {{%4,%5,%6,%7}}, {{%8,%9}}, {{%10,%11,%12,%13}};" '
    ': "=r"(d0),"=r"(d1),"=r"(d2),"=r"(d3) '
    ': "r"({0}),"r"({1}),"r"({2}),"r"({3}),"r"({4}),"r"({5}),"r"(_c[0]),"r"(_c[1]),"r"(_c[2]),"r"(_c[3])); '
    '_c[0]=d0; _c[1]=d1; _c[2]=d2; _c[3]=d3; return 0; }}())',
    shape=(), dtype=dtypes.int32, fmt=True).call(a0, a1, a2, a3, b0, b1, c_buf.after(*deps), inline=False)
  return tok.after(*deps)[0].store(call)

def _mma_i8_zero(a0:UOp, a1:UOp, a2:UOp, a3:UOp, b0:UOp, b1:UOp, c_buf:UOp, tok:UOp, *deps:UOp) -> UOp:
  call = UOp.native(
    '([&](){{ int* _c = (int*)({6}); int d0, d1, d2, d3; '
    'asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {{%0,%1,%2,%3}}, {{%4,%5,%6,%7}}, {{%8,%9}}, {{0,0,0,0}};" '
    ': "=r"(d0),"=r"(d1),"=r"(d2),"=r"(d3) '
    ': "r"({0}),"r"({1}),"r"({2}),"r"({3}),"r"({4}),"r"({5})); '
    '_c[0]=d0; _c[1]=d1; _c[2]=d2; _c[3]=d3; return 0; }}())',
    shape=(), dtype=dtypes.int32, fmt=True).call(a0, a1, a2, a3, b0, b1, c_buf.after(*deps), inline=False)
  return tok.after(*deps)[0].store(call)

def _read_c4(c_buf:UOp, j:int, *deps:UOp) -> UOp:
  return UOp.native(f"((int*)({{0}}))[{j}]", shape=(), dtype=dtypes.int32, fmt=True).call(c_buf.after(*deps), inline=False)

@functools.cache
def cuda_q8_0_i8_mma(out_f:int, in_f:int, raw_bytes:int, M:int, tm:int=4, tn:int=2) -> UOp:
  # Blackwell sm_103a INT8 MMA (m16n8k32) Q8_0 prefill GEMM: 4 warps/block -> BM = tm*16 (64), BN = 4*tn*8 (64)!
  # Each warp owns tn*8 = 16 output cols (2 N-tiles of 8) x tm*16 = 64 rows (4 M-tiles of 16) -> 8 MMA tiles/warp!
  # K step = 32 (exact 1 Q8_0 / Q8_1 group!) -> zero sub-group splitting!
  assert in_f % 32 == 0 and out_f % 32 == 0 and M % (tm * 16) == 0
  gc = in_f // 32
  bm, bn = tm * 16, 4 * tn * 8
  m_blks, n_blks = M // bm, (out_f + bn - 1) // bn
  row_bytes = gc * 34

  out = _p(0, (1, M, out_f), dtypes.float32)
  raw = _p(1, (raw_bytes,), dtypes.uint8)
  xq = _p(2, (M, gc, 8), dtypes.uint32)
  xds = _p(3, (M, gc, 2), dtypes.float32)

  gid = UOp.range(m_blks * n_blks, 0, AxisType.GLOBAL)
  wid = UOp.range(4, 1, AxisType.LOCAL)
  lane = UOp.range(32, -1, AxisType.WARP)
  mb, nb = gid // n_blks, gid % n_blks
  m0, n0_blk = mb * bm, nb * bn
  gid8, t4 = lane // 4, lane % 4  # gid8 in 0..7, t4 in 0..3

  # Shared memory for A tile: smA[bm, 8] uint32 (32 int8 per row) + smXd[bm] float32 (scale per row)
  smA = UOp.alloc((bm, 8), dtypes.uint32, addrspace=AddrSpace.LOCAL)
  smXd = UOp.alloc((bm,), dtypes.float32, addrspace=AddrSpace.LOCAL)
  tid = wid * 32 + lane  # 0..127

  acc = UOp.alloc((tm, tn, 4), dtypes.float32, addrspace=AddrSpace.REG)
  c_tmp = [[UOp.alloc((4,), dtypes.int32, addrspace=AddrSpace.REG) for _ in range(tn)] for _ in range(tm)]
  tok = UOp.alloc((1,), dtypes.int32, addrspace=AddrSpace.REG)
  zf, zi = UOp.const(0.0, dtypes.float32), UOp.const(0, dtypes.int32)
  init_u = [acc[ti, ni, j].store(zf) for ti in range(tm) for ni in range(tn) for j in range(4)] + [tok[0].store(zi)]
  acc = acc.after(UOp.group(*init_u))

  g = UOp.range(gc, 5)
  # Cooperative load of X[m0..m0+bm-1, g, 0..7]: 64 rows x 8 uint32 = 512 uint32 / 128 threads = 4 uint32/thread!
  r_ld = tid // 2   # 0..63
  c_ld = (tid % 2) * 4
  ok_rld = r_ld < bm
  r_ld_s = r_ld.minimum(bm - 1)
  ld_u = [smA.after(g)[ok_rld.where(r_ld_s, Invalid), c_ld + j].store(xq[m0 + r_ld_s, g, c_ld + j].load()) for j in range(4)]
  ld_u.append(smXd.after(g)[(tid).minimum(bm - 1).valid(tid < bm)].store(xds[m0 + tid.minimum(bm - 1), g, 0].load()))
  sm_r = UOp.group(*ld_u).barrier()
  sA, sXd = smA.after(sm_r), smXd.after(sm_r)

  # Load A fragments & scales for tm M-tiles
  a_frags = []
  xd_lo, xd_hi = [], []
  for ti in range(tm):
    rm = ti * 16 + gid8
    a_frags.append((sA[rm, t4].load(), sA[rm + 8, t4].load(), sA[rm, t4 + 4].load(), sA[rm + 8, t4 + 4].load()))
    xd_lo.append(sXd[rm].load())
    xd_hi.append(sXd[rm + 8].load())

  wt = sm_r
  upds = []
  for ni in range(tn):
    col_b = n0_blk + (wid * tn + ni) * 8 + gid8
    col_ok = col_b < out_f
    col_s = col_b.minimum(out_f - 1)
    b_g = col_s.cast(dtypes.int64) * row_bytes + g.cast(dtypes.int64) * 34
    b0 = col_ok.where(_ld_u32_ua(raw.after(g), b_g + 2 + t4.cast(dtypes.int64) * 4), UOp.const(0, dtypes.uint32))
    b1 = col_ok.where(_ld_u32_ua(raw.after(g), b_g + 18 + t4.cast(dtypes.int64) * 4), UOp.const(0, dtypes.uint32))
    sc_n = col_ok.where(_half_u16(_ld_u16(raw.after(g), b_g)), zf)
    # Broadcast sc_n across the 4 lanes of the same gid8 (Wait: in m16n8k32, output C cols are t4*2 and t4*2+1, which belong to gid8 = t4*2 and t4*2+1!)
    sc_c0 = _shfl_idx(sc_n, (t4 * 2) * 4)
    sc_c1 = _shfl_idx(sc_n, (t4 * 2 + 1) * 4)
    for ti in range(tm):
      a0, a1, a2, a3 = a_frags[ti]
      wt = _mma_i8_zero(a0, a1, a2, a3, b0, b1, c_tmp[ti][ni], tok, wt)
      d0 = _read_c4(c_tmp[ti][ni], 0, wt).float() * sc_c0 * xd_lo[ti]
      d1 = _read_c4(c_tmp[ti][ni], 1, wt).float() * sc_c1 * xd_lo[ti]
      d2 = _read_c4(c_tmp[ti][ni], 2, wt).float() * sc_c0 * xd_hi[ti]
      d3 = _read_c4(c_tmp[ti][ni], 3, wt).float() * sc_c1 * xd_hi[ti]
      for j, dv in enumerate((d0, d1, d2, d3)):
        upds.append(acc[ti, ni, j].store(acc.after(g)[ti, ni, j].load() + dv))
  done_g = UOp.group(*upds).barrier().end(g)
  af = acc.after(done_g)

  sts = []
  for ti in range(tm):
    rm = m0 + ti * 16 + gid8
    for ni in range(tn):
      cn = n0_blk + (wid * tn + ni) * 8 + t4 * 2
      ok0, ok1 = cn < out_f, (cn + 1) < out_f
      sts += [
        out[0, rm, ok0.where(cn, Invalid)].store(af[ti, ni, 0].load()),
        out[0, rm, ok1.where(cn + 1, Invalid)].store(af[ti, ni, 1].load()),
        out[0, rm + 8, ok0.where(cn, Invalid)].store(af[ti, ni, 2].load()),
        out[0, rm + 8, ok1.where(cn + 1, Invalid)].store(af[ti, ni, 3].load()),
      ]
  return UOp.group(*sts).end(lane, wid, gid).sink(arg=KernelInfo(name="cuda_q8_0_i8_mma", opts_to_apply=()))

@functools.cache
def cuda_q6k_i8_mma(out_f:int, in_f:int, raw_bytes:int, M:int, groups:int=1, tm:int=4, tn:int=2) -> UOp:
  # Blackwell sm_103a INT8 MMA (m16n8k32) Q6_K prefill GEMM (single or grouped)!
  # Note: Q6_K has 16-element sub-scales (sc0 for k=0..15, sc1 for k=16..31) inside each 32-element group -> 2 MMAs (lo half & hi half, matching CDNA3!)
  assert in_f % 256 == 0 and out_f % groups == 0 and M % (tm * 16) == 0
  out_g, gc, n_sb = out_f // groups, in_f // 32, in_f // 256
  bm, bn = tm * 16, 4 * tn * 8
  m_blks, n_blks = M // bm, (out_g + bn - 1) // bn
  row_bytes = n_sb * 210

  out = _p(0, (1, M, out_f), dtypes.float32)
  raw = _p(1, (raw_bytes,), dtypes.uint8)
  xq = _p(2, (M * groups, gc, 8), dtypes.uint32)
  xds = _p(3, (M * groups, gc, 2), dtypes.float32)

  gid = UOp.range(groups * m_blks * n_blks, 0, AxisType.GLOBAL)
  wid = UOp.range(4, 1, AxisType.LOCAL)
  lane = UOp.range(32, -1, AxisType.WARP)
  g_id = gid // (m_blks * n_blks)
  rem = gid % (m_blks * n_blks)
  mb, nb = rem // n_blks, rem % n_blks
  m0, n0_blk = mb * bm, nb * bn
  gid8, t4 = lane // 4, lane % 4
  tid = wid * 32 + lane

  smA = UOp.alloc((bm, 8), dtypes.uint32, addrspace=AddrSpace.LOCAL)
  smXd = UOp.alloc((bm,), dtypes.float32, addrspace=AddrSpace.LOCAL)

  acc = UOp.alloc((tm, tn, 4), dtypes.float32, addrspace=AddrSpace.REG)
  c0_t = [[UOp.alloc((4,), dtypes.int32, addrspace=AddrSpace.REG) for _ in range(tn)] for _ in range(tm)]
  c1_t = [[UOp.alloc((4,), dtypes.int32, addrspace=AddrSpace.REG) for _ in range(tn)] for _ in range(tm)]
  tok = UOp.alloc((1,), dtypes.int32, addrspace=AddrSpace.REG)
  zf, zi, zu = UOp.const(0.0, dtypes.float32), UOp.const(0, dtypes.int32), UOp.const(0, dtypes.uint32)
  c60, c80 = UOp.const(0x60606060, dtypes.uint32), UOp.const(0x80808080, dtypes.uint32)
  init_u = [acc[ti, ni, j].store(zf) for ti in range(tm) for ni in range(tn) for j in range(4)] + [tok[0].store(zi)]
  acc = acc.after(UOp.group(*init_u))

  sb = UOp.range(n_sb, 5)
  sub = UOp.range(8, 6)
  g_cur = sb * 8 + sub

  # Cooperative load X for this 32-element group
  r_ld = tid // 2
  c_ld = (tid % 2) * 4
  ok_rld = r_ld < bm
  r_ld_s = r_ld.minimum(bm - 1)
  x_row = (m0 + r_ld_s) * groups + g_id if groups > 1 else (m0 + r_ld_s)
  x_row_s = (m0 + tid.minimum(bm - 1)) * groups + g_id if groups > 1 else (m0 + tid.minimum(bm - 1))
  ld_u = [smA.after(sb, sub)[ok_rld.where(r_ld_s, Invalid), c_ld + j].store(xq[x_row, g_cur, c_ld + j].load()) for j in range(4)]
  ld_u.append(smXd.after(sb, sub)[tid.minimum(bm - 1).valid(tid < bm)].store(xds[x_row_s, g_cur, 0].load()))
  sm_r = UOp.group(*ld_u).barrier()
  sA, sXd = smA.after(sm_r), smXd.after(sm_r)

  a_frags, xd_lo, xd_hi = [], [], []
  for ti in range(tm):
    rm = ti * 16 + gid8
    a_frags.append((sA[rm, t4].load(), sA[rm + 8, t4].load(), sA[rm, t4 + 4].load(), sA[rm + 8, t4 + 4].load()))
    xd_lo.append(sXd[rm].load())
    xd_hi.append(sXd[rm + 8].load())

  half128, q32 = sub // 4, sub % 4
  ql_off = half128.cast(dtypes.int64) * 64 + (q32 % 2).cast(dtypes.int64) * 32 + t4.cast(dtypes.int64) * 4
  qh_off = 128 + half128.cast(dtypes.int64) * 32 + t4.cast(dtypes.int64) * 4
  ql_sh = ((q32 // 2) * 4).cast(dtypes.uint32)
  qh_sh = (q32 * 2).cast(dtypes.uint32)

  wt = sm_r
  upds = []
  for ni in range(tn):
    col_loc = n0_blk + (wid * tn + ni) * 8 + gid8
    col_ok = col_loc < out_g
    col_g = g_id * out_g + col_loc.minimum(out_g - 1)
    b_sb = col_g.cast(dtypes.int64) * row_bytes + sb.cast(dtypes.int64) * 210
    raw_d = raw.after(sb, sub)
    ql0 = _ld_u32_ua(raw_d, b_sb + ql_off)
    ql1 = _ld_u32_ua(raw_d, b_sb + ql_off + 16)
    qh0 = _ld_u32_ua(raw_d, b_sb + qh_off)
    qh1 = _ld_u32_ua(raw_d, b_sb + qh_off + 16)
    w0 = col_ok.where(((((ql0 >> ql_sh) & 0x0f0f0f0f) | (((qh0 >> qh_sh) & 0x03030303) << 4)) + c60) ^ c80, zu)
    w1 = col_ok.where(((((ql1 >> ql_sh) & 0x0f0f0f0f) | (((qh1 >> qh_sh) & 0x03030303) << 4)) + c60) ^ c80, zu)
    d_f = _half_u16(_ld_u16(raw_d, b_sb + 208))
    sc_w = _ld_u16(raw_d, b_sb + 192 + sub.cast(dtypes.int64) * 2)
    sc0_n = col_ok.where((sc_w & 255).cast(dtypes.uint8).bitcast(dtypes.int8).float() * d_f, zf)
    sc1_n = col_ok.where(((sc_w >> 8) & 255).cast(dtypes.uint8).bitcast(dtypes.int8).float() * d_f, zf)
    sc0_c0, sc0_c1 = _shfl_idx(sc0_n, (t4 * 2) * 4), _shfl_idx(sc0_n, (t4 * 2 + 1) * 4)
    sc1_c0, sc1_c1 = _shfl_idx(sc1_n, (t4 * 2) * 4), _shfl_idx(sc1_n, (t4 * 2 + 1) * 4)
    for ti in range(tm):
      a0, a1, a2, a3 = a_frags[ti]
      # Lo half (k=0..15): pass (w0, 0); Hi half (k=16..31): pass (0, w1)
      wt = _mma_i8_zero(a0, a1, zu, zu, w0, zu, c0_t[ti][ni], tok, wt)
      wt = _mma_i8_zero(zu, zu, a2, a3, zu, w1, c1_t[ti][ni], tok, wt)
      d0 = (_read_c4(c0_t[ti][ni], 0, wt).float() * sc0_c0 + _read_c4(c1_t[ti][ni], 0, wt).float() * sc1_c0) * xd_lo[ti]
      d1 = (_read_c4(c0_t[ti][ni], 1, wt).float() * sc0_c1 + _read_c4(c1_t[ti][ni], 1, wt).float() * sc1_c1) * xd_lo[ti]
      d2 = (_read_c4(c0_t[ti][ni], 2, wt).float() * sc0_c0 + _read_c4(c1_t[ti][ni], 2, wt).float() * sc1_c0) * xd_hi[ti]
      d3 = (_read_c4(c0_t[ti][ni], 3, wt).float() * sc0_c1 + _read_c4(c1_t[ti][ni], 3, wt).float() * sc1_c1) * xd_hi[ti]
      for j, dv in enumerate((d0, d1, d2, d3)):
        upds.append(acc[ti, ni, j].store(acc.after(sb, sub)[ti, ni, j].load() + dv))
  done_k = UOp.group(*upds).barrier().end(sub).end(sb)
  af = acc.after(done_k)

  sts = []
  for ti in range(tm):
    rm = m0 + ti * 16 + gid8
    for ni in range(tn):
      cn_loc = n0_blk + (wid * tn + ni) * 8 + t4 * 2
      cn = g_id * out_g + cn_loc
      ok0, ok1 = cn_loc < out_g, (cn_loc + 1) < out_g
      sts += [
        out[0, rm, ok0.where(cn, Invalid)].store(af[ti, ni, 0].load()),
        out[0, rm, ok1.where(cn + 1, Invalid)].store(af[ti, ni, 1].load()),
        out[0, rm + 8, ok0.where(cn, Invalid)].store(af[ti, ni, 2].load()),
        out[0, rm + 8, ok1.where(cn + 1, Invalid)].store(af[ti, ni, 3].load()),
      ]
  return UOp.group(*sts).end(lane, wid, gid).sink(arg=KernelInfo(name="cuda_q6k_i8_mma", opts_to_apply=()))

@functools.cache
def cuda_moe_iq1s_i8_mma(out_f:int, in_f:int, raw_bytes:int, n_e:int, max_toks:int, max_tiles:int,
                         *, dual_swiglu:int=0, limit:float=0.0, tm:int=4, tn:int=2, ndev:int=1, local_experts:int=0) -> UOp:
  if local_experts <= 0: local_experts = n_e // ndev
  # Blackwell sm_103a INT8 MMA (m16n8k32) sorted-tile MoE IQ1_S GEMM (fused gate+up SwiGLU or down)!
  assert in_f % 256 == 0 and out_f % 32 == 0
  gc, n_sb = in_f // 32, in_f // 256
  bm, bn = tm * 16, 4 * tn * 8
  n_blks = (out_f + bn - 1) // bn
  row_bytes = n_sb * 50
  exp_bytes = out_f * row_bytes

  s_i = itertools.count()
  out = _p(next(s_i), (max_toks, out_f), dtypes.float32)
  raw0 = _p(next(s_i), (raw_bytes,), dtypes.uint8)
  raw1 = _p(next(s_i), (raw_bytes,), dtypes.uint8) if dual_swiglu else None
  xq = _p(next(s_i), (max_toks, gc, 8), dtypes.uint32)
  xds = _p(next(s_i), (max_toks, gc, 2), dtypes.float32)
  t_e = _p(next(s_i), (max_tiles,), dtypes.int32)
  t_o = _p(next(s_i), (max_tiles,), dtypes.int32)
  t_c = _p(next(s_i), (max_tiles,), dtypes.int32)
  order = _p(next(s_i), (max_toks,), dtypes.int32)
  grid = _p(next(s_i), (4096,), dtypes.uint32)
  n_tiles_p = _p(next(s_i), (1,), dtypes.int32)

  gid = UOp.range(max_tiles * n_blks, 0, AxisType.GLOBAL)
  wid = UOp.range(4, 1, AxisType.LOCAL)
  lane = UOp.range(32, -1, AxisType.WARP)
  tile_id, nb = gid // n_blks, gid % n_blks
  n0_blk = nb * bn
  gid8, t4 = lane // 4, lane % 4
  tid = wid * 32 + lane

  live_t = tile_id < n_tiles_p[0].load()
  ts = tile_id.minimum(max_tiles - 1)
  e_raw = live_t.where(t_e[ts].load(), UOp.const(-1, dtypes.int32)).cast(dtypes.weakint)
  e_loc = (e_raw - UOp.range(ndev, 10, AxisType.DEVICE) * local_experts) if ndev > 1 else e_raw
  in_sh = live_t & (e_loc >= 0) & (e_loc < local_experts)
  e_safe = e_loc.maximum(0).minimum(local_experts - 1)
  off0 = t_o[ts].load().cast(dtypes.weakint)
  cnt = t_c[ts].load().cast(dtypes.weakint)

  # Load token indices into shared mem (bm entries)
  smIdx = UOp.alloc((bm,), dtypes.int32, addrspace=AddrSpace.LOCAL)
  smOk = UOp.alloc((bm,), dtypes.int32, addrspace=AddrSpace.LOCAL)
  idx_ok = tid < bm
  t_ok = tid < cnt
  pos_m = (off0 + tid).maximum(0).minimum(max_toks - 1)
  sm_i_done = UOp.group(
    smIdx[idx_ok.where(tid, Invalid)].store(t_ok.where(order[pos_m].load(), UOp.const(0, dtypes.int32))),
    smOk[idx_ok.where(tid, Invalid)].store(t_ok.cast(dtypes.int32)),
  ).barrier()
  sIdx, sOk = smIdx.after(sm_i_done), smOk.after(sm_i_done)

  g_use = _cuda_grid_smem(grid, IQ1_S, tid, 128) if dual_swiglu else grid
  smA = UOp.alloc((bm, 8), dtypes.uint32, addrspace=AddrSpace.LOCAL)
  smXd = UOp.alloc((bm, 2), dtypes.float32, addrspace=AddrSpace.LOCAL)

  n_sides = 2 if dual_swiglu else 1
  acc = UOp.alloc((n_sides, tm, tn, 4), dtypes.float32, addrspace=AddrSpace.REG)
  c_tmp = [[[UOp.alloc((4,), dtypes.int32, addrspace=AddrSpace.REG) for _ in range(tn)] for _ in range(tm)] for _ in range(n_sides)]
  tok = UOp.alloc((1,), dtypes.int32, addrspace=AddrSpace.REG)
  zf, zi, zu = UOp.const(0.0, dtypes.float32), UOp.const(0, dtypes.int32), UOp.const(0, dtypes.uint32)
  init_u = [acc[sd, ti, ni, j].store(zf) for sd in range(n_sides) for ti in range(tm) for ni in range(tn) for j in range(4)] + [tok[0].store(zi)]
  acc = acc.after(UOp.group(*init_u), g_use, sm_i_done)

  # Early-exit entire superblock loop when tile is inactive or not on this EP shard!
  sb = UOp.range(in_sh.where(UOp.const(n_sb, dtypes.weakint), UOp.const(0, dtypes.weakint)), 5)
  sub = UOp.range(8, 6)
  g_cur = sb * 8 + sub

  r_ld = tid // 2
  c_ld = (tid % 2) * 4
  row_m = sIdx[r_ld].load().cast(dtypes.weakint).maximum(0).minimum(max_toks - 1)
  row_ok = sOk[r_ld].load().ne(0)
  row_ms = sIdx[tid.minimum(bm - 1)].load().cast(dtypes.weakint).maximum(0).minimum(max_toks - 1)
  row_oks = sOk[tid.minimum(bm - 1)].load().ne(0)
  ld_u = [smA.after(sb, sub)[r_ld, c_ld + j].store(row_ok.where(xq[row_m, g_cur, c_ld + j].load(), zu)) for j in range(4)]
  ld_u += [
    smXd.after(sb, sub)[idx_ok.where(tid, Invalid), 0].store(row_oks.where(xds[row_ms, g_cur, 0].load(), zf)),
    smXd.after(sb, sub)[idx_ok.where(tid, Invalid), 1].store(row_oks.where(xds[row_ms, g_cur, 1].load(), zf)),
  ]
  sm_r = UOp.group(*ld_u).barrier()
  sA, sXd = smA.after(sm_r), smXd.after(sm_r)

  a_frags, xd_lo, xd_hi, xs_lo, xs_hi = [], [], [], [], []
  for ti in range(tm):
    rm = ti * 16 + gid8
    a_frags.append((sA[rm, t4].load(), sA[rm + 8, t4].load(), sA[rm, t4 + 4].load(), sA[rm + 8, t4 + 4].load()))
    xd_lo.append(sXd[rm, 0].load()); xd_hi.append(sXd[rm + 8, 0].load())
    xs_lo.append(sXd[rm, 1].load()); xs_hi.append(sXd[rm + 8, 1].load())

  exp_base = e_safe.cast(dtypes.int64) * exp_bytes
  wt = sm_r
  upds = []
  # In IQ1_S, each 32-element group (sub) has 4 x 8-element blocks -> t4 in {0,1,2,3} maps to:
  #   p_lo = t4 // 2 (blocks 0,1 -> k=0..15), word = t4 % 2 (lo/hi u32 of that 8-element block)
  #   p_hi = 2 + t4 // 2 (blocks 2,3 -> k=16..31), word = t4 % 2
  p_lo = t4 // 2
  p_hi = 2 + p_lo
  w_sel = t4 % 2
  for sd, raw_s in enumerate((raw0, raw1) if dual_swiglu else (raw0,)):
    assert raw_s is not None
    raw_d = raw_s.after(sb, sub)
    for ni in range(tn):
      col_n = n0_blk + (wid * tn + ni) * 8 + gid8
      col_ok = col_n < out_f
      b_sb = exp_base + col_n.minimum(out_f - 1).cast(dtypes.int64) * row_bytes + sb.cast(dtypes.int64) * 50
      qs_w = _ld_u32_ua(raw_d, b_sb + 2 + sub.cast(dtypes.int64) * 4)
      qh_u = _ld_u16(raw_d, b_sb + 34 + sub.cast(dtypes.int64) * 2)
      sc_n = col_ok.where((((qh_u >> 12) & 7) * 2 + 1).float() * _half_u16(_ld_u16(raw_d, b_sb)), zf)
      dl_n = (qh_u >> 15).eq(0).where(UOp.const(0.125, dtypes.float32), UOp.const(-0.125, dtypes.float32)) * sc_n
      idx_lo = ((((qs_w >> (p_lo * 8).cast(dtypes.uint32)) & 255) | (((qh_u >> (p_lo * 3).cast(dtypes.uint32)) & 7) << 8)) * 2 + w_sel.cast(dtypes.uint32)).cast(dtypes.weakint)
      idx_hi = ((((qs_w >> (p_hi * 8).cast(dtypes.uint32)) & 255) | (((qh_u >> (p_hi * 3).cast(dtypes.uint32)) & 7) << 8)) * 2 + w_sel.cast(dtypes.uint32)).cast(dtypes.weakint)
      b0 = col_ok.where(g_use[idx_lo].load(), zu)
      b1 = col_ok.where(g_use[idx_hi].load(), zu)
      sc_c0, sc_c1 = _shfl_idx(sc_n, (t4 * 2) * 4), _shfl_idx(sc_n, (t4 * 2 + 1) * 4)
      dl_c0, dl_c1 = _shfl_idx(dl_n, (t4 * 2) * 4), _shfl_idx(dl_n, (t4 * 2 + 1) * 4)
      for ti in range(tm):
        a0, a1, a2, a3 = a_frags[ti]
        wt = _mma_i8_zero(a0, a1, a2, a3, b0, b1, c_tmp[sd][ti][ni], tok, wt)
        d0 = _read_c4(c_tmp[sd][ti][ni], 0, wt).float() * xd_lo[ti] * sc_c0 + xs_lo[ti] * dl_c0
        d1 = _read_c4(c_tmp[sd][ti][ni], 1, wt).float() * xd_lo[ti] * sc_c1 + xs_lo[ti] * dl_c1
        d2 = _read_c4(c_tmp[sd][ti][ni], 2, wt).float() * xd_hi[ti] * sc_c0 + xs_hi[ti] * dl_c0
        d3 = _read_c4(c_tmp[sd][ti][ni], 3, wt).float() * xd_hi[ti] * sc_c1 + xs_hi[ti] * dl_c1
        for j, dv in enumerate((d0, d1, d2, d3)):
          upds.append(acc[sd, ti, ni, j].store(acc.after(sb, sub)[sd, ti, ni, j].load() + dv))
  done_k = UOp.group(*upds).barrier().end(sub).end(sb)
  af = acc.after(done_k)

  sts = []
  for ti in range(tm):
    rm0, rm1 = ti * 16 + gid8, ti * 16 + gid8 + 8
    idx0, ok_r0 = sIdx[rm0].load().cast(dtypes.weakint), in_sh & sOk[rm0].load().ne(0)
    idx1, ok_r1 = sIdx[rm1].load().cast(dtypes.weakint), in_sh & sOk[rm1].load().ne(0)
    for ni in range(tn):
      cn = n0_blk + (wid * tn + ni) * 8 + t4 * 2
      ok_c0, ok_c1 = cn < out_f, (cn + 1) < out_f
      if dual_swiglu:
        vs = [_swiglu_f(af[0, ti, ni, j].load(), af[1, ti, ni, j].load(), limit) for j in range(4)]
      else:
        vs = [af[0, ti, ni, j].load() for j in range(4)]
      sts += [
        out[(ok_r0 & ok_c0).where(idx0, Invalid), cn.minimum(out_f - 1)].store(vs[0]),
        out[(ok_r0 & ok_c1).where(idx0, Invalid), (cn + 1).minimum(out_f - 1)].store(vs[1]),
        out[(ok_r1 & ok_c0).where(idx1, Invalid), cn.minimum(out_f - 1)].store(vs[2]),
        out[(ok_r1 & ok_c1).where(idx1, Invalid), (cn + 1).minimum(out_f - 1)].store(vs[3]),
      ]
  return UOp.group(*sts).end(lane, wid, gid).sink(arg=KernelInfo(name="cuda_moe_iq1s_i8_mma", optimized=True, estimates=Estimates(ops=2 * max_toks * out_f * in_f, mem=raw_bytes + max_toks * (in_f + out_f * 4))))


@functools.cache
def cuda_moe_build_tiles(n_e:int, max_toks:int, max_tiles:int, bm:int=64) -> UOp:
  # Single-block CUDA MoE router -> sorted token order + expert tile metadata (t_e, t_o, t_c, n_tiles)
  t_e = _p(0, (max_tiles,), dtypes.int32)
  t_o = _p(1, (max_tiles,), dtypes.int32)
  t_c = _p(2, (max_tiles,), dtypes.int32)
  order = _p(3, (max_toks,), dtypes.int32)
  n_tiles_p = _p(4, (1,), dtypes.int32)
  sel = _p(5, (max_toks,), dtypes.int32)
  vtok = _p(6, (1,), dtypes.int32)
  tid = UOp.range(256, 0, AxisType.LOCAL)
  sm_cnt = UOp.alloc((n_e,), dtypes.int32, addrspace=AddrSpace.LOCAL)
  sm_off = UOp.alloc((n_e,), dtypes.int32, addrspace=AddrSpace.LOCAL)
  sm_cur = UOp.alloc((n_e,), dtypes.int32, addrspace=AddrSpace.LOCAL)
  sm_t0 = UOp.alloc((n_e,), dtypes.int32, addrspace=AddrSpace.LOCAL)
  tok = UOp.alloc((1,), dtypes.int32, addrspace=AddrSpace.REG)
  # Zero counts
  z0 = UOp.const(0, dtypes.int32)
  ei = UOp.range((n_e + 255) // 256, 1)
  eidx = tid + ei * 256
  z_done = sm_cnt[(eidx < n_e).where(eidx, Invalid)].store(z0).end(ei).barrier()
  # Atomic histogram over active tokens
  ti = UOp.range((max_toks + 255) // 256, 2)
  tidx = tid + ti * 256
  tok_lim = vtok[0].load()
  t_ok = tidx < tok_lim
  ev = t_ok.where(sel[tidx.minimum(max_toks - 1)].load(), UOp.const(-1, dtypes.int32))
  h_call = _nat("([&](){{ int _e = {1}; if (_e >= 0 && _e < " + str(n_e) + ") atomicAdd(((int*)({0})) + _e, 1); return 0; }}())", dtypes.int32, sm_cnt.after(z_done), ev, inline=False)
  h_done = tok[0].store(h_call).end(ti).barrier()
  # Thread 0 exclusive prefix sum for token offsets & tile offsets (n_e=384 takes ~2 us!)
  p_call = _nat("([&](){{ if ({0} == 0) {{ int* _c=(int*)({1}); int* _o=(int*)({2}); int* _cu=(int*)({3}); int* _t0=(int*)({4}); int _so=0, _st=0; for(int _e=0;_e<" + str(n_e) + ";_e++){{ int _n=_c[_e]; _o[_e]=_so; _cu[_e]=_so; _t0[_e]=_st; _so+=_n; _st+=(_n+" + str(bm-1) + ")/" + str(bm) + "; }} ((int*)({5}))[0]=_st; }} return 0; }}())",
                dtypes.int32, tid, sm_cnt.after(h_done), sm_off.after(h_done), sm_cur.after(h_done), sm_t0.after(h_done), n_tiles_p, inline=False)
  p_done = tok.after(h_done)[0].store(p_call).barrier()
  # Scatter token indices into order[]
  ti2 = UOp.range((max_toks + 255) // 256, 3)
  tidx2 = tid + ti2 * 256
  t_ok2 = tidx2 < tok_lim
  ev2 = t_ok2.where(sel[tidx2.minimum(max_toks - 1)].load(), UOp.const(-1, dtypes.int32))
  sc_call = _nat("([&](){{ int _e = {1}; if (_e >= 0 && _e < " + str(n_e) + ") {{ int _p = atomicAdd(((int*)({0})) + _e, 1); ((int*)({2}))[_p] = {3}; }} return 0; }}())",
                 dtypes.int32, sm_cur.after(p_done), ev2, order, tidx2, inline=False)
  sc_done = tok.after(p_done)[0].store(sc_call).end(ti2).barrier()
  # Fill tile descriptors (t_e, t_o, t_c)
  ei2 = UOp.range((n_e + 255) // 256, 4)
  eidx2 = tid + ei2 * 256
  f_call = _nat("([&](){{ int _e = {0}; if (_e < " + str(n_e) + ") {{ int _n=((int*)({1}))[_e], _o=((int*)({2}))[_e], _t0=((int*)({3}))[_e]; int _nt=(_n+" + str(bm-1) + ")/" + str(bm) + "; for(int _k=0;_k<_nt;_k++){{ int _rem=_n-_k*" + str(bm) + "; ((int*)({4}))[_t0+_k]=_e; ((int*)({5}))[_t0+_k]=_o+_k*" + str(bm) + "; ((int*)({6}))[_t0+_k]=_rem>" + str(bm) + "?" + str(bm) + ":_rem; }} }} return 0; }}())",
                dtypes.int32, eidx2, sm_cnt.after(sc_done), sm_off.after(sc_done), sm_t0.after(sc_done), t_e, t_o, t_c, inline=False)
  f_done = tok.after(sc_done)[0].store(f_call).end(ei2)
  return f_done.end(tid).sink(arg=KernelInfo(name="cuda_moe_build_tiles", optimized=True, estimates=Estimates(ops=max_toks * 4, mem=max_toks * 8)))


def _v_cu(slot:int, name:str) -> UOp:
  return UOp.variable(name, -(1 << 20), 1 << 20).replace(
    arg=ParamArg(slot, dtypes.weakint, (-(1 << 20), 1 << 20), name, AddrSpace.ALU, None)).unbind_all()[0]


@functools.cache
def cuda_q5k_i8_mma(out_f:int, in_f:int, raw_bytes:int, M:int, groups:int=1, tm:int=4, tn:int=2) -> UOp:
  assert in_f % 256 == 0 and out_f % groups == 0 and (out_f // groups) % 32 == 0 and M % 16 == 0
  out_g = out_f // groups
  gc, n_sb = in_f // 32, in_f // 256
  bm, bn = tm * 16, 4 * tn * 8
  m_blks, n_blks = M // bm, (out_g + bn - 1) // bn
  row_bytes = n_sb * 176
  grp_bytes = out_g * row_bytes
  out = _p(0, (1, M, out_f), dtypes.float32)
  raw = _p(1, (raw_bytes,), dtypes.uint8)
  xq_p = _p(2, (M * groups, gc, 8), dtypes.uint32)
  xds_p = _p(3, (M * groups, gc, 2), dtypes.float32)
  gid = UOp.range(groups * m_blks * n_blks, 0, AxisType.GLOBAL)
  warp = UOp.range(4, 1, AxisType.LOCAL)
  lane = UOp.range(32, -1, AxisType.WARP)
  tid = warp * 32 + lane
  g_i = gid // (m_blks * n_blks)
  rem = gid % (m_blks * n_blks)
  mb, nb = rem // n_blks, rem % n_blks
  m0 = mb * bm
  r_mma, c_mma = lane // 4, lane % 4
  a_xq_s = UOp.alloc((bm, 8, 8), dtypes.uint32, addrspace=AddrSpace.LOCAL)
  a_xd_s = UOp.alloc((bm, 8, 2), dtypes.float32, addrspace=AddrSpace.LOCAL)
  acc = UOp.alloc((tm, tn, 4), dtypes.float32, addrspace=AddrSpace.REG)
  c_tmp = [[UOp.alloc((4,), dtypes.int32, addrspace=AddrSpace.REG) for _ in range(tn)] for _ in range(tm)]
  tok_r = UOp.alloc((1,), dtypes.int32, addrspace=AddrSpace.REG)
  z_f = UOp.const(0.0, dtypes.float32)
  acc = acc.after(UOp.group(*(acc[ti, nj, j].store(z_f) for ti in range(tm) for nj in range(tn) for j in range(4))))
  g_off = g_i.cast(dtypes.int64) * grp_bytes
  c0f = UOp.const(0x0F0F0F0F, dtypes.uint32)
  c01 = UOp.const(0x01010101, dtypes.uint32)
  sb = UOp.range(n_sb, 10)
  n_xq = bm * 64
  la = UOp.range((n_xq + 127) // 128, 11)
  li = tid + la * 128
  ok_l = li < n_xq
  li_s = li.minimum(n_xq - 1)
  ar, asub, aw = li_s // 64, (li_s % 64) // 8, li_s % 8
  xr = (m0 + ar) * groups + g_i
  st_xq = a_xq_s.after(sb)[ar.valid(ok_l), asub, aw].store(xq_p[xr, sb * 8 + asub, aw].load()).end(la)
  n_ds = bm * 16
  ld = UOp.range((n_ds + 127) // 128, 12)
  di = tid + ld * 128
  ok_d = di < n_ds
  di_s = di.minimum(n_ds - 1)
  dr, dsub, df = di_s // 16, (di_s % 16) // 2, di_s % 2
  dxr = (m0 + dr) * groups + g_i
  st_ds = a_xd_s.after(sb)[dr.valid(ok_d), dsub, df].store(xds_p[dxr, sb * 8 + dsub, df].load()).end(ld)
  lds_done = UOp.group(st_xq, st_ds).barrier()
  aq_r, ads_r = a_xq_s.after(lds_done), a_xd_s.after(lds_done)
  b_sbs, d_scs, d_mns, s0s, s1s, s2s = [], [], [], [], [], []
  for nj in range(tn):
    gn = (nb * bn + (warp * tn + nj) * 8 + r_mma).minimum(out_g - 1)
    b_sb = g_off + gn.cast(dtypes.int64) * row_bytes + sb.cast(dtypes.int64) * 176
    b_sbs.append(b_sb)
    d_scs.append(_half_u16(_ld_u16(raw.after(sb), b_sb)))
    d_mns.append(_half_u16(_ld_u16(raw.after(sb), b_sb + 2)))
    s0s.append(_ld_u32_ua(raw.after(sb), b_sb + 4))
    s1s.append(_ld_u32_ua(raw.after(sb), b_sb + 8))
    s2s.append(_ld_u32_ua(raw.after(sb), b_sb + 12))
  sub = UOp.range(8, 13)
  is_hi = (sub >= 4)
  j_s = (sub & 3).cast(dtypes.uint32) * 8
  pair = (sub // 2).cast(dtypes.int64)
  nib_sh = ((sub & 1) * 4).cast(dtypes.uint32)
  sub_u = sub.cast(dtypes.uint32)
  a_frags, xd_r0, xd_r1, xs_r0, xs_r1 = [], [], [], [], []
  for ti in range(tm):
    r0, r1 = ti * 16 + r_mma, ti * 16 + r_mma + 8
    a_frags.append((aq_r[r0, sub, c_mma].load(), aq_r[r1, sub, c_mma].load(), aq_r[r0, sub, c_mma + 4].load(), aq_r[r1, sub, c_mma + 4].load()))
    xd_r0.append(ads_r[r0, sub, 0].load()); xd_r1.append(ads_r[r1, sub, 0].load())
    xs_r0.append(ads_r[r0, sub, 1].load()); xs_r1.append(ads_r[r1, sub, 1].load())
  upds = []
  wt = lds_done
  for nj in range(tn):
    b_sb = b_sbs[nj]
    b0_s = (s0s[nj] >> j_s) & 255
    b1_s = (s1s[nj] >> j_s) & 255
    b2_s = (s2s[nj] >> j_s) & 255
    sc_n = is_hi.where((b2_s & 15) | ((b0_s >> 6) << 4), b0_s & 63).float() * d_scs[nj]
    mn_n = is_hi.where((b2_s >> 4) | ((b1_s >> 6) << 4), b1_s & 63).float() * d_mns[nj]
    sc_e, sc_o = _shfl_idx(sc_n, c_mma * 8), _shfl_idx(sc_n, c_mma * 8 + 4)
    mn_e, mn_o = _shfl_idx(mn_n, c_mma * 8), _shfl_idx(mn_n, c_mma * 8 + 4)
    qs_lo = _ld_u32_ua(raw.after(sb, sub), b_sb + 48 + pair * 32 + c_mma.cast(dtypes.int64) * 4)
    qh_lo = _ld_u32_ua(raw.after(sb, sub), b_sb + 16 + c_mma.cast(dtypes.int64) * 4)
    wb0 = ((qs_lo >> nib_sh) & c0f) | (((qh_lo >> sub_u) & c01) << 4)
    qs_hi = _ld_u32_ua(raw.after(sb, sub), b_sb + 48 + pair * 32 + 16 + c_mma.cast(dtypes.int64) * 4)
    qh_hi = _ld_u32_ua(raw.after(sb, sub), b_sb + 32 + c_mma.cast(dtypes.int64) * 4)
    wb1 = ((qs_hi >> nib_sh) & c0f) | (((qh_hi >> sub_u) & c01) << 4)
    for ti in range(tm):
      a0, a1, a2, a3 = a_frags[ti]
      wt = _mma_i8_zero(a0, a1, a2, a3, wb0, wb1, c_tmp[ti][nj], tok_r, wt)
      c0, c1, c2, c3 = (_read_c4(c_tmp[ti][nj], j, wt).float() for j in range(4))
      upds.append(acc[ti, nj, 0].store(acc.after(sb, sub)[ti, nj, 0].load() + c0 * xd_r0[ti] * sc_e - xs_r0[ti] * mn_e))
      upds.append(acc[ti, nj, 1].store(acc.after(sb, sub)[ti, nj, 1].load() + c1 * xd_r0[ti] * sc_o - xs_r0[ti] * mn_o))
      upds.append(acc[ti, nj, 2].store(acc.after(sb, sub)[ti, nj, 2].load() + c2 * xd_r1[ti] * sc_e - xs_r1[ti] * mn_e))
      upds.append(acc[ti, nj, 3].store(acc.after(sb, sub)[ti, nj, 3].load() + c3 * xd_r1[ti] * sc_o - xs_r1[ti] * mn_o))
  loop_done = UOp.group(*upds).end(sub).barrier().end(sb)
  af = acc.after(loop_done)
  sts = []
  for ti in range(tm):
    for nj in range(tn):
      n_base = nb * bn + (warp * tn + nj) * 8 + c_mma * 2
      r0, r1 = m0 + ti * 16 + r_mma, m0 + ti * 16 + r_mma + 8
      ok0, ok1 = (n_base < out_g), ((n_base + 1) < out_g)
      n0_g, n1_g = g_i * out_g + n_base.minimum(out_g - 1), g_i * out_g + (n_base + 1).minimum(out_g - 1)
      sts.append(out[0, r0, n0_g.valid(ok0)].store(af[ti, nj, 0].load()))
      sts.append(out[0, r0, n1_g.valid(ok1)].store(af[ti, nj, 1].load()))
      sts.append(out[0, r1, n0_g.valid(ok0)].store(af[ti, nj, 2].load()))
      sts.append(out[0, r1, n1_g.valid(ok1)].store(af[ti, nj, 3].load()))
  return UOp.group(*sts).end(lane, warp, gid).sink(arg=KernelInfo(name="cuda_q5k_i8_mma", opts_to_apply=()))


@functools.cache
def cuda_moe_iq2xxs_i8_mma(out_f:int, in_f:int, raw_bytes:int, n_e:int, max_toks:int, max_tiles:int, x_rows:int=0,
                           *, dual_swiglu:int=0, limit:float=0.0, tm:int=4, tn:int=2) -> UOp:
  assert in_f % 256 == 0 and out_f % 32 == 0
  gc, n_sb = in_f // 32, in_f // 256
  bm, bn = tm * 16, 4 * tn * 8
  n_blks = (out_f + bn - 1) // bn
  row_bytes = n_sb * 66
  exp_bytes = out_f * row_bytes
  s_i = itertools.count()
  out = _p(next(s_i), (max_toks, out_f), dtypes.float32)
  raw0 = _p(next(s_i), (raw_bytes,), dtypes.uint8)
  raw1 = _p(next(s_i), (raw_bytes,), dtypes.uint8) if dual_swiglu else None
  xr_n = x_rows if x_rows > 0 else max_toks
  xq_p = _p(next(s_i), (xr_n, gc, 8), dtypes.uint32)
  xds_p = _p(next(s_i), (xr_n, gc, 2), dtypes.float32)
  grid = _p(next(s_i), (_GRID_LEN[IQ2_XXS],), dtypes.uint32)
  tok_idx = _p(next(s_i), (max_toks,), dtypes.int32)
  tile_exp = _p(next(s_i), (max_tiles,), dtypes.int32)
  tile_off = _p(next(s_i), (max_tiles,), dtypes.int32)
  tile_cnt = _p(next(s_i), (max_tiles,), dtypes.int32)
  n_tiles_p = _p(next(s_i), (1,), dtypes.int32)
  x_share_p = _p(next(s_i), (1,), dtypes.int32)
  gid = UOp.range(max_tiles * n_blks, 0, AxisType.GLOBAL)
  warp = UOp.range(4, 1, AxisType.LOCAL)
  lane = UOp.range(32, -1, AxisType.WARP)
  tid = warp * 32 + lane
  tile_id, nb = gid // n_blks, gid % n_blks
  r_mma, c_mma = lane // 4, lane % 4
  nt = n_tiles_p[0].load()
  active = tile_id.cast(dtypes.int32) < nt
  t_safe = tile_id.minimum(max_tiles - 1)
  exp_i = active.where(tile_exp[t_safe].load(), UOp.const(0, dtypes.int32)).maximum(0).minimum(n_e - 1)
  t_off = active.where(tile_off[t_safe].load(), UOp.const(0, dtypes.int32))
  t_cnt = active.where(tile_cnt[t_safe].load(), UOp.const(0, dtypes.int32))
  xs_div = x_share_p[0].load().maximum(1)
  g_use = _cuda_grid_smem(grid, IQ2_XXS, tid, 128)
  idx_s = UOp.alloc((bm,), dtypes.int32, addrspace=AddrSpace.LOCAL)
  ti_ld = tok_idx[(t_off + tid).maximum(0).minimum(max_toks - 1)].load()
  idx_r = idx_s.after(idx_s[tid.valid(tid < bm)].store((tid < t_cnt).where(ti_ld, UOp.const(0, dtypes.int32))).barrier())
  a_xq_s = UOp.alloc((bm, 8, 8), dtypes.uint32, addrspace=AddrSpace.LOCAL)
  a_xd_s = UOp.alloc((bm, 8, 2), dtypes.float32, addrspace=AddrSpace.LOCAL)
  n_sides = 2 if dual_swiglu else 1
  acc = UOp.alloc((tm, tn, n_sides, 4), dtypes.float32, addrspace=AddrSpace.REG)
  c_tmp = [[[UOp.alloc((4,), dtypes.int32, addrspace=AddrSpace.REG) for _ in range(tn)] for _ in range(tm)] for _ in range(n_sides)]
  tok_r = UOp.alloc((1,), dtypes.int32, addrspace=AddrSpace.REG)
  z_f, z_u32 = UOp.const(0.0, dtypes.float32), UOp.const(0, dtypes.uint32)
  acc = acc.after(UOp.group(*(acc[ti, nj, si, j].store(z_f) for ti in range(tm) for nj in range(tn) for si in range(n_sides) for j in range(4))))
  e_off = exp_i.cast(dtypes.int64) * exp_bytes
  sides = (raw0, raw1) if raw1 is not None else (raw0,)
  sb = UOp.range(active.where(n_sb, 0), 10)
  n_xq = bm * 64
  la = UOp.range((n_xq + 127) // 128, 11)
  li = tid + la * 128
  ok_l = li < n_xq
  li_s = li.minimum(n_xq - 1)
  ar, asub, aw = li_s // 64, (li_s % 64) // 8, li_s % 8
  xr = (idx_r[ar].load() // xs_div).maximum(0).minimum(xr_n - 1)
  ok_r = ok_l & (ar < t_cnt)
  st_xq = a_xq_s.after(sb)[ar.valid(ok_l), asub, aw].store(ok_r.where(xq_p[xr, sb * 8 + asub, aw].load(), z_u32)).end(la)
  n_ds = bm * 16
  ld = UOp.range((n_ds + 127) // 128, 12)
  di = tid + ld * 128
  ok_d = di < n_ds
  di_s = di.minimum(n_ds - 1)
  dr, dsub, df = di_s // 16, (di_s % 16) // 2, di_s % 2
  dxr = (idx_r[dr].load() // xs_div).maximum(0).minimum(xr_n - 1)
  ok_dr = ok_d & (dr < t_cnt)
  st_ds = a_xd_s.after(sb)[dr.valid(ok_d), dsub, df].store(ok_dr.where(xds_p[dxr, sb * 8 + dsub, df].load(), z_f)).end(ld)
  lds_done = UOp.group(st_xq, st_ds).barrier()
  aq_r, ads_r = a_xq_s.after(lds_done), a_xd_s.after(lds_done)
  b_sbs, d_fs = [], []
  for nj in range(tn):
    gn = (nb * bn + (warp * tn + nj) * 8 + r_mma).minimum(out_f - 1)
    b_sb = e_off + gn.cast(dtypes.int64) * row_bytes + sb.cast(dtypes.int64) * 66
    b_sbs.append(b_sb)
    d_fs.append([_half_u16(_ld_u16(rq.after(sb), b_sb)) for rq in sides])
  sub = UOp.range(8, 13)
  a_frags, xd_r0, xd_r1 = [], [], []
  for ti in range(tm):
    r0, r1 = ti * 16 + r_mma, ti * 16 + r_mma + 8
    a_frags.append((aq_r[r0, sub, c_mma].load(), aq_r[r1, sub, c_mma].load(), aq_r[r0, sub, c_mma + 4].load(), aq_r[r1, sub, c_mma + 4].load()))
    xd_r0.append(ads_r[r0, sub, 0].load()); xd_r1.append(ads_r[r1, sub, 0].load())
  upds = []
  wt = lds_done
  for nj in range(tn):
    b_sb = b_sbs[nj]
    for si, rq in enumerate(sides):
      qs_w = _ld_u32_ua(rq.after(sb, sub), b_sb + 2 + sub.cast(dtypes.int64) * 8)
      sg_w = _ld_u32_ua(rq.after(sb, sub), b_sb + 6 + sub.cast(dtypes.int64) * 8)
      sc_n = d_fs[nj][si] * ((sg_w >> 28).float() + 0.5) * 0.25
      sc_e, sc_o = _shfl_idx(sc_n, c_mma * 8), _shfl_idx(sc_n, c_mma * 8 + 4)
      p0 = (c_mma // 2).cast(dtypes.uint32)
      p1 = (2 + (c_mma // 2)).cast(dtypes.uint32)
      hw = (c_mma & 1).cast(dtypes.int32)
      s8_0 = _iq_even_signs((sg_w >> (p0 * 7)) & 127)
      s8_1 = _iq_even_signs((sg_w >> (p1 * 7)) & 127)
      gi0 = ((qs_w >> (p0 * 8)) & 255).cast(dtypes.int32) * 2 + hw
      gi1 = ((qs_w >> (p1 * 8)) & 255).cast(dtypes.int32) * 2 + hw
      wb0 = _iq_signed_word(g_use[gi0].load(), hw.eq(0).where(s8_0, s8_0 >> 4))
      wb1 = _iq_signed_word(g_use[gi1].load(), hw.eq(0).where(s8_1, s8_1 >> 4))
      for ti in range(tm):
        a0, a1, a2, a3 = a_frags[ti]
        wt = _mma_i8_zero(a0, a1, a2, a3, wb0, wb1, c_tmp[si][ti][nj], tok_r, wt)
        c0, c1, c2, c3 = (_read_c4(c_tmp[si][ti][nj], j, wt).float() for j in range(4))
        upds.append(acc[ti, nj, si, 0].store(acc.after(sb, sub)[ti, nj, si, 0].load() + c0 * xd_r0[ti] * sc_e))
        upds.append(acc[ti, nj, si, 1].store(acc.after(sb, sub)[ti, nj, si, 1].load() + c1 * xd_r0[ti] * sc_o))
        upds.append(acc[ti, nj, si, 2].store(acc.after(sb, sub)[ti, nj, si, 2].load() + c2 * xd_r1[ti] * sc_e))
        upds.append(acc[ti, nj, si, 3].store(acc.after(sb, sub)[ti, nj, si, 3].load() + c3 * xd_r1[ti] * sc_o))
  loop_done = UOp.group(*upds).end(sub).barrier().end(sb)
  af = acc.after(loop_done)
  sts = []
  for ti in range(tm):
    for nj in range(tn):
      n_base = nb * bn + (warp * tn + nj) * 8 + c_mma * 2
      r0_l, r1_l = ti * 16 + r_mma, ti * 16 + r_mma + 8
      t0_d = idx_r[r0_l].load().maximum(0).minimum(max_toks - 1)
      t1_d = idx_r[r1_l].load().maximum(0).minimum(max_toks - 1)
      ok_r0, ok_r1 = active & (r0_l < t_cnt), active & (r1_l < t_cnt)
      ok_n0, ok_n1 = (n_base < out_f), ((n_base + 1) < out_f)
      n0_c, n1_c = n_base.minimum(out_f - 1), (n_base + 1).minimum(out_f - 1)
      for idx_j, (td, ok_r, nc, ok_n) in enumerate([(t0_d, ok_r0, n0_c, ok_n0), (t0_d, ok_r0, n1_c, ok_n1), (t1_d, ok_r1, n0_c, ok_n0), (t1_d, ok_r1, n1_c, ok_n1)]):
        v = _swiglu_f(af[ti, nj, 0, idx_j].load(), af[ti, nj, 1, idx_j].load(), limit) if dual_swiglu else af[ti, nj, 0, idx_j].load()
        sts.append(out[td.valid(ok_r & ok_n), nc].store(v))
  est = Estimates(ops=2 * max_toks * out_f * in_f * n_sides, mem=raw_bytes + max_toks * (in_f + out_f * 4))
  return UOp.group(*sts).end(lane, warp, gid).sink(arg=KernelInfo(name="cuda_moe_iq2xxs_i8_mma", estimates=est, optimized=True))


def _cuda_rope_pair(v:UOp, lane:UOp, d_idx:UOp, D:int, rope_dim:int, freqs:UOp, f_row:UOp, frq_w:int, inv:bool=False) -> UOp:
  if rope_dim <= 0: return v
  r_half = rope_dim // 2
  in_r = d_idx >= (D - rope_dim)
  ri = ((d_idx - (D - rope_dim)).maximum(0) // 2).minimum(max(r_half - 1, 0))
  c_r = freqs[f_row, ri].load()
  s_r = freqs[f_row, (r_half + ri).minimum(frq_w - 1)].load()
  vp = _shfl_xor(v, 1)
  is_odd = (lane & 1).ne(0)
  rot = (is_odd.where(v * c_r - vp * s_r, v * c_r + vp * s_r) if inv else is_odd.where(v * c_r + vp * s_r, v * c_r - vp * s_r))
  return in_r.where(rot, v)


@functools.cache
def cuda_comp_attn(H:int, D:int, T_pad:int, S:int, S_win:int, P:int, K_sel:int, ratio:int, use_idx:int, F_len:int, rope_dim:int, q_dt:DType) -> UOp:
  assert H % 8 == 0 and D % 32 == 0 and rope_dim % 2 == 0
  d_per = D // 32
  frq_w = max(rope_dim, 2)
  h_blks = H // 8
  out = _p(0, (1, T_pad, H, D), dtypes.float32)
  q = _p(1, (1, T_pad, H, D), q_dt)
  k_win = _p(2, (1, S_win, D), dtypes.half)
  k_pools = _p(3, (1, P, D), dtypes.half)
  pool_idx = _p(4, (1, 1, T_pad, K_sel), dtypes.int32)
  sink = _p(5, (H,), dtypes.float32)
  freqs = _p(6, (F_len, frq_w), dtypes.float32)
  start_pos, vtok = _v_cu(7, "start_pos"), _v_cu(8, "vtok")
  gid = UOp.range(T_pad * h_blks, 0, AxisType.GLOBAL)
  warp = UOp.range(8, 1, AxisType.LOCAL)
  lane = UOp.range(32, -1, AxisType.WARP)
  tid = warp * 32 + lane
  hb, tok = gid % h_blks, gid // h_blks
  h_i = hb * 8 + warp
  pos_s = start_pos.maximum(0)
  pos_t = pos_s + tok
  ok_tok = (tok < vtok) & (start_pos >= 0)
  f_row = pos_t.minimum(F_len - 1)
  q_reg = UOp.alloc((d_per,), dtypes.float32, addrspace=AddrSpace.REG)
  q_sts = []
  for j in range(d_per):
    d_idx = j * 32 + lane
    qv = q[0, tok, h_i, d_idx].load().float()
    q_sts.append(q_reg[j].store(_cuda_rope_pair(qv, lane, d_idx, D, rope_dim, freqs, f_row, frq_w, inv=False)))
  q_r = q_reg.after(UOp.group(*q_sts))
  f0, fneg, scale = UOp.const(0.0, dtypes.float32), UOp.const(-1e30, dtypes.float32), UOp.const(1.0 / math.sqrt(D), dtypes.float32)
  m_r = UOp.alloc((1,), dtypes.float32, addrspace=AddrSpace.REG)
  l_r = UOp.alloc((1,), dtypes.float32, addrspace=AddrSpace.REG)
  o_acc = UOp.alloc((d_per,), dtypes.float32, addrspace=AddrSpace.REG)
  init_done = UOp.group(m_r[0].store(sink[h_i].load()), l_r[0].store(UOp.const(1.0, dtypes.float32)), *(o_acc[j].store(f0) for j in range(d_per)))
  m_r, l_r, o_acc = m_r.after(init_done), l_r.after(init_done), o_acc.after(init_done)
  w_lo = (pos_t + 1 - S).maximum(0)
  w_len = pos_t - w_lo + 1
  live_p = (pos_t + 1) // ratio if ratio > 0 else UOp.const(0, dtypes.int32)
  n_kv = w_len + ((live_p.minimum(K_sel) if use_idx else live_p.minimum(P)) if ratio > 0 else UOp.const(0, dtypes.int32))
  n_tiles = (n_kv + 15) // 16
  kv_s = UOp.alloc((16, D), dtypes.half, addrspace=AddrSpace.LOCAL)
  val_s = UOp.alloc((16,), dtypes.int32, addrspace=AddrSpace.LOCAL)
  def _slot(idx:UOp, en:UOp|bool=True) -> tuple[UOp, UOp, UOp]:
    iw = idx < w_len
    ip = (idx >= w_len) & (idx < n_kv)
    if ratio == 0: return iw, UOp.const(False, dtypes.bool), UOp.const(0, dtypes.int32)
    if use_idx:
      g_idx = ip if en is True else (ip & en)
      p = g_idx.where(pool_idx[0, 0, tok, (idx - w_len).maximum(0).minimum(K_sel - 1).valid(g_idx)].load(), UOp.const(-1, dtypes.int32))
    else: p = (idx - w_len).maximum(0)
    return iw, ip & (p >= 0) & (p < P), p
  ti = UOp.range(ok_tok.where(n_tiles, 0), 10)
  tile_base = ti * 16
  lr = UOp.range((16 * D + 255) // 256, 11)
  lidx = tid + lr * 256
  kr, kd = lidx // D, lidx % D
  kv_i = tile_base + kr
  in_w, p_ok, pid = _slot(kv_i)
  w_slot = ((w_lo + kv_i) % S_win).maximum(0).minimum(S_win - 1)
  p_slot = pid.maximum(0).minimum(P - 1)
  st_kv = kv_s.after(ti)[kr, kd].store(in_w.where(k_win[0, w_slot.valid(in_w), kd].load(), k_pools[0, p_slot.valid(p_ok), kd].load())).end(lr)
  v_inw, v_pok, _ = _slot(tile_base + tid.minimum(15), tid < 16)
  kv_ready = UOp.group(st_kv, val_s.after(ti)[tid.valid(tid < 16)].store((v_inw | v_pok).cast(dtypes.int32))).barrier()
  kv_r, val_r = kv_s.after(kv_ready), val_s.after(kv_ready)
  ks = UOp.range(16, 12)
  kv_v = val_r[ks].load().ne(0)
  dot = f0
  k_vals = []
  for j in range(d_per):
    kv_f = kv_r[ks, j * 32 + lane].load().float()
    k_vals.append(kv_f)
    dot = dot + q_r[j].load() * kv_f
  for sh in (16, 8, 4, 2, 1): dot = dot + _shfl_xor(dot, sh)
  s_m = kv_v.where(dot * scale, fneg)
  m_old, l_old = m_r.after(ti, ks)[0].load(), l_r.after(ti, ks)[0].load()
  m_new = _fmax(m_old, s_m)
  alpha = _fast_exp(m_old - m_new)
  p_v = kv_v.where(_fast_exp(s_m - m_new), f0)
  step_ops = [m_r[0].store(m_new), l_r[0].store(l_old * alpha + p_v), *(o_acc[j].store(o_acc.after(ti, ks)[j].load() * alpha + p_v * k_vals[j]) for j in range(d_per))]
  tile_done = UOp.group(*step_ops).end(ks).barrier().end(ti)
  o_fin, l_fin = o_acc.after(tile_done), l_r.after(tile_done)
  lv = l_fin[0].load()
  inv_l = (lv > 0.0).where(lv.reciprocal(), f0)
  out_sts = []
  for j in range(d_per):
    d_idx = j * 32 + lane
    out_sts.append(out[0, tok.valid(ok_tok), h_i, d_idx].store(_cuda_rope_pair(o_fin[j].load() * inv_l, lane, d_idx, D, rope_dim, freqs, f_row, frq_w, inv=True)))
  max_kv = S + ((K_sel if use_idx else P) if ratio > 0 else 0)
  est = Estimates(ops=4 * T_pad * H * D * max_kv, mem=T_pad * H * D * (4 + q_dt.itemsize) + (S_win + (P if ratio > 0 else 0)) * D * 2)
  return UOp.group(*out_sts).end(lane, warp, gid).sink(arg=KernelInfo(name="cuda_comp_attn", estimates=est, optimized=True))


def _w32_reduce_add(v:UOp) -> UOp:
  for m in (16, 8, 4, 2, 1): v = v + _shfl_xor(v, m)
  return v

def _load_w_cu(p:UOp, idx:UOp, round_w:int) -> UOp:
  v = p[idx].load()
  return v.cast(dtypes.uint16).bitcast(dtypes.bfloat16).float() if round_w == 2 else (v.cast(dtypes.uint16).bitcast(dtypes.float16).float() if round_w == 1 else v.float())

@functools.cache
def cuda_hc_coeffs(D:int, T_pad:int, iters:int, eps:float, norm_eps:float, round_b:int, round_s:int,
                   mix_dt:DType, x_dt:DType, base_dt:DType, scale_dt:DType) -> UOp:
  # Fused Warp32 CUDA Hyper-Connection RMS + 20-iter Sinkhorn-Knopp (eliminates 39*80 = 3,120 unfused UOp nodes!)
  assert D % 4 == 0
  feat = 4 * D
  n_v4, warps = feat // 4, 8
  th = warps * 32
  n_it = (n_v4 + th - 1) // th

  out_own = _p(0, (1, T_pad, 4), dtypes.float32)
  out_post = _p(1, (1, T_pad, 4), dtypes.float32)
  out_comb = _p(2, (1, T_pad, 4, 4), dtypes.float32)
  mix = _p(3, (1, T_pad, 24), mix_dt)
  x = _p(4, (1, T_pad, feat), x_dt)
  base = _p(5, (24,), base_dt)
  scale = _p(6, (3,), scale_dt)
  vtok = _v_cu(7, "vtok")

  tok = UOp.range(T_pad, 0, AxisType.GLOBAL)
  warp = UOp.range(warps, 1, AxisType.LOCAL)
  lane = UOp.range(32, -1, AxisType.WARP)
  tid, ok_tok = warp * 32 + lane, tok < vtok

  ss_acc = UOp.alloc((1,), dtypes.float32, addrspace=AddrSpace.REG)
  ss_acc = ss_acc.after(ss_acc[0].store(UOp.const(0.0, dtypes.float32)))
  it = UOp.range(n_it, 3)
  i4 = tid + it * th
  ok_d, d0 = i4 < n_v4, i4.minimum(n_v4 - 1) * 4
  vs = [x[0, tok, d0 + j].load().float() for j in range(4)]
  sq = ok_d.where(vs[0] * vs[0] + vs[1] * vs[1] + vs[2] * vs[2] + vs[3] * vs[3], UOp.const(0.0, dtypes.float32))
  p1 = ss_acc[0].store(ss_acc.after(it)[0].load() + sq).end(it)
  sm = UOp.alloc((warps,), dtypes.float32, addrspace=AddrSpace.LOCAL)
  w_sum = _w32_reduce_add(ss_acc.after(p1)[0].load())
  sr = sm.after(sm[warp.valid(lane.eq(0))].store(w_sum).barrier())
  tot = sr[0].load() + sr[1].load() + sr[2].load() + sr[3].load() + sr[4].load() + sr[5].load() + sr[6].load() + sr[7].load()
  rms = _nat("rsqrtf({0})", dtypes.float32, tot * UOp.const(1.0 / float(feat), dtypes.float32) + UOp.const(norm_eps, dtypes.float32))

  is_comb = lane < 16
  idx = is_comb.where(lane + 8, (lane - 16).minimum(7).maximum(0))
  which = is_comb.where(UOp.const(2, dtypes.int32), (lane < 20).where(UOp.const(0, dtypes.int32), UOp.const(1, dtypes.int32)))
  b_v = _load_w_cu(base, idx, round_b)
  s_v = _load_w_cu(scale, which, round_s)
  v = mix[0, tok, idx].load().float() * rms * s_v + b_v
  sig = (UOp.const(1.0, dtypes.float32) + _fast_exp(-v)).reciprocal()
  prepost = which.eq(0).where(sig + UOp.const(eps, dtypes.float32), sig * UOp.const(2.0, dtypes.float32))

  def _rsum(u:UOp, op=lambda a, b: a + b) -> UOp: return op(y := op(u, _shfl_xor(u, 1)), _shfl_xor(y, 2))
  def _csum(u:UOp) -> UOp: return (y := u + _shfl_xor(u, 4)) + _shfl_xor(y, 8)
  e = _fast_exp(v - _rsum(v, _fmax))
  reg = UOp.alloc((1,), dtypes.float32, addrspace=AddrSpace.REG)
  reg = reg.after(reg[0].store(e * _rsum(e).reciprocal() + UOp.const(eps, dtypes.float32)))
  sit = UOp.range(2 * iters - 1, 4)
  cv = reg.after(sit)[0].load()
  c = reg.after(reg[0].store(cv * ((sit % 2).eq(0).where(_csum(cv), _rsum(cv)) + UOp.const(eps, dtypes.float32)).reciprocal()).end(sit))[0].load()

  w0 = ok_tok & warp.eq(0)
  st = UOp.group(
    out_own[0, tok, (lane - 16).minimum(3).maximum(0).valid(w0 & (lane >= 16) & (lane < 20))].store(prepost),
    out_post[0, tok, (lane - 20).minimum(3).maximum(0).valid(w0 & (lane >= 20) & (lane < 24))].store(prepost),
    out_comb[0, tok, (lane // 4).minimum(3), (lane % 4).valid(w0 & (lane < 16))].store(c),
  )
  return st.end(lane, warp, tok).sink(arg=KernelInfo(name="cuda_hc_coeffs", opts_to_apply=()))


@functools.cache
def cuda_moe_route_topk(E:int, K:int, T_pad:int, scale:float, lg_dt:DType, b_dt:DType, round_b:int=0) -> UOp:
  # Fused Warp32 CUDA MoE softplus-sqrt router + top-K selection + normalized scaling!
  assert E >= K and 1 <= K <= 16
  out_sel = _p(0, (1, T_pad, K), dtypes.int32)
  out_prob = _p(1, (1, T_pad, K), dtypes.float32)
  logits = _p(2, (1, T_pad, E), lg_dt)
  bias = _p(3, (E,), b_dt)
  vtok = _v_cu(4, "vtok")

  n_it = (E + 31) // 32
  tok = UOp.range(T_pad, 0, AxisType.GLOBAL)
  lane = UOp.range(32, -1, AxisType.WARP)
  ok_tok = tok < vtok

  sc_r = UOp.alloc((n_it,), dtypes.float32, addrspace=AddrSpace.REG)
  rt_r = UOp.alloc((n_it,), dtypes.float32, addrspace=AddrSpace.REG)
  fneg = UOp.const(-math.inf, dtypes.float32)
  init_ops = []
  for it in range(n_it):
    e = lane + it * 32
    ok_e = e < E
    e_s = e.minimum(E - 1)
    x = logits[0, tok, e_s].load().float()
    x = x.eq(x).where(x.minimum(1e18), -30.0)
    sp = (x > 20.0).where(x, _nat("logf(1.0f + __expf({0}))", dtypes.float32, x.maximum(-30.0).minimum(20.0)))
    sc = _nat("sqrtf(fmaxf({0}, 0.0f))", dtypes.float32, sp)
    rt = sc + _load_w_cu(bias, e_s, round_b)
    rt_ok = ok_e & rt.eq(rt)
    rt_s = ok_e.where(rt_ok.where(rt.maximum(-1e30).minimum(1e30), -1e30), fneg)
    init_ops += [sc_r[it].store(rt_ok.where(sc, 0.0)), rt_r[it].store(rt_s)]
  st0 = UOp.group(*init_ops)
  sc_v, rt_cur = sc_r.after(st0), rt_r.after(st0)

  win_i = UOp.alloc((K,), dtypes.int32, addrspace=AddrSpace.REG)
  win_s = UOp.alloc((K,), dtypes.float32, addrspace=AddrSpace.REG)
  p_sum = UOp.const(0.0, dtypes.float32)
  prev = st0
  for k in range(K):
    bv = rt_cur.after(prev)[0].load()
    bi = lane.cast(dtypes.int32)
    bs = sc_v[0].load()
    for it in range(1, n_it):
      cv = rt_cur.after(prev)[it].load()
      ci = (lane + it * 32).cast(dtypes.int32)
      cs = sc_v[it].load()
      tk = (cv > bv) | (cv.eq(bv) & (ci < bi))
      bv, bi, bs = tk.where(cv, bv), tk.where(ci, bi), tk.where(cs, bs)
    for m in (16, 8, 4, 2, 1):
      ov, oi, os_ = _shfl_xor(bv, m), _shfl_xor(bi, m), _shfl_xor(bs, m)
      tk = (ov > bv) | (ov.eq(bv) & (oi < bi))
      bv, bi, bs = tk.where(ov, bv), tk.where(oi, bi), tk.where(os_, bs)
    p_sum = p_sum + bs
    mask_ops = [win_i[k].store(bi), win_s[k].store(bs)]
    for it in range(n_it):
      ci = (lane + it * 32).cast(dtypes.int32)
      mask_ops.append(rt_r[it].store(ci.eq(bi).where(fneg, rt_cur.after(prev)[it].load())))
    prev = UOp.group(*mask_ops)

  inv_sum = (p_sum > 0.0).where(UOp.const(scale, dtypes.float32) * p_sum.reciprocal(), UOp.const(0.0, dtypes.float32))
  wi_f, ws_f = win_i.after(prev), win_s.after(prev)
  sts = []
  for k in range(K):
    ok_w = ok_tok & lane.eq(0)
    sts += [
      out_sel[0, tok, UOp.const(k, dtypes.int32).valid(ok_w)].store(wi_f[k].load()),
      out_prob[0, tok, UOp.const(k, dtypes.int32).valid(ok_w)].store(ws_f[k].load() * inv_sum),
    ]
  return UOp.group(*sts).end(lane, tok).sink(arg=KernelInfo(name="cuda_moe_route_topk", opts_to_apply=()))


@functools.cache
def cuda_topk_indices(rows:int, N:int, k:int) -> UOp:
  # Fast single-block (256-thread) CUDA top-K index selector (replaces 256-step unfused Tensor.topk!).
  # Uses SMEM copy of row scores (supports N <= 16384 in 64 KB SMEM; returns -1 for -inf entries).
  assert k <= N and N <= 16384
  out = _p(0, (rows * k,), dtypes.int32)
  inp = _p(1, (rows * N,), dtypes.float32)

  row = UOp.range(rows, 0, AxisType.GLOBAL)
  tid = UOp.range(256, 1, AxisType.LOCAL)
  sm_v = UOp.alloc((N,), dtypes.float32, addrspace=AddrSpace.LOCAL)
  sm_bv = UOp.alloc((8,), dtypes.float32, addrspace=AddrSpace.LOCAL)
  sm_bi = UOp.alloc((8,), dtypes.int32, addrspace=AddrSpace.LOCAL)
  tok = UOp.alloc((1,), dtypes.int32, addrspace=AddrSpace.REG)

  # Single native block body doing cooperative SMEM load + k warp-reduced argmax passes (fast, ~15 us for N=4376, k=256!)
  code = (
    "([&](){{ "
    "int _tid = (int)({0}), _row = (int)({1}); "
    "float* _sv = (float*)({2}); float* _bv = (float*)({3}); int* _bi = (int*)({4}); "
    "const float* _in = (const float*)({5}) + (long long)_row * " + str(N) + "; "
    "int* _out = (int*)({6}) + (long long)_row * " + str(k) + "; "
    "for (int _i = _tid; _i < " + str(N) + "; _i += 256) _sv[_i] = _in[_i]; "
    "__syncthreads(); "
    "int _w = _tid >> 5, _l = _tid & 31; "
    "for (int _kk = 0; _kk < " + str(k) + "; _kk++) {{ "
    "  float _mv = -3.402823466e+38f; int _mi = -1; "
    "  for (int _i = _tid; _i < " + str(N) + "; _i += 256) {{ "
    "    float _v = _sv[_i]; if (_v > _mv || (_v == _mv && (_mi < 0 || _i < _mi))) {{ _mv = _v; _mi = _i; }} "
    "  }} "
    "  for (int _m = 16; _m > 0; _m >>= 1) {{ "
    "    float _ov = __shfl_xor_sync(0xffffffffu, _mv, _m); int _oi = __shfl_xor_sync(0xffffffffu, _mi, _m); "
    "    if (_ov > _mv || (_ov == _mv && _oi >= 0 && (_mi < 0 || _oi < _mi))) {{ _mv = _ov; _mi = _oi; }} "
    "  }} "
    "  if (_l == 0) {{ _bv[_w] = _mv; _bi[_w] = _mi; }} "
    "  __syncthreads(); "
    "  if (_tid == 0) {{ "
    "    float _gv = -3.402823466e+38f; int _gi = -1; "
    "    for (int _j = 0; _j < 8; _j++) {{ "
    "      float _v = _bv[_j]; int _i = _bi[_j]; "
    "      if (_v > _gv || (_v == _gv && _i >= 0 && (_gi < 0 || _i < _gi))) {{ _gv = _v; _gi = _i; }} "
    "    }} "
    "    if (_gi >= 0 && _gv > -3.402823466e+38f && isfinite(_gv)) {{ _out[_kk] = _gi; _sv[_gi] = -INFINITY; }} "
    "    else {{ _out[_kk] = -1; }} "
    "  }} "
    "  __syncthreads(); "
    "}} return 0; }}())"
  )
  call = _nat(code, dtypes.int32, tid, row, sm_v, sm_bv, sm_bi, inp, out, inline=False)
  return tok[0].store(call).end(tid, row).sink(arg=KernelInfo(name="cuda_topk_indices", opts_to_apply=(), estimates=Estimates(ops=rows * N * k, mem=rows * (N + k) * 4)))
