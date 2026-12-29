-- IARU HF Championship profile (--lua scripts/iaru.lua).
-- Wraps scripts/contest.lua with *HQ callsign handling (even when unlisted in
-- MASTER.SCP), ITU zone (1..90) cut-digit parsing, and member-society abbrevs.
-- Duplicate and worked-station spot suppression remain in C (spots.c).

local common = require("common")
require("contest")
local base_pick = pick_token

local CUT_DIGIT = {
  T = "0", O = "0", A = "1", U = "2", V = "3",
  ["4"] = "4", E = "5", ["6"] = "6", B = "7", D = "8", N = "9",
}

local RST_TOK = {
  ["5NN"] = true, ["599"] = true, HNN = true, ENN = true, SNN = true, VNN = true,
}

local POST_RST_WORDS = {
  TU = true, DE = true, R = true, RR = true, K = true,
  BK = true, AR = true, SK = true, ["73"] = true, TEST = true, CQ = true,
}

local IARU_SOCIETIES = {
  IARU = true, R1 = true, R2 = true, R3 = true,
  ARRL = true, RAC = true, RSGB = true, DARC = true, REF = true,
  ARI = true, URE = true, REP = true, VERON = true, UBA = true,
  USKA = true, OEVSV = true, EDR = true, NRRL = true, SSA = true,
  SRAL = true, IRA = true, IRTS = true, PZK = true, CRC = true,
  SARA = true, MRASZ = true, FRR = true, BFRA = true, HRS = true,
  ZRS = true, SRS = true, ARABIH = true, MARP = true, LRMD = true,
  LRG = true, ERAU = true, UARL = true, SRR = true, BFRR = true,
  ARM = true, KFRR = true, IARC = true, SARS = true, ARS = true,
  JARL = true, KARL = true, CRSA = true, WIA = true, NZART = true,
  SARL = true, LABRE = true, LU = true, CE = true, FMRE = true,
  NARS = true,
}

local function match_iaru_society(tok)
  if not tok or tok == "" then return nil end
  if IARU_SOCIETIES[tok] then return tok end
  if #tok >= 3 and #tok <= 6 and tok:match("^[A-Z0-9]+$") then
    local best_soc, best_d = nil, 2
    for soc, _ in pairs(IARU_SOCIETIES) do
      if math.abs(#soc - #tok) <= 1 then
        local d = cw.morse_dist(tok, soc)
        if d < best_d then
          best_d = d
          best_soc = soc
        end
      end
    end
    if best_d == 1 then return best_soc end
  end
  return nil
end

local function is_hq_call(tok)
  if not tok or tok == "" then return false end
  local base = common.split_portable(tok)
  if #base < 4 or #base > 6 or base:sub(-2) ~= "HQ" then
    return false
  end
  local pfx = base:sub(1, -3)
  return pfx:match("^[A-Z0-9]*%d$") ~= nil
      and pfx:match("[A-Z]") ~= nil
      and cw.has_call_shape(base)
end

local function parse_itu_zone(tok)
  if not tok or #tok < 1 or #tok > 2 then return nil, nil end
  local out = {}
  for i = 1, #tok do
    local ch = tok:sub(i, i)
    local d = ch:match("%d") or CUT_DIGIT[ch]
    if not d then return nil, nil end
    out[i] = d
  end
  local s = table.concat(out)
  local n = tonumber(s)
  if n and n >= 1 and n <= 90 then return n, s end
  return nil, nil
end

local function after_rst(log_buf)
  if not log_buf or log_buf == "" then return false end
  local last = log_buf:match("(%S+)%s*$")
  return last ~= nil and RST_TOK[last] == true
end

function pick_token(ctx)
  local vit = ctx.vit_tok or ""
  local ctc = ctx.ctc_tok or ""
  local conf = ctx.ctc_conf or 0.0
  local v_base, v_suf = common.split_portable(vit)
  local c_base, c_suf = common.split_portable(ctc)

  -- Preserve valid 4..6 char *HQ calls verbatim even if absent from MASTER.SCP
  if is_hq_call(v_base) then
    return vit
  end

  -- Promote confident CTC *HQ candidates (single token or inside a multi-word CTC phrase)
  if ctc ~= "" and conf >= 0.30 then
    if not ctc:find(" ", 1, true) and not common.is_dit_noise(c_base)
        and is_hq_call(c_base)
        and (v_base == "" or cw.morse_dist(v_base, c_base) <= 2) then
      return c_base .. (c_suf ~= "" and c_suf or v_suf)
    elseif ctc:find(" ", 1, true) and conf >= 0.72 then
      for w in ctc:gmatch("%S+") do
        local wb, ws = common.split_portable(w)
        if is_hq_call(wb) and (v_base == "" or cw.morse_dist(v_base, wb) <= 2) then
          return wb .. (ws ~= "" and ws or v_suf)
        end
      end
    end
  end

  -- Handle glued 5NN<society> tokens (e.g. "5NNDARC" -> "5NN DARC")
  local rst_pfx, glued_ex = vit:match("^(5NN)(%u%u%u%u?%u?)$")
  if rst_pfx and glued_ex then
    local soc = match_iaru_society(glued_ex)
    if soc then
      return rst_pfx .. " " .. soc
    end
  end

  -- Exchange slot right after RST: society abbreviation or ITU zone 1..90
  if after_rst(ctx.log_buf) then
    if POST_RST_WORDS[vit] then
      return nil
    end
    if IARU_SOCIETIES[vit] then
      return nil
    end
    if IARU_SOCIETIES[ctc] and conf >= 0.55
        and (vit == "" or cw.morse_dist(vit, ctc) <= 2) then
      return ctc
    end
    local vz, vs = parse_itu_zone(vit)
    local cz, cs = parse_itu_zone(ctc)
    if cz and not vz and not POST_RST_WORDS[ctc] and conf >= 0.55 then
      return cs
    end
    if vz then
      return vs
    end
  end

  return base_pick(ctx)
end

local function parse_iaru_exchange(tokens, idx)
  local t1 = tokens[idx + 1]
  if not t1 then return "QSO" end
  local pfx = t1:sub(1, 3)
  if not RST_TOK[pfx] then return "QSO" end
  local ex = (#t1 > 3) and t1:sub(4, 9) or tokens[idx + 2]
  if not ex or ex == "" or POST_RST_WORDS[ex] then return "QSO" end
  local soc = match_iaru_society(ex)
  if soc then
    return "5NN " .. soc
  end
  local z, zs = parse_itu_zone(ex)
  if z then
    return "5NN " .. zs
  end
  return "QSO"
end

function extract_spots(ctx)
  return common.extract_spots(ctx, {
    rst_tokens = RST_TOK,
    allow_hq_calls = true,
    parse_exchange = parse_iaru_exchange,
  })
end

function filter_online_spot(ctx)
  if is_hq_call(ctx.base_call) then
    return true
  end
  return common.filter_online_spot(ctx)
end
