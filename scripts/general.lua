-- General band / ragchew profile for CWSkimmer (--lua scripts/general.lua).
-- Recognizes Q-codes, ragchew vocabulary, and short CW prosigns/abbreviations.
-- Duplicate and worked-station suppression remain in C (spots.c).

local common = require("common")
local split_portable = common.split_portable
local is_dit_noise = common.is_dit_noise

local Q_CODES = {
  QRA = true, QRB = true, QRG = true, QRH = true, QRI = true, QRK = true,
  QRL = true, QRM = true, QRN = true, QRO = true, QRP = true, QRQ = true,
  QRS = true, QRT = true, QRU = true, QRV = true, QRW = true, QRX = true,
  QRZ = true, QSB = true, QSD = true, QSL = true, QSO = true, QSP = true,
  QSY = true, QTC = true, QTH = true, QTR = true,
}

local RAGCHEW = {
  NAME = true, OP = true, RIG = true, ANT = true, PWR = true, WX = true,
  TEMP = true, CONDX = true, BAND = true, SIG = true, RST = true, UR = true,
  MY = true, IS = true, HR = true, FB = true, FINE = true, SOLID = true,
  COPY = true, CPY = true, GLAD = true, NICE = true, MEET = true, CUAGN = true,
  BCNU = true, HNY = true, MNI = true, TNX = true, TKS = true, FER = true,
  ABT = true, WID = true, WUD = true, HV = true, VY = true, GUD = true,
  MORN = true, GM = true, GA = true, GE = true, GN = true, OM = true,
  YL = true, XYL = true, JR = true, OLD = true, YRS = true, HAM = true,
  DIPOLE = true, YAGI = true, VERT = true, EFHW = true, INV = true, VEE = true,
  LOOP = true, BEAM = true, WATTS = true, SUN = true, RAIN = true, SNOW = true,
  CLDY = true, CLR = true, WIND = true, WARM = true, COLD = true, COOL = true,
  DEG = true,
}

local SHORT_CW = {
  AA = true, AR = true, AS = true, BK = true, BT = true, CL = true,
  KN = true, SK = true, VA = true, VE = true, CFM = true, RPT = true,
  AGN = true, PSE = true, PLS = true, SRI = true, SRY = true, DR = true,
  ES = true, NR = true, NW = true, HW = true, R = true, RR = true,
  K = true, TU = true, ["73"] = true, ["88"] = true, ["599"] = true,
  ["589"] = true, ["579"] = true, ["569"] = true, ["559"] = true,
  ["449"] = true, ["339"] = true, ["5NN"] = true, ["57N"] = true,
  ["55N"] = true,
}

local function is_general_cw(tok)
  local base = tok:gsub("%?+$", "")
  if base == "" then return false end
  return Q_CODES[base] == true
      or RAGCHEW[base] == true
      or SHORT_CW[base] == true
      or cw.is_abbrev(base)
end

function pick_token(ctx)
  local vit = ctx.vit_tok or ""
  if vit == "" then return nil end

  -- Keep Q-codes (including QRL?/QRZ?), ragchew words, prosigns, and CW abbrevs
  if is_general_cw(vit) then return nil end

  local ctc = ctx.ctc_tok or ""
  local conf = ctx.ctc_conf or 0.0
  local has_db = cw.has_db()
  local v_base, v_suf = split_portable(vit)

  -- Allow clean multi-word CTC phrases when not in a QRM collision
  if ctc ~= "" and not is_dit_noise(ctc)
      and ctc:find(" ", 1, true) and not ctx.qrm_collision and conf >= 0.80 then
    return ctc
  end

  if has_db and cw.in_scp(v_base) then return nil end

  if ctc ~= "" and not is_dit_noise(ctc) then
    -- Recover a Q-code, ragchew word, or short notation when CTC is confident
    if is_general_cw(ctc) and not cw.has_call_shape(v_base)
        and cw.morse_dist(v_base, ctc:gsub("%?+$", "")) <= 2
        and conf >= 0.65 then
      return ctc
    end

    local c_base = split_portable(ctc)
    if c_base ~= v_base then
      local fd = cw.morse_dist(v_base, c_base)
      if has_db and cw.in_scp(c_base) and fd <= 2 and conf >= 0.72 then
        return c_base .. v_suf
      end
      if cw.has_call_shape(c_base) and fd <= 1 and conf >= 0.85
          and (ctx.vit_cost or 0.0) > 1.25 then
        return c_base .. v_suf
      end
    end
  end

  -- Only snap non-SCP band calls to an SCP neighbor when CTC agrees
  if has_db and ctc ~= "" then
    local nbr = cw.scp_suggest(v_base)
    if nbr and nbr == ctc and cw.has_call_shape(nbr)
        and cw.morse_dist(v_base, nbr) <= 2 and conf >= 0.55 then
      return nbr .. v_suf
    end
  end

  return nil
end

function extract_spots(ctx)
  return common.extract_spots(ctx, { allow_qso_spots = true })
end

function should_online_verify(base)
  return common.should_online_verify(base)
end

function filter_online_spot(ctx)
  return common.filter_online_spot(ctx)
end
