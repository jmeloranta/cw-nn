-- Weak DX skimmer profile (--mode dx / --lua scripts/dx.lua).
-- Focused on CQ DX, DE, and split-frequency (UP / QSX) DX stations with
-- relaxed repeat rules for weak/QSB signals and HamDB verification.

local common = require("common")
require("contest")

local UNLISTED_MIN_HITS = 2

local DX_END = {
  K = true, Z = true, PSE = true, AR = true, CQ = true,
  UP = true, QSX = true, BK = true, KN = true,
}

local RST_PREFIX = {
  ["5NN"] = true, ["599"] = true, ["579"] = true, ["559"] = true,
}

local NON_CALL_WORDS = {
  TEST = true, POTA = true, SOTA = true, IOTA = true,
  WWFF = true, BOTA = true, QRZ = true, ["5NN"] = true,
  QSL = true, QTH = true, QRM = true, QRN = true, QSB = true,
  UP = true, QSX = true, DX = true,
}

local function is_spot_call(tok)
  if not tok or tok == "" or NON_CALL_WORDS[tok] then
    return false
  end
  return cw.is_spot_call(tok)
end

local function is_cq_token(tok)
  if not tok or is_spot_call(tok) or tok == "TEST" or tok == "CQTEST" then
    return false
  end
  return tok == "CQ" or tok:sub(1, 2) == "CQ"
end

function extract_spots(ctx)
  local tokens = ctx.tokens or {}
  local n = #tokens
  local s = ctx.start_idx or 1
  local ended_space = ctx.ended_space
  local has_db = cw.has_db()
  local out = {}

  local function in_scp(tok)
    if not has_db then
      return false
    end
    if cw.in_scp(tok) then
      return true
    end
    local base = common.split_portable(tok)
    return base ~= tok and cw.in_scp(base)
  end

  local function count_hits(tok)
    local c = 0
    for k = s, n do
      if tokens[k] == tok then
        c = c + 1
      end
    end
    return c
  end

  local function meets_repeat_rule(tok)
    if in_scp(tok) then
      return true
    end
    return count_hits(tok) >= UNLISTED_MIN_HITS
  end

  local function emit(call, tag, strong)
    out[#out + 1] = {
      call = call,
      tag = tag,
      strong = strong and true or false,
      near_check = false,
    }
  end

  for i = s, n - 1 do
    local tok = tokens[i]
    if is_cq_token(tok) then
      local idx = i + 1
      local skipped = 0
      local has_de = false
      local tag = "CQ"

      while idx <= n and skipped < 6 do
        local ct = tokens[idx]
        if ct == "DE" or (not is_spot_call(ct) and #ct >= 3
                          and ct:sub(-2) == "DE") then
          has_de = true
          idx = idx + 1
          break
        elseif is_cq_token(ct) or cw.is_cq_mod(ct) then
          if ct == "DX" or ct == "IOTA" or ct == "SOTA" or ct == "POTA" then
            tag = ct
          end
          idx = idx + 1
          skipped = skipped + 1
        else
          break
        end
      end

      local cand = tokens[idx]
      local nxt = tokens[idx + 1]
      local nxt2 = tokens[idx + 2]
      if cand and nxt and cand ~= nxt and is_spot_call(nxt) and in_scp(nxt) and
          (not in_scp(cand) or (nxt2 ~= nil and (DX_END[nxt2] == true or nxt2 == nxt))) then
        idx = idx + 1
        cand = nxt
        nxt = tokens[idx + 1]
      end
      local is_rst_reply = nxt ~= nil and RST_PREFIX[nxt:sub(1, 3)] == true
      if cand and is_spot_call(cand) and not is_rst_reply then
        local at_end = (idx < n) or ended_space
        local confirmed = (nxt == cand)
            or (nxt ~= nil and (DX_END[nxt] == true or nxt:sub(1, 2) == "UP" or nxt:sub(1, 3) == "QSX"))
            or (idx > s and tokens[idx - 1] == cand)
            or (in_scp(cand) and (count_hits(cand) >= 2 or (idx == n and at_end)))
        if confirmed and meets_repeat_rule(cand) then
          emit(cand, tag, has_de or (nxt ~= nil and DX_END[nxt] == true))
        end
      end
    elseif tok == "DE" and i + 1 <= n then
      local cand = tokens[i + 1]
      local nxt = tokens[i + 2]
      if is_spot_call(cand) and (nxt == cand or (nxt and DX_END[nxt]))
          and meets_repeat_rule(cand) then
        emit(cand, "DX", true)
      end
    end
  end

  return out
end

function should_online_verify(base)
  return common.should_online_verify(base)
end

function filter_online_spot(ctx)
  return common.filter_online_spot(ctx)
end
