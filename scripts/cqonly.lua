-- CQ-only skimmer profile (--lua scripts/cq_only.lua).
-- Emits spots exclusively for stations actively calling non-contest CQ
-- (excluding TEST / CQ TEST, QRZ?, TU pickups, and mid-QSO DE exchanges).
-- Calls absent from MASTER.SCP require at least 3 repeats in the buffer.
-- Duplicate and worked-station suppression remain in C (spots.c).

local common = require("common")
require("contest")

local UNLISTED_MIN_HITS = 3

local CQ_END = {
  K = true, Z = true, PSE = true, AR = true, CQ = true,
}

local RST_PREFIX = {
  ["5NN"] = true, ["599"] = true,
}

local NON_CALL_WORDS = {
  TEST = true, POTA = true, SOTA = true, IOTA = true,
  WWFF = true, BOTA = true, QRZ = true, ["5NN"] = true,
  QSL = true, QTH = true, QRM = true, QRN = true, QSB = true,
}

local PROG_TAGS = {
  SOTA = true, POTA = true, WWFF = true, IOTA = true, BOTA = true,
}

local function is_spot_call(tok)
  if not tok or tok == "" or NON_CALL_WORDS[tok] then
    return false
  end
  if tok:find("/", 1, true) then
    local p1, p2, extra = tok:match("^([^/]+)/([^/]+)(.*)$")
    if not p1 or extra ~= "" then
      return false
    end
    if cw.has_call_shape(p1) and p2:match("^%d[A-Z][A-Z]?$") ~= nil then
      return cw.is_spot_call(tok, true)
    end
  end
  return cw.is_spot_call(tok, true)
end

local function is_contest_token(tok)
  return tok == "TEST" or tok == "CQTEST"
end

local function is_cq_token(tok)
  if not tok or is_spot_call(tok) or is_contest_token(tok) then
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

  local function emit(call, tag, strong, near_check)
    out[#out + 1] = {
      call = call,
      tag = tag,
      strong = strong and true or false,
      near_check = near_check and true or false,
    }
  end

  for i = s, n - 1 do
    local tok = tokens[i]
    if is_cq_token(tok) then
      local idx = i + 1
      local skipped = 0
      local has_de = false
      local is_contest = false
      local tag = "CQ"

      -- Walk through repeated CQ tokens, modifiers (DX, NA, POTA, ...), and DE.
      while idx <= n and skipped < 6 do
        local ct = tokens[idx]
        if is_contest_token(ct) then
          is_contest = true
          break
        elseif ct == "DE" or (not is_spot_call(ct) and #ct >= 3
                              and ct:sub(-2) == "DE") then
          has_de = true
          idx = idx + 1
          break
        elseif is_cq_token(ct) or cw.is_cq_mod(ct) then
          if PROG_TAGS[ct] then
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
      local is_rst_reply = nxt ~= nil and RST_PREFIX[nxt:sub(1, 3)] == true
      local ends_with_test = is_contest_token(nxt)
          or (nxt == "CQ" and is_contest_token(tokens[idx + 2]))

      if not is_contest and not ends_with_test
          and cand and is_spot_call(cand) and not is_rst_reply then
        local prog = PROG_TAGS[tag] == true
        local at_end = (idx < n) or ended_space
        local confirmed = false
        local has_end = false

        if nxt and PROG_TAGS[nxt] then
          tag, prog, confirmed, has_end = nxt, true, true, true
        end
        if nxt == cand then
          confirmed = true
        end
        if nxt and CQ_END[nxt] then
          confirmed, has_end = true, true
        end
        if idx > s and tokens[idx - 1] == cand then
          confirmed = true
        end
        if prog and at_end then
          confirmed, has_end = true, true
        end
        if not confirmed and in_scp(cand) then
          if count_hits(cand) >= 2 or (idx == n and at_end) then
            confirmed = true
          end
        end

        if confirmed and meets_repeat_rule(cand) then
          emit(cand, tag, (has_de and has_end) or (prog and at_end), false)
        elseif idx + 2 <= n
            and is_spot_call(nxt)
            and CQ_END[tokens[idx + 2]]
            and (in_scp(nxt)
                 or (has_de and #cand == #nxt
                     and cw.morse_dist(cand, nxt) <= 2
                     and meets_repeat_rule(nxt))) then
          -- Recover a garbled first call when the repeated call before K/AR is clean.
          emit(nxt, tag, true, false)
        end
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
