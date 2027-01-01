-- Shared token and spot-trigger helpers for CWSkimmer Lua profiles.

if debug and debug.getinfo(2, "S") == nil then
  error("scripts/common.lua is a shared helper module, not a standalone rule set")
end

local M = {}

function M.split_portable(tok)
  local base, suf = tok:match("^([^/]+)(/.*)$")
  if base then
    return base, suf
  end
  return tok, ""
end

local function in_scp_or_base(tok)
  if not cw.has_db() then
    return false
  end
  if cw.in_scp(tok) then
    return true
  end
  local base = M.split_portable(tok)
  return base ~= tok and cw.in_scp(base)
end

function M.is_dit_noise(w)
  local n = #w
  if n == 0 or w == "TEST" then
    return false
  end
  local bad = 0
  for i = 1, n do
    local c = w:sub(i, i)
    if c == "E" or c == "I" or c == "S" or c == "H"
        or c == "5" or c == "T" or c == "?" then
      bad = bad + 1
    end
  end
  return (bad * 100 >= n * 65)
end

local DEFAULT_PROG_TAGS = {
  SOTA = true, POTA = true, WWFF = true, IOTA = true, BOTA = true,
}
local DEFAULT_CQ_END = {
  TEST = true, CQ = true, K = true, Z = true, PSE = true, AR = true,
  ["QRZ?"] = true, QRZ = true, KN = true, BK = true,
}
local DEFAULT_RST = { ["5NN"] = true, ["599"] = true }
local DEFAULT_CQ_START = { CQ = true, TEST = true, ["QRZ?"] = true }
local NON_CALL_WORDS = {
  TEST = true, POTA = true, SOTA = true, IOTA = true,
  WWFF = true, BOTA = true, QRZ = true, ["5NN"] = true,
  QSL = true, QTH = true, QRM = true, QRN = true, QSB = true,
}

local VALID_PORTABLE_SUF = {
  P = true, M = true, MM = true, AM = true, QRP = true,
  B = true, R = true, A = true, J = true, LH = true,
  FF = true, S = true, I = true,
}

local function is_valid_portable(tok, allow_ext)
  if not tok:find("/", 1, true) then
    return true
  end
  if tok:sub(1, 1) == "/" or tok:sub(-1, -1) == "/" then
    return false
  end
  local p1, p2, extra = tok:match("^([^/]+)/([^/]+)(.*)$")
  if not p1 or extra ~= "" then
    return false
  end
  if #p2 == 1 then
    return p2:match("%d") ~= nil or VALID_PORTABLE_SUF[p2] == true
  end
  if VALID_PORTABLE_SUF[p2] then
    return true
  end
  if allow_ext and cw.has_call_shape(p1) and p2:match("^%d[A-Z][A-Z]?$") ~= nil then
    return true
  end
  -- Country-prefix portable (e.g. EA8/DL1ABC or VK6/K3LR)
  return #p1 >= 2 and #p1 <= 4 and #p2 >= 4 and cw.has_call_shape(p2)
end

local function is_spot_call(tok, allow_ext)
  if not tok or tok == "" or NON_CALL_WORDS[tok] then
    return false
  end
  if not is_valid_portable(tok, allow_ext) then
    return false
  end
  return cw.is_spot_call(tok, allow_ext)
end

local function default_parse_exchange(tokens, idx, rst_set, allow_ext)
  local t1 = tokens[idx + 1]
  if not t1 then return "QSO" end
  local pfx = t1:sub(1, 3)
  if not rst_set[pfx] then return "QSO" end
  if #t1 > 3 then
    return pfx .. " " .. t1:sub(4, 9)
  end
  local t2 = tokens[idx + 2]
  if t2 and #t2 >= 1 and #t2 <= 5 and t2 ~= "TU" and t2 ~= "R"
      and not is_spot_call(t2, allow_ext) then
    return pfx .. " " .. t2
  end
  return "QSO"
end
function M.extract_spots(ctx, opts)
  opts = opts or {}
  local prog_tags = opts.prog_tags or DEFAULT_PROG_TAGS
  local cq_end = opts.cq_end or DEFAULT_CQ_END
  local rst_set = opts.rst_tokens or DEFAULT_RST
  local cq_start = opts.cq_start or DEFAULT_CQ_START
  local allow_qso = opts.allow_qso_spots == true
  local allow_hq = opts.allow_hq_calls == true
  local allow_ext = opts.allow_extended_portable == true
  local ex_fallback = allow_qso and (opts.exchange_fallback == true)
  local parse_ex = opts.parse_exchange or function(toks, idx)
    return default_parse_exchange(toks, idx, rst_set, allow_ext)
  end

  local tokens = ctx.tokens or {}
  local n = #tokens
  local s = ctx.start_idx or 1
  local ended_space = ctx.ended_space
  local out = {}

  local function emit(call, tag, strong, near_check)
    out[#out + 1] = {
      call = call,
      tag = tag,
      strong = strong and true or false,
      near_check = near_check and true or false,
    }
  end

  local function count_hits(tok)
    local c = 0
    for k = s, n do
      if tokens[k] == tok then c = c + 1 end
    end
    return c
  end

  if allow_hq and n == s and ended_space and is_spot_call(tokens[s], allow_ext)
      and #tokens[s] >= 4 and #tokens[s] <= 6
      and tokens[s]:match("^[A-Z0-9]*[A-Z][A-Z0-9]*%dHQ$") then
    emit(tokens[s], "TEST", true, false)
  end

  for i = s, n - 1 do
    local tok = tokens[i]
    local nxt = tokens[i + 1]
    local next_done = (i + 1 < n) or ended_space

    if is_spot_call(tok, allow_ext) then
      local in_db = in_scp_or_base(tok)
      local hits = count_hits(tok)
      local is_hq = allow_hq and (#tok >= 4 and #tok <= 6 and tok:match("^[A-Z0-9]*[A-Z][A-Z0-9]*%dHQ$") ~= nil)
      if (nxt == "TEST" or nxt == "QRZ?")
          and (((in_db or is_hq) and (#tok >= 4 or hits >= 2))
               or (not in_db and not is_hq and hits >= 3)) then
        emit(tok, "TEST", true, false)
      elseif (in_db or is_hq) and next_done and nxt == tok
          and (i == s or tokens[i - 1] ~= "DE") then
        local rep_tag = is_hq and "TEST" or (allow_qso and "QSO" or "S&P")
        emit(tok, rep_tag, true, not is_hq)
      elseif allow_qso and ((in_db and hits >= 2) or hits >= 3)
          and (i == s or tokens[i - 1] ~= "DE") then
        emit(tok, "QSO", true, true)
      elseif allow_qso and in_db and next_done and rst_set[nxt:sub(1, 3)]
          and not (function() for k = s, i - 1 do if is_spot_call(tokens[k], allow_ext) and tokens[k] ~= tok then return true end end return false end)()
          and (i == s or tokens[i - 1] ~= "DE")
          and parse_ex(tokens, i) ~= "QSO" then
        emit(tok, "QSO", true, true)
      elseif ex_fallback and not in_db and next_done
          and rst_set[nxt:sub(1, 3)] then
        local ex_tag = parse_ex(tokens, i)
        if ex_tag ~= "QSO" then
          emit(tok, ex_tag, true, true)
        end
      end
    elseif next_done and tok == "TU" and is_spot_call(nxt, allow_ext)
        and in_scp_or_base(nxt)
        and (i + 2 > n or not rst_set[tokens[i + 2]:sub(1, 3)]) then
      emit(nxt, "TEST", true, true)
    elseif allow_qso and next_done and tok == "DE"
        and (i == s or is_spot_call(tokens[i - 1], allow_ext))
        and is_spot_call(nxt, allow_ext) then
      local nxt_in_db = in_scp_or_base(nxt)
      if nxt_in_db then
        emit(nxt, "QSO", true, false)
      elseif ex_fallback then
        local ex_tag = parse_ex(tokens, i + 1)
        if ex_tag ~= "QSO" then
          emit(nxt, ex_tag, true, false)
        end
      end
    elseif cq_start[tok] then
      local cand_idx, skipped, has_de = i + 1, 0, false
      local tag = (tok == "TEST") and "TEST" or "CQ"
      while cand_idx <= n and skipped < 6 do
        local ct = tokens[cand_idx]
        if ct == "DE" or (not is_spot_call(ct, allow_ext) and #ct >= 3
                          and ct:sub(-2) == "DE") then
          has_de = true
          cand_idx = cand_idx + 1
          break
        elseif ct == "CQ" or ct == "TEST"
            or (not is_spot_call(ct, allow_ext) and ct:sub(1, 2) == "CQ")
            or cw.is_cq_mod(ct) then
          if prog_tags[ct] then tag = ct end
          cand_idx = cand_idx + 1
          skipped = skipped + 1
        else
          break
        end
      end
      local cand = tokens[cand_idx]
      local cand_nxt = tokens[cand_idx + 1]
      local is_rst_reply = cand_nxt ~= nil and rst_set[cand_nxt:sub(1, 3)] == true
      if cand and is_spot_call(cand, allow_ext) and not is_rst_reply then
        local confirmed, has_end = false, false
        local prog = prog_tags[tag] == true
        local at_end = (cand_idx < n) or ended_space
        if cand_idx + 1 <= n and prog_tags[tokens[cand_idx + 1]] then
          tag, prog, confirmed, has_end = tokens[cand_idx + 1], true, true, true
        end
        if tokens[cand_idx + 1] == cand then confirmed = true end
        if tokens[cand_idx + 1] and cq_end[tokens[cand_idx + 1]] then
          confirmed, has_end = true, true
        end
        if cand_idx > s and tokens[cand_idx - 1] == cand then
          confirmed = true
        end
        if tokens[cand_idx + 1] == "CQ" and tokens[cand_idx + 2] == "TEST" then
          confirmed = true
        end
        if prog and at_end then confirmed, has_end = true, true end
        local cand_is_hq = allow_hq and (#cand >= 4 and #cand <= 6 and cand:match("^[A-Z0-9]*[A-Z][A-Z0-9]*%dHQ$") ~= nil)
        if not confirmed and (in_scp_or_base(cand) or cand_is_hq) then
          if count_hits(cand) >= 2 or (cand_idx == n and at_end)
              or (i > s and (tokens[i - 1] == "TU"
                             or tokens[i - 1] == "R")) then
            confirmed = true
          end
        end
        local sub_near = (tok == "TEST" and i > s and tokens[i - 1] ~= "CQ")
        if confirmed then
          emit(cand, tag, (has_de and has_end) or (prog and at_end) or cand_is_hq, sub_near)
        elseif cand_idx + 2 <= n
            and is_spot_call(tokens[cand_idx + 1], allow_ext)
            and (cq_end[tokens[cand_idx + 2]]
                 or (tokens[cand_idx + 2] == tokens[cand_idx + 1]
                     and in_scp_or_base(tokens[cand_idx + 1])))
            and (in_scp_or_base(tokens[cand_idx + 1])
                 or (has_de and #cand == #tokens[cand_idx + 1]
                     and cw.morse_dist(cand, tokens[cand_idx + 1]) <= 2)) then
          emit(tokens[cand_idx + 1], tag, true, sub_near)
        end
      end
    end
  end
  return out
end

local function in_range(p2, lo, hi)
  return p2 >= lo and p2 <= hi
end

function M.is_us_prefix(base)
  if not base or base == "" then
    return false
  end
  local s = base:upper()
  local c1 = s:sub(1, 1)
  local p2 = s:sub(1, 2)
  return c1 == "K" or c1 == "N" or c1 == "W" or in_range(p2, "AA", "AL")
end

function M.is_hamdb_supported(base)
  if not base or base == "" then
    return false
  end
  local s = base:upper()
  local p2 = s:sub(1, 2)

  -- United States: K, N, W, AA-AL
  if M.is_us_prefix(s) then
    return true
  end
  -- Canada: CF-CK, CY-CZ, VA-VG, VO, VX-VY, XJ-XO
  if in_range(p2, "CF", "CK") or in_range(p2, "CY", "CZ")
      or in_range(p2, "VA", "VG") or p2 == "VO"
      or in_range(p2, "VX", "VY") or in_range(p2, "XJ", "XO") then
    return true
  end
  -- Australia: AX, VH-VN, VZ
  if p2 == "AX" or in_range(p2, "VH", "VN") or p2 == "VZ" then
    return true
  end
  -- Germany: DA-DR
  if in_range(p2, "DA", "DR") then
    return true
  end
  -- Czech Republic: OK, OL
  if p2 == "OK" or p2 == "OL" then
    return true
  end

  return false
end

function M.should_online_verify(base)
  return M.is_hamdb_supported(base)
end

function M.filter_online_spot(ctx)
  if ctx.status ~= "invalid" then
    return true
  end
  -- Keep strong multi-decode stations even if missing from both SCP and HamDB.
  if (ctx.snr_db or 0) >= 15 and (ctx.decode_hits or 0) >= 3 then
    return true
  end
  return false
end

return M
