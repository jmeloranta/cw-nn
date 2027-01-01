-- Contest profile for CWSkimmer (--lua scripts/contest.lua, default profile).
-- Replaces C arb_pick_token and spot-trigger extraction; duplicate/worked
-- suppression stays in spots.c.

local common = require("common")
local split_portable = common.split_portable
local is_dit_noise = common.is_dit_noise

local function is_call_loose(w)
  local n = #w
  if n < 4 or n > 9 or cw.is_abbrev(w) then return false end
  local letters, digits = 0, 0
  for i = 1, n do
    local c = w:sub(i, i)
    if c:match("%a") then letters = letters + 1
    elseif c:match("%d") then digits = digits + 1
    elseif c ~= "/" then return false end
  end
  return letters >= 2 and digits >= 1 and digits <= 2
      and w:sub(1, 1):match("%w") ~= nil
      and w:sub(n, n):match("%w") ~= nil
end

local function token_in_log(log_buf, tok)
  if not log_buf or log_buf == "" or tok == "" then return false end
  for w in log_buf:gmatch("%S+") do
    if w == tok then return true end
  end
  return false
end

local function valid_ctc_phrase(ctc, has_db)
  if not has_db then return false end
  local has_scp_call = false
  local tok_cnt = 0
  for w in ctc:gmatch("%S+") do
    tok_cnt = tok_cnt + 1
    if is_dit_noise(w) then return false end
    local base = split_portable(w)
    if cw.has_call_shape(base) and cw.in_scp(base) then
      has_scp_call = true
    elseif not cw.is_abbrev(w) and not w:match("^%d%d?%d?$") then
      return false
    end
  end
  return tok_cnt >= 2 and has_scp_call
end

local function arb_score(c, ref_cost)
  local s = 0.0
  if c.vit_cost and ref_cost then
    local dv = c.vit_cost - ref_cost
    if dv > 0 then s = s - 1.25 * dv end
  elseif c.is_unlisted_call then
    s = s - ((ref_cost and ref_cost > 1.35) and 0.30 or 0.50)
  else
    s = s - 1.85
  end
  local p = math.min(1.0, math.max(1e-4, c.ctc_prob or 0.25))
  s = s + 0.90 * math.log(p)
  if c.fd == 1 then s = s - 0.70
  elseif c.fd == 2 then s = s - 1.15
  elseif c.fd >= 3 then s = s - 2.20 * c.fd end
  if c.in_scp then s = s + 2.35 end
  if c.is_runner then s = s + 1.40
  elseif c.in_log then s = s + 1.10 end
  return s
end

function pick_token(ctx)
  local vit = ctx.vit_tok or ""
  if vit == "" then return nil end
  if vit == "SNN" or vit == "VNN" or vit == "HNN" then return "5NN" end

  local ref = ctx.vit_cost or 0.0
  local ctc = ctx.ctc_tok or ""
  local conf = ctx.ctc_conf or 0.0
  local has_db = cw.has_db()
  local vit_has_space = vit:find(" ", 1, true) ~= nil
  local vit_norm = vit_has_space and vit:gsub(" ", "") or vit
  local v_base, v_suf = split_portable(vit_norm)
  local v_call = not vit_has_space and cw.has_call_shape(v_base)

  local log_buf = ctx.log_buf or ""
  local after_de = log_buf:match("DE%s*$") ~= nil
  local after_tu = log_buf:match("TU%s*$") ~= nil
  local defer_short_de = after_de and v_call and #v_base == 4

  -- Snap corrupted post-TU or glued TU<call> sign-off callsigns using CTC substring or runner_call/log_buf
  if not after_de then
    local refs = { ctx.runner_call or "", ctx.last_call or "" }
    for w in log_buf:gmatch("%S+") do
      local wb = split_portable(w)
      if #wb >= 4 and cw.has_call_shape(wb) and (not has_db or cw.in_scp(wb)) then
        refs[#refs + 1] = wb
      end
    end
    local tu_pfx, call_w, rest = "", nil, ""
    if after_tu then
      call_w, rest = vit:match("^(%S+)(.*)$")
    else
      local sp_w, sp_rest = vit:match("^TU%s+(%S+)(.*)$")
      if sp_w then
        tu_pfx = "TU "
        call_w = sp_w
        rest = sp_rest
      else
        local glued_w, glued_rest = vit:match("^TU(%S+)(.*)$")
        if glued_w then
          tu_pfx = "TU "
          call_w = glued_w
          rest = glued_rest
        end
      end
    end
    if call_w then
      local core_w, tail_d = call_w:match("^([A-Z0-9/]+%a)(%d)$")
      if core_w and #core_w >= 4 then
        call_w = core_w
        rest = " " .. tail_d .. (rest or "")
      end
      local call_in_scp = has_db and cw.has_call_shape(call_w) and cw.in_scp(call_w)
      if not call_in_scp and #call_w >= 4 and #call_w <= 7 and not cw.is_abbrev(call_w) and call_w:match("^[A-Z0-9/]+$") then
        if has_db and cw.has_call_shape(call_w) then
          local sug = cw.scp_suggest(call_w)
          if sug and sug ~= "" and cw.has_call_shape(sug) then
            return tu_pfx .. sug .. (rest or "")
          end
        end
        if has_db and ctc ~= "" and conf >= 0.85 then
          for len = 6, 4, -1 do
            for i = 1, #ctc - len + 1 do
              local sub = ctc:sub(i, i + len - 1)
              if sub ~= call_w and cw.has_call_shape(sub) and cw.in_scp(sub)
                  and math.abs(#sub - #call_w) <= 1
                  and cw.morse_dist(call_w, sub) <= 2 then
                return tu_pfx .. sub .. (rest or "")
              end
            end
          end
        end
        for _, rcall in ipairs(refs) do
          local r_base = split_portable(rcall)
          if r_base ~= "" and r_base ~= call_w and cw.has_call_shape(r_base) then
            local ctc_has_ref = (ctc ~= "" and conf >= 0.80 and ctc:find(r_base, 1, true) ~= nil)
            local dist_ok = (math.abs(#r_base - #call_w) <= 1 and cw.morse_dist(call_w, r_base) <= 2)
            if ctc_has_ref or dist_ok then
              return tu_pfx .. r_base .. (rest or "")
            end
          end
        end
      end
    end
  end

  local ctc_disagrees = (ctc ~= "" and not ctc:find(" ", 1, true) and ctc ~= vit_norm and conf >= 0.65)
  local cands = {{
    tok = v_base,
    suf = v_suf,
    vit_cost = ref,
    ctc_prob = (not vit_has_space and ctc == vit_norm) and conf or (ctc_disagrees and 0.08 or 0.25),
    fd = 0,
    in_scp = not vit_has_space and has_db and cw.in_scp(v_base),
    is_runner = not vit_has_space and ctx.runner_call ~= "" and v_base == ctx.runner_call,
    in_log = not vit_has_space and token_in_log(log_buf, v_base),
  }}

  if ctc ~= "" and ctc:find(" ", 1, true) then
    if not cands[1].in_scp and not ctx.qrm_collision and conf >= 0.72
        and valid_ctc_phrase(ctc, has_db) then
      local ctc_norm = ctc:gsub(" ", "")
      if cw.morse_dist(vit_norm, ctc_norm) <= 3 then
        return ctc
      end
    end
    if has_db and not cands[1].in_scp and conf >= 0.80 then
      for w in ctc:gmatch("%S+") do
        local c_base, c_suf = split_portable(w)
        if #c_base >= 4 and cw.has_call_shape(c_base) and cw.in_scp(c_base) then
          local fd = cw.morse_dist(v_base, c_base)
          if fd <= 3 or #v_base <= 4 then
            cands[#cands + 1] = {
              tok = c_base,
              suf = (c_suf ~= "") and c_suf or v_suf,
              vit_cost = ref + 0.25,
              ctc_prob = conf,
              fd = (fd <= 2) and fd or 1,
              in_scp = true,
              is_runner = ctx.runner_call ~= "" and c_base == ctx.runner_call,
              in_log = token_in_log(log_buf, c_base),
            }
            break
          end
        end
      end
    end
  end

  -- Rescue high-confidence CTC callsign glued to a clipped RST/exchange tail when Viterbi has high cost
  if has_db and not cands[1].in_scp and ref >= 4.0 and ctc ~= ""
      and not ctc:find(" ", 1, true) and conf >= 0.85 and #ctc >= 5 and #ctc <= 9 then
    for clen = math.min(6, #ctc - 1), 4, -1 do
      local pfx = ctc:sub(1, clen)
      local tail = ctc:sub(clen + 1)
      if cw.has_call_shape(pfx) and cw.in_scp(pfx)
          and (tail == "5NN" or tail == "ENN" or tail == "599" or tail == "NE" or tail == "NN") then
        return pfx .. v_suf .. " 5NN"
      elseif cw.has_call_shape(pfx) and cw.in_scp(pfx) and #tail <= 2 then
        return pfx .. v_suf
      end
    end
  end

  if ctc ~= "" and not ctc:find(" ", 1, true)
      and not is_dit_noise(ctc) then
    local c_base, c_suf = split_portable(ctc)
    local c_scp = has_db and cw.in_scp(c_base)
    local c_call = cw.has_call_shape(c_base)
    local fd = cw.morse_dist(v_base, c_base)
    local allowed
    if vit_has_space then
      allowed = ((c_scp and conf >= 0.70)
          or (c_call and conf >= 0.65))
          and fd <= 2
    elseif cands[1].in_scp then
      allowed = (c_scp and conf >= 0.78 and #c_base >= #v_base and fd <= 1 and ref > 0.45)
    else
      local scp_min = defer_short_de and 0.85 or 0.55
      allowed = (
        (c_scp and conf >= scp_min)
        or (cw.is_abbrev(c_base) and not v_call and conf >= 0.65)
        or (c_call and conf >= 0.72)
      ) and (not v_call or fd <= 2 or conf >= 0.85)
    end
    local unlisted_call = (not vit_has_space and not c_scp and c_call
        and #c_base >= 5 and conf >= 0.88 and fd <= 1
        and not defer_short_de)
    if allowed and (c_base ~= v_base or (c_suf ~= "" and c_suf ~= v_suf)) then
      cands[#cands + 1] = {
        tok = c_base,
        suf = (c_suf ~= "") and c_suf or v_suf,
        vit_cost = c_scp and (ref + 0.25) or nil,
        ctc_prob = conf,
        fd = fd,
        in_scp = c_scp,
        is_unlisted_call = unlisted_call,
        is_runner = ctx.runner_call ~= "" and c_base == ctx.runner_call,
        in_log = token_in_log(log_buf, c_base),
      }
    end
  end
  -- Lua-owned repeat-callsign consensus (replaces C resolve_repeat_callsign in --nn mode)
  if not vit_has_space and not cands[1].in_scp and is_call_loose(v_base) then
    local refs = { ctx.runner_call or "", ctx.last_call or "" }
    for _, rcall in ipairs(refs) do
      local r_base = split_portable(rcall)
      if r_base ~= "" and r_base ~= v_base and cw.has_call_shape(r_base)
          and not (after_de and r_base == ctx.runner_call) then
        local r_scp = has_db and cw.in_scp(r_base)
        local ldiff = math.abs(#r_base - #v_base)
        local fd = cw.morse_dist(v_base, r_base)
        local max_fd = r_scp and 3 or 1
        if ldiff <= (r_scp and 1 or 0) and fd >= 1 and fd <= max_fd then
          cands[#cands + 1] = {
            tok = r_base,
            suf = v_suf,
            vit_cost = ref + 0.25,
            ctc_prob = (ctc == r_base and conf >= 0.40) and conf or 0.30,
            fd = (fd <= 2) and fd or 2,
            in_scp = r_scp,
            is_runner = ctx.runner_call ~= "" and r_base == ctx.runner_call,
            in_log = token_in_log(log_buf, r_base),
          }
          break
        end
      end
    end
  end

  if vit_has_space and has_db then
    local changed_sp = false
    local out_words = {}
    for w in vit:gmatch("%S+") do
      local wb, ws = split_portable(w)
      if is_call_loose(wb) and not cw.in_scp(wb) then
        local sug = cw.scp_suggest(wb)
        if sug and sug ~= wb and cw.has_call_shape(sug) and cw.morse_dist(wb, sug) <= 2 then
          out_words[#out_words + 1] = sug .. ws
          changed_sp = true
        else
          out_words[#out_words + 1] = w
        end
      else
        out_words[#out_words + 1] = w
      end
    end
    if changed_sp then
      return table.concat(out_words, " ")
    end
  end

  local snr = ctx.snr_db or 0.0
  local weak_or_qrm = ctx.qrm_collision or (snr > 0.0 and snr < 4.5)
  if not vit_has_space and has_db and not cands[1].in_scp and is_call_loose(v_base) then
    local nbr = cw.scp_suggest(v_base)
    if #v_base == #ctc + 1 and #ctc >= 4 and conf >= 0.85 and v_base:sub(3) == ctc:sub(2) then
      local cand_call = v_base:sub(1, 1) .. ctc
      if cand_call ~= v_base and cw.has_call_shape(cand_call) then
        return cand_call .. v_suf
      end
    end
    if nbr and nbr ~= v_base and cw.has_call_shape(nbr)
        and not is_dit_noise(nbr)
        and (#cands < 2 or nbr ~= cands[2].tok) then
      local fd = cw.morse_dist(v_base, nbr)
      local ctc_agrees = ((ctc == nbr and conf >= 0.40)
          or (#ctc >= 4 and conf >= 0.85 and nbr:sub(-#ctc) == ctc))
      local hq_1elem = (fd == 1 and nbr:sub(-2) == "HQ"
          and (snr <= 0.0 or snr >= 4.0))
      local max_nbr_fd = (after_tu or log_buf:match("TEST%s*$")) and 3 or 2
      local allow_nbr = ctc_agrees
          or hq_1elem
          or (not defer_short_de and fd <= max_nbr_fd)
      if fd >= 1 and allow_nbr then
        cands[#cands + 1] = {
          tok = nbr, suf = v_suf, vit_cost = ref + 0.35,
          ctc_prob = ctc_agrees and conf or 0.25, fd = fd, in_scp = true,
          is_runner = ctx.runner_call ~= "" and nbr == ctx.runner_call,
          in_log = token_in_log(log_buf, nbr),
        }
      end
    end
  end

  local best, best_s = 1, arb_score(cands[1], ref)
  for i = 2, #cands do
    local s = arb_score(cands[i], ref)
    if s > best_s then best, best_s = i, s end
  end
  if best == 1 then return nil end
  if v_call and not cw.has_call_shape(cands[best].tok) then return nil end
  return cands[best].tok .. (cands[best].suf or v_suf)
end

function extract_spots(ctx)
  local hits = common.extract_spots(ctx)
  local runner = ctx.runner_call or ""
  local filtered = {}
  for i = 1, #hits do
    local h = hits[i]
    local is_run_tag = (h.tag == "TEST" or h.tag == "CQ")
    if h.tag ~= "S&P" and not h.near_check and
        (h.tag == "TEST" or (runner ~= "" and h.call == runner and is_run_tag) or
         (runner == "" and h.tag == "CQ")) then
      filtered[#filtered + 1] = h
    end
  end
  return filtered
end

function should_online_verify(base)
  return common.should_online_verify(base)
end

function filter_online_spot(ctx)
  return common.filter_online_spot(ctx)
end
