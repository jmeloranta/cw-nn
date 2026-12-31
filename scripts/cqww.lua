-- CQ WW CW profile (--lua scripts/cqww.lua).
-- Wraps scripts/contest.lua with soft CQ zone (1..40) prefix cross-checks
-- and secondary exchange fallback when MASTER.SCP misses a callsign.
-- Duplicate and worked-station spot suppression remain in C (spots.c).

local common = require("common")
require("contest")
local base_pick = pick_token

local CUT_DIGIT = {
  T = "0", O = "0", A = "1", U = "2", V = "3",
  ["4"] = "4", E = "5", ["6"] = "6", B = "7", D = "8", N = "9",
}

local RST_TOK = {
  ["5NN"] = true, ["599"] = true, ENN = true, HNN = true, SNN = true, VNN = true,
}

local POST_RST_WORDS = {
  TU = true, DE = true, R = true, RR = true, K = true,
  BK = true, AR = true, SK = true, ["73"] = true, TEST = true, CQ = true,
}

local GENERIC_SUFFIX = {
  P = true, M = true, MM = true, AM = true, QRP = true,
  A = true, B = true, L = true, LH = true,
}

-- Allowed CQ zones (1..40) by longest matching prefix (3 -> 2 -> 1 chars).
local PREFIX_ZONES = {
  -- North America, Alaska & Greenland (Zones 1..6, 40)
  KL7 = { [1] = true }, KL = { [1] = true }, AL = { [1] = true },
  NL = { [1] = true }, WL = { [1] = true },
  VE = { [1] = true, [2] = true, [3] = true, [4] = true, [5] = true },
  VA = { [1] = true, [2] = true, [3] = true, [4] = true, [5] = true },
  VO = { [2] = true, [5] = true }, VY = { [1] = true, [5] = true },
  K = { [3] = true, [4] = true, [5] = true },
  N = { [3] = true, [4] = true, [5] = true },
  W = { [3] = true, [4] = true, [5] = true },
  AA = { [3] = true, [4] = true, [5] = true },
  AB = { [3] = true, [4] = true, [5] = true },
  AC = { [3] = true, [4] = true, [5] = true },
  AD = { [3] = true, [4] = true, [5] = true },
  AE = { [3] = true, [4] = true, [5] = true },
  AF = { [3] = true, [4] = true, [5] = true },
  AG = { [3] = true, [4] = true, [5] = true },
  AH = { [31] = true }, KH7 = { [31] = true }, NH7 = { [31] = true }, WH7 = { [31] = true },
  AI = { [3] = true, [4] = true, [5] = true },
  AJ = { [3] = true, [4] = true, [5] = true },
  AK = { [3] = true, [4] = true, [5] = true },
  XE = { [6] = true }, XF = { [6] = true }, ["6D"] = { [6] = true },
  OX = { [40] = true }, TF = { [40] = true }, JW = { [40] = true },

  -- Central America & Caribbean (Zones 7..9)
  TG = { [7] = true }, TI = { [7] = true }, YN = { [7] = true },
  HP = { [7] = true }, HR = { [7] = true }, YS = { [7] = true },
  V3 = { [7] = true },
  KP4 = { [8] = true }, WP4 = { [8] = true }, NP4 = { [8] = true },
  KP2 = { [8] = true }, CM = { [8] = true }, CO = { [8] = true },
  HI = { [8] = true }, ["6Y"] = { [8] = true }, ZF = { [8] = true },
  VP5 = { [8] = true }, C6 = { [8] = true }, VP2 = { [8] = true },
  ["8P"] = { [8] = true }, J3 = { [8] = true }, J6 = { [8] = true },
  J7 = { [8] = true }, J8 = { [8] = true }, V2 = { [8] = true },
  FG = { [8] = true }, FM = { [8] = true }, FS = { [8] = true },
  PJ2 = { [9] = true }, PJ4 = { [9] = true }, P4 = { [9] = true },
  ["9Y"] = { [9] = true },

  -- South America (Zones 9..13)
  HK = { [9] = true }, YV = { [9] = true }, ["8R"] = { [9] = true },
  PZ = { [9] = true }, FY = { [9] = true },
  HC = { [10] = true }, OA = { [10] = true }, CP = { [10] = true },
  PY = { [11] = true }, PP = { [11] = true }, PQ = { [11] = true },
  PR = { [11] = true }, PS = { [11] = true }, PT = { [11] = true },
  PU = { [11] = true }, PV = { [11] = true }, PW = { [11] = true },
  ZP = { [11] = true },
  CE = { [12] = true }, XQ = { [12] = true },
  LU = { [13] = true }, LW = { [13] = true }, CX = { [13] = true },
  VP8 = { [13] = true },

  -- Europe (Zones 14..16, 20)
  G = { [14] = true }, M = { [14] = true }, ["2E"] = { [14] = true },
  GM = { [14] = true }, GW = { [14] = true }, GI = { [14] = true },
  EI = { [14] = true }, F = { [14] = true }, TM = { [14] = true },
  DL = { [14] = true }, DA = { [14] = true }, DB = { [14] = true },
  DC = { [14] = true }, DD = { [14] = true }, DF = { [14] = true },
  DG = { [14] = true }, DH = { [14] = true }, DJ = { [14] = true },
  DK = { [14] = true }, DM = { [14] = true }, DO = { [14] = true },
  PA = { [14] = true }, PB = { [14] = true }, PC = { [14] = true },
  PD = { [14] = true }, PE = { [14] = true }, ON = { [14] = true },
  LX = { [14] = true }, HB = { [14] = true }, OE = { [15] = true },
  EA = { [14] = true }, EB = { [14] = true }, EC = { [14] = true },
  CT = { [14] = true }, OZ = { [14] = true }, LA = { [14] = true },
  SM = { [14] = true }, SA = { [14] = true },
  OH0 = { [15] = true }, OH = { [15] = true }, OF = { [15] = true },
  OG = { [15] = true }, I = { [15] = true }, IK = { [15] = true },
  IZ = { [15] = true }, IU = { [15] = true }, SP = { [15] = true },
  SN = { [15] = true }, SO = { [15] = true }, SQ = { [15] = true },
  OK = { [15] = true }, OL = { [15] = true }, OM = { [15] = true },
  HA = { [15] = true }, HG = { [15] = true }, S5 = { [15] = true },
  ["9A"] = { [15] = true }, E7 = { [15] = true }, YU = { [15] = true },
  ["4O"] = { [15] = true }, Z3 = { [15] = true }, ZA = { [15] = true },
  LY = { [15] = true }, YL = { [15] = true }, ES = { [15] = true },
  UR = { [16] = true }, US = { [16] = true }, UT = { [16] = true },
  UU = { [16] = true }, UV = { [16] = true }, UW = { [16] = true },
  UX = { [16] = true }, UY = { [16] = true }, UZ = { [16] = true },
  EU = { [16] = true }, EV = { [16] = true }, EW = { [16] = true },
  ER = { [16] = true },
  UA9 = { [17] = true, [18] = true }, R9 = { [17] = true, [18] = true },
  R8 = { [17] = true, [18] = true }, R0 = { [18] = true, [19] = true },
  UA0 = { [18] = true, [19] = true },
  UA = { [16] = true }, R = { [16] = true },
  YO = { [20] = true }, YP = { [20] = true }, YQ = { [20] = true },
  YR = { [20] = true }, LZ = { [20] = true }, SV = { [20] = true },
  TA = { [20] = true }, ["5B"] = { [20] = true }, ["4X"] = { [20] = true },
  ["4Z"] = { [20] = true }, OD = { [20] = true },

  -- Middle East & Asia (Zones 17, 21..28)
  UN = { [17] = true }, UP = { [17] = true }, UQ = { [17] = true },
  UK = { [17] = true }, EY = { [17] = true }, EZ = { [17] = true },
  EX = { [17] = true },
  HZ = { [21] = true }, ["7Z"] = { [21] = true }, A4 = { [21] = true },
  A6 = { [21] = true }, A7 = { [21] = true }, A9 = { [21] = true },
  ["9K"] = { [21] = true }, YI = { [21] = true }, EP = { [21] = true },
  ["4L"] = { [21] = true }, ["4K"] = { [21] = true }, EK = { [21] = true },
  VU = { [22] = true }, AP = { [22] = true }, ["4S"] = { [22] = true },
  ["9N"] = { [22] = true },
  JT = { [23] = true }, BY0 = { [23] = true },
  BY = { [23] = true, [24] = true }, BA = { [24] = true },
  BD = { [24] = true }, BG = { [24] = true }, BH = { [24] = true },
  BI = { [24] = true }, BV = { [24] = true }, VR = { [24] = true },
  JA = { [25] = true }, JE = { [25] = true }, JF = { [25] = true },
  JG = { [25] = true }, JH = { [25] = true }, JI = { [25] = true },
  JJ = { [25] = true }, JK = { [25] = true }, JL = { [25] = true },
  JM = { [25] = true }, JN = { [25] = true }, JO = { [25] = true },
  JP = { [25] = true }, JQ = { [25] = true }, JR = { [25] = true },
  JS = { [25] = true }, HL = { [25] = true }, DS = { [25] = true },
  HS = { [26] = true }, E2 = { [26] = true }, XV = { [26] = true },
  ["3W"] = { [26] = true }, XU = { [26] = true }, XZ = { [26] = true },
  DU = { [27] = true }, ["4F"] = { [27] = true },
  YB = { [28] = true }, YC = { [28] = true }, YD = { [28] = true },
  YE = { [28] = true }, YF = { [28] = true }, ["9M"] = { [28] = true },
  ["9V"] = { [28] = true }, V8 = { [28] = true },

  -- Oceania & Africa (Zones 29..39)
  VK6 = { [29] = true }, VK = { [29] = true, [30] = true },
  KH6 = { [31] = true }, NH6 = { [31] = true }, WH6 = { [31] = true },
  KH2 = { [27] = true },
  ZL = { [32] = true }, ZM = { [32] = true }, FK = { [32] = true },
  YJ = { [32] = true }, ["3D2"] = { [32] = true }, A3 = { [32] = true },
  EA8 = { [33] = true }, EA9 = { [33] = true }, CT3 = { [33] = true },
  CN = { [33] = true }, ["3V"] = { [33] = true }, ["7X"] = { [33] = true },
  SU = { [34] = true }, ["5A"] = { [34] = true }, ST = { [34] = true },
  ["5N"] = { [35] = true }, ["6W"] = { [35] = true }, ["9G"] = { [35] = true },
  EL = { [35] = true }, TU = { [35] = true }, D4 = { [35] = true },
  ["9Q"] = { [36] = true }, TR = { [36] = true }, TL = { [36] = true },
  TJ = { [36] = true }, D2 = { [36] = true }, ZD7 = { [36] = true },
  ["5H"] = { [37] = true }, ["5Z"] = { [37] = true }, ["5X"] = { [37] = true },
  ET = { [37] = true }, ["9J"] = { [36] = true },
  ZS = { [38] = true }, ZR = { [38] = true }, ZU = { [38] = true },
  V5 = { [38] = true }, A2 = { [38] = true }, Z2 = { [38] = true },
  ["7P"] = { [38] = true }, ["3DA"] = { [38] = true }, C9 = { [37] = true },
  ["5R"] = { [39] = true }, ["3B8"] = { [39] = true }, VQ9 = { [39] = true },
  FR = { [39] = true }, S7 = { [39] = true },
}

local function lookup_exact_prefix(seg)
  local ru_dig = seg:match("^R([0-9])") or seg:match("^R[A-Z]([0-9])") or seg:match("^U[A-I]([0-9])")
  if ru_dig then
    if ru_dig == "8" or ru_dig == "9" then return { [17] = true, [18] = true } end
    if ru_dig == "0" then return { [18] = true, [19] = true } end
    return { [16] = true }
  end
  for len = math.min(3, #seg), 1, -1 do
    local z = PREFIX_ZONES[seg:sub(1, len)]
    if z then return z end
  end
  return nil
end

local function zones_for_call(call)
  if not call or call == "" then return nil end
  if not call:find("/", 1, true) then
    return lookup_exact_prefix(call)
  end
  for seg in call:gmatch("[^/]+") do
    if #seg >= 1 and #seg <= 3 and not GENERIC_SUFFIX[seg] then
      local z = PREFIX_ZONES[seg]
      if z then return z end
    end
  end
  return lookup_exact_prefix(common.split_portable(call))
end

local function parse_zone(tok)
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
  if n and n >= 1 and n <= 40 then return n, s end
  return nil, nil
end

local function after_rst(log_buf)
  if not log_buf or log_buf == "" then return false end
  local last = log_buf:match("(%S+)%s*$")
  return last ~= nil and RST_TOK[last] == true
end

function pick_token(ctx)
  local vit = ctx.vit_tok or ""
  if after_rst(ctx.log_buf) and not POST_RST_WORDS[vit] then
    local call = (ctx.last_call ~= "" and ctx.last_call) or ctx.runner_call
    local allowed = zones_for_call(call)
    if allowed then
      local vz = parse_zone(vit)
      local ctc = ctx.ctc_tok or ""
      local cz, cs = parse_zone(ctc)
      if cz and not POST_RST_WORDS[ctc] and allowed[cz]
          and (not vz or not allowed[vz])
          and (ctx.ctc_conf or 0.0) >= 0.45 then
        return cs
      end
    end
  end
  return base_pick(ctx)
end

local function parse_cqww_exchange(tokens, idx)
  local call = tokens[idx]
  local allowed = zones_for_call(call)
  if not allowed then return "QSO" end
  local t1 = tokens[idx + 1]
  if not t1 then return "QSO" end
  local pfx = t1:sub(1, 3)
  if not RST_TOK[pfx] then return "QSO" end
  local ex = (#t1 > 3) and t1:sub(4, 9) or tokens[idx + 2]
  if not ex or ex == "" or POST_RST_WORDS[ex] then return "QSO" end
  local z, zs = parse_zone(ex)
  if z and allowed[z] then
    return "5NN " .. zs
  end
  return "QSO"
end

function extract_spots(ctx)
  return common.extract_spots(ctx, {
    rst_tokens = RST_TOK,
    exchange_fallback = true,
    parse_exchange = parse_cqww_exchange,
  })
end

function filter_online_spot(ctx)
  if ctx.mode_tag and ctx.mode_tag:match("^5NN %d%d?$") then
    return true
  end
  return common.filter_online_spot(ctx)
end
