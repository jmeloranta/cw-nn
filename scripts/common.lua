-- Shared token helpers for CWSkimmer Lua profiles.

local M = {}

function M.split_portable(tok)
  local base, suf = tok:match("^([^/]+)(/.*)$")
  if base then
    return base, suf
  end
  return tok, ""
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

return M
