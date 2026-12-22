-- Raw / pass-through profile for CWSkimmer (--lua scripts/raw.lua).
-- Disables all Lua token rewriting, spot extraction, and HamDB verification,
-- and sets general beam mode to avoid MASTER.SCP callsign substitution.

if cw and cw.set_beam_mode then
  cw.set_beam_mode("general")
end

-- Return nil so C keeps the raw Viterbi token untouched
function pick_token(ctx)
  return nil
end

-- Return an empty table so no DX spots are emitted
function extract_spots(ctx)
  return {}
end

-- Disable background HamDB lookups
function should_online_verify(base)
  return false
end

function filter_online_spot(ctx)
  return false
end
