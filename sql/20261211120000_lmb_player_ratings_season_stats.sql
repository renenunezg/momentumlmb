BEGIN;

-- The season stat line on the LMB player cards (backend/players/stat_lines.py), written with every row by the
-- ratings publish.
ALTER TABLE lmb.player_ratings ADD COLUMN IF NOT EXISTS season_stats jsonb;

COMMENT ON COLUMN lmb.player_ratings.season_stats IS
  'The row''s regular-season LMB line from the Stats API, for the card''s role (pos SP or RP pitching, else hitting). Hitters: g, pa, ab, h, d2, d3, hr, r, rbi, sb, cs, bb, hbp, so, sf. Pitchers: g, gs, w, l, sv, bf, outs, h, er, hr, bb, hbp, so, and fip (on the season''s league ERA scale, 2 decimals). Null when the Stats API lists no line for him.';

NOTIFY pgrst, 'reload schema';

COMMIT;
