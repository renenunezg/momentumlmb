BEGIN;

-- Form on the LMB player and prospect cards (backend/players/form.py). The ratings publish and the prospect board
-- write it with every row, and `python -m backend.players.run form --write` refreshes it on the published rows.
ALTER TABLE lmb.player_ratings ADD COLUMN IF NOT EXISTS form numeric;
ALTER TABLE lmb.prospects ADD COLUMN IF NOT EXISTS form numeric;

COMMENT ON COLUMN lmb.player_ratings.form IS
  'Run value per 100 PA over a batter''s last 10 games minus his season rate. Pitchers (pos SP or RP) per 100 batters faced, sign flipped so positive is hot: starters over their last 3 appearances, relievers over their last 5 or as many more as it takes to reach 20 batters faced. Run values are the WAR ledger''s park- and month-adjusted linear weights (pitchers with balls in play at their expected value). The row''s season, anchored on his own games; null when the window would be his whole season.';
COMMENT ON COLUMN lmb.prospects.form IS
  'Run value per 100 PA over a hitter''s last 10 LMB games minus his LMB season rate. Pitchers per 100 batters faced, sign flipped so positive is hot: starters over their last 3 LMB appearances, relievers over their last 5 or as many more as it takes to reach 20 batters faced. Run values are the WAR ledger''s park- and month-adjusted linear weights (pitchers with balls in play at their expected value). The board''s snapshot season, anchored on his own games; null when the window would be his whole LMB season or he played no LMB games.';

NOTIFY pgrst, 'reload schema';

COMMIT;
