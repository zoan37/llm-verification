# Scheduled Live Endpoint Audits (Home-Lab Timer → Static JSON Time-Series)

Run continuous OpenRouter endpoint audits from your always-on home-lab machine (DGX Spark or MacBook Pro M5 Max) with local Tier C referees and zero cloud GPU costs.

## One-command sweep + site rebuild

```bash
cd ~/Documents/GitHub/llm-verification
.venv/bin/python experiments/live_sweep.py --rotate-prompts

# Rebuild zoan.space Live Audit Hub (pure static HTML + JSON feed + timeseries)
.venv/bin/python -m llmverify live-site \
  --reports-dir results/live \
  --html ~/Documents/GitHub/website/llm-verification/live.html \
  --index-out ~/Documents/GitHub/website/llm-verification/live/index.json \
  --timeseries ~/Documents/GitHub/website/llm-verification/live/timeseries.json \
  --zoan-nav --feed-href live/index.json

cp results/live/*.json ~/Documents/GitHub/website/llm-verification/live/
cd ~/Documents/GitHub/website && python3 scripts/sync_nav.py --check
```

## Example `systemd` User Timer (Linux / DGX Spark, every 12h)

`~/.config/systemd/user/lv-live-audit.service`:
```ini
[Unit]
Description=llm-verification scheduled live endpoint audit

[Service]
Type=oneshot
WorkingDirectory=%h/Documents/GitHub/llm-verification
ExecStart=%h/Documents/GitHub/llm-verification/.venv/bin/python experiments/live_sweep.py --rotate-prompts
```

`~/.config/systemd/user/lv-live-audit.timer`:
```ini
[Unit]
Description=Run llm-verification live endpoint audit every 12 hours

[Timer]
OnCalendar=04:00,16:00
Persistent=true

[Install]
WantedBy=timers.target
```

Enable with:
```bash
systemctl --user daemon-reload
systemctl --user enable --now lv-live-audit.timer
```
