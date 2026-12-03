#!/bin/bash
# Fetch style tags + difficulty owners for every training beatmapset from the osu! API (about 13 h at 50/min).
# Resumable: each set is cached once; resubmit to continue. Then: python -m src.v3.data.osu_api join $V3_DATA_ROOT
# Needs ~/.config/osu-gen/osu-api.json ({"client_id": ..., "client_secret": "..."}, chmod 600).
#SBATCH --job-name=v3-osuapi
#SBATCH --partition=main
#SBATCH --account=general
#SBATCH --exclude=gpuk[001-018],halk[0001-0159]
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=20:00:00
#SBATCH --requeue
#SBATCH --output=/scratch/asj102/osu_project/logs/v3-osuapi-%j.log
set -euo pipefail
source "$SLURM_SUBMIT_DIR/scripts/amarel/v3/common.sh"
python -m src.v3.data.osu_api crawl "$V3_DATA_ROOT" --per-minute "${OSU_API_PER_MINUTE:-50}"
python -m src.v3.data.osu_api join "$V3_DATA_ROOT"
