#!/bin/bash
# Final small style-steering run for the report.
# One GPU, sequential languages, no concurrent sbatch jobs.
#SBATCH --job-name=style-final
#SBATCH --partition=u22
#SBATCH --account=research
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=6G
#SBATCH --time=06:00:00
#SBATCH --exclude=gnode011
#SBATCH --output=/home2/manoj.pentakota/logs/style-final-%j.out

set -x
source /home2/manoj.pentakota/venvs/sas312/bin/activate
cd /home2/manoj.pentakota/Controlled-Generation-Study/sas-e2
export PYTHONUNBUFFERED=1

for lang in en hi te; do
  extra=""
  if [ "$lang" != "en" ]; then
    extra="--min-new-tokens 60"
  fi
  echo "===== FINAL $lang ====="
  python scripts/style_study.py run --lang "$lang" --layer 18 \
    --prompts 20 --alphas 4 --random-seeds 3 --random-alpha 4 \
    --max-new-tokens 128 --batch-size 6 $extra \
    --out "artifacts/style/final_${lang}" || echo "FAILED final_${lang}"
done
