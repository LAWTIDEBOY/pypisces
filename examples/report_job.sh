#!/bin/bash
# Assessment report of a run in a batch job (SLURM): every notebook executed, HTML pages and index.html.
#SBATCH --job-name=pypisces-report
#SBATCH --time=04:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --output=pypisces_report_%j.log

source activate pypisces              # or: conda activate pypisces / source ~/venvs/pypisces/bin/activate
RUN=/scratch/$USER/run42              # outputs of the run
MESH=/scratch/$USER/mesh_mask.nc

pypisces-report --run "$RUN" --mesh "$MESH" --years 2000 2009 --label run42 \
                --out "$RUN/pypisces_report"
# with a second run (adds the comparison notebook):
#   pypisces-report --run "$RUN" --mesh "$MESH" --run-b /scratch/$USER/run41 --label-b run41 --out report_42_vs_41
