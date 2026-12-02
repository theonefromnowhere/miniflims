#!/usr/bin/env bash
#SBATCH --job-name=mf-abacus-mock
#SBATCH --partition=htc
#SBATCH --time=0-06:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --licenses=sps
#
# HOD mock of an AbacusPNG box (efondi's halo catalogues, M >= 3e12 Msun/h), gridded
# for configs/abacus_*. Submit from the repo:
#
#   cd /sps/euclid/Users/$USER/miniflims && sbatch --output=data/abacus/mock-%j.out cluster/slurm/abacus_dense_mock.sh
#   sbatch --output=data/abacus/mock-%j.out --export=ALL,SIM=Abacus_pngbase_c300_ph000,TAG=c300_ph000_m13,FNL=30,LOGMMIN=13.0,NS=64 \
#       cluster/slurm/abacus_dense_mock.sh
#
# HOD: a central in every halo above M_min, Zheng-type satellites with M_0 = M_min,
# M_1' = 17 M_min, alpha = 1.
#   default (LOGMMIN unset): every catalogue halo (step at 10^12.45, below the 3e12
#            cut), M_0 = 3e12, M_1' = 17 x 3e12 -> data/abacus/<TAG>_all3e12_<n>.npz
#   LOGMMIN=x: step at 10^x, M_0 = 10^x, M_1' = 17 x 10^x   -> data/abacus/<TAG>_<n>.npz
# Same seed for every mesh, so all grids hold the same galaxies. Cosmology: Abacus
# c000 (cb), shared by the PNG boxes (same particle mass).
# Abacus f_NL (local), from the low-k halo bias: c000 0, c300 +30, c301 -30, c302 +100, c303 -100.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
set +u
source cluster/activate.sh >/dev/null
set -u
export JAX_PLATFORMS=cpu PYTHONUNBUFFERED=1  # CPU node: skip the CUDA plugin; live log

SIM="${SIM:-Abacus_pngbase_c302_ph000}"
TAG="${TAG:-c302_ph000}"
FNL="${FNL:-100}"
NS="${NS:-64 128}"
SRC="/sps/euclid/Users/efondi/abacus_png/$SIM"
if [ -z "${LOGMMIN:-}" ]; then
    HOD='{"log_mmin": 12.45, "sigma_logm": 0.005, "log_m0": 12.4771, "log_m1p": 13.7076, "alpha": 1.0}'
    SUFFIX="_all3e12"
else
    HOD=$(python -c "import json, math; x = float('$LOGMMIN'); print(json.dumps(dict(log_mmin=x, sigma_logm=0.005, log_m0=x, log_m1p=x + math.log10(17.0), alpha=1.0)))")
    SUFFIX=""
fi
mkdir -p data/abacus
echo "$SIM  f_NL = $FNL  HOD $HOD"

for n in $NS; do
    echo "=== $SIM -> ${n}^3"
    python scripts/make_hod_mock.py "$SRC/halos_z0.300.npz" --hod-params "$HOD" \
        --sigma8 0.8114 --omega-m 0.3138 --cosmology 0.6736,0.0493,0.9649 --seed 1 \
        -c "configs/abacus_c302_all3e12_${n}_stdp.yaml" --matter-cube "$SRC/df_m_256_z0.300.npy" \
        --truth-png "$FNL" -o "data/abacus/${TAG}${SUFFIX}_${n}.npz"
done
