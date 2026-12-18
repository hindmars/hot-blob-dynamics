#!/bin/zsh
# Extra T_bg scans (0.85, 0.95, 0.97, 0.99) for the R_max formula: FL and gl_sc,
# T_pk = 10, walls a = 1, both geometries, 10 eV - 10 keV (13 energies).
PY=/opt/miniconda3/envs/pttools/bin/python
mkdir -p logs_hi
jobs_list=()
for tb in 0.99 0.97 0.95 0.85; do
 for eos in normal gl_sc; do
   jobs_list+=("$PY fld_slab_scan.py --tpeak 10 --tbg $tb --wall 1.048 --eos $eos --nq 13 --qmin 0.00299201 --qmax 2.99201 > logs_hi/col_${eos}_${tb}.log 2>&1")
   jobs_list+=("$PY fld_rmax_scan.py --compare --tpeak 10 --tbg $tb --wall 1.048 --eos $eos --nq 13 --qmin 0.00313493 --qmax 3.13493 > logs_hi/sph_${eos}_${tb}.log 2>&1")
 done
done
printf '%s\n' "${jobs_list[@]}" | xargs -P 7 -I{} zsh -c '{}'
echo ALL DONE
