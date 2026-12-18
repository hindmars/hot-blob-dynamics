#!/bin/zsh
# Superfluid-EOS scans for the 6.8 um slab, 10 eV - 10 keV (13 energies),
# T_pk = 10, T_bg = 0.7/0.8/0.9, walls a = 1, 2 (wall = a d/l_c), both geometries.
PY=/opt/miniconda3/envs/pttools/bin/python
mkdir -p logs_sf
jobs_list=()
for eos in gl_wc gl_sc bcs; do
 for tb in 0.7 0.8 0.9; do
  for w in 1.048 2.096; do
   jobs_list+=("$PY fld_slab_scan.py --tpeak 10 --tbg $tb --wall $w --eos $eos --nq 13 --qmin 0.00299201 --qmax 2.99201 > logs_sf/col_${eos}_${tb}_${w}.log 2>&1")
   jobs_list+=("$PY fld_rmax_scan.py --compare --tpeak 10 --tbg $tb --wall $w --eos $eos --nq 13 --qmin 0.00313493 --qmax 3.13493 > logs_sf/sph_${eos}_${tb}_${w}.log 2>&1")
  done
 done
done
printf '%s\n' "${jobs_list[@]}" | xargs -P 7 -I{} zsh -c '{}'
echo ALL DONE
