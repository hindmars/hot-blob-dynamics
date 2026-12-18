#!/bin/zsh
# T_pk = 30 versions of the 6.8 um slab scans (a = 1 only), 10 eV - 10 keV.
PY=/opt/miniconda3/envs/pttools/bin/python
mkdir -p logs_sf
jobs_list=()
for eos in ${EOSLIST:-gl_sc}; do
 for tb in 0.7 0.8 0.9; do
   w=1.048
   jobs_list+=("$PY fld_slab_scan.py --tpeak 30 --tbg $tb --wall $w --eos $eos --nq 13 --qmin 0.00299201 --qmax 2.99201 > logs_sf/col30_${eos}_${tb}.log 2>&1")
   jobs_list+=("$PY fld_rmax_scan.py --compare --tpeak 30 --tbg $tb --wall $w --eos $eos --nq 13 --qmin 0.00313493 --qmax 3.13493 > logs_sf/sph30_${eos}_${tb}.log 2>&1")
 done
done
printf '%s\n' "${jobs_list[@]}" | xargs -P 7 -I{} zsh -c '{}'
echo ALL DONE
