#!/usr/bin/env bash
# MODI 2026-12-10 (mitwd, MIT-BIH head wd 0.5 / 1 + dropout 0.1): command-line check of the mitwd queue against run_mitbih4.sh (the
# runner is not changed by this batch). Fake tree + fake python that records its arguments: nothing trains, no repository file is
# touched. For every queue line of both stages: it reaches python; --head_wd = the line's HWD (absent when unset); --cls_head_dropout =
# DROP; the last --patch_size = PATCH (32 when unset); --tag = rd_pop_lif_memd_lr0.01_v0_wdx + the expected suffix; --seed = the line's
# seed; (tag, seed) pairs and stdout names all distinct.
# usage (from NSMT/): bash nsmt_flif_v1/classification/scripts/check_mitwd_cmd.sh <scratch dir>
set -u
T=${1:?scratch dir}; T=$(realpath "$T")
R=nsmt_flif_v1/classification/scripts/run_mitbih4.sh; D=nsmt_flif_v1/classification/scripts/mitwd_driver.sh
[ -f "$R" ] || { echo "run from NSMT/"; exit 1; }
rm -rf "$T/fake" "$T/args"; mkdir -p "$T/fake/nsmt_flif_v1/classification/scripts" "$T/args"
S="$T/fake/nsmt_flif_v1/classification/scripts"; FW="$T/fake/nsmt_flif_v1/classification"; cp "$R" "$S/run_mitbih4.sh"
FP="$T/fakepy.sh"; printf '#!/usr/bin/env bash\n[ "$1" = - ] && exit 0\nprintf "%%s\\n" "$@" > "$ARGS_OUT"\nexit 0\n' > "$FP"; chmod +x "$FP"
fail=0; q=0; : > "$T/args/q.names"; : > "$T/args/q.out.names"
for st in 1 2; do
  QF=$T/q$st.txt; QONLY=$QF STAGE=$st bash "$D" > /dev/null || { echo "driver QONLY failed (stage $st)"; fail=1; continue; }
  n=$(grep -c . "$QF"); w=$([ $st = 1 ] && echo 7 || echo 6); [ "$n" -eq "$w" ] || { echo "stage $st queue: $n lines (want $w)"; fail=1; }
  while IFS= read -r line; do
    [[ -z $line ]] && continue; q=$((q+1))
    envpart=${line%%bash *}; argpart=${line##*run_mitbih4.sh }
    read -r -a EV <<<"$envpart"; read -r -a AV <<<"$argpart"
    rm -f "$T/args/q$q"; rm -rf "$FW/log" "$FW/results"
    env "${EV[@]}" PY="$FP" ARGS_OUT="$T/args/q$q" bash "$S/run_mitbih4.sh" "${AV[@]}" 0 > "$T/args/q$q.out" 2>&1
    [ -s "$T/args/q$q" ] || { echo "LINE $q did not reach python: $line"; fail=1; continue; }
    get() { awk -v f="$1" 'p{print; p=0} $0==f{p=1}' "$T/args/q$q" | tail -1; }
    cntf() { grep -cx -- "$1" "$T/args/q$q"; }
    hwd=$(sed -nE 's/.*HWD=([^ ]+).*/\1/p' <<<"$envpart"); drop=$(sed -nE 's/.*DROP=([^ ]+).*/\1/p' <<<"$envpart")
    patch=$(sed -nE 's/.*PATCH=([^ ]+).*/\1/p' <<<"$envpart"); seed=${AV[0]}
    suf="${patch:+_p$patch}${hwd:+_hwd$hwd}${drop:+_hdo$drop}"
    tg=$(get --tag); sd=$(get --seed); pz=$(get --patch_size); hw=$(get --head_wd); dr=$(get --cls_head_dropout)
    bad=""
    [ "$tg" = "rd_pop_lif_memd_lr0.01_v0_wdx$suf" ] || bad="$bad tag=$tg(want rd_pop_lif_memd_lr0.01_v0_wdx$suf)"
    [ "$sd" = "$seed" ] || bad="$bad seed=$sd"
    [ "$pz" = "${patch:-32}" ] || bad="$bad patch=$pz"
    if [ -n "$hwd" ]; then [ "$hw" = "$hwd" ] && [ "$(cntf --head_wd)" = 1 ] || bad="$bad head_wd=$hw"; else [ "$(cntf --head_wd)" = 0 ] || bad="$bad head_wd present"; fi
    if [ -n "$drop" ]; then [ "$dr" = "$drop" ] && [ "$(cntf --cls_head_dropout)" = 1 ] || bad="$bad dropout=$dr"; else [ "$(cntf --cls_head_dropout)" = 0 ] || bad="$bad dropout present"; fi
    so=$(grep -oE 'mitbih_[^ /]*' "$T/args/q$q.out" | head -1)
    echo "$tg seed$sd" >> "$T/args/q.names"; echo "$so" >> "$T/args/q.out.names"
    if [ -n "$bad" ]; then echo "LINE $q FAIL:$bad   [$line]"; fail=1; else echo "LINE $q ok: tag $tg seed $sd patch $pz head_wd ${hw:--} dropout ${dr:--} stdout ${so:-?}"; fi
  done < "$QF"
done
du=$(sort "$T/args/q.names" | uniq -d | wc -l); duo=$(sort "$T/args/q.out.names" | uniq -d | wc -l)
echo "queue: $q lines, $(sort -u "$T/args/q.names" | wc -l) distinct (tag, seed), duplicates $du; stdout names duplicates $duo"
[ "$du" = 0 ] && [ "$duo" = 0 ] || fail=1
[ $fail = 0 ] && echo "ALL PASS" || echo "FAIL"
