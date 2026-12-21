#!/usr/bin/env bash
# Downloads the evaluation and training audio used by Say it Loud (resumable; skips existing files).
# CineAudioDB: real films with stems (evaluation only). DnR v3: synthetic film mixes with stems (training + validation).
# Note: the public DnR v3 mirrors only ship some splits: eng has train/val/test, deu has val/test, inc has test only.
# We therefore map remote splits onto our own: deu training clips come from remote "val" (ids 100+),
# deu validation from remote "test"; inc (Indic) is used for evaluation only for now.
set -u
DATA="${SIL_WORK:-$HOME/Desktop/Projects/sil_work}/data"
P=6
fetch() { # repo path out
  [ -s "$3" ] && return 0
  mkdir -p "$(dirname "$3")"
  curl -sfL --retry 5 -o "$3.part" "https://huggingface.co/datasets/$1/resolve/main/$2" && mv "$3.part" "$3" || rm -f "$3.part"
}
export -f fetch

# 1) CineAudioDB, smaller films; linear mix is rebuilt from the stems.
for f in 02 03 04 05 06 07 08; do
  for s in dialogue music sfx production_mix; do
    echo "disco-eth/cineaudiodb data/film_$f/$s.flac $DATA/cineaudiodb/film_$f/$s.flac"
  done
done | xargs -P $P -n 3 bash -c 'fetch "$@"' _
fetch disco-eth/cineaudiodb films.json "$DATA/cineaudiodb/films.json"
fetch disco-eth/cineaudiodb metadata.csv "$DATA/cineaudiodb/metadata.csv"
echo "cineaudiodb done"

# 2) DnR v3.  list <lang> <remote split> <first id> <count> <local split>
list() {
  for i in $(seq $3 $(($3 + $4 - 1))); do id=$(printf "%06d" $i)
    for s in speech music sfx; do echo "kwatcharasupat/dnr-v3-$1 flac/$2/$id/$s.flac $DATA/dnr/$1/$5/$id/$s.flac"; done
  done
}
{ list eng val 0 16 val; list deu test 0 8 val; list inc test 0 16 val; } | xargs -P $P -n 3 bash -c 'fetch "$@"' _
echo "dnr val done"
{ list eng train 0 150 train; list deu val 100 100 train; } | xargs -P $P -n 3 bash -c 'fetch "$@"' _
echo "dnr train done"
{ list eng train 150 250 train; list deu val 200 150 train; } | xargs -P $P -n 3 bash -c 'fetch "$@"' _
echo "dnr train extra done"
