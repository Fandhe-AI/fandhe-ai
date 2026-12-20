#!/usr/bin/env bash
# #5288 のビルド（Mac mini 側。PROCEDURE.txt の 2.）。使い方: build.sh <作業先ディレクトリ>
# - 前提: <作業先>/src に試作ブランチの git archive と、この手順のディレクトリ（docs/perf/logs/train-c3-breakdown-4701/proto-bwd-kernels-5288/）を展開済み。
# - hw-lock（$HOME/work/.fandhe-hw-lock。owner claude-5288-build）を取ってビルドし、終わったら放す。
# - 2 バイナリ（plain＝パッチなし・split＝split.patch）を同じ src から順に作り、当てたパッチは戻す。
set -u
export PATH=$HOME/.cargo/bin:$PATH
B=$1; S=$B/src; OUT=$B/out; HERE=$S/docs/perf/logs/train-c3-breakdown-4701/proto-bwd-kernels-5288
mkdir -p "$OUT" "$B/bin"; LOG=$OUT/build.log
log() { echo "$(date -u +%FT%TZ) $*" | tee -a "$LOG"; }
LOCK=$HOME/work/.fandhe-hw-lock; OWNER="claude-5288-build"; i=0
while ! mkdir "$LOCK" 2>/dev/null; do
  i=$((i+1)); [ $i -ge 720 ] && { log "ABORT lock busy"; exit 4; }; sleep 10
done
echo "$OWNER $(date -u +%FT%TZ)" >"$LOCK/owner"; log "lock acquired"
release() { if [ "$(cut -d' ' -f1 "$LOCK/owner" 2>/dev/null)" = "$OWNER" ]; then rm -f "$LOCK/owner"; rmdir "$LOCK" && log "lock released"; fi; }
trap release EXIT; trap 'log signal; exit 9' HUP INT TERM
build() { # name patch...
  local name=$1; shift; local p
  for p in "$@"; do ( cd "$S" && patch -p1 <"$HERE/$p" >/dev/null ) || { log "ABORT patch $p"; exit 7; }; done
  ( cd "$S" && cargo build --release --locked -p fandhe-ai --example c3_train_breakdown >"$OUT/build-$name.log" 2>&1 ) || { log "ABORT build $name"; exit 7; }
  mkdir -p "$B/bin/$name" && cp "$S/target/release/examples/c3_train_breakdown" "$B/bin/$name/c3_train_breakdown"
  for p in "$@"; do ( cd "$S" && patch -R -p1 <"$HERE/$p" >/dev/null ) || { log "ABORT unpatch $p"; exit 7; }; done
  log "built $name"
}
build plain; build split split.patch
{ for b in plain split; do echo "$(shasum -a 256 "$B/bin/$b/c3_train_breakdown" | cut -d' ' -f1)  c3_train_breakdown ($b)"; done
  for f in split.patch rec.sh.patch kernels_5288.py driver.sh build.sh; do [ -f "$HERE/$f" ] && echo "$(shasum -a 256 "$HERE/$f" | cut -d' ' -f1)  $f"; done; } >"$OUT/bin-sha256.txt"
echo done >"$OUT/BUILD_DONE"; log "BUILD DONE"
