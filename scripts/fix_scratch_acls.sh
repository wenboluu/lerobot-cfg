#!/usr/bin/env bash
# fix_scratch_acls.sh
# ---------------------------------------------------------------------------
# 修复 /scratch/wl2707 (VAST NFSv4) 的 ACL：
#   病根：父目录的 OWNER@ 条目缺少继承标志(fd) -> 新建子目录继承不到 owner 权限，
#         owner 权限位塌成 000 -> 你能建目录却写不进新目录(npm/pip/conda EACCES)。
#   修复：给每个目录写入 *生效的* OWNER@ + *可继承的* fd:OWNER@；
#         同时只保留 owner(全权) 与 sw5973(只读)，去掉 GROUP@/EVERYONE@。
#
# 用法:
#   bash fix_scratch_acls.sh --test            # 只在临时目录验证修复有效，不动现有文件
#   bash fix_scratch_acls.sh --dry-run [ROOT]  # 只统计将处理多少目录/文件
#   bash fix_scratch_acls.sh --run     [ROOT]  # 真正执行(默认 ROOT=/scratch/wl2707)
# ---------------------------------------------------------------------------
set -uo pipefail

ROOT="${2:-/scratch/wl2707}"
SW="sw5973@hpc.nyu.edu"
STAMP="$(date +%Y%m%d_%H%M%S)"
LOG="/scratch/wl2707/fix_scratch_acls.${STAMP}.log"

# 目录：本体生效 OWNER@ + 可继承 fd:OWNER@ ；sw5973 只读+遍历(本体+继承)
DIRSPEC="A::OWNER@:rwaDxtTnNcCy
A:fd:OWNER@:rwaDxtTnNcCy
A::${SW}:rxtncy
A:fd:${SW}:rxtncy"

# 文件：OWNER@ 全权(含执行位，保住脚本/二进制可运行) ；sw5973 只读
FILESPEC="A::OWNER@:rwaDxtTnNcCy
A::${SW}:rtncy"

mode="${1:-}"

verify_one() {  # 在 $1 下复现"新目录能否写入"
  local p="$1/__acl_verify_$$" ; rm -rf "$p" 2>/dev/null
  nfs4_setfacl -s "$DIRSPEC" "$1" 2>/dev/null
  mkdir -p "$p/child" || { echo "  [FAIL] mkdir"; return 1; }
  if touch "$p/child/f.txt" 2>/dev/null && mkdir "$p/child/grand" 2>/dev/null \
     && touch "$p/child/grand/deep.txt" 2>/dev/null; then
    echo "  [OK] 新目录可写，且继承到深层"
  else
    echo "  [FAIL] 新目录仍不可写"; rm -rf "$p"; return 1
  fi
  rm -rf "$p"
}

case "$mode" in
  --test)
    T="/scratch/wl2707/__acl_selftest_$$" ; mkdir -p "$T"
    echo "== 在临时目录验证修复逻辑: $T =="
    verify_one "$T"
    rm -rf "$T"
    ;;

  --dry-run)
    echo "== DRY RUN  ROOT=$ROOT =="
    echo -n "目录数: "; find "$ROOT" -xdev -type d 2>/dev/null | wc -l
    echo -n "文件数: "; find "$ROOT" -xdev -type f 2>/dev/null | wc -l
    echo -n "非 wl2707 属主(无法用本账号改ACL): "
    find "$ROOT" -xdev ! -user wl2707 2>/dev/null | wc -l
    ;;

  --run)
    echo "[$(date)] START  ROOT=$ROOT  LOG=$LOG"
    echo "== 1/2 目录(含 ROOT 本身) ==" | tee -a "$LOG"
    find "$ROOT" -xdev -type d -print0 2>>"$LOG" \
      | xargs -0 -P8 -n150 nfs4_setfacl -s "$DIRSPEC" 2>>"$LOG"
    echo "== 2/2 文件 ==" | tee -a "$LOG"
    find "$ROOT" -xdev -type f -print0 2>>"$LOG" \
      | xargs -0 -P8 -n150 nfs4_setfacl -s "$FILESPEC" 2>>"$LOG"

    echo "== 错误条数(多半是极少数非本人属主文件) ==" | tee -a "$LOG"
    grep -ciE 'denied|error|fail' "$LOG" 2>/dev/null | tee -a "$LOG"
    echo "== 收尾验证: 新目录可写性 ==" | tee -a "$LOG"
    verify_one "$ROOT" | tee -a "$LOG"
    echo "[$(date)] DONE. 详见 $LOG"
    ;;

  *)
    echo "用法: bash $0 {--test | --dry-run [ROOT] | --run [ROOT]}"; exit 2 ;;
esac
