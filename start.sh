#!/bin/sh
# Launch from any working directory using only this project's runtime.
set -eu
cd "$(dirname "$0")"
case "${1:-}" in
  -h|--help)
    echo '用法  ./start.sh [qwen|internvl|smolvlm|qwen-rgb|internvl-rgb|hybrid|rules|rgb] [其他 live 参数]'
    echo '默认使用 Qwen3-VL 2B。窗口按 T 换任务，M 切换模型，Enter 开始，F12 停手。'
    echo '任务  --task bin|lift|return|shift    颜色  --color red|white'
    echo '示例  ./start.sh rgb --task shift --color white'
    echo '示例  ./start.sh internvl --disturbance slip'
    exit 0 ;;
  ''|-*) ;;
  *) policy=$1; shift; set -- --policy "$policy" "$@" ;;
esac
exec ./run live "$@"
