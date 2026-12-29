#!/usr/bin/env bash
# Reproduce the NP-01 live UI actions in a fresh Linux x86-64 scratch directory.
# Install the project's Python and Streamlit dependencies first. No API key required.
set -euo pipefail
if [[ $# -ne 5 ]]; then
  echo 'Usage: bash setup.sh REPO MATR_RAW_DIR MODEL_GGUF LLAMA_SERVER_ZIP FRESH_DIRECTORY' >&2
  exit 2
fi
src=$(realpath "$1")
matr=$(realpath "$2")
model=$(realpath "$3")
release=$(realpath "$4")
here=$(cd "$(dirname "$0")" && pwd)
case "$(realpath -m "$5")/" in "$src/"*) echo "Use a new folder outside the repository." >&2; exit 2 ;; esac
mkdir "$5"
cd "$5"
ln -s "$model" q.gguf
ln -s "$release" server.zip
sha256sum --check <<'HASH'
6a1a2eb6d15622bf3c96857206351ba97e1af16c30d7a74ee38970e434e9407e  q.gguf
6a5ba8b3e9c69ef8318568edfad3617f3d0b2a249ac72c23cf705b1dd8f4a468  server.zip
HASH
unzip -q server.zip -d server
mkdir -p evidence agent/data/{metadata,raw/MATR} agent/configs/baselines/sklearn/xgb
cp "$here/ui.py" .
cp -a "$src"/{batteryml,batteryml_web,bin,docs,image,tests,scripts} agent/
cp "$src"/configs/baselines/sklearn/xgb/matr_{1,2}.yaml agent/configs/baselines/sklearn/xgb/
for name in MATR_batch_20170512.mat MATR_batch_20170630.mat; do
  test -f "$matr/$name"
  ln -s "$matr/$name" agent/data/raw/MATR/
done
echo '[{"name":"MATR","status":"present","path":"data/raw/MATR"}]' > agent/data/metadata/dataset_manifest.json
export PYTHONPATH="$PWD/agent${PYTHONPATH:+:$PYTHONPATH}" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export NO_PROXY=localhost,127.0.0.1 no_proxy=localhost,127.0.0.1 HF_HUB_OFFLINE=1 STREAMLIT_BROWSER_GATHER_USAGE_STATS=false
(
  cd agent
  set +e
  python batteryml_web/core/run_batteryml_cli.py run --config configs/baselines/sklearn/xgb/matr_1.yaml --workspace runs/reference_matr_xgb --train --eval --device cpu --seed 0 --metric RMSE,MAE,MAPE > ../failed.log 2>&1
  echo "$?" > ../failed.exit
)
echo 'python batteryml_web/core/run_batteryml_cli.py run --config configs/baselines/sklearn/xgb/matr_1.yaml --workspace runs/reference_matr_xgb --train --eval --device cpu --seed 0 --metric RMSE,MAE,MAPE' > failed.args
test "$(cat failed.exit)" -eq 2
grep -F -- 'unrecognized arguments: --config' failed.log
LD_LIBRARY_PATH="$PWD/server/build/bin" server/build/bin/llama-server -m q.gguf \
  --host 127.0.0.1 --port 18764 --alias Qwen2.5-1.5B-Instruct-Q4_K_M \
  --threads 3 --threads-batch 3 -c 2048 --ubatch-size 128 --batch-size 256 \
  --parallel 1 --seed 0 -n 512 > server.log 2>&1 &
server=$!
trap 'kill "$server" 2>/dev/null || true' EXIT
for idx in $(seq 1 90); do
  kill -0 "$server"
  if curl --noproxy '*' -fs http://127.0.0.1:18764/health; then break; fi
  sleep 1
done
kill -0 "$server"
curl --noproxy '*' -fsS http://127.0.0.1:18764/health
python -B -u ui.py explain_error suggest_config explain_config > ui.log 2>&1
grep '^MATCH' ui.log
