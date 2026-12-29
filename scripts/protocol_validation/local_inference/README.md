# NP-01 local inference replay

Run this optional experiment on Linux x86-64 with the experimental BatteryML-Agent branch, its Streamlit and Python dependencies, Bash, curl, unzip and sha256sum. Supply the two local raw files `MATR_batch_20170512.mat` and `MATR_batch_20170630.mat` in one directory. Only the raw files' presence is needed for this UI check. The model receives the readiness flags, YAML text, selected configuration and a CLI diagnostic. It receives no cell measurements.

Use the [Qwen2.5 1.5B Instruct Q4_K_M GGUF](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/resolve/91cad51170dc346986eccefdc2dd33a9da36ead9/qwen2.5-1.5b-instruct-q4_k_m.gguf) and the [llama.cpp b6323 Linux build](https://github.com/ggml-org/llama.cpp/releases/download/b6323/llama-b6323-bin-ubuntu-x64.zip). The script checks both hashes before loading the files. Model weights and binaries are excluded.

```bash
bash setup.sh /path/to/BatteryML-Agent /path/to/raw/MATR /path/to/model.gguf /path/to/llama.zip /path/to/new-directory
```

The final directory must be new. The script runs the following steps.

1. Copy the app into an isolated workspace and include only the two original MATR XGBoost configurations. The first is `matr_1.yaml`. In an unrestricted catalog the first configuration may be `clo.yaml`. Use the protocol configuration selector to choose `matr_1.yaml` explicitly.
2. Leave processed inputs absent and intentionally pass the unsupported `--config` option to the CLI. Check for exit 2 and load this real failure log as the last failed run in Streamlit AppTest. The standard interface does not generate that malformed command.
3. Start llama-server on loopback and invoke **Explain last error**, **Suggest model/config** and **Explain this config** through AppTest. A loopback relay preserves the JSON bodies and forwards the original responses. A nonsecret placeholder satisfies the UI's local key check. No remote API is called.
4. Inspect the app's JSON exports under `evidence/`. Files ending in `_body.json` and `_response.json` contain the matching transport records without headers. The original UI exports retain their pending review status. Compare recommendations with the actual files and validate them independently.

CPU speed and software versions may change latency or output. The UI timeout is 60 seconds per request. These records show optional advice in three cases. They do not measure user effort or support a general claim about model reliability. The script never executes a recommendation or launches model training. In a separate numerical check, the validated command retained the positional YAML path and dropped only `--config`.
